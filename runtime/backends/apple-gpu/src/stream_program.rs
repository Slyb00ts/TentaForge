// =============================================================================
// File: stream_program.rs
// Description: The host half of the Apple GPU's Stream program for schedule class 5 (profile `qwen4-exp`, kind 14,
//              Qwen4-35B-A3B; TF-P02-140 phase 3, slices 1 to 3): the shared routed-stream plan read at this backend's
//              strides and recipes (a llama.cpp GGUF's and an MLX release's), every plane held to a product this
//              backend computes, the shape held to its kernels, a seat's recurrent page and a position's pool bytes, the
//              landing of the file's bytes into the program's own arena, and the refusals by name of what it does not run.
// Example: let program = stream_program_plan(&metadata)?; let weights = StreamWeights::new(&program, &metadata, arena)?;
// =============================================================================

//! **One plan, AMD's** (CLAUDE.md, "One path": a mechanism of this model is written once). The image's tensors are
//! placed by `tenta_schedule::stream::stream_plan` over the shared tensor list (`tenta_execution_artifact::StreamTensors`)
//! with the interleaved recipes AMD's mixed engine lays a `qwen4exp` file out by (`Q8_0` into ADR-0016's step, code 6;
//! `Q4_K` and `Q6_K` interleaved by 32, codes 7 and 8; `BF16` into its resident step, code 71) and the MLX affine rows
//! (`184 -> 185`, one a setting, `affine_format_recipes`) the Gemma 4 and Qwen3 MLX roads already read. Every one of those
//! layouts is read by a product this backend already computes, so the routed-stream image needs no new product, only the
//! program's own kernels (the routed block, the gated residual, the n-gram layer, the indexer).
//!
//! **Both sources land** (ADR-0068 amendment of 2026-12-09, profile `qwen4-exp` version 3): a llama.cpp GGUF in its
//! form, an MLX release in the checkpoint's, each tensor in its own encoding (an affine plane at its own bits and
//! group). The landing (`tenta_schedule::stream::StreamLanding`) writes every vector as a kernel reads it, llama.cpp's
//! convention (`1 + w`, `-exp(A_log)` under the checkpoint's form), once: nothing on this side touches a value again.
//!
//! **The kernels' contract on the form** ([`STREAM_FORMS`]): the program reads both, and the one place they differ beyond
//! a landed value is the Gated DeltaNet's value-head order (tiled by llama.cpp's converter, grouped by key head in the
//! checkpoint). That order is a parameter of the Gated DeltaNet kernels (`DeltaShape::with_order`), read from
//! `tenta_schedule::stream::StreamParts::form` through [`value_head_order`] (slice 3), so both forms reach the same cut.
//!
//! **The program's arena is its own layout, reserved at the first weights write** (the coordinator, 2026-12-09): the
//! manifest's arena is the file's tensors as stored, which no kernel reads, so a class-5 load holds nothing at
//! `begin_model_load`, and at its first weights write (the metadata whole by then) plans the image and reserves one buffer
//! of [`StreamProgramPlan::weights_bytes`]: the plan's arena, then its vector arena of `f32` values
//! ([`StreamWeights`]). A refusal there is by name and poisons the load; the pricing word answers the same figure
//! (`device_weight_bytes`), so the one budget charges what the load reserves.
//!
//! **The pass** is the hybrid engine's (`hybrid::stream`, slice 5): the cut of an admitted plan builds the program over
//! the hybrid engine's seats, pool and records, and the profile is computed where its real-model run is recorded
//! (`model_load::RUN_PROFILES`). A streamed program, a verify pass and image rows are refused by name.

use crate::placement::{HybridWidths, METAL_BLOCK_POSITIONS, hybrid_seat_state_buffers};
use crate::refusal::{AppleRefusal, AppleResult};
use crate::shape::{BlockFormat, MAX_ATTENTION_WIDTH, ValueHeadOrder};
use tenta_execution_artifact::{
    ResidentFormatRecipe, ResidentMetadata, STREAM_SCHEDULE_CLASS, StreamFigures, StreamForm,
    affine_format_recipes, interleaved_format_recipes,
};
use tenta_pool_runtime::weights::ArenaBuffer;
use tenta_schedule::mixed::MixedPlan;
use tenta_schedule::plane::{Kind, Plane};
use tenta_schedule::stream::{StreamLanded, StreamLanding};

/// **A llama.cpp `qwen4exp` GGUF's form is refused by name at the cut** until one has run on this backend: the profile's
/// recorded run (`model_load::RUN_PROFILES`) is the checkpoint form's, an MLX release's.
pub(crate) const STREAM_LLAMA_CPP_FORM_NOT_RUN: &str = "the Metal Stream program has run the checkpoint form (an MLX \
     release) only: a llama.cpp qwen4exp GGUF's form has no recorded run on this backend";
/// The program holds every layer in memory: no part of its pass reads a staging slot ([`AppleRefusal::StreamedEngine`]).
pub(crate) const STREAMED_STREAM_PROGRAM: &str =
    "the Metal Stream program holds every layer in memory";
/// The pool the program's attention reads is half precision.
pub(crate) const STREAM_FP8_CACHE_REFUSED: &str =
    "the Metal Stream program reads a half-precision key/value cache alone";

/// **The forms the program's kernels read** (`tenta_schedule::stream::stream_plan`'s `reads`): llama.cpp's and the
/// checkpoint's. **Contract**: every kernel whose numbers depend on the form beyond a landed vector reads it from the
/// plan (`StreamParts::form`); today that is the Gated DeltaNet's value-head order alone ([`value_head_order`]: head `v`
/// reads key head `v % key_heads` under llama.cpp's tiling, `v / (value_heads / key_heads)` under the checkpoint's
/// grouping).
pub(crate) const STREAM_FORMS: [StreamForm; 2] = [StreamForm::LlamaCpp, StreamForm::Checkpoint];

/// **The Gated DeltaNet's value-head order of a form**: tiled where llama.cpp's converter reordered the heads, grouped
/// by key head where the checkpoint's are kept as stored. Read by the engine of slice 5, by the tests until then.
#[must_use]
pub(crate) const fn value_head_order(form: StreamForm) -> ValueHeadOrder {
    match form {
        StreamForm::LlamaCpp => ValueHeadOrder::Tiled,
        StreamForm::Checkpoint => ValueHeadOrder::Grouped,
    }
}

/// **The recipes the program's planes are laid out by**: AMD's mixed engine's (`interleaved_format_recipes`) and the MLX
/// affine rows (`affine_format_recipes`, code 185, one a setting: an affine plane keeps its own bits and group), every
/// destination of which a Metal product reads.
#[must_use]
pub(crate) fn stream_recipes() -> Vec<ResidentFormatRecipe> {
    let mut recipes = interleaved_format_recipes();
    recipes.extend(affine_format_recipes());
    recipes
}

/// **The block format of the Metal product that reads a plane of `kind`**: the kinds the program's recipes lay a plane
/// in (the interleaved `Q4_K`, `Q6_K` and `Q8_0` steps, resident `BF16`, MLX affine), as the dense engine's `format_of`
/// answers them; any other kind is refused by name.
///
/// # Errors
///
/// [`AppleRefusal::NotComputed`] for a kind no recipe of the program lays a plane in.
pub(crate) fn program_format(kind: Kind) -> AppleResult<BlockFormat> {
    match kind {
        Kind::Q4 => Ok(BlockFormat::Q4K),
        Kind::Q6 => Ok(BlockFormat::Q6K),
        Kind::Q8 => Ok(BlockFormat::Q8Step),
        Kind::Bf16 => Ok(BlockFormat::Bf16),
        // a half header is read on whole 8-byte words only at groups of at most 64 (`affine_header_bytes`)
        Kind::Affine(setting)
            if setting.header() != tenta_execution_artifact::AffineScaleEncoding::F32
                && setting.group() > 64 =>
        {
            Err(AppleRefusal::NotComputed(format!(
                "an MLX affine plane of group {} under a {:?} header, which no Metal product reads",
                setting.group(),
                setting.header()
            )))
        }
        Kind::Affine(setting) => Ok(BlockFormat::Affine(setting)),
        other => Err(AppleRefusal::NotComputed(format!(
            "a {other:?} plane, which no recipe of the Metal Stream program lays out"
        ))),
    }
}

/// The stride the products read one super-block of `kind` at ([`program_format`]'s block bytes; zero for a kind refused).
#[must_use]
pub(crate) fn program_stride(kind: Kind) -> usize {
    program_format(kind).map_or(0, BlockFormat::block_bytes)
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
    /// The page's bytes: the seat's recurrent places, its n-gram history and its rings (the engine's State record
    /// prices the same places as it cuts them).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn total(&self) -> u64 {
        self.recurrent.iter().sum::<u64>() + self.history + self.rings
    }
}

/// **An admitted routed-stream image, as the program reads it.** The load reserves and lands it; the cut builds the
/// hybrid engine's Stream program from it (`hybrid::stream`).
#[derive(Debug)]
pub(crate) struct StreamProgramPlan {
    /// The shared plan at this backend's strides, its stream part included.
    pub(crate) plan: MixedPlan,
    pub(crate) figures: StreamFigures,
    pub(crate) seat: StreamSeatBytes,
    /// The pool's bytes a position: every sparse-attention layer's key and value in `f16` and its share of the
    /// indexer's pooled key (one `f16` key of the indexer's width a block of `index_block` positions).
    #[cfg(test)]
    pub(crate) position_bytes: u64,
}

impl StreamProgramPlan {
    /// **The plan with its seats' recurrent state in `f32`** where `state_f32` (the bf16 activation road, ADR-0050
    /// amendment of 2026-12-13: oMLX's state), else as planned (half at a head width of 128): each Gated DeltaNet
    /// layer's state priced at the width its record is cut at.
    ///
    /// # Errors
    ///
    /// [`AppleRefusal::ModelManifest`] for figures past `u64`.
    pub(crate) fn with_recurrent_state(mut self, state_f32: bool) -> AppleResult<Self> {
        self.seat = stream_seat_bytes(&self.figures, state_f32)?;
        Ok(self)
    }

    /// **Whether the plan's metadata runs the bf16 activation road** (`crate::hybrid::stream::bf16_road_serves`, the one
    /// rule the road and the seats' `f32` recurrent state are decided by, `LoadPrecision::decide_stream_road`); `false`
    /// where no Metal engine is built.
    #[must_use]
    pub(crate) fn bf16_road_serves(&self) -> bool {
        #[cfg(all(
            feature = "apple-gpu",
            any(target_os = "macos", target_os = "ios"),
            target_arch = "aarch64"
        ))]
        {
            crate::hybrid::stream::bf16_road_serves(&self.plan)
        }
        #[cfg(not(all(
            feature = "apple-gpu",
            any(target_os = "macos", target_os = "ios"),
            target_arch = "aarch64"
        )))]
        {
            false
        }
    }

    /// **The bytes the load reserves** (one device buffer): the plan's arena, then its vector arena, `f32` values from
    /// [`Self::vectors_at`].
    ///
    /// # Errors
    ///
    /// [`AppleRefusal::ModelManifest`] for figures past `u64`.
    pub(crate) fn weights_bytes(&self) -> AppleResult<u64> {
        (self.plan.vector_values.len() as u64)
            .checked_mul(4)
            .and_then(|vectors| vectors.checked_add(self.vectors_at()))
            .ok_or_else(|| refused("the Stream program's arena overflows"))
    }

    /// Where the vector arena begins in the reserved buffer: past the plan's arena (whole 4 KiB pages).
    #[must_use]
    pub(crate) const fn vectors_at(&self) -> u64 {
        self.plan.arena_bytes
    }

    /// The form the image's tensors are stored in, which the program's kernels read ([`STREAM_FORMS`]); the engine of
    /// slice 5 hands its [`value_head_order`] to the Gated DeltaNet kernels.
    #[must_use]
    pub(crate) fn form(&self) -> StreamForm {
        self.plan
            .stream
            .as_deref()
            .map_or(StreamForm::LlamaCpp, |parts| parts.form)
    }
}

fn refused(reason: impl Into<String>) -> AppleRefusal {
    AppleRefusal::ModelManifest(reason.into())
}

/// **The image's plan**, admitted for the program: a class-5 image of a form the kernels read ([`STREAM_FORMS`]), the
/// shared plan at this backend's strides and recipes, every plane in a layout a Metal product reads, and a shape the
/// program's kernels hold.
///
/// # Errors
///
/// [`AppleRefusal::ModelManifest`] naming the record, plane or figure (an affine setting no recipe lays out among
/// them); [`AppleRefusal::NotComputed`] for a plane no Metal product reads.
pub(crate) fn stream_program_plan(metadata: &ResidentMetadata) -> AppleResult<StreamProgramPlan> {
    if metadata.schedule_class != STREAM_SCHEDULE_CLASS {
        return Err(refused(format!(
            "the Metal Stream program runs schedule class {STREAM_SCHEDULE_CLASS}, not {}",
            metadata.schedule_class
        )));
    }
    let plan = tenta_schedule::stream::stream_plan(
        metadata,
        &stream_recipes(),
        program_stride,
        &STREAM_FORMS,
        // the native-format rule: an MLX affine plane keeps its pairs in the release's own width, each kernel widening
        // them exactly as it reads them
        tenta_schedule::stream::StreamAffineHeaders::AsStored,
        // the native-format rule again: a release's bf16 router stays bf16, the route kernels widening it as they read it
        tenta_schedule::stream::StreamRouter::AsStored,
    )
    .map_err(|error| refused(error.to_string()))?;
    let parts = plan
        .stream
        .as_deref()
        .ok_or_else(|| refused("the routed-stream plan carries no stream part"))?;
    let figures = parts.figures;
    for (what, plane) in program_planes(&plan) {
        program_format(plane.kind).map_err(|refusal| match refusal {
            AppleRefusal::NotComputed(reason) => {
                AppleRefusal::NotComputed(format!("the Stream program's {what}: {reason}"))
            }
            other => other,
        })?;
    }
    program_format(plan.embedding_kind).map_err(|refusal| match refusal {
        AppleRefusal::NotComputed(reason) => {
            AppleRefusal::NotComputed(format!("the Stream program's embedding plane: {reason}"))
        }
        other => other,
    })?;
    admit_figures(&figures)?;
    Ok(StreamProgramPlan {
        seat: stream_seat_bytes(&figures, false)?,
        #[cfg(test)]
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
pub(crate) fn stream_seat_bytes(
    f: &StreamFigures,
    state_f32: bool,
) -> AppleResult<StreamSeatBytes> {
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
    let recurrent =
        hybrid_seat_state_buffers(&widths, recurrent_layers, state_f32).ok_or_else(overflow)?;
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

#[cfg(test)]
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

/// **The program's weights as they land** (slice 2): the file's bytes, written at the metadata's arena offsets as the
/// host's verified weights writes bring them, re-laid by the shared landing (`StreamLanding`) into one buffer of
/// [`StreamProgramPlan::weights_bytes`]: a plane at its plan offset, a vector's `f32` values (each as a kernel reads it,
/// the landing's convention applied there and nowhere else) at [`StreamProgramPlan::vectors_at`] plus four bytes a value.
pub(crate) struct StreamWeights<A: ArenaBuffer> {
    landing: StreamLanding,
    arena: A,
    vectors_at: u64,
    vector_values: u64,
}

impl<A: ArenaBuffer> StreamWeights<A> {
    /// The landing of `program`'s destinations into `arena`, a buffer at least [`StreamProgramPlan::weights_bytes`] long.
    ///
    /// # Errors
    ///
    /// [`AppleRefusal::ModelManifest`] for a buffer shorter than the program's bytes, or a plan whose destinations the
    /// landing refuses.
    pub(crate) fn new(
        program: &StreamProgramPlan,
        metadata: &ResidentMetadata,
        arena: A,
    ) -> AppleResult<Self> {
        let need = program.weights_bytes()?;
        if arena.length() < need {
            return Err(refused(format!(
                "the Metal Stream program's arena of {} bytes is shorter than its plan's {need}",
                arena.length()
            )));
        }
        let parts = program
            .plan
            .stream
            .as_deref()
            .ok_or_else(|| refused("the routed-stream plan carries no stream part"))?;
        let landing =
            StreamLanding::new(parts, metadata).map_err(|error| refused(error.to_string()))?;
        Ok(Self {
            landing,
            arena,
            vectors_at: program.vectors_at(),
            vector_values: program.plan.vector_values.len() as u64,
        })
    }

    /// **Lands one verified weights write** of `bytes` at the weights span's `offset` (the metadata's arena offsets):
    /// every destination it completes is written into the buffer at once.
    ///
    /// # Errors
    ///
    /// [`AppleRefusal::ModelManifest`] for a write the landing refuses (past every destination, a destination written
    /// twice, a re-lay refused) or a destination past its part of the buffer.
    pub(crate) fn land(&mut self, offset: u64, bytes: &[u8]) -> AppleResult<()> {
        let landed = self
            .landing
            .land(offset, bytes)
            .map_err(|error| refused(error.to_string()))?;
        for destination in landed {
            let (at, bytes) = match destination {
                StreamLanded::Arena { offset, bytes } => {
                    if offset
                        .checked_add(bytes.len() as u64)
                        .is_none_or(|end| end > self.vectors_at)
                    {
                        return Err(refused(format!(
                            "a plane landed at {offset} lies past the program's arena of {} bytes",
                            self.vectors_at
                        )));
                    }
                    (offset, bytes)
                }
                StreamLanded::Vector { offset, values } => {
                    if offset
                        .checked_add(values.len() as u64)
                        .is_none_or(|end| end > self.vector_values)
                    {
                        return Err(refused(format!(
                            "a vector landed at value {offset} lies past the program's {} values",
                            self.vector_values
                        )));
                    }
                    let bytes = values
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect();
                    (self.vectors_at + offset * 4, bytes)
                }
                StreamLanded::Kept { offset, bytes } => {
                    if offset
                        .checked_add((bytes.len() as u64).div_ceil(4))
                        .is_none_or(|end| end > self.vector_values)
                    {
                        return Err(refused(format!(
                            "a router kept as stored at word {offset} lies past the program's {} words",
                            self.vector_values
                        )));
                    }
                    (self.vectors_at + offset * 4, bytes)
                }
            };
            let at = usize::try_from(at).map_err(|_| refused("a landing past a usize"))?;
            self.arena
                .write(at, &bytes)
                .map_err(|error| refused(error.to_string()))?;
        }
        Ok(())
    }

    /// Whether every destination has landed.
    #[must_use]
    pub(crate) fn whole(&self) -> bool {
        self.landing.whole()
    }

    /// The buffer, once every destination landed.
    ///
    /// # Errors
    ///
    /// [`AppleRefusal::ModelManifest`] while a destination has not landed.
    pub(crate) fn into_arena(self) -> AppleResult<A> {
        if !self.whole() {
            return Err(refused(
                "a routed-stream load sealed before every tensor landed",
            ));
        }
        Ok(self.arena)
    }

    /// `(offset, length)` of the plan's arena and of its vector arena in the buffer.
    #[must_use]
    pub(crate) const fn spans(&self) -> ((u64, u64), (u64, u64)) {
        (
            (0, self.vectors_at),
            (self.vectors_at, self.vector_values * 4),
        )
    }
}

#[cfg(test)]
#[path = "stream_program_tests.rs"]
mod tests;

/// **The Stream program's pass buffers, one role each** (`hybrid::stream`'s scratch): what [`stream_pass_scratch`] sizes.
pub(crate) mod pass_role {
    pub(crate) const STREAM: usize = 0;
    pub(crate) const NORMED: usize = 1;
    pub(crate) const DI: usize = 2;
    pub(crate) const LOW: usize = 3;
    pub(crate) const SCALARS: usize = 4;
    pub(crate) const UP: usize = 5;
    pub(crate) const BLOCK_INPUT: usize = 6;
    pub(crate) const Y: usize = 7;
    pub(crate) const HALF: usize = 8;
    pub(crate) const MIXED: usize = 9;
    pub(crate) const CONVOLVED: usize = 10;
    pub(crate) const Z: usize = 11;
    pub(crate) const ALPHA: usize = 12;
    pub(crate) const BETA: usize = 13;
    pub(crate) const DELTA: usize = 14;
    pub(crate) const QPROJ: usize = 15;
    pub(crate) const KEY: usize = 16;
    pub(crate) const VALUE: usize = 17;
    pub(crate) const QUERY: usize = 18;
    pub(crate) const KEY_NORMED: usize = 19;
    pub(crate) const ATTENDED: usize = 20;
    pub(crate) const INDEX: usize = 21;
    pub(crate) const INDEX_QUERIES: usize = 22;
    pub(crate) const SCORES: usize = 23;
    pub(crate) const MASK: usize = 24;
    pub(crate) const RUN_ROWS: usize = 25;
    pub(crate) const TURNS: usize = 26;
    pub(crate) const ROTARY: usize = 27;
    pub(crate) const IDS: usize = 28;
    pub(crate) const WEIGHTS: usize = 29;
    pub(crate) const GATES: usize = 30;
    pub(crate) const ORDER: usize = 31;
    pub(crate) const SLOT_OF: usize = 32;
    pub(crate) const OFFSETS: usize = 33;
    pub(crate) const WORK: usize = 34;
    pub(crate) const ITEMS: usize = 35;
    pub(crate) const ACTIVATED: usize = 36;
    pub(crate) const OUTPUTS: usize = 37;
    pub(crate) const SHARED_GATE: usize = 38;
    pub(crate) const SHARED_UP: usize = 39;
    pub(crate) const SHARED_ACT: usize = 40;
    pub(crate) const SHARED: usize = 41;
    pub(crate) const EMBEDDED: usize = 42;
    pub(crate) const NGRAM_KEYS: usize = 43;
    pub(crate) const NGRAM_VALUES: usize = 44;
    pub(crate) const NGRAM_GATED: usize = 45;
    pub(crate) const NGRAM_NORMED: usize = 46;
    pub(crate) const TOKENS: usize = 47;
    pub(crate) const LAST: usize = 48;
    pub(crate) const LOGITS: usize = 49;
    pub(crate) const ROUTE_LOGITS: usize = 50;
    pub(crate) const PARTIALS: usize = 51;
    /// The block input's bf16 copy, the operand a prompt pass's expert tiles read.
    pub(crate) const BLOCK_INPUT_BF16: usize = 52;
    /// Each block's expert counts, which the slot order of a pass of several blocks reads.
    pub(crate) const ORDER_COUNTS: usize = 53;
    pub(crate) const ROLES: usize = 54;
}

/// **The wide prompt words the Stream program runs** (`prompt-pass` `parameters[2]`, the widest word a seat is offered,
/// ADR-0050 amendment of 2026-12-08), widest first: a load offered one cuts its pass scratch at it (a fixed part of the
/// working set, the coordinator's ruling of 2026-12-10), runs a lone prompt's joined chunk run in passes of it, and packs
/// several seats' prompt chunks into one pass of at most it. Every row of such a pass is the bits of its seat's own
/// 512-row passes (`stream_engine_tests::qwen4_35b_a3b_rows_bits_do_not_depend_on_the_wide_pass`).
pub const STREAM_WIDE_PASS_WORDS: [u64; 3] = [8_192, 4_096, 2_048];

/// **What a packed prompt pass of several seats carries** (`hybrid::HybridEngine::step_prompts`): at most `rows` rows
/// and `runs` runs, each a prompt chunk of `least` to `most` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PromptPacking {
    pub(crate) rows: usize,
    pub(crate) runs: usize,
    pub(crate) least: usize,
    pub(crate) most: usize,
}

impl PromptPacking {
    /// Whether a prompt chunk of `tokens` tokens is packed.
    pub(crate) const fn takes(self, tokens: usize) -> bool {
        tokens >= self.least && tokens <= self.most
    }
}

/// **What one pass asks of the program's scratch**: its rows, the rows it answers, and its runs' QSA score and mask
/// rows (each run's rows at its own strides, which grow with the run's last position).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StreamPassNeed {
    pub(crate) rows: usize,
    pub(crate) answer_rows: usize,
    pub(crate) score_bytes: usize,
    pub(crate) mask_bytes: usize,
}

impl StreamPassNeed {
    /// **The widest pass of an engine whose prompt passes are at most `chunk` rows over a window of `window`
    /// positions**: [`crate::placement::pass_rows`] rows, every one at the window's last position (its scores and
    /// mask at their widest strides), answering [`crate::placement::PASS_ANSWER_ROWS`] rows (a batched step's, the
    /// widest answer; a prompt chunk answers one).
    pub(crate) fn widest(chunk: u64, window: u64) -> AppleResult<Self> {
        let size = |value: u64| usize::try_from(value).map_err(|_| AppleRefusal::OutOfRange);
        let rows = size(crate::placement::pass_rows(chunk))?;
        let last = size(window.max(1) - 1)?;
        let scores = tenta_schedule::qsa::visible_blocks(last).max(1);
        let mask = tenta_schedule::qsa::mask_words(tenta_schedule::qsa::attended_blocks(last));
        let bytes = |stride: usize| {
            rows.checked_mul(stride)
                .and_then(|values| values.checked_mul(4))
                .ok_or(AppleRefusal::OutOfRange)
        };
        Ok(Self {
            rows,
            answer_rows: size(crate::placement::PASS_ANSWER_ROWS)?.min(rows),
            score_bytes: bytes(scores)?,
            mask_bytes: bytes(mask)?,
        })
    }
}

/// **Every role's bytes for a pass of `need`** ([`pass_role`]), the one sizing the pass takes its buffers by and the
/// working set prices at [`StreamPassNeed::widest`]: the stream's rows, the reads' and writes' rows, the Gated DeltaNet's
/// and the sparse attention's rows, the indexer's rows, scores and mask, the runs' row words, turns and rotary table, the
/// routed block's ids, weights, order and expert work, the shared expert's rows, the n-gram layer's side rows and its
/// products, the tokens, the head's input and logits of the rows answered, the sparse attention's split parts, the
/// block input's bf16 copy (a prompt pass's expert tiles' operand) and the slot order's block counts.
pub(crate) fn stream_pass_scratch(
    f: &StreamFigures,
    rotary_dim: usize,
    need: StreamPassNeed,
) -> AppleResult<[usize; pass_role::ROLES]> {
    use crate::stream_pass_shape::{QSA_PROJECTED, QSA_TURNS, STREAM_ROW_WORDS};
    use pass_role::*;
    use tenta_schedule::qsa::{INDEX_HEADS, INDEX_WIDTH};
    let size = |value: u64| usize::try_from(value).map_err(|_| AppleRefusal::OutOfRange);
    let (hidden, branches, rank) = (size(f.hidden)?, size(f.branches)?, size(f.rank)?);
    let width = hidden * branches;
    let (heads, kv_heads, head_dim) = (size(f.query_heads)?, size(f.kv_heads)?, size(f.head_dim)?);
    let (key_heads, value_heads, state) =
        (size(f.key_heads)?, size(f.value_heads)?, size(f.state)?);
    let channels = (2 * key_heads + value_heads) * state;
    let inner = value_heads * state;
    let attended_width = heads * head_dim;
    let kv = kv_heads * head_dim;
    let shared_width = size(f.shared_width)?;
    let ple = size(f.table_heads)? * size(f.table_width)?;
    let vocabulary = size(f.vocabulary)?;
    let count = need.rows;
    let routed = crate::stream_shape::RoutedShape::new(
        count,
        hidden,
        size(f.experts)?,
        size(f.top_k)?,
        size(f.expert_width)?,
    )?;
    let slots = routed.slots();
    let rotary = crate::shape::RotaryShape::new(
        u32::try_from(count).map_err(|_| AppleRefusal::OutOfRange)?,
        u32::try_from(heads).map_err(|_| AppleRefusal::OutOfRange)?,
        u32::try_from(head_dim).map_err(|_| AppleRefusal::OutOfRange)?,
        u32::try_from(rotary_dim).map_err(|_| AppleRefusal::OutOfRange)?,
        crate::shape::RotaryPairing::Split,
    )?;
    let attention =
        crate::stream_pass_shape::MaskedAttentionShape::new(heads, kv_heads, head_dim, 1)?;
    let widest = width.max(inner).max(attended_width).max(ple).max(hidden);
    let mut sizes = [0_usize; ROLES];
    for (role, bytes) in [
        (STREAM, count * width * 4),
        (NORMED, count * width * 4),
        (DI, count * (rank + branches) * 4),
        (LOW, count * rank * 4),
        (SCALARS, count * branches * 4),
        (UP, count * width * 4),
        (BLOCK_INPUT, count * hidden * 4),
        (Y, count * hidden * 4),
        (HALF, count * widest * 2),
        (MIXED, count * channels * 4),
        (CONVOLVED, count * channels * 4),
        (Z, count * inner * 4),
        (ALPHA, count * value_heads * 4),
        (BETA, count * value_heads * 4),
        (DELTA, count * inner * 4),
        (QPROJ, count * 2 * attended_width * 4),
        (KEY, count * kv * 4),
        (VALUE, count * kv * 4),
        (QUERY, count * attended_width * 4),
        (KEY_NORMED, count * kv * 4),
        (ATTENDED, count * attended_width.max(inner) * 4),
        (INDEX, count * QSA_PROJECTED * 4),
        (INDEX_QUERIES, count * INDEX_HEADS * INDEX_WIDTH * 4),
        (SCORES, need.score_bytes),
        (MASK, need.mask_bytes),
        // each run's own rows, then the pass's (the seats forms of a decode step read the second)
        (RUN_ROWS, 2 * count * STREAM_ROW_WORDS * 4),
        (TURNS, count * QSA_TURNS * 4),
        (ROTARY, rotary.table_bytes()),
        (IDS, slots * 4),
        (WEIGHTS, slots * 4),
        (GATES, count * 4),
        (ORDER, slots * 4),
        (SLOT_OF, slots * 4),
        (OFFSETS, routed.offset_bytes()),
        (WORK, routed.work_bytes()),
        (ITEMS, 4),
        (ACTIVATED, routed.activated_bytes()),
        (OUTPUTS, routed.output_bytes()),
        (SHARED_GATE, count * shared_width * 4),
        (SHARED_UP, count * shared_width * 4),
        (SHARED_ACT, count * shared_width * 4),
        (SHARED, count * hidden * 4),
        (EMBEDDED, count * ple * 4),
        (NGRAM_KEYS, count * width * 4),
        (NGRAM_VALUES, count * hidden * 4),
        (NGRAM_GATED, count * width * 4),
        (NGRAM_NORMED, count * width * 4),
        (TOKENS, count * branches * 4),
        (LAST, need.answer_rows * hidden * 4),
        (LOGITS, need.answer_rows * vocabulary * 4),
        (ROUTE_LOGITS, routed.logits_bytes()),
        (PARTIALS, attention.partial_bytes(count)),
        (BLOCK_INPUT_BF16, count * hidden * 2),
        (ORDER_COUNTS, routed.order_count_bytes()),
    ] {
        sizes[role] = bytes.max(4);
    }
    Ok(sizes)
}

/// **The code the Stream program's kernels take on the device** when the engine compiles them (`StreamKernels::compile`):
/// two of Metal's 8 MiB code chunks since the bf16 activation road's kernels joined them, measured on the M5 Max
/// (2026-12-13: the engine test's gap grew by 8,794,112 bytes over one chunk;
/// `evidence/TF-P02-140/apple-qwen4-bf16-activations-20261213.md`; one chunk on 2026-12-10).
pub(crate) const STREAM_KERNEL_CODE_BYTES: u64 = 16 << 20;

/// **The records a prompt pass cut at a layer's end walks** (ABI 80; ABI 82, the ADR-0013 amendment of 2026-12-11 on a
/// packed call's cut): one a run of the widest packed pass of whole chunks, the widest pass's rows over the prompt
/// pass's (`chunk`), at least one, so a lone pass's cut walks one and a packed pass of the wide word's 2,048 rows in
/// chunks of 512 four. A packed pass of more runs than this (a seat's short last chunk beside full ones) runs whole.
#[must_use]
pub(crate) fn cut_walked_records(chunk: u64, widest: u64) -> usize {
    usize::try_from(widest / chunk.max(1)).unwrap_or(1).max(1)
}

/// **What the working set prices for an admitted program** (passes of at most `chunk` rows over a window of `window`
/// positions): its landed vector arena, its kernels' code ([`STREAM_KERNEL_CODE_BYTES`]), and its pass scratch, [`stream_pass_scratch`] at [`StreamPassNeed::widest`], each
/// role a buffer, in bytes before page rounding.
pub(crate) fn stream_held(
    program: &StreamProgramPlan,
    rotary_dim: usize,
    (chunk, widest): (u64, u64),
    window: u64,
) -> AppleResult<crate::placement::StreamHeld> {
    let sizes = stream_pass_scratch(
        &program.figures,
        rotary_dim,
        StreamPassNeed::widest(widest, window)?,
    )?;
    // (ABI 80) what a prompt pass cut at a layer's end keeps beside the scratch (`hybrid::stream::MetalStream`): the two
    // spare rows its kept `STREAM` and `NORMED` trade places with, and the records it walks ([`cut_walked_records`], one a
    // run of a packed pass, ABI 82), each a buffer a recurrent place of the seat (each Gated DeltaNet layer's state and
    // window, the n-gram history, each sparse-attention layer's ring)
    let attention = program.figures.attention_layers() as u64;
    let ring = program.seat.rings.checked_div(attention).unwrap_or(0);
    let record: Vec<u64> = program
        .seat
        .recurrent
        .iter()
        .copied()
        .chain([program.seat.history])
        .chain(std::iter::repeat_n(ring, attention as usize))
        .collect();
    let records = cut_walked_records(chunk, widest);
    let cut = [
        sizes[pass_role::STREAM] as u64,
        sizes[pass_role::NORMED] as u64,
    ]
    .into_iter()
    .chain(std::iter::repeat_n(record, records).flatten())
    // the hybrid scratch's one-word capture placeholder, taken by a pass no drafter follows (an attached drafter's
    // capture is priced with the drafter)
    .chain([4])
    .map(|bytes| bytes.max(4));
    Ok(crate::placement::StreamHeld {
        vector_bytes: (program.plan.vector_values.len() as u64)
            .checked_mul(4)
            .ok_or(AppleRefusal::OutOfRange)?,
        kernel_code_bytes: STREAM_KERNEL_CODE_BYTES,
        pass_scratch: sizes.iter().map(|bytes| *bytes as u64).chain(cut).collect(),
    })
}
