// =============================================================================
// File: stream_kernels.rs
// Description: The Metal Stream program's own kernels (`stream.metal`, TF-P02-140 phase 3, slices 3 and 4), compiled
//              after the kernel set's source and dispatched through one checked constructor each: the gated residual's
//              norm, write and mix, the routed block's route, order, grouped expert products and combine, the QSA
//              indexer's prep, ring, scores and selection, the attention over the selected blocks, and the n-gram
//              layer's gate, convolution and history.
// Example: let stream = StreamKernels::compile(&device)?; device.run(&[stream.route(shape, x, router, gate, ids, w, g)?])?
// =============================================================================

//! **What the program reuses and what is its own.** The products between these kernels are the kernel set's (the
//! `[down | inject]`, `up`, shared expert and mixer products over the plan's planes), and so are the Gated DeltaNet's
//! (`causal_conv_silu_f32`, `l2_norm_f32`, `gated_delta_*` with the plan's [`crate::shape::ValueHeadOrder`]) and its
//! sigmoid output gate (`rms_norm_f32` over each value head, then `sigmoid_gate_f32` of `z`, the same operations the
//! attention's gate runs). What no Metal kernel computed before is here: the stream's grouped norm and its write, the
//! low-rank mix, the router rule, the slot order, the expert products over a work list and the combine (slice 3); the
//! indexer, the attention over the blocks it selects and the n-gram layer (slice 4). Around those the pass reuses the
//! kernel set's: the index, key/value, query and n-gram products, the attention's head norms and rotary,
//! `kv_append_paged_f16` into the hybrid's paged half pool, and `sigmoid_gate_f32` after the attention.
//!
//! **A row's bits are its own** (`stream.metal`'s header): every constructor sizes its grid by the pass's rows and the
//! model's shape alone, and each kernel's sums run in an order no other row of the pass can move.

use crate::device::{
    KernelInput, KernelOutput, MetalBinding, MetalDevice, MetalDispatch, MetalPipeline,
};
use crate::error::MetalError;
use crate::shape::BlockFormat;
use crate::stream_pass_shape::{
    MASKED_ATTENTION_THREADS, MASKED_COMBINE_THREADS, MaskedAttentionShape, NgramShape,
    QSA_LANE_BLOCK_BYTES, QSA_PREP_THREADS, QSA_SCORE_ROWS, QSA_SCORE_THREADS, QSA_SELECT_THREADS,
    QSA_TURNS, QsaShape, StreamRows,
};
use crate::stream_shape::{
    EXPERT_FORMATS, EXPERT_SIMD_GROUPS, ExpertStack, ROUTE_THREADS, ROUTE_TILE, ROUTE_TILE_THREADS,
    RoutedShape, STREAM_ELEMENT_THREADS, STREAM_NORM_THREADS, StreamReadShape, affine_expert_index,
    expert_format_index,
};
use tenta_schedule::qsa::{INDEX_HEADS, INDEX_WIDTH};

/// The Stream program's own kernels, compiled after [`crate::kernels::KERNEL_SOURCE`] (whose block decoders they read).
pub(crate) const STREAM_SOURCE: &str = include_str!("stream.metal");

const SIMD_WIDTH: usize = 32;

/// **The compiled kernels.**
pub(crate) struct StreamKernels {
    norm: MetalPipeline,
    write_norm: MetalPipeline,
    mix_scalars: MetalPipeline,
    mix_read: MetalPipeline,
    route_logits: MetalPipeline,
    /// A prompt chunk's router logits on the matrix units (the delta rule).
    route_logits_prompt: MetalPipeline,
    route: MetalPipeline,
    order: MetalPipeline,
    combine: MetalPipeline,
    /// One a format of [`EXPERT_FORMATS`], in its order.
    gate_up: Vec<MetalPipeline>,
    down: Vec<MetalPipeline>,
    /// One an MLX affine width and group, in [`affine_expert_index`]'s order (a prompt chunk's run on the matrix units,
    /// [`crate::kernels::KernelSet::expert_gate_up_prompt`]).
    affine_gate_up: Vec<MetalPipeline>,
    affine_down: Vec<MetalPipeline>,
    qsa_prep: MetalPipeline,
    qsa_ring: MetalPipeline,
    qsa_scores: MetalPipeline,
    qsa_select: MetalPipeline,
    masked_attention: MetalPipeline,
    masked_combine: MetalPipeline,
    ngram_gate: MetalPipeline,
    ngram_conv: MetalPipeline,
    ngram_keep: MetalPipeline,
}

fn at_least(argument: &'static str, actual: usize, needed: usize) -> Result<(), MetalError> {
    if actual < needed {
        return Err(MetalError::BufferTooSmall {
            argument,
            needed,
            actual,
        });
    }
    Ok(())
}

/// A kernel written for exactly `threads` threads a threadgroup, refused where its pipeline cannot run that many.
fn fixed_threads(pipeline: &MetalPipeline, threads: usize) -> Result<usize, MetalError> {
    let maximum = pipeline.max_threads_per_threadgroup();
    if threads > maximum {
        return Err(MetalError::InvalidThreadgroup {
            requested: threads,
            maximum,
        });
    }
    Ok(threads)
}

/// **The rows buffer holds `rows`' words**: the kernels read the rows the host checked, never others.
fn held_rows(kernel: &'static str, rows: &StreamRows, bytes: &[u8]) -> Result<(), MetalError> {
    let words = rows.bytes();
    if bytes.get(..words.len()) != Some(&words[..]) {
        return Err(MetalError::InvalidShape {
            kernel,
            reason: "the rows buffer does not hold the pass's rows".to_owned(),
        });
    }
    Ok(())
}

/// One element a thread, `STREAM_ELEMENT_THREADS` a threadgroup.
fn element_groups(pipeline: &MetalPipeline, elements: usize) -> ([usize; 3], [usize; 3]) {
    let threads = STREAM_ELEMENT_THREADS.min(pipeline.max_threads_per_threadgroup());
    ([elements.div_ceil(threads).max(1), 1, 1], [threads, 1, 1])
}

/// **The pipeline of an expert product over `stack`** and its threads: a block format's four SIMD groups, an MLX affine
/// width and group's `min(8, steps)` over `columns`.
fn stack_pipeline<'a>(
    (blocks, affine): (&'a [MetalPipeline], &'a [MetalPipeline]),
    stack: ExpertStack,
    columns: usize,
) -> Result<(&'a MetalPipeline, usize), MetalError> {
    let refused = || MetalError::InvalidShape {
        kernel: "stream_expert_gate_up",
        reason: format!("no expert product reads {:?}", stack.format),
    };
    let pipeline = match stack.format {
        BlockFormat::Affine(setting) => {
            let pipeline = affine_expert_index(setting.bits(), setting.group())
                .and_then(|index| affine.get(index))
                .ok_or_else(refused)?;
            let threads = ExpertStack::affine_split(columns) * SIMD_WIDTH;
            return Ok((pipeline, fixed_threads(pipeline, threads)?));
        }
        format => expert_format_index(format)
            .and_then(|index| blocks.get(index))
            .ok_or_else(refused)?,
    };
    Ok((
        pipeline,
        fixed_threads(pipeline, EXPERT_SIMD_GROUPS * SIMD_WIDTH)?,
    ))
}

impl StreamKernels {
    /// Compiles [`STREAM_SOURCE`] after the kernel set's source and builds every pipeline.
    ///
    /// # Errors
    ///
    /// The compiler's refusal, a missing function, or a pipeline of another SIMD width.
    pub(crate) fn compile(device: &MetalDevice) -> Result<Self, MetalError> {
        let library = device.compile(&format!(
            "{}\n{STREAM_SOURCE}",
            crate::kernels::KERNEL_SOURCE
        ))?;
        let pipeline = |name: &str| device.pipeline(&library, name);
        let mut gate_up = Vec::with_capacity(EXPERT_FORMATS.len());
        let mut down = Vec::with_capacity(EXPERT_FORMATS.len());
        for name in EXPERT_FORMATS {
            gate_up.push(pipeline(&format!("stream_expert_gate_up_{name}"))?);
            down.push(pipeline(&format!("stream_expert_down_{name}"))?);
        }
        let (mut affine_gate_up, mut affine_down) = (Vec::new(), Vec::new());
        for bits in tenta_execution_artifact::AFFINE_BITS {
            for group in tenta_execution_artifact::AFFINE_GROUPS {
                let setting = format!("b{bits}_g{group}");
                affine_gate_up.push(pipeline(&format!(
                    "stream_expert_gate_up_affine_{setting}"
                ))?);
                affine_down.push(pipeline(&format!("stream_expert_down_affine_{setting}"))?);
            }
        }
        Ok(Self {
            norm: pipeline("stream_norm_f32")?,
            write_norm: pipeline("stream_write_norm_f32")?,
            mix_scalars: pipeline("stream_mix_scalars_f32")?,
            mix_read: pipeline("stream_mix_read_f32")?,
            route_logits: pipeline("stream_route_logits_f32")?,
            route_logits_prompt: pipeline("stream_route_logits_prompt_f32")?,
            route: pipeline("stream_route_f32")?,
            order: pipeline("stream_route_order")?,
            combine: pipeline("stream_combine_f32")?,
            gate_up,
            down,
            affine_gate_up,
            affine_down,
            qsa_prep: pipeline("stream_qsa_prep_f32")?,
            qsa_ring: pipeline("stream_qsa_ring_f32")?,
            qsa_scores: pipeline("stream_qsa_scores_f32")?,
            qsa_select: pipeline("stream_qsa_select_u32")?,
            masked_attention: pipeline("stream_masked_attention_f16")?,
            masked_combine: pipeline("stream_masked_combine_f32")?,
            ngram_gate: pipeline("stream_ngram_gate_f32")?,
            ngram_conv: pipeline("stream_ngram_conv_f32")?,
            ngram_keep: pipeline("stream_ngram_keep_f32")?,
        })
    }

    /// **The stream's grouped norm**: `normed[row][b] = (R_b · inverse_b) · gain_b` for every branch of every row.
    pub(crate) fn stream_norm<'a>(
        &'a self,
        shape: StreamReadShape,
        stream: impl KernelInput<'a>,
        gain: impl KernelInput<'a>,
        normed: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("stream", stream.byte_len(), shape.stream_bytes())?;
        at_least("gain", gain.byte_len(), shape.gain_bytes())?;
        at_least("normed", normed.byte_len(), shape.stream_bytes())?;
        let threads = fixed_threads(&self.norm, STREAM_NORM_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.norm,
            vec![
                stream.bind(),
                gain.bind(),
                normed.bind(),
                MetalBinding::Inline(shape.norm_words()),
            ],
            shape.norm_groups(),
            [threads, 1, 1],
        ))
    }

    /// **The block's write, then the next read's norm**: `R_b += y · s_b` in place (`s` a layer read's `branches`
    /// scalars a row), then [`Self::stream_norm`] of the written stream.
    pub(crate) fn stream_write_norm<'a>(
        &'a self,
        shape: StreamReadShape,
        stream: impl KernelOutput<'a>,
        output: impl KernelInput<'a>,
        scalars: impl KernelInput<'a>,
        gain: impl KernelInput<'a>,
        normed: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("stream", stream.byte_len(), shape.stream_bytes())?;
        at_least("output", output.byte_len(), shape.hidden_bytes())?;
        at_least("scalars", scalars.byte_len(), shape.write_scalar_bytes())?;
        at_least("gain", gain.byte_len(), shape.gain_bytes())?;
        at_least("normed", normed.byte_len(), shape.stream_bytes())?;
        let threads = fixed_threads(&self.write_norm, STREAM_NORM_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.write_norm,
            vec![
                stream.bind(),
                output.bind(),
                scalars.bind(),
                gain.bind(),
                normed.bind(),
                MetalBinding::Inline(shape.norm_words()),
            ],
            shape.norm_groups(),
            [threads, 1, 1],
        ))
    }

    /// **The low-rank mix's activations and the write scalars** from the `[down | inject]` product's rows.
    pub(crate) fn stream_mix_scalars<'a>(
        &'a self,
        shape: StreamReadShape,
        di: impl KernelInput<'a>,
        low: impl KernelOutput<'a>,
        scalars: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("di", di.byte_len(), shape.di_bytes())?;
        at_least("low", low.byte_len(), shape.low_bytes())?;
        at_least("scalars", scalars.byte_len(), shape.scalar_bytes())?;
        let threads = STREAM_ELEMENT_THREADS.min(self.mix_scalars.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.mix_scalars,
            vec![
                di.bind(),
                low.bind(),
                scalars.bind(),
                MetalBinding::Inline(shape.mix_scalars_words()),
            ],
            [
                (shape.rows() * (shape.rank() + shape.injects())).div_ceil(threads),
                1,
                1,
            ],
            [threads, 1, 1],
        ))
    }

    /// **The block input** from the `up` product's rows and the normed stream.
    pub(crate) fn stream_mix_read<'a>(
        &'a self,
        shape: StreamReadShape,
        up: impl KernelInput<'a>,
        normed: impl KernelInput<'a>,
        mixed: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("up", up.byte_len(), shape.up_bytes())?;
        at_least("normed", normed.byte_len(), shape.stream_bytes())?;
        at_least("mixed", mixed.byte_len(), shape.hidden_bytes())?;
        let threads = STREAM_ELEMENT_THREADS.min(self.mix_read.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.mix_read,
            vec![
                up.bind(),
                normed.bind(),
                mixed.bind(),
                MetalBinding::Inline(shape.mix_read_words()),
            ],
            [(shape.rows() * shape.hidden()).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **Every row's router logits**: each expert's, then the shared expert's gate logit, `experts + 1` a row. `prompt`
    /// is a prompt chunk's pass (the delta rule): its logits run on the matrix units in the tile's order
    /// (`stream_route_logits_prompt_f32`), every other pass's in a decode row's own order.
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for a prompt chunk whose hidden size is not whole [`ROUTE_TILE`]-column stages;
    /// [`MetalError::BufferTooSmall`] for a short buffer.
    pub(crate) fn route_logits<'a>(
        &'a self,
        shape: RoutedShape,
        prompt: bool,
        input: impl KernelInput<'a>,
        router: impl KernelInput<'a>,
        shared_gate: impl KernelInput<'a>,
        logits: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("input", input.byte_len(), shape.hidden_bytes())?;
        at_least("router", router.byte_len(), shape.router_bytes())?;
        at_least("shared_gate", shared_gate.byte_len(), shape.hidden() * 4)?;
        at_least("logits", logits.byte_len(), shape.logits_bytes())?;
        if prompt {
            if !shape.hidden().is_multiple_of(ROUTE_TILE) {
                return Err(MetalError::InvalidShape {
                    kernel: "stream_route_logits_prompt_f32",
                    reason: format!(
                        "a hidden size of {} is not whole {ROUTE_TILE}-column stages",
                        shape.hidden()
                    ),
                });
            }
            let threads = fixed_threads(&self.route_logits_prompt, ROUTE_TILE_THREADS)?;
            return Ok(MetalDispatch::checked(
                &self.route_logits_prompt,
                vec![
                    input.bind(),
                    router.bind(),
                    shared_gate.bind(),
                    logits.bind(),
                    MetalBinding::Inline(shape.route_words()),
                    MetalBinding::Inline(crate::stream_shape::words(&[u32::try_from(
                        shape.rows(),
                    )
                    .map_err(|_| MetalError::InvalidShape {
                        kernel: "stream_route_logits_prompt_f32",
                        reason: "rows past 32 bits".to_owned(),
                    })?])),
                ],
                shape.route_logit_tiles(),
                [threads, 1, 1],
            ));
        }
        let threads = fixed_threads(&self.route_logits, ROUTE_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.route_logits,
            vec![
                input.bind(),
                router.bind(),
                shared_gate.bind(),
                logits.bind(),
                MetalBinding::Inline(shape.route_words()),
            ],
            shape.route_logit_groups(),
            [threads, 1, 1],
        ))
    }

    /// **Every row's route** from its logits ([`Self::route_logits`]): its `top_k` experts ascending and their weights,
    /// and the shared expert's gate.
    pub(crate) fn route<'a>(
        &'a self,
        shape: RoutedShape,
        logits: impl KernelInput<'a>,
        ids: impl KernelOutput<'a>,
        weights: impl KernelOutput<'a>,
        gates: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("logits", logits.byte_len(), shape.logits_bytes())?;
        at_least("ids", ids.byte_len(), shape.slot_bytes())?;
        at_least("weights", weights.byte_len(), shape.slot_bytes())?;
        at_least("gates", gates.byte_len(), shape.gate_bytes())?;
        let threads = fixed_threads(&self.route, ROUTE_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.route,
            vec![
                logits.bind(),
                ids.bind(),
                weights.bind(),
                gates.bind(),
                MetalBinding::Inline(shape.route_words()),
            ],
            [shape.rows(), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **The pass's slot order and work list** from its ids.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn order<'a>(
        &'a self,
        shape: RoutedShape,
        ids: impl KernelInput<'a>,
        order: impl KernelOutput<'a>,
        slot_of: impl KernelOutput<'a>,
        offsets: impl KernelOutput<'a>,
        work: impl KernelOutput<'a>,
        items: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("ids", ids.byte_len(), shape.slot_bytes())?;
        at_least("order", order.byte_len(), shape.slot_bytes())?;
        at_least("slot_of", slot_of.byte_len(), shape.slot_bytes())?;
        at_least("offsets", offsets.byte_len(), shape.offset_bytes())?;
        at_least("work", work.byte_len(), shape.work_bytes())?;
        at_least("items", items.byte_len(), 4)?;
        let threads = fixed_threads(&self.order, ROUTE_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.order,
            vec![
                ids.bind(),
                order.bind(),
                slot_of.bind(),
                offsets.bind(),
                work.bind(),
                items.bind(),
                MetalBinding::Inline(shape.order_words()),
            ],
            [1, 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **The grouped gate and up products with their activation**: each sorted position's `width` activated values
    /// from its row of `input` and its expert's planes in the two stacks, in a decode row's own order (a prompt chunk's
    /// MLX affine products run on the matrix units, [`crate::kernels::KernelSet::expert_gate_up_prompt`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gate_up<'a>(
        &'a self,
        shape: RoutedShape,
        gate: ExpertStack,
        up: ExpertStack,
        gate_planes: impl KernelInput<'a>,
        up_planes: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        order: impl KernelInput<'a>,
        work: impl KernelInput<'a>,
        items: impl KernelInput<'a>,
        activated: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if !gate.pairs_with(up) {
            return Err(MetalError::InvalidShape {
                kernel: "stream_expert_gate_up",
                reason: format!(
                    "a gate stack of {:?} beside an up stack of {:?}: one product reads them together",
                    gate.format, up.format
                ),
            });
        }
        let (pipeline, threads) =
            stack_pipeline((&self.gate_up, &self.affine_gate_up), gate, shape.hidden())?;
        let words = gate.words(shape.width(), shape.hidden(), up, shape.top_k())?;
        at_least(
            "gate_planes",
            gate_planes.byte_len(),
            gate.stack_bytes(shape.experts()),
        )?;
        at_least(
            "up_planes",
            up_planes.byte_len(),
            up.stack_bytes(shape.experts()),
        )?;
        at_least("input", input.byte_len(), shape.hidden_bytes())?;
        at_least("order", order.byte_len(), shape.slot_bytes())?;
        at_least("work", work.byte_len(), shape.work_bytes())?;
        at_least("items", items.byte_len(), 4)?;
        at_least("activated", activated.byte_len(), shape.activated_bytes())?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                gate_planes.bind(),
                up_planes.bind(),
                input.bind(),
                order.bind(),
                work.bind(),
                items.bind(),
                activated.bind(),
                MetalBinding::Inline(words),
            ],
            shape.expert_groups(gate, shape.width()),
            [threads, 1, 1],
        ))
    }

    /// **The grouped down product**: each sorted position's `hidden` outputs from its activated row and its expert's
    /// plane, in a decode row's own order as [`Self::gate_up`]'s.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn down<'a>(
        &'a self,
        shape: RoutedShape,
        down: ExpertStack,
        planes: impl KernelInput<'a>,
        activated: impl KernelInput<'a>,
        work: impl KernelInput<'a>,
        items: impl KernelInput<'a>,
        outputs: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let (pipeline, threads) =
            stack_pipeline((&self.down, &self.affine_down), down, shape.width())?;
        let words = down.words(shape.hidden(), shape.width(), down, shape.top_k())?;
        at_least(
            "planes",
            planes.byte_len(),
            down.stack_bytes(shape.experts()),
        )?;
        at_least("activated", activated.byte_len(), shape.activated_bytes())?;
        at_least("work", work.byte_len(), shape.work_bytes())?;
        at_least("items", items.byte_len(), 4)?;
        at_least("outputs", outputs.byte_len(), shape.output_bytes())?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                planes.bind(),
                activated.bind(),
                work.bind(),
                items.bind(),
                outputs.bind(),
                MetalBinding::Inline(words),
            ],
            shape.expert_groups(down, shape.hidden()),
            [threads, 1, 1],
        ))
    }

    /// **The combine**: each row's experts' outputs weighted in ascending order, then its shared expert's gated output.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn combine<'a>(
        &'a self,
        shape: RoutedShape,
        outputs: impl KernelInput<'a>,
        slot_of: impl KernelInput<'a>,
        weights: impl KernelInput<'a>,
        shared: impl KernelInput<'a>,
        gates: impl KernelInput<'a>,
        combined: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("outputs", outputs.byte_len(), shape.output_bytes())?;
        at_least("slot_of", slot_of.byte_len(), shape.slot_bytes())?;
        at_least("weights", weights.byte_len(), shape.slot_bytes())?;
        at_least("shared", shared.byte_len(), shape.hidden_bytes())?;
        at_least("gates", gates.byte_len(), shape.gate_bytes())?;
        at_least("combined", combined.byte_len(), shape.hidden_bytes())?;
        let threads = STREAM_ELEMENT_THREADS.min(self.combine.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.combine,
            vec![
                outputs.bind(),
                slot_of.bind(),
                weights.bind(),
                shared.bind(),
                gates.bind(),
                combined.bind(),
                MetalBinding::Inline(shape.combine_words()),
            ],
            [(shape.rows() * shape.hidden()).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **The indexer's prep**: every row's four query heads normed and turned at its position into `queries`, and the
    /// key of every block a row closes pooled from the pass's raw keys and its seat's ring into the index lane.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_prep<'a>(
        &'a self,
        shape: QsaShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        projected: impl KernelInput<'a>,
        turns: impl KernelInput<'a>,
        gains: [impl KernelInput<'a>; 2],
        ring: impl KernelInput<'a>,
        table: impl KernelInput<'a>,
        queries: impl KernelOutput<'a>,
        index_keys: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let k = "stream_qsa_prep_f32";
        held_rows(k, rows, rows_buffer.host_bytes())?;
        let count = rows.rows();
        at_least(
            "projected",
            projected.byte_len(),
            count * shape.projected_stride() * 4,
        )?;
        at_least("turns", turns.byte_len(), count * QSA_TURNS * 4)?;
        let [query_gain, key_gain] = gains;
        at_least("query_gain", query_gain.byte_len(), INDEX_WIDTH * 4)?;
        at_least("key_gain", key_gain.byte_len(), INDEX_WIDTH * 4)?;
        at_least(
            "ring",
            ring.byte_len(),
            rows.records() * shape.ring_stride() * 4,
        )?;
        at_least(
            "queries",
            queries.byte_len(),
            count * INDEX_HEADS * INDEX_WIDTH * 4,
        )?;
        rows.hold_table(
            k,
            table.host_bytes(),
            index_keys.byte_len() / QSA_LANE_BLOCK_BYTES,
        )?;
        let threads = fixed_threads(&self.qsa_prep, QSA_PREP_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.qsa_prep,
            vec![
                projected.bind(),
                rows_buffer.bind(),
                turns.bind(),
                query_gain.bind(),
                key_gain.bind(),
                ring.bind(),
                table.bind(),
                queries.bind(),
                index_keys.bind(),
                MetalBinding::Inline(shape.prep_words(rows)),
            ],
            [count, 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **The rings after the pass**: the raw keys of each seat's open block at its last row, run after the prep.
    pub(crate) fn qsa_ring<'a>(
        &'a self,
        shape: QsaShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        projected: impl KernelInput<'a>,
        ring: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        held_rows("stream_qsa_ring_f32", rows, rows_buffer.host_bytes())?;
        at_least(
            "projected",
            projected.byte_len(),
            rows.rows() * shape.projected_stride() * 4,
        )?;
        at_least(
            "ring",
            ring.byte_len(),
            rows.records() * shape.ring_stride() * 4,
        )?;
        let (groups, threads) = element_groups(&self.qsa_ring, rows.rows() * INDEX_WIDTH);
        Ok(MetalDispatch::checked(
            &self.qsa_ring,
            vec![
                projected.bind(),
                rows_buffer.bind(),
                ring.bind(),
                MetalBinding::Inline(shape.ring_words(rows)),
            ],
            groups,
            threads,
        ))
    }

    /// **Every complete block's score** of every row, `tenta_schedule::qsa::score` bit for bit, in the tiling
    /// [`QsaShape::score_rows`] chooses.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_scores<'a>(
        &'a self,
        shape: QsaShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        queries: impl KernelInput<'a>,
        index_keys: impl KernelInput<'a>,
        table: impl KernelInput<'a>,
        scores: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let group_rows = shape.score_rows(rows);
        self.qsa_scores_in_groups(
            shape,
            rows,
            (rows_buffer, queries, index_keys, table),
            scores,
            group_rows,
        )
    }

    /// [`Self::qsa_scores`] with `group_rows` rows a threadgroup, one or [`QSA_SCORE_ROWS`]: the same bits either way.
    pub(crate) fn qsa_scores_in_groups<'a>(
        &'a self,
        shape: QsaShape,
        rows: &StreamRows,
        (rows_buffer, queries, index_keys, table): (
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
        ),
        scores: impl KernelOutput<'a>,
        group_rows: usize,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let k = "stream_qsa_scores_f32";
        if group_rows != 1 && group_rows != QSA_SCORE_ROWS {
            return Err(MetalError::InvalidShape {
                kernel: k,
                reason: format!("{group_rows} rows a threadgroup: one or {QSA_SCORE_ROWS}"),
            });
        }
        held_rows(k, rows, rows_buffer.host_bytes())?;
        shape.hold(rows)?;
        let count = rows.rows();
        at_least(
            "queries",
            queries.byte_len(),
            count * INDEX_HEADS * INDEX_WIDTH * 4,
        )?;
        at_least(
            "scores",
            scores.byte_len(),
            count * shape.score_stride() * 4,
        )?;
        rows.hold_table(
            k,
            table.host_bytes(),
            index_keys.byte_len() / QSA_LANE_BLOCK_BYTES,
        )?;
        let threads = fixed_threads(&self.qsa_scores, QSA_SCORE_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.qsa_scores,
            vec![
                queries.bind(),
                index_keys.bind(),
                table.bind(),
                rows_buffer.bind(),
                scores.bind(),
                MetalBinding::Inline(shape.score_words(rows, group_rows)),
            ],
            shape.score_groups(rows, group_rows),
            [threads, 1, 1],
        ))
    }

    /// **Every row's mask of attended blocks** from its scores, `tenta_schedule::qsa::select_words` bit for bit.
    pub(crate) fn qsa_select<'a>(
        &'a self,
        shape: QsaShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        scores: impl KernelInput<'a>,
        mask: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        held_rows("stream_qsa_select_u32", rows, rows_buffer.host_bytes())?;
        shape.hold(rows)?;
        let count = rows.rows();
        at_least(
            "scores",
            scores.byte_len(),
            count * shape.score_stride() * 4,
        )?;
        at_least("mask", mask.byte_len(), count * shape.mask_stride() * 4)?;
        let threads = fixed_threads(&self.qsa_select, QSA_SELECT_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.qsa_select,
            vec![
                scores.bind(),
                rows_buffer.bind(),
                mask.bind(),
                MetalBinding::Inline(shape.select_words(rows)),
            ],
            [count, 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **The attention over each row's selected blocks** (ungated) from the paged half cache: a row whose walk is long
    /// writes its splits' parts to `partials`, and [`Self::masked_combine`] then writes its output.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn masked_attention<'a>(
        &'a self,
        shape: MaskedAttentionShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        query: impl KernelInput<'a>,
        cache: [impl KernelInput<'a>; 2],
        table: impl KernelInput<'a>,
        mask: impl KernelInput<'a>,
        (output, partials): (impl KernelOutput<'a>, impl KernelOutput<'a>),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let k = "stream_masked_attention_f16";
        held_rows(k, rows, rows_buffer.host_bytes())?;
        shape.hold(rows)?;
        let count = rows.rows();
        let [keys, values] = cache;
        at_least("query", query.byte_len(), count * shape.row_values() * 4)?;
        at_least("mask", mask.byte_len(), count * shape.mask_stride() * 4)?;
        at_least("output", output.byte_len(), count * shape.row_values() * 4)?;
        at_least("partials", partials.byte_len(), shape.partial_bytes(count))?;
        let pool_blocks = keys.byte_len().min(values.byte_len()) / shape.pool_block_bytes();
        rows.hold_table(k, table.host_bytes(), pool_blocks)?;
        let threads = fixed_threads(&self.masked_attention, MASKED_ATTENTION_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.masked_attention,
            vec![
                query.bind(),
                keys.bind(),
                values.bind(),
                output.bind(),
                table.bind(),
                rows_buffer.bind(),
                mask.bind(),
                MetalBinding::Inline(shape.words(rows)),
                partials.bind(),
            ],
            [shape.query_heads(), count, shape.most_splits()],
            [threads, 1, 1],
        ))
    }

    /// **The output of each (head, row) that [`Self::masked_attention`] walked in several splits**, from their parts
    /// in split order; every other row's output is left as that kernel wrote it.
    pub(crate) fn masked_combine<'a>(
        &'a self,
        shape: MaskedAttentionShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        partials: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let k = "stream_masked_combine_f32";
        held_rows(k, rows, rows_buffer.host_bytes())?;
        let count = rows.rows();
        at_least("partials", partials.byte_len(), shape.partial_bytes(count))?;
        at_least("output", output.byte_len(), count * shape.row_values() * 4)?;
        let threads = fixed_threads(&self.masked_combine, MASKED_COMBINE_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.masked_combine,
            vec![
                partials.bind(),
                output.bind(),
                rows_buffer.bind(),
                MetalBinding::Inline(shape.words(rows)),
            ],
            [shape.query_heads(), count, 1],
            [threads, 1, 1],
        ))
    }

    /// **The n-gram layer's gate**: each row's branches' gated values `u` and their norm `n` from its stream, its key
    /// product's rows and its value product's row (`gains`: the key's, the query's and the convolution's).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ngram_gate<'a>(
        &'a self,
        shape: NgramShape,
        rows: &StreamRows,
        stream: impl KernelInput<'a>,
        keys: impl KernelInput<'a>,
        values: impl KernelInput<'a>,
        gains: [impl KernelInput<'a>; 3],
        gated: impl KernelOutput<'a>,
        normed: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let count = rows.rows();
        let width = shape.width();
        at_least("stream", stream.byte_len(), count * width * 4)?;
        at_least("keys", keys.byte_len(), count * shape.key_stride() * 4)?;
        at_least(
            "values",
            values.byte_len(),
            count * shape.value_stride() * 4,
        )?;
        let [key_gain, query_gain, conv_gain] = gains;
        for (argument, gain) in [
            ("key_gain", key_gain.byte_len()),
            ("query_gain", query_gain.byte_len()),
            ("conv_gain", conv_gain.byte_len()),
        ] {
            at_least(argument, gain, width * 4)?;
        }
        at_least("gated", gated.byte_len(), count * width * 4)?;
        at_least("normed", normed.byte_len(), count * width * 4)?;
        let threads = fixed_threads(&self.ngram_gate, STREAM_NORM_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.ngram_gate,
            vec![
                stream.bind(),
                keys.bind(),
                values.bind(),
                key_gain.bind(),
                query_gain.bind(),
                conv_gain.bind(),
                gated.bind(),
                normed.bind(),
                MetalBinding::Inline(shape.gate_words()),
            ],
            [shape.branches(), count, 1],
            [threads, 1, 1],
        ))
    }

    /// **The n-gram layer's convolution and its addition to the stream**: `R += u + silu(conv(n))`, the earlier rows'
    /// `n` from the pass or from each seat's history.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ngram_conv<'a>(
        &'a self,
        shape: NgramShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        normed: impl KernelInput<'a>,
        gated: impl KernelInput<'a>,
        history: impl KernelInput<'a>,
        conv: impl KernelInput<'a>,
        stream: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        held_rows("stream_ngram_conv_f32", rows, rows_buffer.host_bytes())?;
        let (count, width) = (rows.rows(), shape.width());
        at_least("normed", normed.byte_len(), count * width * 4)?;
        at_least("gated", gated.byte_len(), count * width * 4)?;
        at_least(
            "history",
            history.byte_len(),
            rows.records() * shape.history_stride() * 4,
        )?;
        at_least("conv", conv.byte_len(), width * shape.taps() * 4)?;
        at_least("stream", stream.byte_len(), count * width * 4)?;
        let (groups, threads) = element_groups(&self.ngram_conv, count * width);
        Ok(MetalDispatch::checked(
            &self.ngram_conv,
            vec![
                normed.bind(),
                gated.bind(),
                history.bind(),
                conv.bind(),
                rows_buffer.bind(),
                stream.bind(),
                MetalBinding::Inline(shape.conv_words(rows)),
            ],
            groups,
            threads,
        ))
    }

    /// **The histories after the pass**: each seat's last rows' `n`, run after the convolution.
    pub(crate) fn ngram_keep<'a>(
        &'a self,
        shape: NgramShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        normed: impl KernelInput<'a>,
        history: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        held_rows("stream_ngram_keep_f32", rows, rows_buffer.host_bytes())?;
        let (count, width) = (rows.rows(), shape.width());
        at_least("normed", normed.byte_len(), count * width * 4)?;
        at_least(
            "history",
            history.byte_len(),
            rows.records() * shape.history_stride() * 4,
        )?;
        let (groups, threads) = element_groups(&self.ngram_keep, count * width);
        Ok(MetalDispatch::checked(
            &self.ngram_keep,
            vec![
                normed.bind(),
                rows_buffer.bind(),
                history.bind(),
                MetalBinding::Inline(shape.conv_words(rows)),
            ],
            groups,
            threads,
        ))
    }
}

#[cfg(test)]
#[path = "stream_kernels_device_tests.rs"]
mod device_tests;

#[cfg(test)]
#[path = "stream_attention_device_tests.rs"]
mod attention_device_tests;
