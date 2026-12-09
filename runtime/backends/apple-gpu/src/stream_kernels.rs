// =============================================================================
// File: stream_kernels.rs
// Description: The Metal Stream program's own kernels (`stream.metal`, TF-P02-140 phase 3, slice 3), compiled after the
//              kernel set's source and dispatched through one checked constructor each: the gated residual's norm, write
//              and mix, and the routed block's route, order, grouped expert products and combine.
// Example: let stream = StreamKernels::compile(&device)?; device.run(&[stream.route(shape, x, router, gate, ids, w, g)?])?
// =============================================================================

//! **What the program reuses and what is its own.** The products between these kernels are the kernel set's (the
//! `[down | inject]`, `up`, shared expert and mixer products over the plan's planes), and so are the Gated DeltaNet's
//! (`causal_conv_silu_f32`, `l2_norm_f32`, `gated_delta_*` with the plan's [`crate::shape::ValueHeadOrder`]) and its
//! sigmoid output gate (`rms_norm_f32` over each value head, then `sigmoid_gate_f32` of `z`, the same operations the
//! attention's gate runs). What no Metal kernel computed before is here: the stream's grouped norm and its write, the
//! low-rank mix, the router rule, the slot order, the expert products over a work list and the combine.
//!
//! **A row's bits are its own** (`stream.metal`'s header): every constructor sizes its grid by the pass's rows and the
//! model's shape alone, and each kernel's sums run in an order no other row of the pass can move.

use crate::device::{
    KernelInput, KernelOutput, MetalBinding, MetalDevice, MetalDispatch, MetalPipeline,
};
use crate::error::MetalError;
use crate::stream_shape::{
    EXPERT_FORMATS, EXPERT_SIMD_GROUPS, ExpertStack, ROUTE_THREADS, RoutedShape,
    STREAM_ELEMENT_THREADS, STREAM_NORM_THREADS, StreamReadShape, expert_format_index,
};

/// The Stream program's own kernels, compiled after [`crate::kernels::KERNEL_SOURCE`] (whose block decoders they read).
pub(crate) const STREAM_SOURCE: &str = include_str!("stream.metal");

const SIMD_WIDTH: usize = 32;

/// **The compiled kernels.**
pub(crate) struct StreamKernels {
    norm: MetalPipeline,
    write_norm: MetalPipeline,
    mix_scalars: MetalPipeline,
    mix_read: MetalPipeline,
    route: MetalPipeline,
    order: MetalPipeline,
    combine: MetalPipeline,
    /// One a format of [`EXPERT_FORMATS`], in its order.
    gate_up: Vec<MetalPipeline>,
    down: Vec<MetalPipeline>,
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

fn stack_pipeline(
    pipelines: &[MetalPipeline],
    stack: ExpertStack,
) -> Result<&MetalPipeline, MetalError> {
    expert_format_index(stack.format)
        .and_then(|index| pipelines.get(index))
        .ok_or_else(|| MetalError::InvalidShape {
            kernel: "stream_expert_gate_up",
            reason: format!("no expert product reads {:?}", stack.format),
        })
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
        Ok(Self {
            norm: pipeline("stream_norm_f32")?,
            write_norm: pipeline("stream_write_norm_f32")?,
            mix_scalars: pipeline("stream_mix_scalars_f32")?,
            mix_read: pipeline("stream_mix_read_f32")?,
            route: pipeline("stream_route_f32")?,
            order: pipeline("stream_route_order")?,
            combine: pipeline("stream_combine_f32")?,
            gate_up,
            down,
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

    /// **Every row's route**: its `top_k` experts ascending and their weights, and the shared expert's gate.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn route<'a>(
        &'a self,
        shape: RoutedShape,
        input: impl KernelInput<'a>,
        router: impl KernelInput<'a>,
        shared_gate: impl KernelInput<'a>,
        ids: impl KernelOutput<'a>,
        weights: impl KernelOutput<'a>,
        gates: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("input", input.byte_len(), shape.hidden_bytes())?;
        at_least("router", router.byte_len(), shape.router_bytes())?;
        at_least("shared_gate", shared_gate.byte_len(), shape.hidden() * 4)?;
        at_least("ids", ids.byte_len(), shape.slot_bytes())?;
        at_least("weights", weights.byte_len(), shape.slot_bytes())?;
        at_least("gates", gates.byte_len(), shape.gate_bytes())?;
        let threads = fixed_threads(&self.route, ROUTE_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.route,
            vec![
                input.bind(),
                router.bind(),
                shared_gate.bind(),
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
    /// from its row of `input` and its expert's planes in the two stacks.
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
        let pipeline = stack_pipeline(&self.gate_up, gate)?;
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
        let threads = fixed_threads(pipeline, EXPERT_SIMD_GROUPS * SIMD_WIDTH)?;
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
            shape.expert_groups(shape.width()),
            [threads, 1, 1],
        ))
    }

    /// **The grouped down product**: each sorted position's `hidden` outputs from its activated row and its expert's
    /// plane.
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
        let pipeline = stack_pipeline(&self.down, down)?;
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
        let threads = fixed_threads(pipeline, EXPERT_SIMD_GROUPS * SIMD_WIDTH)?;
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
            shape.expert_groups(shape.hidden()),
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
}

#[cfg(test)]
#[path = "stream_kernels_device_tests.rs"]
mod device_tests;
