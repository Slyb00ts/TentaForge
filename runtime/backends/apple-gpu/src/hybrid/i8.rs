// =============================================================================
// File: i8.rs
// Description: The W8A8 prefill product on the Metal engines (TF-P02-096 S5; over the weights' own blocks since 2026-12-07): a prompt chunk's activations quantised to int8 a 32-column block at a time and multiplied on the matrix units by each plane's own integer codes under its own block scales.
// Example: crate::hybrid::i8::encode_block_product(kernels, batch, &ready, slots, plane, rows, weights, tokens, input, output)?;
// =============================================================================

//! **What changes.** A prompt chunk's products (32 tokens or more, or any prompt chunk of a model that takes prompt
//! rows; not a verify pass) quantise their input to int8 a 32-column block of a token at a time (Q8_0's rule), and the
//! product reads each plane's own codes (`Q4_0`, `Q4_K`, `Q6_K`, MLX affine) under its own block scales, summing each
//! 32-column block exactly in int32 and scaling it into the `f32` sum in K order (`i8_block_gemm`): the integer
//! product llama.cpp runs, with the blocks the CPU's integer prompt uses. Nothing is copied or re-rounded: the weights
//! are read where they lie. Everything else — decode, verify, the head, the attention, the recurrence, the norms — is
//! untouched. A token's result depends on its own scales alone, never on the other tokens.
//!
//! **Not exact.** The activations keep 8 bits a block: a different answer from the half-precision product, chosen
//! by the compute-precision plan's `int8` prompt activation (`--prompt-precision w8a8`, or a model's own default where
//! the host's table lists its layout, none today: ADR-0050 amendment of 2026-12-07) and handed to the engine when it is
//! cut.
//!
//! **The feed-forward's down projection stays in half precision** ([`DOWN_IN_HALF`]).

use super::*;
use std::collections::HashMap;

/// **The planes a W8A8 product runs over**, by the plane's arena offset with the rows each is read over, and the widest
/// input any of them reads (the scratch a pass cuts for the quantised activations).
pub(crate) struct I8Planes {
    rows: HashMap<u64, usize>,
    pub(crate) widest_columns: usize,
}

impl I8Planes {
    /// The candidates that take the product ([`takes_i8`]), a plane once.
    pub(crate) fn of(candidates: impl IntoIterator<Item = (Plane, usize)>) -> Self {
        let mut rows = HashMap::new();
        let mut widest_columns = 0;
        for (plane, read) in candidates {
            if takes_i8(plane) && !rows.contains_key(&plane.offset) {
                rows.insert(plane.offset, read);
                widest_columns = widest_columns.max(plane.columns);
            }
        }
        Self {
            rows,
            widest_columns,
        }
    }

    /// The rows the plane at `offset` is read over, where it takes the product.
    pub(crate) fn rows_of(&self, offset: u64) -> Option<usize> {
        self.rows.get(&offset).copied()
    }

    /// The pass scratch of `count` tokens: the int8 codes, the blocks' scales and the blocks' sums, in bytes.
    pub(crate) const fn scratch(&self, count: usize) -> [usize; 3] {
        let codes = count * self.widest_columns;
        [codes, codes / 32 * 4, codes / 32 * 4]
    }
}

/// **The feed-forward's down projection keeps its half-precision product.** It reads the gated
/// activation, whose outliers one scale a token cannot carry: with it in int8 one of eight real
/// prompts (a recipe, after a long context) was refused outright
/// (`evidence/TF-P02-096/s4b-dflash/w8a8-prefill.md`). A constant of the product, not an option.
pub(crate) const DOWN_IN_HALF: bool = true;

/// **Whether a plane takes the W8A8 block product**: a `Q4_0`, `Q4_K` or `Q6_K` plane of whole 256-column blocks, an MLX
/// affine plane of whole 128-column steps (`crate::kernels::i8_block_format`). Every other plane keeps its
/// half-precision product.
pub(crate) fn takes_i8(plane: Plane) -> bool {
    format_of(plane.kind).is_ok_and(|format| {
        u32::try_from(plane.columns)
            .is_ok_and(|columns| crate::kernels::i8_block_format(format, columns).is_some())
    })
}

/// **The refusal of a W8A8 plan an engine cannot compute**, by name, when it is cut: no matrix units
/// on this device, or no plane of the model takes the block product.
///
/// # Errors
///
/// [`AppleRefusal::PrecisionRefused`] naming which.
pub(crate) fn cannot_compute(
    serves: bool,
    planes: impl IntoIterator<Item = (Plane, usize)>,
    engine: &str,
) -> AppleResult<()> {
    if !serves {
        return Err(AppleRefusal::PrecisionRefused(format!(
            "the W8A8 prompt product (--prompt-precision w8a8) runs on the matrix units, which the \
             open-time probe did not find on this device; the {engine} engine computes the \
             half-precision product only"
        )));
    }
    if !planes.into_iter().any(|(plane, _)| takes_i8(plane)) {
        return Err(AppleRefusal::PrecisionRefused(format!(
            "the W8A8 prompt product (--prompt-precision w8a8) reads Q4_0, Q4_K and Q6_K planes of whole \
             256-column blocks and MLX affine planes of whole 128-column steps, and this model's {engine} engine \
             has none"
        )));
    }
    Ok(())
}

/// **The planes the hybrid engine's W8A8 product reads**, with the rows each is read over: every product of the
/// layers, the down projection kept in half ([`DOWN_IN_HALF`]). [`takes_i8`] filters them.
pub(crate) fn hybrid_candidates(plan: &MixedPlan, widths: Widths) -> Vec<(Plane, usize)> {
    let mut wanted: Vec<(Plane, usize)> = Vec::new();
    for layer in &plan.layers {
        let roles = [
            (layer.query, widths.query_rows()),
            (layer.key, widths.kv()),
            (layer.value, widths.kv()),
            (layer.output, widths.hidden),
            (layer.qkv, widths.channels()),
            (layer.gate, widths.inner()),
            (layer.ssm_out, widths.hidden),
            (Some(layer.ffn_gate), widths.feed_forward),
            (Some(layer.ffn_up), widths.feed_forward),
            ((!DOWN_IN_HALF).then_some(layer.ffn_down), widths.hidden),
        ];
        for (plane, rows) in roles {
            if let Some(plane) = plane {
                wanted.push((plane, rows));
            }
        }
    }
    wanted
}

/// **Encodes the W8A8 product of `plane`** (read over `rows`) into `batch`: the input's quantisation once for the
/// products of a group that share it (`ready`), then the block product into `output`. `slots` are the pass's codes,
/// scales and sums ([`I8Planes::scratch`]).
///
/// # Errors
///
/// A refusal of the shape or of a slot.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_block_product<'s>(
    kernels: &'s KernelSet,
    batch: &mut MetalBatch<'s>,
    ready: &std::cell::Cell<bool>,
    (codes, scales, sums): (usize, usize, usize),
    plane: Plane,
    rows: usize,
    weights: MetalView<'s>,
    tokens: u32,
    input: usize,
    output: usize,
) -> AppleResult<()> {
    let shape = GemvShape::new(
        format_of(plane.kind)?,
        narrow(rows, "plane rows")?,
        narrow(plane.columns, "columns")?,
    )?
    .with_group_shift(plane.group_shift)?;
    let columns = shape.columns();
    if !ready.get() {
        batch.encode(move |set| {
            let ([source], [codes, scales, sums]) = set.slots([input], [codes, scales, sums])?;
            kernels.quantize_act_q8_blocks((tokens, columns), source, codes, scales, sums)
        })?;
        ready.set(true);
    }
    batch.encode(move |set| {
        let ([codes, scales, sums], [output]) = set.slots([codes, scales, sums], [output])?;
        kernels.i8_block_gemm(shape, tokens, weights, codes, scales, sums, output)
    })?;
    Ok(())
}

impl HybridEngine {
    /// Whether the W8A8 prompt product runs ([`Self::set_prompt_int8`]).
    pub(crate) const fn prompt_int8_runs(&self) -> bool {
        self.prompt_int8
    }

    /// [`hybrid_candidates`] of this engine's plan.
    fn i8_candidates(&self) -> Vec<(Plane, usize)> {
        hybrid_candidates(&self.plan, self.widths)
    }

    /// **Turns the W8A8 prompt product on or off** (the plan's required `int8` prompt activation,
    /// [`crate::precision::LoadPrecision::prompt_int8`]), when the engine is cut. Refused by name
    /// where it cannot run: no matrix units, or no plane that takes the block product.
    ///
    /// # Errors
    ///
    /// [`AppleRefusal::PrecisionRefused`] naming why, with nothing changed.
    pub(crate) fn set_prompt_int8(&mut self, on: bool) -> AppleResult<()> {
        // (a preferred ask reaches only a Gemma 4 decoder, never this engine)
        if on && self.stream.is_some() {
            return Err(AppleRefusal::PrecisionRefused(
                "the W8A8 prompt product (--prompt-precision w8a8) reads the resident planes, and this run \
                 streams layers from disk"
                    .to_owned(),
            ));
        }
        if on {
            cannot_compute(
                self.kernels.i8_serves(BlockFormat::Q4K, 256),
                self.i8_candidates(),
                "hybrid",
            )?;
        }
        self.prompt_int8 = on;
        self.i8 = on.then(|| Box::new(I8Planes::of(self.i8_candidates())));
        Ok(())
    }

    /// **The W8A8 product of `plane`** when this chunk takes it ([`encode_block_product`]). `false` when it does not
    /// (the caller then encodes the half-precision product).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_i8_product<'s>(
        &'s self,
        batch: &mut MetalBatch<'s>,
        arena: &ArenaView<'s>,
        plane: Plane,
        rows: usize,
        tokens: u32,
        input: usize,
        output: usize,
        convert: bool,
    ) -> AppleResult<bool> {
        // a group's first product starts a new input, whether or not it takes the int8 product: a later plane of the
        // group that does must quantise it, never read the previous group's codes
        if convert {
            self.i8_ready.set(false);
        }
        let Some(i8) = self.i8.as_ref() else {
            return Ok(false);
        };
        // a prompt chunk's pass takes it at any row count (the per-token scales and the exact int32 sums make a row's
        // bits its own); a decode road's short pass keeps the decode tile
        if self.rows_mode.get() || (tokens < crate::kernels::MPP_MIN_TOKENS && !self.prompt_rows) {
            return Ok(false);
        }
        if i8.rows_of(plane.offset) != Some(rows) {
            return Ok(false);
        }
        let weights = self.weights(arena, plane)?;
        encode_block_product(
            &self.kernels,
            batch,
            &self.i8_ready,
            self.i8_slots.get(),
            plane,
            rows,
            weights,
            tokens,
            input,
            output,
        )?;
        Ok(true)
    }
}
