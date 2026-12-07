// =============================================================================
// File: i8.rs
// Description: The W8A8 prefill product on the Metal engines (TF-P02-096 S5; Gemma 4 since 2026-12-07): every K-quant and Q4_0 weight plane rewritten once as int8 with a scale a row, and the product a prompt chunk runs on the matrix units in int8 (twice the half-precision rate).
// Example: engine.ensure_i8(&device, &arena)?;
// =============================================================================

//! **What changes.** A prompt chunk's products (32 tokens or more, not a verify pass) quantise their
//! input to int8 with one scale a token, multiply it by the plane's int8 copy in int32, and scale
//! the sums by the token's and the row's scale. Everything else — decode, verify, the head, the
//! attention, the recurrence, the norms — is untouched, and so are the planes: the int8 copy sits
//! beside them. A token's result depends on its own scale alone, never on the other tokens.
//!
//! **Not exact, an operator's option.** The activations lose all but 7 bits under one scale a
//! token, and a weight row loses what its largest value hides: this is a different answer from the
//! half-precision product. It is a supported option (owner decision of 2026-11-09), chosen by the
//! compute-precision plan — the prompt activation required in `int8`, `--prompt-precision w8a8`
//! (`crate::precision`) — and handed to the engine when it is cut ([`HybridEngine::set_prompt_int8`]);
//! whoever wants the half-precision product does not ask for it. No quality profile admits it as a
//! default (the owner's rule: GSM8K within one problem of exact).
//!
//! **The feed-forward's down projection stays in half precision** ([`DOWN_IN_HALF`]).

use super::*;
use std::collections::HashMap;

/// One plane's int8 copy.
pub(crate) struct I8Plane {
    pub(crate) weights: MetalBuffer,
    pub(crate) scales: MetalBuffer,
    pub(crate) rows: u32,
    pub(crate) columns: u32,
}

/// The int8 copies of an engine's planes by the plane's arena offset, and the widest the scratch
/// buffers of a product must be.
pub(crate) struct I8Weights {
    pub(crate) planes: HashMap<u64, I8Plane>,
    pub(crate) widest_rows: usize,
    pub(crate) widest_columns: usize,
}

/// **The feed-forward's down projection keeps its half-precision product.** It reads the gated
/// activation, whose outliers one scale a token cannot carry: with it in int8 one of eight real
/// prompts (a recipe, after a long context) was refused outright
/// (`evidence/TF-P02-096/s4b-dflash/w8a8-prefill.md`). A constant of the product, not an option.
pub(crate) const DOWN_IN_HALF: bool = true;

/// **Whether a plane of `rows` rows takes an int8 copy**: a Q4_K, Q6_K or Q4_0 plane (Gemma 4's matrices) of whole
/// 256-column steps and whole 64-row tiles. Every other plane keeps its half-precision product.
pub(crate) fn takes_i8(plane: Plane, rows: usize) -> bool {
    matches!(
        format_of(plane.kind),
        Ok(BlockFormat::Q4K | BlockFormat::Q6K | BlockFormat::Q40)
    ) && plane.columns.is_multiple_of(256)
        && rows.is_multiple_of(64)
}

/// **The refusal of a W8A8 plan an engine cannot compute**, by name, when it is cut: no matrix units
/// on this device, or no plane of the model takes an int8 copy.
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
    if !planes
        .into_iter()
        .any(|(plane, rows)| takes_i8(plane, rows))
    {
        return Err(AppleRefusal::PrecisionRefused(format!(
            "the W8A8 prompt product (--prompt-precision w8a8) rewrites Q4_K, Q6_K and Q4_0 planes of \
             whole 256-column blocks and 64-row tiles, and this model's {engine} engine has none"
        )));
    }
    Ok(())
}

/// **The planes the hybrid engine's W8A8 product rewrites**, with the rows each is read over: every product of
/// the layers, the down projection kept in half ([`DOWN_IN_HALF`]). [`takes_i8`] filters them. One list for the
/// engine that makes the copies and for the working set that prices them.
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

/// **What the int8 copies of `candidates` hold on the device**, as it allocates them: for each plane that takes a
/// copy ([`takes_i8`]), once a plane (two roles may name one), a byte a weight and an `f32` scale a row, each a
/// buffer of whole pages. What [`HybridEngine::ensure_i8`] and the dense engine's make, to the byte.
pub(crate) fn planes_bytes(
    candidates: impl IntoIterator<Item = (Plane, usize)>,
    page: u64,
) -> Option<u64> {
    let mut seen = std::collections::HashSet::new();
    let mut total = 0_u64;
    for (plane, rows) in candidates {
        // as `ensure_i8` walks them: a plane is taken once, and only a plane that takes a copy is remembered
        if seen.contains(&plane.offset) || !takes_i8(plane, rows) {
            continue;
        }
        seen.insert(plane.offset);
        let weights = u64::try_from(rows.checked_mul(plane.columns)?).ok()?;
        let scales = u64::try_from(rows.checked_mul(4)?).ok()?;
        total = total
            .checked_add(crate::placement::charged(weights, page))?
            .checked_add(crate::placement::charged(scales, page))?;
    }
    Some(total)
}

/// **The int8 copies a model of the mixed schedule holds under the W8A8 plan**, from its metadata alone (the
/// constants-free geometry, `tenta_schedule::mixed::mixed_geometry`): what a working set prices before any load.
///
/// # Errors
///
/// [`AppleRefusal::ModelManifest`] where the metadata is not a plan this engine reads.
pub(crate) fn hybrid_planes_priced(
    metadata: &tenta_execution_artifact::ResidentMetadata,
    page: u64,
) -> AppleResult<u64> {
    let plan = tenta_schedule::mixed::mixed_geometry(metadata, kernel_block_bytes)
        .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?;
    planes_bytes(hybrid_candidates(&plan, widths_of(&plan)), page).ok_or(AppleRefusal::OutOfRange)
}

impl HybridEngine {
    /// [`hybrid_candidates`] of this engine's plan.
    fn i8_candidates(&self) -> Vec<(Plane, usize)> {
        hybrid_candidates(&self.plan, self.widths)
    }

    /// **Turns the W8A8 prompt product on or off** (the plan's required `int8` prompt activation,
    /// [`crate::precision::LoadPrecision::prompt_int8`]), when the engine is cut. Refused by name
    /// where it cannot run: no matrix units, or no plane that takes an int8 copy.
    ///
    /// # Errors
    ///
    /// [`AppleRefusal::PrecisionRefused`] naming why, with nothing changed.
    pub(crate) fn set_prompt_int8(&mut self, on: bool) -> AppleResult<()> {
        if on && self.stream.is_some() {
            return Err(AppleRefusal::PrecisionRefused(
                "the W8A8 prompt product (--prompt-precision w8a8) reads an int8 copy of every \
                 plane beside the resident weights, and this run streams layers from disk"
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
        Ok(())
    }

    /// **Makes the int8 copies under the W8A8 plan**, one dispatch a plane: when the engine is cut (the seal, so the
    /// load holds them and the post-load check sees them), and a pass asks again, which then finds them made.
    pub(crate) fn ensure_i8(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
    ) -> AppleResult<()> {
        if self.i8.is_some() || !self.prompt_int8 || !self.kernels.i8_serves(BlockFormat::Q4K, 256)
        {
            return Ok(());
        }
        let wanted = self.i8_candidates();
        let mut planes: HashMap<u64, I8Plane> = HashMap::new();
        let (mut widest_rows, mut widest_columns) = (0_usize, 0_usize);
        for (plane, rows) in wanted {
            if planes.contains_key(&plane.offset) {
                continue;
            }
            if !takes_i8(plane, rows) {
                continue;
            }
            let format = format_of(plane.kind)?;
            let (rows_u, columns_u) = (
                narrow(rows, "plane rows")?,
                narrow(plane.columns, "columns")?,
            );
            let shape =
                GemvShape::new(format, rows_u, columns_u)?.with_group_shift(plane.group_shift)?;
            let weights_held = crate::device::HeldAs::Weights;
            let mut weights = device.allocate_as(weights_held, rows * plane.columns)?;
            let mut scales = device.allocate_as(weights_held, rows * 4)?;
            let source = self.weights(arena, plane)?;
            device.run(&[self.kernels.quantize_weight_i8(
                shape,
                source,
                &mut weights,
                &mut scales,
            )?])?;
            widest_rows = widest_rows.max(rows);
            widest_columns = widest_columns.max(plane.columns);
            planes.insert(
                plane.offset,
                I8Plane {
                    weights,
                    scales,
                    rows: rows_u,
                    columns: columns_u,
                },
            );
        }
        self.i8 = Some(Box::new(I8Weights {
            planes,
            widest_rows,
            widest_columns,
        }));
        Ok(())
    }

    /// **The W8A8 product of `plane`** when this chunk takes it: quantise the input once for the
    /// products of a group that share it, the int8 product, the scale pass. `false` when it does
    /// not (the caller then encodes the half-precision product).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_i8_product<'s>(
        &'s self,
        batch: &mut MetalBatch<'s>,
        plane: Plane,
        rows: usize,
        tokens: u32,
        input: usize,
        output: usize,
        convert: bool,
    ) -> AppleResult<bool> {
        let Some(i8) = self.i8.as_ref() else {
            return Ok(false);
        };
        // a prompt chunk's pass takes it at any row count (the per-token scales and the exact int32 sums make a row's
        // bits its own); a decode road's short pass keeps the decode tile
        if self.rows_mode || (tokens < crate::kernels::MPP_MIN_TOKENS && !self.prompt_rows) {
            return Ok(false);
        }
        let Some(copy) = i8.planes.get(&plane.offset) else {
            return Ok(false);
        };
        if copy.rows as usize != rows {
            return Ok(false);
        }
        if convert {
            self.i8_ready.set(false);
        }
        let kernels = &self.kernels;
        let (act, act_scale, sums) = self.i8_slots.get();
        let columns = copy.columns;
        if !self.i8_ready.get() {
            batch.encode(move |set| {
                let ([source], [quantised, scales]) = set.slots([input], [act, act_scale])?;
                kernels.quantize_act_i8(tokens, columns, source, quantised, scales)
            })?;
            self.i8_ready.set(true);
        }
        let weights = MetalView::new(&copy.weights, 0, copy.weights.byte_len())?;
        let row_scales = MetalView::new(&copy.scales, 0, copy.scales.byte_len())?;
        let n = copy.rows;
        batch.encode(move |set| {
            let ([quantised], [sums]) = set.slots([act], [sums])?;
            kernels.gemm_i8((tokens, n, columns), quantised, weights, sums)
        })?;
        batch.encode(move |set| {
            let ([sums, scales], [output]) = set.slots([sums, act_scale], [output])?;
            kernels.scale_i32((tokens, n), sums, scales, row_scales, output)
        })?;
        Ok(true)
    }
}
