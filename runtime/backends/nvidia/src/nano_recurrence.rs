// =============================================================================
// File: nano_recurrence.rs
// Description: One complete coordinator GDP update for an expert-sharded target.
// Example: let output = lane.recurrent(layer, &mut seat, &row)?;
// =============================================================================

use super::super::products::ROW_AT;
use super::super::{NanoArenas, error};
use super::{Gains, MODEL, NanoOperators, Update, debit, residual, row_fits};
use crate::driver::{Arg, CLASS_GRANULE, DeviceBuffer, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nemochonk::block::{
    nano_gate_rows, nano_gate_rows_grid, nano_gate_single, nano_gate_single_grid,
    nano_history_rows, nano_history_rows_grid, nano_rates_rows, nano_rates_rows_grid,
    nano_recurrence_rows, nano_recurrence_rows_grid,
};
use crate::emitter::kernels::nemochonk::{
    nano_convolution, nano_convolution_grid, nano_delta_f32, nano_delta_grid, nano_gate,
    nano_gate_grid, nano_rates, nano_rates_grid,
};
use crate::emitter::{EmitError, PtxKernel};
use crate::engine::{EngineError, target_of};
use crate::nano_state::NanoState;
use std::sync::Arc;
use tenta_execution_artifact::{ExecutionManifest, nemochonk_branches};

const GDP_HEADS: usize = 24;
const GDP_LAYERS: usize = 32;
const MIXED: usize = GDP_HEADS * 704 * 4;
const RATES: usize = GDP_HEADS * 4 * 4;
const RESULT: usize = GDP_HEADS * 64 * 4;
// Alpha bias and decay gain per head, then the output norm gain.
const SCALES: usize = GDP_HEADS * 2 * 4;
const LAYER_GAINS: usize = SCALES + RESULT;
const TOKEN: usize = MIXED + RATES + RESULT;

/// One token's intermediates followed by the constants of every GDP layer.
const GDP: usize = TOKEN + GDP_LAYERS * LAYER_GAINS;
/// The residual streams share the granule that the GDP work pays for.
pub(super) const WORK: usize = GDP + residual::WORK;
const _: () = assert!(GDP.is_multiple_of(16) && WORK as u64 <= CLASS_GRANULE);

#[derive(Clone, Copy)]
struct Layer {
    filter: usize,
    gains: usize,
}

pub(super) struct Recurrence {
    layers: [Option<Layer>; MODEL.layers],
    conv: Arc<LoadedKernel>,
    rates: Arc<LoadedKernel>,
    delta: Arc<LoadedKernel>,
    gate: Arc<LoadedKernel>,
    rates_rows: Arc<LoadedKernel>,
    state_rows: Arc<LoadedKernel>,
    history_rows: Arc<LoadedKernel>,
    /// The gate of a block, in binary32 where the plan coded the prompt.
    gate_rows: Arc<LoadedKernel>,
    coded: bool,
    work: DeviceBuffer,
}

impl Recurrence {
    /// The constants come from the decoded and checked host vectors, so the
    /// device copy accepts exactly the storage types that those accept.
    pub(super) fn bind(
        weights: &NanoArenas,
        m: &ExecutionManifest,
        vectors: &Gains,
        left: &mut u64,
    ) -> Result<Self, EngineError> {
        let card = weights.buffers[0].card();
        let target = target_of(card)?;
        let mut layers = [None; MODEL.layers];
        let mut constants = Vec::with_capacity(GDP_LAYERS * LAYER_GAINS);
        for i in weights.layers() {
            let slot = layers.get_mut(i).ok_or("missing Nano layer")?;
            if nemochonk_branches(i).ok_or("missing Nano layer")?.0 {
                continue;
            }
            let key = format!("blk.{i}.ssm_conv1d.weight");
            let t = m
                .tensors
                .iter()
                .find(|t| t.name == key)
                .ok_or("missing Nano convolution")?;
            let g = t.nano_row_geometry().map_err(error)?;
            let (rank, start, len) = weights.resident(t.span, t.offset, g.rows)?;
            if rank != 0
                || len != t.length
                || g.columns != 4
                || g.ggml_type != 0
                || len != (MIXED * 4) as u64
            {
                return Err("invalid Nano convolution weights".into());
            }
            *slot = Some(Layer {
                filter: usize::try_from(start).map_err(error)?,
                gains: TOKEN + constants.len(),
            });
            for (key, count) in [
                ("ssm_dt.bias", GDP_HEADS),
                ("ssm_a.weight", GDP_HEADS),
                ("ssm_norm.weight", GDP_HEADS * 64),
            ] {
                let gain = vectors
                    .get(i)
                    .and_then(|v| v.get(key))
                    .filter(|v| v.len() == count)
                    .ok_or("missing Nano GDP gain")?;
                constants.extend(gain.iter().flat_map(|v| v.to_le_bytes()));
            }
        }
        // A stage of a span leaves the room of the other layers' constants unused.
        if TOKEN + constants.len() > GDP {
            return Err("unexpected Nano GDP layer count".into());
        }
        debit(left, WORK)?;
        let modules = ModuleMap::new();
        let load = |kernel: Result<PtxKernel, EmitError>| {
            let kernel = kernel.map_err(|e| EngineError(format!("{e:?}")))?;
            modules
                .load(card, &kernel.descriptor, &kernel.image)
                .map_err(error)
        };
        let conv = load(nano_convolution(target))?;
        let rates = load(nano_rates(target))?;
        let delta = load(nano_delta_f32(target, GDP_HEADS as u32))?;
        let gate = load(nano_gate(target))?;
        let rates_rows = load(nano_rates_rows(target))?;
        let state_rows = load(nano_recurrence_rows(target))?;
        let history_rows = load(nano_history_rows(target))?;
        let coded = weights.prompt().coded;
        let gate_rows = load(if coded {
            nano_gate_single(target)
        } else {
            nano_gate_rows(target)
        })?;
        let work = card.alloc(WORK)?;
        work.view(TOKEN, constants.len())?.write(&constants)?;
        Ok(Self {
            layers,
            conv,
            rates,
            delta,
            gate,
            rates_rows,
            state_rows,
            history_rows,
            gate_rows,
            coded,
            work,
        })
    }

    /// The room behind the GDP work. It must not outlive this value.
    pub(super) fn residual_room(&self) -> Result<DeviceBuffer, EngineError> {
        Ok(self.work.alias(GDP, residual::WORK)?)
    }
}

impl NanoOperators {
    /// Mutates the seat in stream order. Never retry a failed submitted pass.
    pub fn recurrent(
        &mut self,
        id: usize,
        seat: &mut NanoState,
        x: &[f32],
    ) -> Result<Vec<f32>, EngineError> {
        if self.failed {
            return Err("failed Nano operators".into());
        }
        let result = self
            .queue_recurrent(id, seat, Some(x))
            .and_then(|update| self.products.fetch(update.at));
        match result {
            Ok(row) => {
                self.failed = false;
                Ok(row.to_vec())
            }
            Err(e) => {
                if self.failed {
                    seat.invalidate();
                    self.recurrence.work.card().synchronize()?;
                }
                Err(e)
            }
        }
    }

    /// Queue one GDP layer on the default stream and leave its update unread.
    /// The input is the row at the scratch start, or `x` once uploaded there.
    /// An error after the first submission leaves the operators failed. The
    /// caller must invalidate the seat then.
    pub(super) fn queue_recurrent(
        &mut self,
        id: usize,
        seat: &NanoState,
        x: Option<&[f32]>,
    ) -> Result<Update, EngineError> {
        let invalid = || EngineError::from("invalid Nano recurrence");
        let r = &self.recurrence;
        let layer = r.layers.get(id).copied().flatten().ok_or_else(invalid)?;
        if !seat.belongs_to(r.work.card()) || x.is_some_and(|x| !row_fits(x)) {
            return Err(invalid());
        }
        let [matrix, history] = seat.layer(id)?;
        if matrix.len() != GDP_HEADS * 64 * 128 * 4 {
            return Err(invalid());
        }
        let w = self.weights.buffers[0].view(layer.filter, MIXED * 4)?;
        let mixed = r.work.view(0, MIXED)?;
        let rates = r.work.view(MIXED, RATES)?;
        let result = r.work.view(MIXED + RATES, RESULT)?;
        let scales = r.work.view(layer.gains, SCALES)?;
        let norm = r.work.view(layer.gains + SCALES, RESULT)?;
        self.failed = true;
        if let Some(x) = x {
            self.products.load(ROW_AT, x)?;
        }
        let row = self.products.stage_gdp(id)?;
        let rate_grid =
            nano_rates_grid([row.rates.len(), scales.len(), rates.len()]).ok_or_else(invalid)?;
        let conv_grid = nano_convolution_grid([row.qkv.len(), w.len(), history.len(), mixed.len()])
            .ok_or_else(invalid)?;
        let delta_grid = nano_delta_grid(GDP_HEADS as u32).ok_or_else(invalid)?;
        let gate_grid = nano_gate_grid([result.len(), row.gate.len(), norm.len(), row.gated.len()])
            .ok_or_else(invalid)?;
        r.rates
            .launch(
                &rate_grid,
                &[Arg::View(&row.rates), Arg::View(&scales), Arg::View(&rates)],
                None,
            )
            .map_err(error)?;
        r.conv
            .launch(
                &conv_grid,
                &[
                    Arg::View(&row.qkv),
                    Arg::View(&w),
                    Arg::View(&history),
                    Arg::View(&mixed),
                ],
                None,
            )
            .map_err(error)?;
        r.delta
            .launch(
                &delta_grid,
                &[
                    Arg::View(&mixed),
                    Arg::View(&rates),
                    Arg::View(&matrix),
                    Arg::View(&result),
                    Arg::U32(1),
                ],
                None,
            )
            .map_err(error)?;
        r.gate
            .launch(
                &gate_grid,
                &[
                    Arg::View(&result),
                    Arg::View(&row.gate),
                    Arg::View(&norm),
                    Arg::View(&row.gated),
                ],
                None,
            )
            .map_err(error)?;
        let at = self.products.finish_gdp(id)?;
        Ok(Update { at, extra: None })
    }
}

impl NanoOperators {
    /// `queue_recurrent` for the consecutive rows of a prompt block, whose input lies at the start of the
    /// block scratch. The updates and the seat's planes have the bits of one call a row.
    pub(super) fn queue_recurrent_rows(
        &mut self,
        id: usize,
        seat: &NanoState,
        tokens: usize,
    ) -> Result<Update, EngineError> {
        let invalid = || EngineError::from("invalid Nano recurrence block");
        let r = &self.recurrence;
        let layer = r.layers.get(id).copied().flatten().ok_or_else(invalid)?;
        if !seat.belongs_to(r.work.card()) {
            return Err(invalid());
        }
        let count = Arg::U32(tokens as u32);
        let [matrix, history] = seat.layer(id)?;
        let w = self.weights.buffers[0].view(layer.filter, MIXED * 4)?;
        let scales = r.work.view(layer.gains, SCALES)?;
        let norm = r.work.view(layer.gains + SCALES, RESULT)?;
        self.failed = true;
        let b = self.products.stage_gdp_rows(id, tokens)?;
        // The planes are read until the last result is written, so the results take the place of the consumed input.
        let result = b.mixed.part(0, b.result.len())?;
        let rate_grid =
            nano_rates_rows_grid(tokens, [b.projected.len(), scales.len(), b.rates.len()])
                .ok_or_else(invalid)?;
        let state_grid = nano_recurrence_rows_grid(
            tokens,
            [
                b.qkv.len(),
                w.len(),
                history.len(),
                b.rates.len(),
                matrix.len(),
                result.len(),
            ],
        )
        // Its loads and stores of four values need the state there.
        .filter(|_| matrix.address().is_multiple_of(16))
        .ok_or_else(invalid)?;
        let history_grid =
            nano_history_rows_grid(tokens, [b.qkv.len(), history.len()]).ok_or_else(invalid)?;
        let gate_bytes = [result.len(), b.gate.len(), norm.len(), b.gated.len()];
        let gate_grid = if r.coded {
            nano_gate_single_grid(tokens, gate_bytes)
        } else {
            nano_gate_rows_grid(tokens, gate_bytes)
        };
        let gate_grid = gate_grid.ok_or_else(invalid)?;
        r.rates_rows
            .launch(
                &rate_grid,
                &[
                    Arg::View(&b.projected),
                    Arg::View(&scales),
                    Arg::View(&b.rates),
                    count,
                ],
                None,
            )
            .map_err(error)?;
        r.state_rows
            .launch(
                &state_grid,
                &[
                    Arg::View(&b.qkv),
                    Arg::View(&w),
                    Arg::View(&history),
                    Arg::View(&b.rates),
                    Arg::View(&matrix),
                    Arg::View(&result),
                    count,
                ],
                None,
            )
            .map_err(error)?;
        r.history_rows
            .launch(
                &history_grid,
                &[Arg::View(&b.qkv), Arg::View(&history), count],
                None,
            )
            .map_err(error)?;
        let mut args = [&result, &b.gate, &norm, &b.gated].map(Arg::View).to_vec();
        args.extend(r.coded.then_some(count));
        r.gate_rows.launch(&gate_grid, &args, None).map_err(error)?;
        let at = self.products.finish_gdp_rows(id, tokens)?;
        Ok(Update { at, extra: None })
    }
}
