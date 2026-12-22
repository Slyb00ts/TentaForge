// =============================================================================
// File: nano_recurrence.rs
// Description: One complete coordinator GDP update for an expert-sharded target.
// Example: let output = lane.recurrent(layer, &mut seat, &row)?;
// =============================================================================

use super::super::{NanoArenas, Projection, error};
use super::{MODEL, NanoOperators, debit};
use crate::driver::{Arg, DeviceBuffer, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nemochonk::{
    nano_convolution, nano_convolution_grid, nano_delta_f32, nano_delta_grid,
};
use crate::engine::{EngineError, target_of};
use crate::nano_state::NanoState;
use std::sync::Arc;
use tenta_execution_artifact::{ExecutionManifest, nemochonk_branches};

const GDP_HEADS: usize = 24;
const MIXED: usize = GDP_HEADS * 704 * 4;
const RATES: usize = GDP_HEADS * 4 * 4;
const RESULT: usize = GDP_HEADS * 64 * 4;

pub(super) const WORK: usize = MIXED + RATES + RESULT;

pub(super) struct Recurrence {
    offsets: [Option<usize>; MODEL.layers],
    conv: Arc<LoadedKernel>,
    delta: Arc<LoadedKernel>,
    work: DeviceBuffer,
}

impl Recurrence {
    pub(super) fn bind(
        weights: &NanoArenas,
        m: &ExecutionManifest,
        left: &mut u64,
    ) -> Result<Self, EngineError> {
        let card = weights.buffers[0].card();
        let target = target_of(card)?;
        let mut offsets = [None; MODEL.layers];
        for (i, slot) in offsets.iter_mut().enumerate() {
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
            let (rank, start, len) = weights
                .layout
                .locate_rows(t.span, t.offset, 0, g.rows)
                .map_err(error)?;
            if rank != 0
                || len != t.length
                || g.columns != 4
                || g.ggml_type != 0
                || len != (MIXED * 4) as u64
            {
                return Err("invalid Nano convolution weights".into());
            }
            *slot = Some(usize::try_from(start).map_err(error)?);
        }
        let bytes = WORK;
        debit(left, bytes)?;
        let modules = ModuleMap::new();
        let c = nano_convolution(target).map_err(|e| EngineError(format!("{e:?}")))?;
        let d =
            nano_delta_f32(target, GDP_HEADS as u32).map_err(|e| EngineError(format!("{e:?}")))?;
        Ok(Self {
            offsets,
            conv: modules.load(card, &c.descriptor, &c.image).map_err(error)?,
            delta: modules.load(card, &d.descriptor, &d.image).map_err(error)?,
            work: card.alloc(bytes)?,
        })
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
        let result = self.update(id, seat, x);
        if self.failed {
            seat.invalidate();
            self.recurrence.work.card().synchronize()?;
        }
        result
    }
    fn update(&mut self, id: usize, seat: &NanoState, x: &[f32]) -> Result<Vec<f32>, EngineError> {
        let invalid = || EngineError::from("invalid Nano recurrence");
        let r = &self.recurrence;
        let offset = r.offsets.get(id).copied().flatten().ok_or_else(invalid)?;
        if !seat.belongs_to(r.work.card())
            || x.len() != MODEL.hidden
            || !x.iter().all(|v| v.is_finite())
        {
            return Err(invalid());
        }
        let [matrix, history] = seat.layer(id)?;
        if matrix.len() != GDP_HEADS * 64 * 128 * 4 {
            return Err(invalid());
        }
        let w = self.weights.buffers[0].view(offset, MIXED * 4)?;
        let mixed = r.work.view(0, MIXED)?;
        let rates = r.work.view(MIXED, RATES)?;
        let result = r.work.view(MIXED + RATES, RESULT)?;
        let conv = nano_convolution_grid([MIXED, w.len(), history.len(), mixed.len()])
            .ok_or_else(invalid)?;
        let delta = nano_delta_grid(GDP_HEADS as u32).ok_or_else(invalid)?;
        let gain = |key: &str, n: usize| {
            self.gains[id]
                .get(key)
                .filter(|v| v.len() == n)
                .ok_or_else(invalid)
        };
        let bias = gain("ssm_dt.bias", GDP_HEADS)?;
        let decay = gain("ssm_a.weight", GDP_HEADS)?;
        let norm = gain("ssm_norm.weight", GDP_HEADS * 64)?;
        self.failed = true;
        let [beta, alpha, gate]: [Vec<f32>; 3] = self
            .products
            .project_tail(id, Projection::Attention, x, 3)?
            .try_into()
            .map_err(|_| invalid())?;
        if [beta.len(), alpha.len(), gate.len()] != [3 * GDP_HEADS, GDP_HEADS, 64 * GDP_HEADS] {
            return Err(invalid());
        }
        let sigmoid = |a: f64| 1. / (1. + (-a).exp());
        let mut data = [0u8; RATES];
        for (i, b) in data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let v = if i < GDP_HEADS {
                let z = f64::from(alpha[i]) + f64::from(bias[i]);
                f64::from(decay[i]) * (z.max(0.) + (-z.abs()).exp().ln_1p())
            } else {
                sigmoid(f64::from(beta[i - GDP_HEADS]))
            } as f32;
            if !v.is_finite() {
                return Err(invalid());
            }
            *b = v.to_le_bytes();
        }
        rates.write(&data)?;
        let qkv = self.products.projected_qkv()?;
        r.conv
            .launch(
                &conv,
                &[
                    Arg::View(&qkv),
                    Arg::View(&w),
                    Arg::View(&history),
                    Arg::View(&mixed),
                ],
                None,
            )
            .map_err(error)?;
        r.delta
            .launch(
                &delta,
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
        let mut bytes = [0u8; RESULT];
        result.read(&mut bytes)?;
        let mut y = Vec::with_capacity(GDP_HEADS * 64);
        for (h, head) in bytes.as_chunks::<256>().0.iter().enumerate() {
            let a: [f64; 64] = std::array::from_fn(|i| {
                let g = f64::from(gate[64 * h + i]);
                f64::from(f32::from_le_bytes(head.as_chunks::<4>().0[i])) * g * sigmoid(g)
            });
            let denom = (a.iter().map(|z| z * z).sum::<f64>() / 64. + 1e-5).sqrt();
            y.extend(
                a.iter()
                    .enumerate()
                    .map(|(i, z)| (z / denom * f64::from(norm[64 * h + i])) as f32),
            );
        }
        let out = self
            .products
            .project(id, Projection::Output, &y)?
            .pop()
            .ok_or_else(invalid)?;
        self.failed = false;
        Ok(out)
    }
}
