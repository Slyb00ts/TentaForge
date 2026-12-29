// =============================================================================
// File: nano_short.rs
// Description: Prepared output rows for the exact greedy picks of one GB10.
// Example: short.queue(&readouts, rows, &records)?;
// =============================================================================

use super::{MODEL, error};
use crate::driver::{Arg, DeviceBuffer, DeviceView, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nano_product::q8_short::{
    self, BOUNDS, FLAG, GROUPS, MOST, ROWS, STRIDE, THREADS, TILES, WARPS, WIDTH,
};
use crate::emitter::{EmitError, PtxKernel};
use crate::engine::{EngineError, e, target_of};
use crate::kernel::{LaunchConfig, Target};
use std::sync::Arc;
use tenta_execution_artifact::NanoRowGeometry;

pub(super) use q8_short::WORK;

#[cfg(test)]
#[path = "nano_short_card_tests.rs"]
mod card_tests;
const _: () = assert!(WIDTH == MODEL.hidden && ROWS == MODEL.vocabulary);

/// Only a native Q8_0 head has the layout and accumulation order of the proof.
pub(super) fn shortens(name: &str, shape: &NanoRowGeometry) -> bool {
    name == "output.weight"
        && shape.ggml_type == 8
        && [shape.columns, shape.rows] == [WIDTH as u64, ROWS as u64]
}

type Program = Arc<LoadedKernel>;

/// The matrix is an alias of the original weights. Its full scores remain
/// available to every request that needs more than a greedy record.
pub(super) struct ShortPicks {
    matrix: DeviceBuffer,
    copy: DeviceBuffer,
    work: DeviceBuffer,
    bound: Program,
    scans: Vec<Program>,
    sharpen: Program,
    refine: Program,
    finish: Program,
}

fn dims(x: usize, y: usize) -> LaunchConfig {
    LaunchConfig {
        grid: [x as u32, y as u32, 1],
        block: [THREADS as u32, 1, 1],
        dynamic_shared_bytes: 0,
    }
}

impl ShortPicks {
    pub(super) fn bind((matrix, code): (DeviceBuffer, u32)) -> Result<Self, EngineError> {
        if code != 8 || matrix.len() != STRIDE * ROWS {
            return Err("invalid Nano output matrix for the greedy screen".into());
        }
        let card = Arc::clone(matrix.card());
        let target = target_of(&card)?;
        if !matches!(target, Target::Sm121a) {
            return Err("the Nano greedy screen needs one GB10".into());
        }
        let modules = ModuleMap::new();
        let load = |result: Result<PtxKernel, EmitError>| {
            let kernel = e(result)?;
            modules
                .load(&card, &kernel.descriptor, &kernel.image)
                .map_err(|why| EngineError(format!("Nano greedy screen: {why}")))
        };
        let pack = load(q8_short::pack(target))?;
        let own = Self {
            matrix,
            copy: card.alloc(WORK[0])?,
            work: card.alloc(WORK[1])?,
            bound: load(q8_short::bounds(target))?,
            scans: (1..=MOST)
                .map(|rows| load(q8_short::screen(target, rows)))
                .collect::<Result<_, _>>()?,
            sharpen: load(q8_short::score_first(target))?,
            refine: load(q8_short::refine(target))?,
            finish: load(q8_short::finish(target))?,
        };
        let args = [Arg::Ptr(&own.matrix), Arg::Ptr(&own.copy)];
        pack.launch(&dims(TILES / WARPS, 1), &args, None)
            .map_err(error)?;
        own.hush(&[])?;
        Ok(own)
    }

    /// Rebuild the bounds when the mask changes. A negative bound is
    /// reserved for a suppressed token. A nonfinite scale sets the flag
    /// for an exhaustive evaluation on the card.
    pub(super) fn hush(&self, tokens: &[u32]) -> Result<(), EngineError> {
        self.copy.view(FLAG, 4)?.write(&[0; 4])?;
        let args = [Arg::Ptr(&self.matrix), Arg::Ptr(&self.copy)];
        self.bound
            .launch(&dims(ROWS / WARPS, 1), &args, None)
            .map_err(error)?;
        self.copy.card().synchronize()?;
        for &id in tokens.iter().filter(|&&id| (id as usize) < ROWS) {
            self.copy
                .view(BOUNDS + 4 * id as usize, 4)?
                .write(&(-1.0f32).to_le_bytes())?;
        }
        Ok(())
    }

    pub(super) fn takes(&self, rows: usize) -> bool {
        (1..=self.most()).contains(&rows)
    }

    pub(super) fn most(&self) -> usize {
        self.scans.len()
    }

    /// All four launches use the default stream behind the readouts.
    /// No intermediate result travels to the host.
    pub(super) fn queue(
        &self,
        readouts: &DeviceView<'_>,
        rows: usize,
        records: &DeviceBuffer,
    ) -> Result<(), EngineError> {
        if !self.takes(rows)
            || readouts.len() != 4 * WIDTH * rows
            || records.len() < super::picks::RECORD * rows
        {
            return Err("invalid Nano greedy screen buffers".into());
        }
        let args = [
            Arg::Ptr(&self.matrix),
            Arg::Ptr(&self.copy),
            Arg::Ptr(&self.work),
            Arg::View(readouts),
        ];
        self.scans[rows - 1]
            .launch(&dims(TILES / WARPS, 1), &args[1..], None)
            .map_err(error)?;
        self.sharpen
            .launch(&dims(rows, 1), &args, None)
            .map_err(error)?;
        self.refine
            .launch(&dims(GROUPS, rows), &args, None)
            .map_err(error)?;
        self.finish
            .launch(
                &dims(rows, 1),
                &[Arg::Ptr(&self.work), Arg::Ptr(records)],
                None,
            )
            .map_err(error)
    }
}
