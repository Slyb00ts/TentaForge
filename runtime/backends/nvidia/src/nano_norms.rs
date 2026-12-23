// =============================================================================
// File: nano_norms.rs
// Description: The index norms of the Nano sparse layers over rows that stay on the coordinator.
// Example: norms.queue(arena, (layer, IndexSide::Key), &rows, &spread, &raised)?;
// =============================================================================

use super::NanoArenas;
use crate::driver::{Arg, Card, DeviceBuffer, DeviceView, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nemochonk::sparse::{
    FEW_INDEX_ROWS, SPREAD, index_mean, index_mean_wide, index_mean_wide_grid, index_norm,
    index_norm_grids,
};
use crate::engine::{EngineError, target_of};
use crate::kernel::LaunchConfig;
use std::collections::BTreeMap;
use std::sync::Arc;
use tenta_execution_artifact::{ExecutionManifest, nemochonk_branches};

/// The two norms of a sparse layer's index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::nano_arena) enum IndexSide {
    Key,
    Query,
}

impl IndexSide {
    const fn name(self) -> &'static str {
        match self {
            Self::Key => "k_norm",
            Self::Query => "q_norm",
        }
    }
}

/// Where a gain and a bias lie in the coordinator's arena, and their values.
struct Place {
    starts: [usize; 2],
    width: usize,
}

pub(super) struct Norms {
    mean: Arc<LoadedKernel>,
    /// The mean of a few rows, for the same bits.
    mean_wide: Arc<LoadedKernel>,
    scale: Arc<LoadedKernel>,
    places: BTreeMap<(usize, IndexSide), Place>,
}

fn invalid() -> EngineError {
    "invalid Nano index norm".into()
}

impl Norms {
    pub(super) fn bind(
        arenas: &NanoArenas,
        manifest: &ExecutionManifest,
        card: &Arc<Card>,
        modules: &ModuleMap,
    ) -> Result<Self, EngineError> {
        let target = target_of(card)?;
        let find = |layer: usize, norm: IndexSide, part: &str| {
            let name = format!("blk.{layer}.indexer.{}.{part}", norm.name());
            let t = manifest.tensors.iter().find(|t| t.name == name);
            let t = t.ok_or_else(invalid)?;
            let g = t
                .nano_row_geometry()
                .map_err(|e| EngineError(e.to_string()))?;
            let (rank, start, bytes) = arenas.resident(t.span, t.offset, g.rows)?;
            // The programs read FP32 values.
            if rank != 0 || g.ggml_type != 0 || g.rows != 1 || bytes != 4 * g.columns {
                return Err(invalid());
            }
            let size = |n: u64| usize::try_from(n).map_err(|_| invalid());
            Ok((size(start)?, size(g.columns)?))
        };
        let mut places = BTreeMap::new();
        for layer in (0..).take_while(|&layer| nemochonk_branches(layer).is_some()) {
            if !nemochonk_branches(layer).is_some_and(|(sparse, _)| sparse) {
                continue;
            }
            for norm in [IndexSide::Key, IndexSide::Query] {
                let (gain, width) = find(layer, norm, "weight")?;
                let (bias, other) = find(layer, norm, "bias")?;
                if width != other {
                    return Err(invalid());
                }
                let starts = [gain, bias];
                places.insert((layer, norm), Place { starts, width });
            }
        }
        let load = |build: fn(_) -> Result<_, _>| {
            let kernel: crate::emitter::PtxKernel = build(target)
                .map_err(|e: crate::emitter::EmitError| EngineError(format!("{e:?}")))?;
            modules
                .load(card, &kernel.descriptor, &kernel.image)
                .map_err(|e| EngineError(e.to_string()))
        };
        Ok(Self {
            mean: load(index_mean)?,
            mean_wide: load(index_mean_wide)?,
            scale: load(index_norm)?,
            places,
        })
    }

    /// Queue the norm of contiguous FP32 rows in their place, with the bits of `nano_sparse::normalize`. `spread` holds
    /// [`SPREAD`] bytes a row meanwhile. A result that is not finite raises the word.
    pub(super) fn queue(
        &self,
        arena: &DeviceBuffer,
        place: (usize, IndexSide),
        rows: &DeviceView<'_>,
        spread: &DeviceView<'_>,
        raised: &DeviceView<'_>,
    ) -> Result<(), EngineError> {
        let Place { starts, width } = self.places.get(&place).ok_or_else(invalid)?;
        let count = rows.len() / (4 * width);
        if rows.len() != 4 * width * count || spread.len() < SPREAD * count {
            return Err(invalid());
        }
        let [wide, many] = [*width, count].map(|n| n as u32);
        let [mean, scale] = index_norm_grids(many, wide).ok_or_else(invalid)?;
        let [gain, bias] = [
            arena.view(starts[0], 4 * width)?,
            arena.view(starts[1], 4 * width)?,
        ];
        let launch = |program: &LoadedKernel, grid: &LaunchConfig, args: &[Arg<'_>]| {
            let queued = program.launch(grid, args, None);
            queued.map_err(|e| EngineError(e.to_string()))
        };
        let (values, spread) = (Arg::View(rows), Arg::View(spread));
        if many <= FEW_INDEX_ROWS {
            let grid = index_mean_wide_grid(many, wide).ok_or_else(invalid)?;
            launch(&self.mean_wide, &grid, &[values, spread, Arg::U32(wide)])?;
        } else {
            let args = [values, spread, Arg::U32(wide), Arg::U32(many)];
            launch(&self.mean, &mean, &args)?;
        }
        let [gain, bias, raised] = [&gain, &bias, raised].map(Arg::View);
        launch(
            &self.scale,
            &scale,
            &[values, spread, gain, bias, raised, Arg::U32(wide)],
        )
    }
}
