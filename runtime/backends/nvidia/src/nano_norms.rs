// =============================================================================
// File: nano_norms.rs
// Description: The index norms of the Nano sparse layers over rows that stay on the coordinator.
// Example: norms.queue(arena, (layer, IndexSide::Key), &rows, &spread, &raised)?;
// =============================================================================

use super::super::branches;
use super::NanoArenas;
use crate::driver::{Arg, Card, DeviceBuffer, DeviceView, LoadedKernel, ModuleMap, Stream};
use crate::emitter::kernels::nemochonk::sparse::{
    FEW_INDEX_ROWS, SPREAD, index_mean, index_mean_wide, index_mean_wide_grid, index_norm,
    index_norm_grids,
};
use crate::engine::{EngineError, target_of};
use crate::kernel::LaunchConfig;
use std::collections::BTreeMap;
use std::sync::Arc;
use tenta_execution_artifact::ManifestTensorDescriptor;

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
        tensors: &[ManifestTensorDescriptor],
        card: &Arc<Card>,
        modules: &ModuleMap,
    ) -> Result<Self, EngineError> {
        let target = target_of(card)?;
        let find = |layer: usize, norm: IndexSide, part: &str| {
            let name = format!("blk.{layer}.indexer.{}.{part}", norm.name());
            let t = tensors.iter().find(|t| t.name == name);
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
        for layer in arenas.layers() {
            if !branches(layer).is_some_and(|(sparse, _)| sparse) {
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

    /// Queue the norm of contiguous FP32 rows in their place, with the bits of `nano_attention::normalize`. `spread` holds
    /// [`SPREAD`] bytes a row meanwhile. A result that is not finite raises the word of its row.
    pub(super) fn queue(
        &self,
        arena: &DeviceBuffer,
        place: (usize, IndexSide),
        rows: &DeviceView<'_>,
        spread: &DeviceView<'_>,
        raised: &DeviceView<'_>,
    ) -> Result<(), EngineError> {
        self.queue_means(place, rows, spread, None)?;
        self.queue_scales(arena, place, rows, spread, raised)
    }

    /// Queue what [`Self::queue_scales`] reads of the rows, which stay as they are, on a stream or the default one.
    pub(super) fn queue_means(
        &self,
        place: (usize, IndexSide),
        rows: &DeviceView<'_>,
        spread: &DeviceView<'_>,
        stream: Option<&Stream>,
    ) -> Result<(), EngineError> {
        let width = self.places.get(&place).ok_or_else(invalid)?.width;
        let (many, [mean, _]) = Self::shape(width, rows, spread)?;
        let wide = width as u32;
        let (values, spread) = (Arg::View(rows), Arg::View(spread));
        if many <= FEW_INDEX_ROWS {
            let grid = index_mean_wide_grid(many, wide).ok_or_else(invalid)?;
            let args = [values, spread, Arg::U32(wide)];
            launch(&self.mean_wide, &grid, &args, stream)
        } else {
            let args = [values, spread, Arg::U32(wide), Arg::U32(many)];
            launch(&self.mean, &mean, &args, stream)
        }
    }

    /// Queue the norm of rows in their place behind their [`Self::queue_means`].
    pub(super) fn queue_scales(
        &self,
        arena: &DeviceBuffer,
        place: (usize, IndexSide),
        rows: &DeviceView<'_>,
        spread: &DeviceView<'_>,
        raised: &DeviceView<'_>,
    ) -> Result<(), EngineError> {
        let Place { starts, width } = self.places.get(&place).ok_or_else(invalid)?;
        let (_, [_, scale]) = Self::shape(*width, rows, spread)?;
        let [gain, bias] = [
            arena.view(starts[0], 4 * width)?,
            arena.view(starts[1], 4 * width)?,
        ];
        let views = [rows, spread, &gain, &bias, raised].map(Arg::View);
        let args: Vec<_> = views.into_iter().chain([Arg::U32(*width as u32)]).collect();
        launch(&self.scale, &scale, &args, None)
    }

    /// The rows of a call and the grids of its two launches.
    fn shape(
        width: usize,
        rows: &DeviceView<'_>,
        spread: &DeviceView<'_>,
    ) -> Result<(u32, [LaunchConfig; 2]), EngineError> {
        let count = rows.len() / (4 * width);
        if rows.len() != 4 * width * count || spread.len() < SPREAD * count {
            return Err(invalid());
        }
        let [wide, many] = [width, count].map(|n| n as u32);
        Ok((many, index_norm_grids(many, wide).ok_or_else(invalid)?))
    }
}

fn launch(
    program: &LoadedKernel,
    grid: &LaunchConfig,
    args: &[Arg<'_>],
    stream: Option<&Stream>,
) -> Result<(), EngineError> {
    let queued = program.launch(grid, args, stream);
    queued.map_err(|e| EngineError(e.to_string()))
}
