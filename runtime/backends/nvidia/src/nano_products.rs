// =============================================================================
// File: nano_products.rs
// Description: Resident dense and shared Nano projections on the coordinating rank.
// Example: let output = products.run(layer, &row)?;
// =============================================================================

use super::NanoArenas;
use crate::driver::CLASS_GRANULE;
use crate::driver::{Arg, DeviceBuffer, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nano_product::{nano_product, nano_up, product_grid};
use crate::engine::{EngineError, target_of};
use crate::kernel::LaunchConfig;
use std::collections::BTreeMap;
use std::sync::Arc;
use tenta_execution_artifact::{ExecutionManifest, nemochonk_branches};
use tenta_quant::NumericRegistry;

const WIDTH: usize = tenta_core_types::ModelShape::nemochonk_nano().hidden;
const WIDEST: usize = tenta_core_types::ModelShape::nemochonk_nano().feed_forward;
const ROW_BYTES: usize = 4 * WIDTH;
const WORK_BYTES: usize = 2 * ROW_BYTES + 4 * WIDEST;

struct Product {
    function: Arc<LoadedKernel>,
    grid: LaunchConfig,
    table: Option<Arc<DeviceBuffer>>,
    start: usize,
    bytes: usize,
    columns: u32,
}

/// A single serialized lane. The allocator charges scratch and each distinct
/// indexed lane table once. The lane retains the sealed arenas.
pub struct NanoFeedForward {
    blocks: BTreeMap<usize, (Product, Product)>,
    scratch: DeviceBuffer,
    arenas: Arc<NanoArenas>,
    failed: bool,
}

fn host_size(n: u64) -> Result<usize, EngineError> {
    usize::try_from(n).map_err(|_| EngineError::from("Nano size exceeds the host address space"))
}

impl NanoFeedForward {
    /// Resolve whole matrices from an authenticated target. Reject split or
    /// missing rows before any work can be submitted. Only the coordinator
    /// owns these projections, including the shared branch of a routed layer.
    pub fn bind(
        arenas: Arc<NanoArenas>,
        manifest: &ExecutionManifest,
        allowance: u64,
    ) -> Result<(Self, u64), EngineError> {
        if manifest
            .content_address()
            .map_err(|e| EngineError(e.to_string()))?
            != arenas.address
        {
            return Err("unbound Nano product manifest".into());
        }
        let card = arenas
            .buffers
            .first()
            .ok_or("missing Nano coordinator")?
            .card();
        let layout = &arenas.layout;
        let registry =
            NumericRegistry::with_standard_formats().map_err(|e| EngineError(e.to_string()))?;
        let mut left = allowance
            .checked_sub((WORK_BYTES as u64).next_multiple_of(CLASS_GRANULE))
            .ok_or("insufficient Nano scratch room")?;
        let modules = ModuleMap::new();

        let target = target_of(card)?;
        let arena_bytes = arenas.buffers[0].len();
        let mut tables = BTreeMap::new();
        let mut blocks = BTreeMap::new();
        for id in 0..tenta_core_types::ModelShape::nemochonk_nano().layers {
            let (_, branch) = nemochonk_branches(id).ok_or("unknown Nano block")?;
            let (suffix, mid) = match branch {
                0 => continue,
                1 => ("", WIDEST),
                2 => ("_shexp", 4096),
                _ => return Err("unknown Nano feed-forward kind".into()),
            };
            let mut product = |up: bool| -> Result<Product, EngineError> {
                let (direction, cols, rows) = if up {
                    ("up", WIDTH, mid)
                } else {
                    ("down", mid, WIDTH)
                };
                let name = format!("blk.{id}.ffn_{direction}{suffix}.weight");
                let t = manifest
                    .tensors
                    .iter()
                    .find(|t| t.name == name)
                    .ok_or("missing Nano projection")?;
                let g = layout
                    .geometry(t.span, t.offset)
                    .map_err(|e| EngineError(e.to_string()))?;
                if g != t
                    .nano_row_geometry()
                    .map_err(|e| EngineError(e.to_string()))?
                    || g.columns != cols as u64
                    || g.rows != rows as u64
                {
                    return Err("invalid Nano projection shape".into());
                }
                let (rank, start, bytes) = layout
                    .locate_rows(t.span, t.offset, 0, g.rows)
                    .map_err(|e| EngineError(e.to_string()))?;
                if rank != 0
                    || bytes != t.length
                    || start
                        .checked_add(bytes)
                        .is_none_or(|end| end > arena_bytes as u64)
                {
                    return Err("invalid Nano projection placement".into());
                }
                let code = g.ggml_type;
                let grid = product_grid(code, cols as u32, rows as u32, bytes)
                    .ok_or("invalid Nano projection grid")?;
                let kernel = if up {
                    nano_up(target, code, false)
                } else {
                    nano_product(target, code)
                }
                .map_err(|e| EngineError(format!("{e:?}")))?;
                let function = modules
                    .load(card, &kernel.descriptor, &kernel.image)
                    .map_err(|e| EngineError(e.to_string()))?;
                let table = if (12..=23).contains(&code) {
                    if let std::collections::btree_map::Entry::Vacant(slot) = tables.entry(code) {
                        let data = tenta_quant::packed_lanes::compile(&registry, code)
                            .ok_or("missing Nano lane map")?;
                        left = left
                            .checked_sub((data.len() as u64).next_multiple_of(CLASS_GRANULE))
                            .ok_or("insufficient Nano table room")?;
                        let buffer = card.alloc(data.len())?;
                        buffer.write(&data)?;
                        slot.insert(Arc::new(buffer));
                    }
                    Some(Arc::clone(
                        tables.get(&code).ok_or("missing Nano lane table")?,
                    ))
                } else {
                    None
                };
                Ok(Product {
                    function,
                    grid,
                    table,
                    start: host_size(start)?,
                    bytes: host_size(bytes)?,
                    columns: cols as u32,
                })
            };
            blocks.insert(id, (product(true)?, product(false)?));
        }
        let scratch = card.alloc(WORK_BYTES)?;
        Ok((
            Self {
                blocks,
                scratch,
                arenas,
                failed: false,
            },
            left,
        ))
    }

    /// Synchronous row boundary. Both launches share the default stream.
    /// No intermediate values cross the host boundary.
    pub fn run(&mut self, layer: usize, row: &[f32]) -> Result<[f32; WIDTH], EngineError> {
        let (up, down) = self
            .blocks
            .get(&layer)
            .ok_or("no Nano projection for layer")?;
        let arena = &self.arenas.buffers[0];
        if self.failed
            || !Arc::ptr_eq(arena.card(), self.scratch.card())
            || row.len() != WIDTH
            || !row.iter().all(|v| v.is_finite())
        {
            return Err("invalid Nano feed-forward input".into());
        }
        let input = self.scratch.view(0, ROW_BYTES)?;
        let mid = self.scratch.view(ROW_BYTES, 4 * down.columns as usize)?;
        let out = self.scratch.view(WORK_BYTES - ROW_BYTES, ROW_BYTES)?;
        let mut bytes = [0u8; ROW_BYTES];
        for (word, x) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(row) {
            *word = x.to_le_bytes();
        }
        let up_weights = arena.view(up.start, up.bytes)?;
        let down_weights = arena.view(down.start, down.bytes)?;
        self.failed = true;
        input.write(&bytes)?;
        for (matrix, weights, x, y) in [
            (up, up_weights, &input, &mid),
            (down, down_weights, &mid, &out),
        ] {
            let args = [
                Arg::View(&weights),
                Arg::View(x),
                Arg::View(y),
                Arg::U32(matrix.columns),
            ];
            let result = if let Some(map) = &matrix.table {
                let [a, b, c, d] = args;
                matrix
                    .function
                    .launch(&matrix.grid, &[a, b, c, d, Arg::Ptr(map)], None)
            } else {
                matrix.function.launch(&matrix.grid, &args, None)
            };
            if let Err(error) = result {
                self.scratch.card().synchronize()?;
                return Err(EngineError(error.to_string()));
            }
        }
        // Synchronous device-to-host copy on the same default stream.
        out.read(&mut bytes)?;
        let mut result = [0.; WIDTH];
        for (v, word) in result.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *v = f32::from_le_bytes(*word);
        }
        if !result.iter().all(|v| v.is_finite()) {
            return Err("nonfinite Nano projection".into());
        }
        self.failed = false;
        Ok(result)
    }
}
impl Drop for NanoFeedForward {
    fn drop(&mut self) {
        if self.failed {
            let _ = self.scratch.card().synchronize();
        }
    }
}
