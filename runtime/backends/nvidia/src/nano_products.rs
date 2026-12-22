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

/// Coordinator products grouped by shared activation. Logits use the
/// index immediately after the final block.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Projection {
    Attention,
    Output,
    IndexQuery,
    IndexWeights,
    Router,
    Expand,
    Logits,
}

/// A single serialized lane. The allocator charges scratch and each distinct
/// indexed lane table once. The lane retains the sealed arenas.
pub struct NanoFeedForward {
    projections: BTreeMap<(usize, Projection), Vec<Product>>,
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
        let mut projections = BTreeMap::new();
        let mut largest = WORK_BYTES;
        let mut product = |name: String, up: bool| -> Result<Product, EngineError> {
            let t = manifest
                .tensors
                .iter()
                .find(|t| t.name == name)
                .ok_or("missing Nano projection")?;
            let g = layout
                .geometry(t.span, t.offset)
                .map_err(|e| EngineError(e.to_string()))?;
            let cols = host_size(g.columns)?;
            let rows = host_size(g.rows)?;
            if g != t
                .nano_row_geometry()
                .map_err(|e| EngineError(e.to_string()))?
                || cols > u32::MAX as usize
                || rows > u32::MAX as usize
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

        let layers = tenta_core_types::ModelShape::nemochonk_nano().layers;
        for id in 0..=layers {
            let mut add = |role: Projection, names: &[&str]| -> Result<(), EngineError> {
                let mut matrices = Vec::new();
                let mut count = 0usize;
                for name in names {
                    let key = if id == layers {
                        format!("{name}.weight")
                    } else {
                        format!("blk.{id}.{name}.weight")
                    };
                    let m = product(key, false)?;
                    count = count
                        .checked_add(m.grid.grid[0] as usize)
                        .ok_or("Nano output overflow")?;
                    matrices.push(m);
                }
                let cols = matrices.first().ok_or("missing Nano products")?.columns;
                if matrices.iter().any(|m| m.columns != cols) {
                    return Err("incompatible Nano projections".into());
                }
                largest = largest.max(
                    count
                        .checked_add(cols as usize)
                        .and_then(|n| n.checked_mul(4))
                        .ok_or("Nano work overflow")?,
                );
                projections.insert((id, role), matrices);
                Ok(())
            };
            if id == layers {
                add(Projection::Logits, &["output"])?;
                break;
            }
            let (attention, branch) = nemochonk_branches(id).ok_or("unknown Nano layer")?;
            if attention {
                add(
                    Projection::Attention,
                    &["attn_q", "attn_k", "attn_v", "indexer.attn_k"],
                )?;
                add(Projection::IndexQuery, &["indexer.attn_q_b"])?;
                add(Projection::IndexWeights, &["indexer.proj"])?;
            } else {
                add(
                    Projection::Attention,
                    &[
                        "attn_q",
                        "attn_k",
                        "attn_v",
                        "ssm_beta",
                        "ssm_alpha",
                        "attn_gate",
                    ],
                )?;
            }
            add(Projection::Output, &["attn_output"])?;
            let (suffix, mid) = match branch {
                0 => continue,
                1 => ("", WIDEST as u32),
                2 => {
                    add(Projection::Router, &["ffn_gate_inp", "ffn_latent_down"])?;
                    add(Projection::Expand, &["ffn_latent_up"])?;
                    ("_shexp", 4096)
                }
                _ => return Err("unknown Nano feed-forward kind".into()),
            };
            let up = product(format!("blk.{id}.ffn_up{suffix}.weight"), true)?;
            let down = product(format!("blk.{id}.ffn_down{suffix}.weight"), false)?;
            if [up.columns, up.grid.grid[0], down.columns, down.grid.grid[0]]
                != [WIDTH as u32, mid, mid, WIDTH as u32]
            {
                return Err("invalid Nano product shapes".into());
            }
            blocks.insert(id, (up, down));
        }
        let extra = (largest as u64).next_multiple_of(CLASS_GRANULE)
            - (WORK_BYTES as u64).next_multiple_of(CLASS_GRANULE);
        left = left
            .checked_sub(extra)
            .ok_or("insufficient Nano projection room")?;
        let scratch = card.alloc(largest)?;
        Ok((
            Self {
                projections,
                blocks,
                scratch,
                arenas,
                failed: false,
            },
            left,
        ))
    }

    /// Run one fixed group. Each matrix sees the same input, and only the
    /// concatenated result crosses back to the host. Output boundaries follow
    /// manifest row counts in the declared order.
    pub fn project(
        &mut self,
        layer: usize,
        role: Projection,
        row: &[f32],
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        self.project_tail(layer, role, row, 0)
    }

    pub(super) fn project_tail(
        &mut self,
        layer: usize,
        role: Projection,
        row: &[f32],
        skip: usize,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let group = self
            .projections
            .get(&(layer, role))
            .ok_or("missing Nano product group")?;
        if self.failed
            || row.len() != group[0].columns as usize
            || !row.iter().all(|v| v.is_finite())
        {
            return Err("invalid Nano product input".into());
        }
        let source: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
        let input = self.scratch.view(0, source.len())?;
        let mut end = source.len();
        let mut launches = Vec::with_capacity(group.len());
        for matrix in group {
            let weights = self.arenas.buffers[0].view(matrix.start, matrix.bytes)?;
            let len = 4 * matrix.grid.grid[0] as usize;
            let output = self.scratch.view(end, len)?;
            end += len;
            launches.push((matrix, weights, output));
        }
        if skip >= group.len() {
            return Err("invalid Nano product prefix".into());
        }
        let start = source.len()
            + group[..skip]
                .iter()
                .map(|m| 4 * m.grid.grid[0] as usize)
                .sum::<usize>();
        let mut bytes = vec![0u8; end - start];
        let combined = self.scratch.view(start, bytes.len())?;
        self.failed = true;
        input.write(&source)?;
        for (m, weights, out) in &launches {
            let args = [
                Arg::View(weights),
                Arg::View(&input),
                Arg::View(out),
                Arg::U32(m.columns),
            ];
            let result = if let Some(map) = &m.table {
                let [a, b, c, d] = args;
                m.function
                    .launch(&m.grid, &[a, b, c, d, Arg::Ptr(map)], None)
            } else {
                m.function.launch(&m.grid, &args, None)
            };
            if let Err(e) = result {
                self.scratch.card().synchronize()?;
                return Err(EngineError(e.to_string()));
            }
        }
        combined.read(&mut bytes)?;
        let mut words = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b));
        let mut outputs = Vec::with_capacity(group.len());
        for m in &group[skip..] {
            let values: Vec<_> = words.by_ref().take(m.grid.grid[0] as usize).collect();
            if !values.iter().all(|v| v.is_finite()) {
                return Err("nonfinite Nano projection".into());
            }
            outputs.push(values);
        }
        self.failed = false;
        Ok(outputs)
    }

    pub(super) fn projected_qkv(&self) -> Result<crate::driver::DeviceView<'_>, EngineError> {
        self.scratch.view(ROW_BYTES, 16896 * 4).map_err(Into::into)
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
