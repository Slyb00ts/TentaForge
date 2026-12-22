// =============================================================================
// File: nano_products.rs
// Description: Resident dense and shared Nano projections on the coordinating rank.
// Example: let output = products.run(layer, &row)?;
// =============================================================================

use super::NanoArenas;
use crate::driver::CLASS_GRANULE;
use crate::driver::{Arg, DeviceBuffer, DeviceView, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nano_product::coordinator_product;
use crate::engine::{EngineError, target_of};
use crate::kernel::LaunchConfig;
use std::collections::BTreeMap;
use std::slice::from_ref;
use std::sync::Arc;
use tenta_execution_artifact::{ExecutionManifest, nemochonk_branches};
use tenta_quant::NumericRegistry;

const WIDTH: usize = tenta_core_types::ModelShape::nemochonk_nano().hidden;
const WIDEST: usize = tenta_core_types::ModelShape::nemochonk_nano().feed_forward;
const ROW_BYTES: usize = 4 * WIDTH;
const WORK_BYTES: usize = 2 * ROW_BYTES + 4 * WIDEST;

#[path = "nano_block.rs"]
mod block;
pub(super) use block::{MOST as BLOCK_ROWS, WORK as BLOCK_WORK};

struct Product {
    function: Arc<LoadedKernel>,
    grid: LaunchConfig,
    rows: u32,
    table: Option<Arc<DeviceBuffer>>,
    start: usize,
    bytes: usize,
    columns: u32,
    code: u32,
    /// The prompt-block programs. The logits have none.
    block: Option<block::Programs>,
}

/// Scratch bytes of one routed row after its two uploads: the scores and the
/// latent row, the shared activation, and the shared output.
const ROUTER_ROWS: [u32; 2] = [512, 768];
const SHARED_ROWS: u32 = 4096;
const ROUTER_AT: usize = 2 * ROW_BYTES;
const SHARED_MID: usize = ROUTER_AT + 4 * (ROUTER_ROWS[0] + ROUTER_ROWS[1]) as usize;
const SHARED_OUT: usize = SHARED_MID + 4 * SHARED_ROWS as usize;
const _: () = assert!(SHARED_OUT + ROW_BYTES <= WORK_BYTES);

/// Output rows of one GDP input group in manifest projection order: Q, the
/// key and value planes, three betas and one alpha per head, and the gate.
const GDP_ROWS: [u32; 6] = [3072, 9216, 4608, 72, 24, 1536];

/// Device views of one staged GDP row. The gated row takes the place of the
/// consumed input, where the output projection reads it.
pub(super) struct GdpRow<'a> {
    pub(super) qkv: DeviceView<'a>,
    pub(super) rates: DeviceView<'a>,
    pub(super) gate: DeviceView<'a>,
    pub(super) gated: DeviceView<'a>,
}

/// Matrices that read one scratch row and write consecutive outputs.
struct Group<'a> {
    jobs: Vec<(&'a Product, DeviceView<'a>, DeviceView<'a>)>,
    input: DeviceView<'a>,
    output: DeviceView<'a>,
    scratch: &'a DeviceBuffer,
}

impl<'a> Group<'a> {
    /// Resolve every view before the first launch. Offsets are scratch bytes.
    fn resolve(
        matrices: &'a [Product],
        arena: &'a DeviceBuffer,
        scratch: &'a DeviceBuffer,
        input: usize,
        start: usize,
    ) -> Result<Self, EngineError> {
        let columns = matrices.first().ok_or("missing Nano products")?.columns;
        let mut end = start;
        let mut jobs = Vec::with_capacity(matrices.len());
        for matrix in matrices {
            let weights = arena.view(matrix.start, matrix.bytes)?;
            let len = 4 * matrix.rows as usize;
            jobs.push((matrix, weights, scratch.view(end, len)?));
            end += len;
        }
        Ok(Self {
            jobs,
            input: scratch.view(input, 4 * columns as usize)?,
            output: scratch.view(start, end - start)?,
            scratch,
        })
    }

    /// Queue every matrix on the default stream. A refused launch waits for
    /// the work already queued.
    fn submit(&self) -> Result<(), EngineError> {
        for (matrix, weights, output) in &self.jobs {
            let mut args = vec![
                Arg::View(weights),
                Arg::View(&self.input),
                Arg::View(output),
                Arg::U32(matrix.columns),
            ];
            if let Some(map) = &matrix.table {
                args.push(Arg::Ptr(map));
            }
            if let Err(e) = matrix.function.launch(&matrix.grid, &args, None) {
                self.scratch.card().synchronize()?;
                return Err(EngineError(e.to_string()));
            }
        }
        Ok(())
    }

    /// Wait for the concatenated outputs, split them by matrix and refuse a
    /// nonfinite value.
    fn read(&self) -> Result<Vec<Vec<f32>>, EngineError> {
        let mut bytes = vec![0u8; self.output.len()];
        self.output.read(&mut bytes)?;
        let mut words = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b));
        let mut outputs = Vec::with_capacity(self.jobs.len());
        for (matrix, _, _) in &self.jobs {
            let values: Vec<_> = words.by_ref().take(matrix.rows as usize).collect();
            if !values.iter().all(|v| v.is_finite()) {
                return Err("nonfinite Nano projection".into());
            }
            outputs.push(values);
        }
        Ok(outputs)
    }
}

fn fits(matrices: &[Product], row: &[f32]) -> bool {
    matrices
        .first()
        .is_some_and(|m| m.columns as usize == row.len())
        && row.iter().all(|v| v.is_finite())
}

fn row_bytes(row: &[f32]) -> Vec<u8> {
    row.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn full_row(outputs: Vec<Vec<f32>>) -> Result<[f32; WIDTH], EngineError> {
    outputs
        .into_iter()
        .next()
        .and_then(|row| row.try_into().ok())
        .ok_or_else(|| "invalid Nano product row".into())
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
/// indexed lane table once. The lane retains the sealed arenas. A staged
/// group is queued and unread, and only its own second call may follow.
pub struct NanoFeedForward {
    projections: BTreeMap<(usize, Projection), Vec<Product>>,
    blocks: BTreeMap<usize, (Product, Product)>,
    scratch: DeviceBuffer,
    block: block::Block,
    arenas: Arc<NanoArenas>,
    staged: Option<(usize, Projection)>,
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
            .and_then(|left| left.checked_sub((BLOCK_WORK as u64).next_multiple_of(CLASS_GRANULE)))
            .ok_or("insufficient Nano scratch room")?;
        let modules = ModuleMap::new();

        let target = target_of(card)?;
        let arena_bytes = arenas.buffers[0].len();
        let mut tables = BTreeMap::new();
        let mut programs = BTreeMap::new();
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
            let (rank, start, bytes) = arenas.resident(t.span, t.offset, g.rows)?;
            if rank != 0
                || bytes != t.length
                || start
                    .checked_add(bytes)
                    .is_none_or(|end| end > arena_bytes as u64)
            {
                return Err("invalid Nano projection placement".into());
            }
            let code = g.ggml_type;
            let (kernel, grid) =
                coordinator_product(target, code, cols as u32, rows as u32, bytes, up)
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
            let shape = [code, cols as u32, rows as u32];
            let block = if name == "output.weight" {
                None
            } else {
                // A program's text depends on the row count only below eight rows.
                let class = (code, cols, rows.min(8), up);
                if let std::collections::btree_map::Entry::Vacant(slot) = programs.entry(class) {
                    slot.insert(block::programs(card, target, &modules, shape, bytes, up)?);
                }
                programs.get(&class).cloned()
            };
            Ok(Product {
                function,
                grid,
                rows: rows as u32,
                table,
                start: host_size(start)?,
                bytes: host_size(bytes)?,
                columns: cols as u32,
                code,
                block,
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
                        .checked_add(m.rows as usize)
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
            if [up.columns, up.rows, down.columns, down.rows]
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
        let block = block::Block::new(card)?;
        Ok((
            Self {
                projections,
                blocks,
                scratch,
                block,
                arenas,
                staged: None,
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
        let matrices = self
            .projections
            .get(&(layer, role))
            .ok_or("missing Nano product group")?;
        if self.failed || !fits(matrices, row) {
            return Err("invalid Nano product input".into());
        }
        let source = row_bytes(row);
        let arena = &self.arenas.buffers[0];
        let group = Group::resolve(matrices, arena, &self.scratch, 0, source.len())?;
        self.failed = true;
        group.input.write(&source)?;
        group.submit()?;
        let outputs = group.read()?;
        self.failed = false;
        Ok(outputs)
    }

    /// Queue one GDP input group and leave every output on the device. Only
    /// finish_gdp for the same layer may follow, after the caller queued the
    /// gated row on the default stream. Every other product refuses until
    /// that call succeeds, and a drop before it waits for the card.
    pub(super) fn stage_gdp(
        &mut self,
        layer: usize,
        row: &[f32],
    ) -> Result<GdpRow<'_>, EngineError> {
        let matrices = self
            .projections
            .get(&(layer, Projection::Attention))
            .ok_or("missing Nano product group")?;
        if self.failed
            || !fits(matrices, row)
            || row.len() != WIDTH
            || !matrices.iter().map(|m| m.rows).eq(GDP_ROWS)
        {
            return Err("invalid Nano product input".into());
        }
        let arena = &self.arenas.buffers[0];
        let group = Group::resolve(matrices, arena, &self.scratch, 0, ROW_BYTES)?;
        let [q, k, v, beta, alpha, gate] = GDP_ROWS.map(|n| 4 * n as usize);
        let rates = ROW_BYTES + q + k + v;
        let views = GdpRow {
            qkv: self.scratch.view(ROW_BYTES, q + k + v)?,
            rates: self.scratch.view(rates, beta + alpha)?,
            gate: self.scratch.view(rates + beta + alpha, gate)?,
            gated: self.scratch.view(0, gate)?,
        };
        self.failed = true;
        group.input.write(&row_bytes(row))?;
        group.submit()?;
        self.staged = Some((layer, Projection::Attention));
        Ok(views)
    }

    /// Project the gated row of a staged GDP layer. This is the layer's only
    /// wait. A nonfinite value anywhere in the staged chain reaches these
    /// rows and is refused here.
    pub(super) fn finish_gdp(&mut self, layer: usize) -> Result<Vec<f32>, EngineError> {
        if self.staged.take() != Some((layer, Projection::Attention)) {
            return Err("unstaged Nano GDP row".into());
        }
        let matrices = self
            .projections
            .get(&(layer, Projection::Output))
            .filter(|m| m.len() == 1 && m[0].columns == GDP_ROWS[5])
            .ok_or("missing Nano product group")?;
        let gated = 4 * GDP_ROWS[5] as usize;
        let arena = &self.arenas.buffers[0];
        let group = Group::resolve(matrices, arena, &self.scratch, 0, gated)?;
        group.submit()?;
        let row = group.read()?.pop().ok_or("missing Nano products")?;
        self.failed = false;
        Ok(row)
    }

    /// Score one routed row and start its shared branch before the host
    /// routes, so the coordinator computes while the experts are packed.
    /// Both rows cross in one copy. The scores are read and checked before
    /// the shared branch is queued. Only shared for the same layer may
    /// follow. Every other product refuses until that call succeeds.
    pub(super) fn route(
        &mut self,
        layer: usize,
        shortcut: &[f32],
        row: &[f32],
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let router = self
            .projections
            .get(&(layer, Projection::Router))
            .ok_or("missing Nano product group")?;
        let (up, down) = self
            .blocks
            .get(&layer)
            .ok_or("no Nano projection for layer")?;
        let (up, down) = (from_ref(up), from_ref(down));
        if self.failed
            || !fits(router, shortcut)
            || !fits(up, row)
            || [shortcut.len(), row.len()] != [WIDTH; 2]
            || !router.iter().map(|m| m.rows).eq(ROUTER_ROWS)
            || up[0].rows != SHARED_ROWS
        {
            return Err("invalid Nano product input".into());
        }
        let arena = &self.arenas.buffers[0];
        let scores = Group::resolve(router, arena, &self.scratch, 0, ROUTER_AT)?;
        let up = Group::resolve(up, arena, &self.scratch, ROW_BYTES, SHARED_MID)?;
        let down = Group::resolve(down, arena, &self.scratch, SHARED_MID, SHARED_OUT)?;
        let rows = self.scratch.view(0, ROUTER_AT)?;
        let mut source = row_bytes(shortcut);
        source.extend(row_bytes(row));
        self.failed = true;
        rows.write(&source)?;
        scores.submit()?;
        let outputs = scores.read()?;
        up.submit()?;
        down.submit()?;
        self.staged = Some((layer, Projection::Router));
        Ok(outputs)
    }

    /// Wait for the shared branch that route started.
    pub(super) fn shared(&mut self, layer: usize) -> Result<[f32; WIDTH], EngineError> {
        if self.staged.take() != Some((layer, Projection::Router)) {
            return Err("unstaged Nano shared branch".into());
        }
        let (_, down) = self
            .blocks
            .get(&layer)
            .ok_or("no Nano projection for layer")?;
        let arena = &self.arenas.buffers[0];
        let down = Group::resolve(from_ref(down), arena, &self.scratch, SHARED_MID, SHARED_OUT)?;
        let result = full_row(down.read()?)?;
        self.failed = false;
        Ok(result)
    }

    /// Synchronous row boundary. Both launches share the default stream.
    /// No intermediate values cross the host boundary.
    pub fn run(&mut self, layer: usize, row: &[f32]) -> Result<[f32; WIDTH], EngineError> {
        let (up, down) = self
            .blocks
            .get(&layer)
            .ok_or("no Nano projection for layer")?;
        let (up, down) = (from_ref(up), from_ref(down));
        let arena = &self.arenas.buffers[0];
        if self.failed || !Arc::ptr_eq(arena.card(), self.scratch.card()) || !fits(up, row) {
            return Err("invalid Nano feed-forward input".into());
        }
        let last = WORK_BYTES - ROW_BYTES;
        let up = Group::resolve(up, arena, &self.scratch, 0, ROW_BYTES)?;
        let down = Group::resolve(down, arena, &self.scratch, ROW_BYTES, last)?;
        self.failed = true;
        up.input.write(&row_bytes(row))?;
        up.submit()?;
        down.submit()?;
        // Synchronous device-to-host copy on the same default stream.
        let result = full_row(down.read()?)?;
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
