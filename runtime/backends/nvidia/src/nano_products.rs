// =============================================================================
// File: nano_products.rs
// Description: Resident dense and shared Nano projections on the coordinating rank.
// Example: let output = products.run(layer, &row)?;
// =============================================================================

use super::NanoArenas;
use crate::driver::CLASS_GRANULE;
use crate::driver::{Arg, DeviceBuffer, DeviceView, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nano_product::{MOST_PARTS, coordinator_group, coordinator_product};
use crate::emitter::kernels::nemochonk::int8::Int8Weights;
use crate::engine::{EngineError, target_of};
use crate::kernel::LaunchConfig;
use crate::nano_sparse::normalize;
use std::collections::BTreeMap;
use std::sync::Arc;
use tenta_execution_artifact::{ExecutionManifest, nemochonk_branches};
use tenta_quant::NumericRegistry;
use tenta_schedule::nemochonk::expert_route;

const WIDTH: usize = tenta_core_types::ModelShape::nemochonk_nano().hidden;
const WIDEST: usize = tenta_core_types::ModelShape::nemochonk_nano().feed_forward;
const ROW_BYTES: usize = 4 * WIDTH;
const WORK_BYTES: usize = 2 * ROW_BYTES + 4 * WIDEST;

#[path = "nano_block.rs"]
mod block;
pub(super) use block::{PromptShape, RowCoding, work as block_work};
#[path = "nano_handoff.rs"]
mod handoff;
use handoff::RouterHandoff;
pub(super) use handoff::handoff_bytes;
#[path = "nano_norms.rs"]
mod norms;
use norms::IndexSide;

struct Product {
    function: Arc<LoadedKernel>,
    grid: LaunchConfig,
    rows: u32,
    table: Option<Arc<DeviceBuffer>>,
    start: usize,
    bytes: usize,
    columns: u32,
    code: u32,
    /// Whether it is an up projection, whose activation is stored.
    up: bool,
    /// The prompt-block programs. The logits have none, nor has a matrix with coded ones.
    block: Option<block::Programs>,
    /// The prompt-block programs over rows of codes, where the plan asks for them and the matrix has them.
    coded: Option<block::CodedPrograms>,
}

/// Matrices that read one input and write one behind another.
struct Matrices {
    list: Vec<Product>,
    /// The launches that a decode row takes several of them in. Every other matrix has its own.
    merged: Vec<Merged>,
}

/// The rows of several matrices of one encoding in one launch.
struct Merged {
    function: Arc<LoadedKernel>,
    grid: LaunchConfig,
    members: Vec<Member>,
}

/// A matrix of the list, the launch row that it starts at and the output row that it writes first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Member {
    matrix: usize,
    first: u32,
    row: u32,
}

/// The matrices of each encoding, from the encodings and the row counts of a list.
fn alike(matrices: &[(u32, u32)]) -> Vec<Vec<Member>> {
    let mut kinds: Vec<(u32, u32, Vec<Member>)> = Vec::new();
    let mut row = 0;
    for (matrix, &(code, rows)) in matrices.iter().enumerate() {
        let known = kinds
            .iter()
            .position(|(of, _, members)| *of == code && members.len() < MOST_PARTS);
        let at = known.unwrap_or_else(|| {
            kinds.push((code, 0, Vec::new()));
            kinds.len() - 1
        });
        let (_, first, members) = &mut kinds[at];
        members.push(Member {
            matrix,
            first: *first,
            row,
        });
        *first += rows;
        row += rows;
    }
    kinds.into_iter().map(|(_, _, members)| members).collect()
}

/// The experts of one token in gate order, and their weights.
pub(super) type GateRoute = ([usize; 10], [f32; 10]);

/// A decode row or a prompt block. Each has scratch of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NanoTurn {
    Row,
    Block(usize),
}

impl NanoTurn {
    pub(super) const fn tokens(self) -> usize {
        match self {
            Self::Row => 1,
            Self::Block(tokens) => tokens,
        }
    }
}

/// Rows that the residual streams leave for the next operators: its input at
/// the scratch start, and a routed layer's expert input behind every group
/// that runs before the router reads it.
pub(super) const ROW_AT: usize = 0;
pub(super) const SHORTCUT_AT: usize = 96 * 1024;

/// Where the expert input of a pass lies in its scratch.
pub(super) const fn shortcut_at(pass: NanoTurn) -> usize {
    match pass {
        NanoTurn::Row => SHORTCUT_AT,
        NanoTurn::Block(tokens) => block::kept_at(tokens),
    }
}

/// Scratch bytes of one routed row: the scores and the latent row, the shared
/// activation, and the shared output. The reduced latent row takes the place
/// of the consumed input and its expansion follows it.
const LATENT_ROW: u32 = 768;
const EXPANDED_AT: usize = ROW_AT + 4 * LATENT_ROW as usize;
const ROUTER_ROWS: [u32; 2] = [512, 768];
const SHARED_ROWS: u32 = 4096;
const ROUTER_AT: usize = 2 * ROW_BYTES;
const SHARED_MID: usize = ROUTER_AT + 4 * (ROUTER_ROWS[0] + ROUTER_ROWS[1]) as usize;
const SHARED_OUT: usize = SHARED_MID + 4 * SHARED_ROWS as usize;
const _: () = assert!(SHARED_OUT + ROW_BYTES <= WORK_BYTES && EXPANDED_AT + ROW_BYTES <= ROUTER_AT);

/// Output rows of one GDP input group in manifest projection order: Q, the
/// key and value planes, three betas and one alpha per head, and the gate.
const GDP_ROWS: [u32; 6] = [3072, 9216, 4608, 72, 24, 1536];
const GDP_END: usize = ROW_BYTES
    + 4 * (GDP_ROWS[0] + GDP_ROWS[1] + GDP_ROWS[2] + GDP_ROWS[3] + GDP_ROWS[4] + GDP_ROWS[5])
        as usize;

/// Output rows of one sparse input group in manifest projection order: the
/// query, the key, the value and the index row. The weights of the four index
/// queries follow them, and then the merged row and its projection.
///
/// The query waits on the device until the attention has read it. Between the
/// start and it lies the room of the index queries, which are projected
/// meanwhile.
const SPARSE_ROWS: [u32; 4] = [4096, 256, 256, 128];
const INDEX_WEIGHTS: u32 = 4;
const INDEX_QUERIES: u32 = 512;
const QUERY_BYTES: usize = 4 * SPARSE_ROWS[0] as usize;
const QUERY_AT: usize = ROW_BYTES + 4 * INDEX_QUERIES as usize;
const KEY_AT: usize = QUERY_AT + QUERY_BYTES;
const INDEX_AT: usize = KEY_AT + 4 * (SPARSE_ROWS[1] + SPARSE_ROWS[2]) as usize;
const WEIGHTS_AT: usize = INDEX_AT + 4 * SPARSE_ROWS[3] as usize;
const MERGED_AT: usize = WEIGHTS_AT + 4 * INDEX_WEIGHTS as usize;
const SPARSE_AT: usize = MERGED_AT + QUERY_BYTES;
const _: () = assert!(
    SHORTCUT_AT >= WORK_BYTES && SHORTCUT_AT >= GDP_END && SHORTCUT_AT >= SPARSE_AT + ROW_BYTES
);

/// One sparse input group on the host, without the query. The input row and its
/// index weights come along only where the index selects positions.
pub(super) struct SparseRow {
    pub(super) key: Vec<f32>,
    pub(super) value: Vec<f32>,
    pub(super) index: Vec<f32>,
    pub(super) select: Option<(Vec<f32>, [f32; INDEX_WEIGHTS as usize])>,
}

/// Device views of one staged GDP row. The gated row takes the place of the
/// consumed input, where the output projection reads it.
pub(super) struct GdpRow<'a> {
    pub(super) qkv: DeviceView<'a>,
    pub(super) rates: DeviceView<'a>,
    pub(super) gate: DeviceView<'a>,
    pub(super) gated: DeviceView<'a>,
}

/// One launch of a [`Group`].
struct Job<'a> {
    function: &'a LoadedKernel,
    grid: &'a LaunchConfig,
    weights: DeviceView<'a>,
    output: DeviceView<'a>,
    table: Option<&'a DeviceBuffer>,
    /// The weights of each further matrix, the launch row that it starts at and the output rows between the launch's rows
    /// and its own.
    further: Vec<(DeviceView<'a>, u32, u32)>,
}

/// Matrices that read one scratch row and write consecutive outputs.
struct Group<'a> {
    jobs: Vec<Job<'a>>,
    matrices: &'a [Product],
    input: DeviceView<'a>,
    output: DeviceView<'a>,
    scratch: &'a DeviceBuffer,
}

impl<'a> Group<'a> {
    /// Resolve every view before the first launch. Offsets are scratch bytes.
    fn resolve(
        matrices: &'a Matrices,
        arena: &'a DeviceBuffer,
        scratch: &'a DeviceBuffer,
        input: usize,
        start: usize,
    ) -> Result<Self, EngineError> {
        let list = &matrices.list;
        let columns = list.first().ok_or("missing Nano products")?.columns;
        let place = |rows: u32| start + 4 * rows as usize;
        let mut jobs = Vec::with_capacity(list.len());
        let mut row = 0;
        for (i, matrix) in list.iter().enumerate() {
            let end = row + matrix.rows;
            let merged = matrices.merged.iter().find_map(|launch| {
                let at = launch.members.iter().position(|m| m.matrix == i)?;
                Some((launch, at))
            });
            let weights = |m: &Product| arena.view(m.start, m.bytes);
            match merged {
                Some((launch, 0)) => {
                    let mut last = end;
                    let mut further = Vec::with_capacity(launch.members.len() - 1);
                    for member in &launch.members[1..] {
                        let matrix = &list[member.matrix];
                        last = member.row + matrix.rows;
                        let skip = member.row - row - member.first;
                        further.push((weights(matrix)?, member.first, skip));
                    }
                    jobs.push(Job {
                        function: &launch.function,
                        grid: &launch.grid,
                        weights: weights(matrix)?,
                        output: scratch.view(place(row), place(last) - place(row))?,
                        table: matrix.table.as_deref(),
                        further,
                    });
                }
                Some(_) => {}
                None => jobs.push(Job {
                    function: &matrix.function,
                    grid: &matrix.grid,
                    weights: weights(matrix)?,
                    output: scratch.view(place(row), place(end) - place(row))?,
                    table: matrix.table.as_deref(),
                    further: Vec::new(),
                }),
            }
            row = end;
        }
        Ok(Self {
            jobs,
            matrices: list,
            input: scratch.view(input, 4 * columns as usize)?,
            output: scratch.view(start, place(row) - start)?,
            scratch,
        })
    }

    /// Queue every matrix on the default stream. A refused launch waits for
    /// the work already queued.
    fn submit(&self) -> Result<(), EngineError> {
        let columns = (self.input.len() / 4) as u32;
        for job in &self.jobs {
            let mut args = vec![
                Arg::View(&job.weights),
                Arg::View(&self.input),
                Arg::View(&job.output),
                Arg::U32(columns),
            ];
            args.extend(job.table.map(Arg::Ptr));
            for (weights, first, skip) in &job.further {
                args.extend([Arg::View(weights), Arg::U32(*first), Arg::U32(*skip)]);
            }
            if let Err(e) = job.function.launch(job.grid, &args, None) {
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
        let mut outputs = Vec::with_capacity(self.matrices.len());
        for matrix in self.matrices {
            let values: Vec<_> = words.by_ref().take(matrix.rows as usize).collect();
            if !values.iter().all(|v| v.is_finite()) {
                return Err("nonfinite Nano projection".into());
            }
            outputs.push(values);
        }
        Ok(outputs)
    }
}

fn fits(matrices: &Matrices, row: &[f32]) -> bool {
    matrices
        .list
        .first()
        .is_some_and(|m| m.columns as usize == row.len())
        && row.iter().all(|v| v.is_finite())
}

/// Whether every matrix of a group reads `columns` values and they return `rows`.
fn shaped(matrices: &Matrices, columns: usize, rows: &[u32]) -> bool {
    let list = &matrices.list;
    list.iter().all(|m| m.columns as usize == columns) && list.iter().map(|m| &m.rows).eq(rows)
}

/// The finite values of host bytes.
fn finite(bytes: &[u8]) -> Option<Vec<f32>> {
    let words = bytes.as_chunks::<4>().0.iter();
    let values: Vec<_> = words.map(|b| f32::from_le_bytes(*b)).collect();
    values.iter().all(|v| v.is_finite()).then_some(values)
}

fn row_bytes(row: &[f32]) -> Vec<u8> {
    row.iter().flat_map(|x| x.to_le_bytes()).collect()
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
    projections: BTreeMap<(usize, Projection), Matrices>,
    /// The up and down projections of a dense or shared branch.
    blocks: BTreeMap<usize, [Matrices; 2]>,
    /// Dropped before the two buffers below: it waits for its copy, which reads them.
    handoff: RouterHandoff,
    scratch: DeviceBuffer,
    block: block::Block,
    norms: norms::Norms,
    arenas: Arc<NanoArenas>,
    staged: Option<(usize, Projection)>,
    failed: bool,
}

/// The encodings of a float matrix, as ggml numbers them.
const FLOAT32: u32 = 0;
const BF16: u32 = 30;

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
        let prompt = arenas.prompt();
        let mut left = allowance
            .checked_sub((WORK_BYTES as u64).next_multiple_of(CLASS_GRANULE))
            .and_then(|left| {
                left.checked_sub((block_work(prompt) as u64).next_multiple_of(CLASS_GRANULE))
            })
            .ok_or("insufficient Nano scratch room")?;
        let modules = ModuleMap::new();

        let target = target_of(card)?;
        let arena_bytes = arenas.buffers[0].len();
        let mut tables = BTreeMap::new();
        let mut programs = BTreeMap::new();
        let mut coded = BTreeMap::new();
        let mut blocks = BTreeMap::new();
        let mut projections = BTreeMap::new();
        let mut largest = SHORTCUT_AT + ROW_BYTES;
        // `codes` is whether the plan lets the matrix read rows of codes in a prompt block.
        let mut product = |name: String, up: bool, codes: bool| -> Result<Product, EngineError> {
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
            // A release's F32 matrix may hold BF16 values, and then half of its bytes say everything.
            let (code, bytes) = if g.ggml_type == FLOAT32 && arenas.narrow(start, bytes)? {
                (BF16, bytes / 2)
            } else {
                (g.ggml_type, bytes)
            };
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
            let coded = if let Some(weights) = Int8Weights::of(code).filter(|_| codes) {
                let class = (weights, cols, up);
                if let std::collections::btree_map::Entry::Vacant(slot) = coded.entry(class) {
                    let shape = (weights, cols as u32);
                    slot.insert(block::coded_programs(card, target, &modules, shape, up)?);
                }
                coded.get(&class).cloned()
            } else {
                None
            };
            let block = if name == "output.weight" || coded.is_some() {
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
                up,
                block,
                coded,
            })
        };

        let merge = |list: Vec<Product>| -> Result<Matrices, EngineError> {
            let kinds: Vec<_> = list.iter().map(|m| (m.code, m.rows)).collect();
            let mut merged = Vec::new();
            for members in alike(&kinds).into_iter().filter(|kind| kind.len() > 1) {
                let of = &list[members[0].matrix];
                let parts: Vec<_> = members
                    .iter()
                    .map(|m| (list[m.matrix].rows, list[m.matrix].bytes as u64))
                    .collect();
                let (kernel, grid) = coordinator_group(target, of.code, of.columns, &parts)
                    .map_err(|e| EngineError(format!("{e:?}")))?;
                let function = modules
                    .load(card, &kernel.descriptor, &kernel.image)
                    .map_err(|e| EngineError(e.to_string()))?;
                merged.push(Merged {
                    function,
                    grid,
                    members,
                });
            }
            Ok(Matrices { list, merged })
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
                    let m = product(key, false, prompt.coded && block::codes(name))?;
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
                projections.insert((id, role), merge(matrices)?);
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
            let names = ["up", "down"].map(|way| format!("blk.{id}.ffn_{way}{suffix}.weight"));
            // The activation between them has one format, so both read codes or neither does.
            let codes = prompt.coded
                && names.iter().all(|name| {
                    let tensor = manifest.tensors.iter().find(|t| &t.name == name);
                    let shape = tensor.and_then(|t| t.nano_row_geometry().ok());
                    shape.is_some_and(|g| Int8Weights::of(g.ggml_type).is_some())
                });
            let [up, down] = names;
            let up = product(up, true, codes)?;
            let down = product(down, false, codes)?;
            if [up.columns, up.rows, down.columns, down.rows]
                != [WIDTH as u32, mid, mid, WIDTH as u32]
            {
                return Err("invalid Nano product shapes".into());
            }
            blocks.insert(id, [merge(vec![up])?, merge(vec![down])?]);
        }
        let extra = (largest as u64).next_multiple_of(CLASS_GRANULE)
            - (WORK_BYTES as u64).next_multiple_of(CLASS_GRANULE);
        left = left
            .checked_sub(extra)
            .ok_or("insufficient Nano projection room")?;
        let scratch = card.alloc(largest)?;
        let block = block::Block::new(card, prompt)?;
        let norms = norms::Norms::bind(&arenas, manifest, card, &modules)?;
        let handoff = RouterHandoff::bind(card, prompt.rows)?;
        Ok((
            Self {
                projections,
                blocks,
                scratch,
                block,
                norms,
                handoff,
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

    fn scratch(&self, pass: NanoTurn) -> &DeviceBuffer {
        match pass {
            NanoTurn::Row => &self.scratch,
            NanoTurn::Block(_) => &self.block.scratch,
        }
    }

    /// The full rows of a pass at one offset of its scratch.
    pub(super) fn rows(&self, at: usize, pass: NanoTurn) -> Result<DeviceView<'_>, EngineError> {
        Ok(self.scratch(pass).view(at, pass.tokens() * ROW_BYTES)?)
    }

    /// Upload one full row to a scratch offset.
    pub(super) fn load(&mut self, at: usize, row: &[f32]) -> Result<(), EngineError> {
        if self.failed || row.len() != WIDTH || !row.iter().all(|v| v.is_finite()) {
            return Err("invalid Nano product input".into());
        }
        self.failed = true;
        self.scratch.view(at, ROW_BYTES)?.write(&row_bytes(row))?;
        self.failed = false;
        Ok(())
    }

    /// Wait for the full row at one scratch offset and refuse a nonfinite value.
    pub(super) fn fetch(&mut self, at: usize) -> Result<[f32; WIDTH], EngineError> {
        self.failed = true;
        let mut bytes = [0u8; ROW_BYTES];
        self.scratch.view(at, ROW_BYTES)?.read(&mut bytes)?;
        let words = bytes.as_chunks::<4>().0;
        let row: [f32; WIDTH] = std::array::from_fn(|i| f32::from_le_bytes(words[i]));
        if !row.iter().all(|v| v.is_finite()) {
            return Err("nonfinite Nano projection".into());
        }
        self.failed = false;
        Ok(row)
    }

    /// Queue the GDP input group of the row at the scratch start and leave
    /// every output on the device. Only finish_gdp for the same layer may
    /// follow, after the caller queued the gated row on the default stream.
    /// Every other product refuses until that call succeeds, and a drop
    /// before it waits for the card.
    pub(super) fn stage_gdp(&mut self, layer: usize) -> Result<GdpRow<'_>, EngineError> {
        let matrices = self
            .projections
            .get(&(layer, Projection::Attention))
            .filter(|m| shaped(m, WIDTH, &GDP_ROWS))
            .ok_or("missing Nano product group")?;
        if self.failed {
            return Err("invalid Nano product input".into());
        }
        let arena = &self.arenas.buffers[0];
        let group = Group::resolve(matrices, arena, &self.scratch, ROW_AT, ROW_BYTES)?;
        let [q, k, v, beta, alpha, gate] = GDP_ROWS.map(|n| 4 * n as usize);
        let rates = ROW_BYTES + q + k + v;
        let views = GdpRow {
            qkv: self.scratch.view(ROW_BYTES, q + k + v)?,
            rates: self.scratch.view(rates, beta + alpha)?,
            gate: self.scratch.view(rates + beta + alpha, gate)?,
            gated: self.scratch.view(0, gate)?,
        };
        self.failed = true;
        group.submit()?;
        self.staged = Some((layer, Projection::Attention));
        Ok(views)
    }

    /// Queue the output projection of a staged GDP layer's gated row and
    /// return the scratch offset of the update. A nonfinite value anywhere in
    /// the staged chain reaches that row, and its reader refuses it.
    pub(super) fn finish_gdp(&mut self, layer: usize) -> Result<usize, EngineError> {
        if self.staged.take() != Some((layer, Projection::Attention)) {
            return Err("unstaged Nano GDP row".into());
        }
        let columns = GDP_ROWS[5] as usize;
        let matrices = self
            .projections
            .get(&(layer, Projection::Output))
            .filter(|m| shaped(m, columns, &[WIDTH as u32]))
            .ok_or("missing Nano product group")?;
        let arena = &self.arenas.buffers[0];
        let update = 4 * columns;
        Group::resolve(matrices, arena, &self.scratch, 0, update)?.submit()?;
        self.failed = false;
        Ok(update)
    }

    /// Project the row at the scratch start for one sparse layer and wait for
    /// all but the query in one copy. A selecting index also needs the row
    /// itself and its index weights.
    pub(super) fn sparse(&mut self, layer: usize, select: bool) -> Result<SparseRow, EngineError> {
        let rows = self
            .projections
            .get(&(layer, Projection::Attention))
            .filter(|m| shaped(m, WIDTH, &SPARSE_ROWS))
            .ok_or("missing Nano product group")?;
        let weights = self
            .projections
            .get(&(layer, Projection::IndexWeights))
            .filter(|m| shaped(m, WIDTH, &[INDEX_WEIGHTS]))
            .ok_or("missing Nano product group")?;
        if self.failed {
            return Err("invalid Nano product input".into());
        }
        let arena = &self.arenas.buffers[0];
        let rows = Group::resolve(rows, arena, &self.scratch, ROW_AT, QUERY_AT)?;
        let weights = Group::resolve(weights, arena, &self.scratch, ROW_AT, WEIGHTS_AT)?;
        let span = if select {
            ROW_AT..MERGED_AT
        } else {
            KEY_AT..WEIGHTS_AT
        };
        let mut bytes = vec![0u8; span.len()];
        self.failed = true;
        rows.submit()?;
        if select {
            weights.submit()?;
        }
        self.scratch
            .view(span.start, span.len())?
            .read(&mut bytes)?;
        // The copy passes over the query and the room before it, which hold no value for the host.
        let take = |at: usize, n: u32| -> Result<Vec<f32>, EngineError> {
            let row = bytes[at - span.start..][..4 * n as usize]
                .as_chunks::<4>()
                .0;
            let row: Vec<_> = row.iter().map(|b| f32::from_le_bytes(*b)).collect();
            if !row.iter().all(|v| v.is_finite()) {
                return Err("nonfinite Nano projection".into());
            }
            Ok(row)
        };
        let [_, key, value, index] = SPARSE_ROWS;
        let value_at = KEY_AT + 4 * key as usize;
        let row = SparseRow {
            key: take(KEY_AT, key)?,
            value: take(value_at, value)?,
            index: take(value_at + 4 * value as usize, index)?,
            select: if select {
                let weights: [f32; INDEX_WEIGHTS as usize] = take(WEIGHTS_AT, INDEX_WEIGHTS)?
                    .try_into()
                    .map_err(|_| "invalid Nano index weights")?;
                Some((take(ROW_AT, WIDTH as u32)?, weights))
            } else {
                None
            },
        };
        self.failed = false;
        Ok(row)
    }

    /// Queue the products of a pass's sparse layer and leave them on the device: the queries, the planes of the cache with
    /// their index rows normalized, and where the index `selects` the index weights. A value that is not finite raises the
    /// word there or where the caller stores the planes.
    pub(super) fn queue_sparse(
        &mut self,
        layer: usize,
        pass: NanoTurn,
        selects: bool,
        raised: &DeviceView<'_>,
    ) -> Result<(), EngineError> {
        let sparse = self
            .projections
            .get(&(layer, Projection::Attention))
            .filter(|m| shaped(m, WIDTH, &SPARSE_ROWS))
            .ok_or("missing Nano product group")?;
        let weights = self
            .projections
            .get(&(layer, Projection::IndexWeights))
            .filter(|m| shaped(m, WIDTH, &[INDEX_WEIGHTS]))
            .ok_or("missing Nano product group")?;
        if self.failed {
            return Err("invalid Nano product input".into());
        }
        self.failed = true;
        let arena = &self.arenas.buffers[0];
        let weights = selects.then_some(weights);
        match pass {
            NanoTurn::Row => {
                Group::resolve(sparse, arena, &self.scratch, ROW_AT, QUERY_AT)?.submit()?;
                if let Some(weights) = weights {
                    Group::resolve(weights, arena, &self.scratch, ROW_AT, WEIGHTS_AT)?.submit()?;
                }
            }
            NanoTurn::Block(tokens) => {
                let weights = weights.map(|weights| weights.list.as_slice());
                self.block
                    .queue_sparse(arena, &sparse.list, weights, tokens)?;
            }
        }
        let (scratch, tokens) = (self.scratch(pass), pass.tokens());
        let place = |at: usize, bytes: usize| scratch.view(tokens * at, tokens * bytes);
        let index = place(INDEX_AT, WEIGHTS_AT - INDEX_AT)?;
        // Nothing lies in the room of the index queries yet.
        let spread = place(ROW_BYTES, QUERY_AT - ROW_BYTES)?;
        self.norms
            .queue(arena, (layer, IndexSide::Key), &index, &spread, raised)?;
        self.failed = false;
        Ok(())
    }

    /// Queue the weights of a decode row's four index queries, from the row at the scratch start.
    pub(super) fn queue_index_weights(&mut self, layer: usize) -> Result<(), EngineError> {
        let weights = self
            .projections
            .get(&(layer, Projection::IndexWeights))
            .filter(|m| shaped(m, WIDTH, &[INDEX_WEIGHTS]))
            .ok_or("missing Nano product group")?;
        if self.failed {
            return Err("invalid Nano product input".into());
        }
        let arena = &self.arenas.buffers[0];
        let weights = Group::resolve(weights, arena, &self.scratch, ROW_AT, WEIGHTS_AT)?;
        self.failed = true;
        weights.submit()?;
        self.failed = false;
        Ok(())
    }

    /// The planes of the last queued sparse call, `[tokens, 256]`, `[tokens, 256]` and `[tokens, 128]`.
    pub(super) fn cache_planes(&self, pass: NanoTurn) -> Result<DeviceView<'_>, EngineError> {
        let (scratch, tokens) = (self.scratch(pass), pass.tokens());
        Ok(scratch.view(tokens * KEY_AT, tokens * (WEIGHTS_AT - KEY_AT))?)
    }

    /// Queue the index queries of the pass that [`Self::queue_sparse`] left, from the rows at its scratch start, which they
    /// consume. The mean of a row is one long sum, which a card does no faster for one row than for a thousand, so a row
    /// alone takes `gains` on the host.
    pub(super) fn queue_index_queries(
        &mut self,
        layer: usize,
        pass: NanoTurn,
        gains: [&[f32]; 2],
        raised: &DeviceView<'_>,
    ) -> Result<(), EngineError> {
        let matrices = self
            .projections
            .get(&(layer, Projection::IndexQuery))
            .filter(|m| shaped(m, WIDTH, &[INDEX_QUERIES]))
            .ok_or("missing Nano product group")?;
        let arena = &self.arenas.buffers[0];
        match pass {
            NanoTurn::Row => {
                let group = Group::resolve(matrices, arena, &self.scratch, ROW_AT, ROW_BYTES)?;
                let mut row = [0; ROW_BYTES];
                self.failed = true;
                group.input.read(&mut row)?;
                let row: Vec<_> = row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                let row = normalize(&row, gains[0], gains[1])?;
                if !row.iter().all(|v| v.is_finite()) {
                    return Err("nonfinite Nano index query".into());
                }
                group.input.write(&row_bytes(&row))?;
                group.submit()?;
            }
            NanoTurn::Block(tokens) => {
                self.failed = true;
                let rows = self.block.scratch.view(ROW_AT, tokens * ROW_BYTES)?;
                let room = tokens * (QUERY_AT - ROW_BYTES);
                let spread = self.block.scratch.view(tokens * ROW_BYTES, room)?;
                self.norms
                    .queue(arena, (layer, IndexSide::Query), &rows, &spread, raised)?;
                self.block
                    .queue_index_queries(arena, &matrices.list, tokens)?;
            }
        }
        self.failed = false;
        Ok(())
    }

    /// The index queries of a pass, `[tokens, 4, 128]`, and their weights, `[tokens, 4]`, unread and unchecked.
    pub(super) fn index_places(&self, pass: NanoTurn) -> Result<[DeviceView<'_>; 2], EngineError> {
        let (scratch, tokens) = (self.scratch(pass), pass.tokens());
        let place = |from: usize, to: usize| scratch.view(tokens * from, tokens * (to - from));
        Ok([place(ROW_BYTES, QUERY_AT)?, place(WEIGHTS_AT, MERGED_AT)?])
    }

    /// The query rows of the last sparse call of a pass, unread and unchecked,
    /// and the place of their merged rows, `[tokens, 4096]` each.
    pub(super) fn sparse_places(&self, pass: NanoTurn) -> Result<[DeviceView<'_>; 2], EngineError> {
        let (scratch, tokens) = (self.scratch(pass), pass.tokens());
        let place = |at: usize| scratch.view(tokens * at, tokens * QUERY_BYTES);
        Ok([place(QUERY_AT)?, place(MERGED_AT)?])
    }

    /// Queue the output projection of the merged sparse row and return the
    /// scratch offset of the update.
    pub(super) fn output(&mut self, layer: usize) -> Result<usize, EngineError> {
        let matrices = self
            .projections
            .get(&(layer, Projection::Output))
            .filter(|m| shaped(m, SPARSE_ROWS[0] as usize, &[WIDTH as u32]))
            .ok_or("missing Nano product group")?;
        if self.failed {
            return Err("invalid Nano product input".into());
        }
        let arena = &self.arenas.buffers[0];
        let group = Group::resolve(matrices, arena, &self.scratch, MERGED_AT, SPARSE_AT)?;
        self.failed = true;
        group.submit()?;
        self.failed = false;
        Ok(SPARSE_AT)
    }

    /// Score the shortcut row and queue the shared branch of the row at the
    /// scratch start behind it. The coordinator computes that branch while the
    /// scores cross and the host picks the experts under `bias`. Return the
    /// route and the latent row. Only expand for the same layer may follow.
    /// Every other product refuses until that call succeeds.
    pub(super) fn route(
        &mut self,
        layer: usize,
        bias: &[f32],
    ) -> Result<(GateRoute, Vec<f32>), EngineError> {
        self.score(layer, |handoff, scores| handoff.send(scores))?;
        let bytes = 4 * (ROUTER_ROWS[0] + ROUTER_ROWS[1]) as usize;
        let words = finite(self.handoff.take(bytes)?);
        let words = words.ok_or("nonfinite Nano projection")?;
        let (scores, latent) = words
            .split_at_checked(ROUTER_ROWS[0] as usize)
            .ok_or("missing Nano scores")?;
        let route = expert_route(scores, bias).ok_or("invalid Nano route")?;
        Ok((route, latent.to_vec()))
    }

    /// `route` where the card chooses: `choose` queues the choice and the experts from the scores and the latent row
    /// behind them. Nothing is read back.
    pub(super) fn route_on_card(
        &mut self,
        layer: usize,
        choose: impl FnOnce(&DeviceView<'_>) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.score(layer, |_, scores| choose(scores))
    }

    /// Queue the router of the shortcut row, what `beside` does with its rows, and the shared branch of the row at the
    /// scratch start.
    fn score(
        &mut self,
        layer: usize,
        beside: impl FnOnce(&mut RouterHandoff, &DeviceView<'_>) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let router = self
            .projections
            .get(&(layer, Projection::Router))
            .filter(|m| shaped(m, WIDTH, &ROUTER_ROWS))
            .ok_or("missing Nano product group")?;
        let [up, down] = self
            .blocks
            .get(&layer)
            .filter(|[up, _]| shaped(up, WIDTH, &[SHARED_ROWS]))
            .ok_or("no Nano projection for layer")?;
        if self.failed {
            return Err("invalid Nano product input".into());
        }
        let arena = &self.arenas.buffers[0];
        let scores = Group::resolve(router, arena, &self.scratch, SHORTCUT_AT, ROUTER_AT)?;
        let up = Group::resolve(up, arena, &self.scratch, ROW_AT, SHARED_MID)?;
        let down = Group::resolve(down, arena, &self.scratch, SHARED_MID, SHARED_OUT)?;
        self.failed = true;
        scores.submit()?;
        beside(&mut self.handoff, &scores.output)?;
        up.submit()?;
        down.submit()?;
        self.staged = Some((layer, Projection::Router));
        Ok(())
    }

    /// Where the reduced latent row goes between route and expand. The shared
    /// branch is queued before it and has read this place by then.
    pub(super) fn latent(&self) -> Result<DeviceView<'_>, EngineError> {
        Ok(self.scratch.view(ROW_AT, 4 * LATENT_ROW as usize)?)
    }

    /// Queue the expansion of the latent row and return the scratch offsets of
    /// the shared and the expanded row. Both are unread and unchecked.
    pub(super) fn expand(&mut self, layer: usize) -> Result<[usize; 2], EngineError> {
        if self.staged.take() != Some((layer, Projection::Router)) {
            return Err("unstaged Nano shared branch".into());
        }
        let matrices = self
            .projections
            .get(&(layer, Projection::Expand))
            .filter(|m| shaped(m, LATENT_ROW as usize, &[WIDTH as u32]))
            .ok_or("missing Nano product group")?;
        let arena = &self.arenas.buffers[0];
        Group::resolve(matrices, arena, &self.scratch, ROW_AT, EXPANDED_AT)?.submit()?;
        self.failed = false;
        Ok([SHARED_OUT, EXPANDED_AT])
    }

    /// Where [`Self::queue_scores`] leaves its row, as a buffer that must not outlive this one.
    pub(super) fn scores(&self) -> Result<DeviceBuffer, EngineError> {
        let bytes = 4 * tenta_core_types::ModelShape::nemochonk_nano().vocabulary;
        Ok(self.scratch.alias(ROW_BYTES, bytes)?)
    }

    /// Project the row at the scratch start to the vocabulary and leave the
    /// scores there. A nonfinite value of the row reaches every score.
    pub(super) fn queue_scores(&mut self) -> Result<(), EngineError> {
        let model = tenta_core_types::ModelShape::nemochonk_nano();
        let matrices = self
            .projections
            .get(&(model.layers, Projection::Logits))
            .filter(|m| shaped(m, WIDTH, &[model.vocabulary as u32]))
            .ok_or("missing Nano product group")?;
        if self.failed {
            return Err("invalid Nano product input".into());
        }
        let arena = &self.arenas.buffers[0];
        let group = Group::resolve(matrices, arena, &self.scratch, ROW_AT, ROW_BYTES)?;
        self.failed = true;
        group.submit()?;
        self.failed = false;
        Ok(())
    }

    /// Queue both products of the row at the scratch start and return the
    /// scratch offset of the result.
    pub(super) fn dense(&mut self, layer: usize) -> Result<usize, EngineError> {
        let [up, down] = self
            .blocks
            .get(&layer)
            .ok_or("no Nano projection for layer")?;
        let arena = &self.arenas.buffers[0];
        if self.failed || !Arc::ptr_eq(arena.card(), self.scratch.card()) {
            return Err("invalid Nano feed-forward input".into());
        }
        let last = WORK_BYTES - ROW_BYTES;
        let up = Group::resolve(up, arena, &self.scratch, ROW_AT, ROW_BYTES)?;
        let down = Group::resolve(down, arena, &self.scratch, ROW_BYTES, last)?;
        self.failed = true;
        up.submit()?;
        down.submit()?;
        self.failed = false;
        Ok(last)
    }

    /// Synchronous row boundary. Both launches share the default stream.
    /// No intermediate values cross the host boundary.
    pub fn run(&mut self, layer: usize, row: &[f32]) -> Result<[f32; WIDTH], EngineError> {
        if !self.blocks.contains_key(&layer) {
            return Err("no Nano projection for layer".into());
        }
        self.load(ROW_AT, row)?;
        let last = self.dense(layer)?;
        self.fetch(last)
    }
}
impl Drop for NanoFeedForward {
    fn drop(&mut self) {
        if self.failed {
            let _ = self.scratch.card().synchronize();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_launch_takes_the_matrices_of_one_encoding() {
        let member = |matrix, first, row| Member { matrix, first, row };
        let gdp =
            |codes: [u32; 6]| alike(&std::array::from_fn::<_, 6, _>(|i| (codes[i], GDP_ROWS[i])));
        let one = [
            member(0, 0, 0),
            member(1, 3072, 3072),
            member(2, 12288, 12288),
            member(3, 16896, 16896),
            member(4, 16968, 16968),
            member(5, 16992, 16992),
        ];
        assert_eq!(gdp([8; 6]), [one.to_vec()]);
        assert_eq!(
            gdp([14, 14, 8, 14, 0, 8]),
            [
                vec![
                    member(0, 0, 0),
                    member(1, 3072, 3072),
                    member(3, 12288, 16896)
                ],
                vec![member(2, 0, 12288), member(5, 4608, 16992)],
                vec![member(4, 0, 16968)],
            ]
        );
        assert_eq!(alike(&[(8, 4); MOST_PARTS + 1]).len(), 2);
    }
}
