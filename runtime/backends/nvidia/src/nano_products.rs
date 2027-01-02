// =============================================================================
// File: nano_products.rs
// Description: Resident dense and shared Nano projections on the coordinating rank.
// Example: let output = products.run(layer, &row)?;
// =============================================================================

use super::NanoArenas;
use super::bf16::{self, RoundedReader};
use super::side::{SideRoad, forks_early};
use super::tables::{LaneTable, LaneTables};
use super::{HEAD_LAYER, branches, turned_down};
use crate::driver::CLASS_GRANULE;
use crate::driver::{Arg, DeviceBuffer, DeviceView, LoadedKernel, ModuleMap, Stream};
use crate::emitter::kernels::nano_product::q8_columns::{
    q8_columns, q8_columns_grid, q8_columns_pay, turn_q8, turn_q8_grid,
};
use crate::emitter::kernels::nano_product::{MOST_PARTS, coordinator_group, coordinator_product};
use crate::emitter::kernels::nemochonk::bf16::{Lift, Stored, nano_bf16_product};
use crate::emitter::kernels::nemochonk::int8::{
    self, Int8Codes, Int8Out, Int8Weights, MOST_WALKED, int8_few_form, int8_lone_form, int8_spans,
    int8_spans_grid,
};
use crate::emitter::kernels::nemochonk::router::nano_router_rows;
use crate::emitter::kernels::nemochonk::small::{SmallRows, nano_small_rows};
use crate::emitter::{EmitError, PtxKernel};
use crate::engine::{EngineError, target_of};
use crate::kernel::{LaunchConfig, Target};
use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::ops::Range;
use std::sync::Arc;
use tenta_execution_artifact::ManifestTensorDescriptor;
use tenta_schedule::nemochonk::expert_route;

const WIDTH: usize = tenta_core_types::ModelShape::nemochonk_nano().hidden;
const WIDEST: usize = tenta_core_types::ModelShape::nemochonk_nano().feed_forward;
const ROW_BYTES: usize = 4 * WIDTH;
const WORK_BYTES: usize = 2 * ROW_BYTES + 4 * WIDEST;

#[path = "nano_block.rs"]
mod block;
pub(crate) use block::NanoHeadPlanes;
pub(super) use block::{
    CodedTurn, MOST_SLICES, PromptShape, ROWS_WORK, RowCoding, codes, work as block_work,
};
#[path = "nano_handoff.rs"]
mod handoff;
use handoff::RouterHandoff;
pub(super) use handoff::handoff_bytes;
#[path = "nano_norms.rs"]
mod norms;
use crate::emitter::kernels::nemochonk::sparse::SPREAD;
use norms::IndexSide;

struct Product {
    function: Arc<LoadedKernel>,
    grid: LaunchConfig,
    rows: u32,
    table: Option<LaneTable>,
    start: usize,
    bytes: usize,
    columns: u32,
    code: u32,
    /// What its programs store. Only a prompt's over rows of codes stores [`Int8Out::Halves`].
    out: Int8Out,
    /// The programs over several rows, for the bits of the one-row program, where any pass has those.
    block: Option<block::Programs>,
    /// The prompt-block programs over rows of codes, where the plan asks for them and the matrix has them.
    coded: Option<block::CodedPrograms>,
    /// The copy of the matrix that those read, where the card holds one.
    spans: Option<CopyRoom>,
    /// The programs of a pass of decode rows, likewise.
    turns: Option<block::CodedPrograms>,
    /// The router's program over rows in FP16, where the plan lets a prompt's products read codes and the file's router is
    /// BF16.
    halves: Option<Arc<LoadedKernel>>,
    /// The prompt-block program over rows rounded to BF16 and what it stores, where the plan rounds them and the matrix is one of
    /// those that [`bf16::reader`] names.
    rounded: Option<(Stored, Arc<LoadedKernel>)>,
    /// The program of a small matrix whose rows a prompt under the coded plan reads in more bits than a code has.
    small: Option<(Target, SmallRows, Arc<LoadedKernel>)>,
}

/// Matrices that read one input and write one behind another.
struct Matrices {
    list: Vec<Product>,
    /// The launches that a decode row takes several of them in. Every other matrix has its own.
    merged: Vec<Merged>,
    /// Those that a pass of two rows and more takes, for each number of rows. Every other matrix has its tiles.
    few: Vec<Vec<Merged>>,
    /// The launches that a pass of a few rows in FP32 takes several matrices in.
    tiled: Vec<block::Tiled>,
    /// The copy of the only matrix that a few decode rows read, where the card holds one.
    turned: Option<Turned>,
}

/// The room of a matrix of `bytes` in the one buffer that holds every [`Turned`] copy of a card.
pub(super) fn turned_room(bytes: usize) -> usize {
    bytes.next_multiple_of(256)
}

/// Where one copy of a matrix lies in the buffer of all copies of its kind.
struct CopyRoom {
    copies: Arc<DeviceBuffer>,
    at: usize,
    bytes: usize,
}

impl CopyRoom {
    fn view(&self) -> Result<DeviceView<'_>, EngineError> {
        Ok(self.copies.view(self.at, self.bytes)?)
    }
}

/// The buffer of the copies with one scale a span, how much of it holds one, and the program that writes them.
struct SpanCopies {
    room: Arc<DeviceBuffer>,
    taken: usize,
    program: Arc<LoadedKernel>,
}

impl SpanCopies {
    /// Room for every matrix of the part that [`super::spanned`] names, where the plan asks for their copies.
    fn open(
        arenas: &NanoArenas,
        tensors: &[ManifestTensorDescriptor],
        modules: &ModuleMap,
    ) -> Result<Option<Self>, EngineError> {
        if !arenas.copies.spans {
            return Ok(None);
        }
        let scope = arenas.scope(tensors);
        let mut bytes = 0;
        for t in tensors.iter().filter(|t| scope.holds(t.span, t.offset)) {
            let shape = t.nano_row_geometry();
            if super::spanned(&t.name, &shape.map_err(|e| EngineError(e.to_string()))?) {
                bytes += turned_room(host_size(t.length)?);
            }
        }
        if bytes == 0 {
            return Ok(None);
        }
        let card = arenas.buffers[0].card();
        let kernel = int8_spans(target_of(card)?).map_err(|e| EngineError(format!("{e:?}")))?;
        let program = modules.load(card, &kernel.descriptor, &kernel.image);
        Ok(Some(Self {
            room: Arc::new(card.alloc(bytes)?),
            taken: 0,
            program: program.map_err(|e| EngineError(e.to_string()))?,
        }))
    }

    /// Copy the matrix of `[columns, rows]` that lies in the arena at `from`, so many bytes of it.
    fn copy(
        &mut self,
        arena: &DeviceBuffer,
        from: (u64, u64),
        shape: [u32; 2],
    ) -> Result<CopyRoom, EngineError> {
        let (start, bytes) = (host_size(from.0)?, host_size(from.1)?);
        let copy = CopyRoom {
            copies: Arc::clone(&self.room),
            at: self.taken,
            bytes,
        };
        self.taken += turned_room(bytes);
        let grid = int8_spans_grid(shape).ok_or("a Nano matrix that is not copied")?;
        let file = arena.view(start, bytes)?;
        let args = [
            Arg::View(&file),
            Arg::View(&copy.view()?),
            Arg::U32(shape[0]),
        ];
        self.program
            .launch(&grid, &args, None)
            .map_err(|e| EngineError(e.to_string()))?;
        Ok(copy)
    }
}

/// A `Q8_0` matrix turned by columns beside the file's rows, and its programs for one token and more.
struct Turned {
    copy: CopyRoom,
    programs: Vec<Arc<LoadedKernel>>,
    grid: LaunchConfig,
    rows: u32,
}

impl Turned {
    /// Copy a matrix of the arena on its card, `at` bytes into the buffer of all copies.
    fn copy(
        arena: &DeviceBuffer,
        (copies, at): (&Arc<DeviceBuffer>, usize),
        modules: &ModuleMap,
        matrix: &Product,
    ) -> Result<Self, EngineError> {
        let card = arena.card();
        let target = target_of(card)?;
        let load = |kernel: Result<PtxKernel, EmitError>| {
            let kernel = kernel.map_err(|e| EngineError(format!("{e:?}")))?;
            modules
                .load(card, &kernel.descriptor, &kernel.image)
                .map_err(|e| EngineError(e.to_string()))
        };
        let Product { columns, rows, .. } = *matrix;
        let shape = "a Nano matrix that is not turned";
        let bytes = matrix.bytes;
        let [from, to] = [arena.view(matrix.start, bytes)?, copies.view(at, bytes)?];
        let args = [Arg::View(&from), Arg::View(&to), Arg::U32(columns)];
        load(turn_q8(target))?
            .launch(&turn_q8_grid(columns, rows).ok_or(shape)?, &args, None)
            .map_err(|e| EngineError(e.to_string()))?;
        let programs = (1..=q8_columns_pay(columns)).map(|n| load(q8_columns(target, columns, n)));
        Ok(Self {
            copy: CopyRoom {
                copies: Arc::clone(copies),
                at,
                bytes,
            },
            programs: programs.collect::<Result<_, _>>()?,
            grid: q8_columns_grid(columns, rows).ok_or(shape)?,
            rows,
        })
    }

    /// The copy.
    fn weights(&self) -> Result<DeviceView<'_>, EngineError> {
        self.copy.view()
    }

    /// The program of so many tokens, where reading by columns pays for them.
    fn program(&self, tokens: usize) -> Option<&LoadedKernel> {
        let program = self.programs.get(tokens.checked_sub(1)?)?;
        Some(program.as_ref())
    }
}

impl Matrices {
    /// The launches that a pass of so many rows takes several matrices in.
    fn few(&self, tokens: usize) -> &[Merged] {
        let several = tokens.checked_sub(2).and_then(|i| self.few.get(i));
        several.map_or(&[], Vec::as_slice)
    }
}

/// The rows of several matrices of one encoding in one launch, or those of any that codes the row itself.
struct Merged {
    function: Arc<LoadedKernel>,
    grid: LaunchConfig,
    members: Vec<Member>,
    /// The block of a launch in codes that each member starts at.
    starts: Option<Vec<u32>>,
    /// The turns of its blocks, where its program goes down the rows.
    turns: Option<u32>,
}

/// A matrix of the list, the launch row that it starts at and the output row that it writes first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Member {
    matrix: usize,
    first: u32,
    row: u32,
}
const _: () = assert!(MOST_PARTS == int8::MOST_PARTS);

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

/// A decode row, the decode rows of one pass or a prompt block. Each has scratch of its own. The rows of a pass have the
/// bits of a decode row whatever their number, and a block has the prompt's arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NanoTurn {
    Row,
    Rows(usize),
    Block(usize),
}

/// The scratch of the prompt's blocks.
const BLOCK: usize = 0;

impl NanoTurn {
    pub(super) const fn tokens(self) -> usize {
        match self {
            Self::Row => 1,
            Self::Rows(tokens) | Self::Block(tokens) => tokens,
        }
    }

    /// Whose scratch a pass of several rows has.
    const fn place(self) -> usize {
        match self {
            Self::Rows(_) => 1,
            Self::Row | Self::Block(_) => BLOCK,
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
        NanoTurn::Rows(tokens) | NanoTurn::Block(tokens) => block::kept_at(tokens),
    }
}

const LATENT_ROW: u32 = 768;
const ROUTER_ROWS: [u32; 2] = [512, 768];
const SHARED_ROWS: u32 = 4096;
/// Scratch bytes of the shared branch of a routed row: the activation and the output.
const SHARED_MID: usize = ROW_BYTES;
const SHARED_OUT: usize = SHARED_MID + 4 * SHARED_ROWS as usize;
/// Those of the experts' branch, behind its input: the scores and the latent row, the reduced latent row and its
/// expansion. No other operator of a row uses them, so the branch runs beside the layer's attention.
const ROUTER_AT: usize = SHORTCUT_AT + ROW_BYTES;
const REDUCED_AT: usize = ROUTER_AT + 4 * (ROUTER_ROWS[0] + ROUTER_ROWS[1]) as usize;
pub(super) const EXPANDED_AT: usize = REDUCED_AT + 4 * LATENT_ROW as usize;
/// The openings of a GDP layer's gate, in binary64.
const OPENING_AT: usize = EXPANDED_AT + ROW_BYTES;
const BRANCH_END: usize = OPENING_AT + 8 * GDP_ROWS[GATE] as usize;
const _: () = assert!(SHARED_OUT + ROW_BYTES <= WORK_BYTES);

/// Output rows of one GDP input group in manifest projection order: Q, the
/// key and value planes, three betas and one alpha per head, and the gate.
const GDP_ROWS: [u32; 6] = [3072, 9216, 4608, 72, 24, 1536];
/// The matrices of the betas and the alphas among them, and that of the gate.
const RATED: Range<usize> = 3..5;
const GATE: usize = 5;
/// Scratch offsets of a GDP row behind its input: the planes of the queries, keys and values, the rates, and the gate.
const PLANES_AT: usize = ROW_BYTES;
const RATED_AT: usize = PLANES_AT + 4 * (GDP_ROWS[0] + GDP_ROWS[1] + GDP_ROWS[2]) as usize;
const GATE_AT: usize = RATED_AT + 4 * (GDP_ROWS[3] + GDP_ROWS[4]) as usize;
const GDP_END: usize = GATE_AT + 4 * GDP_ROWS[GATE] as usize;
/// The update of a GDP row, behind the planes: the history reads them on the side road until the layer ends. The rates and
/// the gate, whose place it takes, have been read by then.
const UPDATE_AT: usize = RATED_AT;

/// Where a launch of a GDP row's products stands around the fork of its side road.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GdpTurn {
    Front,
    Side,
    Behind,
}

/// The program of the rates runs on the side and reads the gate too. So a launch that computes the gate, or a rate beside
/// anything else, comes in front of the fork. The rates alone run on the side, and the rest behind the fork.
fn gdp_turn(members: &[usize]) -> GdpTurn {
    let rates = members.iter().filter(|m| RATED.contains(m)).count();
    if !members.contains(&GATE) && rates == 0 {
        GdpTurn::Behind
    } else if rates == members.len() {
        GdpTurn::Side
    } else {
        GdpTurn::Front
    }
}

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
/// The means of the index queries' norm, which run beside the layer's products.
const MEANS_AT: usize = SPARSE_AT + ROW_BYTES;
const _: () = assert!(
    SHORTCUT_AT >= WORK_BYTES
        && SHORTCUT_AT >= GDP_END
        && SHORTCUT_AT >= UPDATE_AT + ROW_BYTES
        && SHORTCUT_AT >= MEANS_AT + SPREAD
);

/// Device views of one staged GDP row. The gated row takes the place of the
/// consumed input, where the output projection reads it. The openings of the gate wait for their program.
pub(super) struct GdpRow<'a> {
    pub(super) qkv: DeviceView<'a>,
    pub(super) rates: DeviceView<'a>,
    pub(super) gate: DeviceView<'a>,
    pub(super) opening: DeviceView<'a>,
    pub(super) gated: DeviceView<'a>,
}

/// One launch of a [`Group`].
struct Job<'a> {
    /// Which matrices of the group it multiplies, in ascending order.
    members: Vec<usize>,
    function: &'a LoadedKernel,
    grid: &'a LaunchConfig,
    weights: DeviceView<'a>,
    output: DeviceView<'a>,
    table: Option<DeviceView<'a>>,
    /// The word behind the views.
    word: u32,
    further: Vec<Further<'a>>,
    /// The word behind the further matrices.
    turns: Option<u32>,
}

/// A further matrix of a launch: its weights, and where a launch in codes writes it.
struct Further<'a> {
    weights: DeviceView<'a>,
    output: Option<DeviceView<'a>>,
    /// The launch row that it starts at and the output rows between the launch's rows and its own, or its rows and the
    /// block that it starts at.
    words: [u32; 2],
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
        let turned = matrices.turned.as_ref();
        if let Some((turned, function)) = turned.and_then(|t| Some((t, t.program(1)?))) {
            row = turned.rows;
            jobs.push(Job {
                members: vec![0],
                function,
                grid: &turned.grid,
                weights: turned.weights()?,
                output: scratch.view(start, place(row) - start)?,
                table: None,
                word: row,
                further: Vec::new(),
                turns: None,
            });
        }
        for (i, matrix) in list.iter().enumerate().skip(jobs.len()) {
            let end = row + matrix.rows;
            let merged = matrices.merged.iter().find_map(|launch| {
                let at = launch.members.iter().position(|m| m.matrix == i)?;
                Some((launch, at))
            });
            let weights = |m: &Product| arena.view(m.start, m.bytes);
            let lines = |row: u32, end: u32| scratch.view(place(row), place(end) - place(row));
            match merged {
                Some((launch, 0)) => {
                    // A launch in codes reads a table for fewer encodings than an exact one.
                    let codes = launch.starts.as_ref().and(Int8Weights::of(matrix.code));
                    let table = matrix.table.as_ref();
                    let table = table.filter(|_| codes.is_none_or(Int8Weights::tabled));
                    let mut last = end;
                    let mut further = Vec::with_capacity(launch.members.len() - 1);
                    for (at, member) in launch.members.iter().enumerate().skip(1) {
                        let matrix = &list[member.matrix];
                        let end = member.row + matrix.rows;
                        let (output, words) = match &launch.starts {
                            Some(starts) => {
                                (Some(lines(member.row, end)?), [matrix.rows, starts[at]])
                            }
                            None => {
                                last = end;
                                (None, [member.first, member.row - row - member.first])
                            }
                        };
                        further.push(Further {
                            weights: weights(matrix)?,
                            output,
                            words,
                        });
                    }
                    jobs.push(Job {
                        members: launch.members.iter().map(|m| m.matrix).collect(),
                        function: &launch.function,
                        grid: &launch.grid,
                        weights: weights(matrix)?,
                        output: lines(row, last)?,
                        table: table.map(LaneTable::view).transpose()?,
                        word: launch.starts.as_ref().map_or(columns, |_| matrix.rows),
                        further,
                        turns: launch.turns,
                    });
                }
                Some(_) => {}
                None => jobs.push(Job {
                    members: vec![i],
                    function: &matrix.function,
                    grid: &matrix.grid,
                    weights: weights(matrix)?,
                    output: lines(row, end)?,
                    table: matrix.table.as_ref().map(LaneTable::view).transpose()?,
                    word: columns,
                    further: Vec::new(),
                    turns: None,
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

    /// Queue every matrix on the default stream.
    fn submit(&self) -> Result<(), EngineError> {
        self.submit_on(None)
    }

    /// Queue every matrix on a stream. A refused launch waits for the work
    /// already queued.
    fn submit_on(&self, stream: Option<&Stream>) -> Result<(), EngineError> {
        self.submit_where(stream, |_| true)
    }

    /// Queue the launches whose matrices `wanted` takes on a stream.
    fn submit_where(
        &self,
        stream: Option<&Stream>,
        wanted: impl Fn(&[usize]) -> bool,
    ) -> Result<(), EngineError> {
        for job in self.jobs.iter().filter(|job| wanted(&job.members)) {
            let mut args = vec![
                Arg::View(&job.weights),
                Arg::View(&self.input),
                Arg::View(&job.output),
                Arg::U32(job.word),
            ];
            args.extend(job.table.as_ref().map(Arg::View));
            for further in &job.further {
                args.push(Arg::View(&further.weights));
                args.extend(further.output.as_ref().map(Arg::View));
                args.extend(further.words.map(Arg::U32));
            }
            args.extend(job.turns.map(Arg::U32));
            if let Err(e) = job.function.launch(job.grid, &args, stream) {
                // A thread that records has nothing to wait for, and its wait is refused.
                let _ = self.scratch.card().synchronize();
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

/// The values of host bytes.
fn values_of(bytes: &[u8]) -> Vec<f32> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|b| f32::from_le_bytes(*b)).collect()
}

fn is_finite(values: &[f32]) -> bool {
    values.iter().all(|v| v.is_finite())
}

fn row_bytes(row: &[f32]) -> Vec<u8> {
    row.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Coordinator products grouped by shared activation. Logits use the index behind the final block, which is that of the
/// prediction head's own groups too. No arena has both.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Projection {
    Attention,
    Output,
    IndexQuery,
    IndexWeights,
    Router,
    Expand,
    Logits,
    /// The prediction head's rows of twice the width.
    Join,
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
    /// The scratch of a prompt block, then that of a pass of several decode rows with the scores of each behind it.
    several: [block::Block; 2],
    norms: norms::Norms,
    /// Where the means of the index queries' norm run.
    means: SideRoad,
    arenas: Arc<NanoArenas>,
    staged: Option<(usize, Projection)>,
    /// The layer whose router is queued and whose latent row is not expanded.
    routed: Option<usize>,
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
    pub(super) fn bind(
        arenas: Arc<NanoArenas>,
        tensors: &[ManifestTensorDescriptor],
        allowance: u64,
        tables: &LaneTables,
    ) -> Result<(Self, u64), EngineError> {
        let card = arenas
            .buffers
            .first()
            .ok_or("missing Nano coordinator")?
            .card();
        let layout = &arenas.layout;
        let prompt = arenas.prompt();
        let turns = arenas.turns();
        let mut left = allowance
            .checked_sub((WORK_BYTES as u64).next_multiple_of(CLASS_GRANULE))
            .and_then(|left| {
                left.checked_sub((block_work(prompt) as u64).next_multiple_of(CLASS_GRANULE))
            })
            .and_then(|left| left.checked_sub((ROWS_WORK as u64).next_multiple_of(CLASS_GRANULE)))
            .ok_or("insufficient Nano scratch room")?;
        let modules = ModuleMap::new();

        let target = target_of(card)?;
        let arena_bytes = arenas.buffers[0].len();
        let mut programs: BTreeMap<_, block::Programs> = BTreeMap::new();
        let mut coded = BTreeMap::new();
        let mut blocks = BTreeMap::new();
        // The layers whose down matrix is copied, each with its place in the one buffer of the copies, and that buffer's length.
        let (mut copied, mut copies) = (Vec::new(), 0);
        let mut spans = SpanCopies::open(&arenas, tensors, &modules)?;
        if let Some(spans) = &spans {
            left = (spans.room.len() as u64)
                .checked_next_multiple_of(CLASS_GRANULE)
                .and_then(|bytes| left.checked_sub(bytes))
                .ok_or("insufficient Nano projection room")?;
        }
        let mut projections = BTreeMap::new();
        let mut largest = BRANCH_END;
        let router = nano_router_rows(target).map_err(|e| EngineError(format!("{e:?}")))?;
        let round = |stored: Stored| -> Result<_, EngineError> {
            let kernel = nano_bf16_product(target, stored, Lift::Exponents)
                .map_err(|e| EngineError(format!("{e:?}")))?;
            let program = modules.load(card, &kernel.descriptor, &kernel.image);
            Ok((stored, program.map_err(|e| EngineError(e.to_string()))?))
        };
        let rounding = (prompt.rounds)
            .then(|| Ok::<_, EngineError>([round(Stored::Sums)?, round(Stored::Activated)?]))
            .transpose()?;
        let mut smalls = BTreeMap::new();
        let small_program = |of: SmallRows, known: &mut BTreeMap<_, Arc<LoadedKernel>>| {
            if let Some(program) = known.get(&of) {
                return Ok(Arc::clone(program));
            }
            let kernel = nano_small_rows(target, of).map_err(|e| EngineError(format!("{e:?}")))?;
            let program = modules
                .load(card, &kernel.descriptor, &kernel.image)
                .map_err(|e| EngineError(format!("Nano small rows {of:?}: {e}")))?;
            known.insert(of, Arc::clone(&program));
            Ok::<_, EngineError>(program)
        };
        // `codes` is whether the plan lets the matrix read rows of codes in a prompt block, and in a decode row.
        let mut product = |name: String,
                           out: Int8Out,
                           codes: [bool; 2]|
         -> Result<Product, EngineError> {
            let up = out == Int8Out::Activated;
            let t = tensors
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
            let shape = [code, cols as u32, rows as u32];
            let copied = spans.as_mut().filter(|_| super::spanned(&name, &g));
            let copied = copied
                .map(|spans| spans.copy(&arenas.buffers[0], (start, bytes), [shape[1], shape[2]]))
                .transpose()?;
            let threaded = arenas.owned && codes[0] && super::threaded(&name, &g);
            let mut of = |codes: Int8Codes| -> Result<_, EngineError> {
                let Some(weights) = Int8Weights::of(code) else {
                    return Ok(None);
                };
                let weights = match (codes, &copied) {
                    (Int8Codes::Eight, Some(_)) => Int8Weights::Spans,
                    (Int8Codes::Eight, None) if threaded => Int8Weights::Threads,
                    _ => weights,
                };
                let out = block::coded_out(out, codes);
                let class = (weights, cols, out, codes == Int8Codes::Eight);
                if let Entry::Vacant(slot) = coded.entry(class) {
                    let shape = (weights, cols as u32);
                    slot.insert(block::coded_programs(
                        card, target, &modules, shape, codes, out,
                    )?);
                }
                Ok(coded.get(&class).cloned())
            };
            let [prompt, turns] = codes;
            let coded = { prompt.then(|| of(Int8Codes::Eight)).transpose()? }.flatten();
            let turns = { turns.then(|| of(Int8Codes::Sixteen)).transpose()? }.flatten();
            // A program's text depends on the row count only below eight rows.
            let class = (code, cols, rows.min(8), up);
            let block = match programs.entry(class) {
                _ if coded.is_some() && turns.is_some() => None,
                Entry::Occupied(known) => Some(known.get().clone()),
                Entry::Vacant(slot) => {
                    let loaded = block::programs(card, target, &modules, shape, bytes, up)?;
                    Some(slot.insert(loaded).clone())
                }
            };
            let scores = name.ends_with("ffn_gate_inp.weight") && arenas.prompt().codes.is_some();
            let halves = [code, cols as u32, rows as u32] == [BF16, WIDTH as u32, ROUTER_ROWS[0]];
            let halves = (scores && halves)
                .then(|| modules.load(card, &router.descriptor, &router.image))
                .transpose()
                .map_err(|e| EngineError(e.to_string()))?;
            let rounded = match (&rounding, bf16::reader(&name)) {
                (Some(programs), Some(RoundedReader::Matrix(stored))) => {
                    if code != BF16 || up != (stored == Stored::Activated) {
                        return Err("a Nano matrix that no rounded product reads".into());
                    }
                    let mut programs = programs.iter();
                    programs.find(|(own, _)| *own == stored).cloned()
                }
                _ => None,
            };
            // A small matrix that a prompt never reads in codes: the rates of a GDP layer, and the index of a sparse one.
            let small = (arenas.prompt().codes.is_some() && !codes[0] && !up)
                .then(|| SmallRows::of([code, cols as u32, rows as u32]))
                .flatten();
            let small = match small {
                Some(of) => Some((target, of, small_program(of, &mut smalls)?)),
                None => None,
            };
            Ok(Product {
                halves,
                rounded,
                small,
                function,
                grid,
                rows: rows as u32,
                table: tables.of(code)?,
                start: host_size(start)?,
                bytes: host_size(bytes)?,
                columns: cols as u32,
                code,
                out,
                block,
                coded,
                spans: copied,
                turns,
            })
        };

        let merge = |list: Vec<Product>| -> Result<Matrices, EngineError> {
            let kinds: Vec<_> = list.iter().map(|m| (m.code, m.rows)).collect();
            let mut merged = Vec::new();
            let mut few: Vec<_> = (2..=MOST_WALKED).map(|_| Vec::new()).collect();
            let mut tiled = Vec::new();
            for members in alike(&kinds) {
                let of = &list[members[0].matrix];
                let weights = Int8Weights::of(of.code).filter(|_| of.turns.is_some());
                if let Some(weights) = weights {
                    let rows: Vec<_> = members.iter().map(|m| list[m.matrix].rows).collect();
                    let shape = (weights, of.columns);
                    for (i, own) in (2..).zip(&mut few) {
                        let own_form = int8_few_form(target, weights, of.columns, &rows, i);
                        if let Some(form) = own_form {
                            let launch = block::lone_program(
                                card,
                                target,
                                &modules,
                                (shape, form),
                                &rows,
                                of.out,
                            )?;
                            own.push(launch.over(members.clone()));
                        }
                    }
                    let form = int8_lone_form(target, weights, of.columns, &rows);
                    let shape = (shape, form);
                    let launch = block::lone_program(card, target, &modules, shape, &rows, of.out)?;
                    merged.push(launch.over(members));
                    continue;
                }
                if members.len() == 1 {
                    continue;
                }
                // Where the rates have a road of their own, no launch may hold them with the planes.
                let blocks = members.iter().all(|m| list[m.matrix].block.is_some());
                if blocks && !forks_early(target) {
                    let rows = members.iter().map(|m| list[m.matrix].rows).collect();
                    let places = members.iter().map(|m| m.matrix).collect();
                    let of = (of.code, of.columns);
                    tiled.extend(block::Tiled::load(
                        card, target, &modules, of, places, rows,
                    )?);
                }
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
                    starts: None,
                    turns: None,
                });
            }
            Ok(Matrices {
                list,
                merged,
                few,
                tiled,
                turned: None,
            })
        };
        let layers = super::every_layer().end;
        let scores = arenas.scores().then_some(None);
        // whether a prompt block may multiply a matrix by rows of codes
        let integer = |name: &str| {
            let tensor = tensors.iter().find(|t| t.name == name);
            let shape = tensor.and_then(|t| t.nano_row_geometry().ok());
            prompt.codes.is_some() && shape.is_some_and(|g| Int8Weights::of(g.ggml_type).is_some())
        };
        for layer in arenas.layers().map(Some).chain(scores) {
            let id = layer.unwrap_or(layers);
            let mut add = |role: Projection, names: &[&str]| -> Result<(), EngineError> {
                let mut matrices = Vec::new();
                let mut count = 0usize;
                // The recurrence reads its three planes in one format.
                let planes = ["attn_q", "attn_k", "attn_v"];
                let halved = names.contains(&"ssm_beta")
                    && planes
                        .iter()
                        .all(|name| integer(&format!("blk.{id}.{name}.weight")));
                for name in names {
                    let key = match layer {
                        None => format!("{name}.weight"),
                        Some(id) => format!("blk.{id}.{name}.weight"),
                    };
                    // The join reads codes in a prompt's blocks alone: a draft goes on from every row of its other passes.
                    let join = role == Projection::Join;
                    let codes = [
                        prompt.codes.is_some() && (block::codes(name) || join),
                        turns.is_some() && !join,
                    ];
                    let out = if halved && planes.contains(name) {
                        Int8Out::Halves
                    } else {
                        Int8Out::Plain
                    };
                    let m = product(key, out, codes)?;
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
            if layer.is_none() {
                add(Projection::Logits, &["output"])?;
                break;
            }
            if id == HEAD_LAYER {
                add(Projection::Join, &["nextn.eh_proj"])?;
            }
            let (attention, branch) = branches(id).ok_or("unknown Nano layer")?;
            if attention {
                add(
                    Projection::Attention,
                    &["attn_q", "attn_k", "attn_v", "indexer.attn_k"],
                )?;
                add(Projection::IndexQuery, &["indexer.attn_q_b"])?;
                add(Projection::IndexWeights, &["indexer.proj"])?;
            } else {
                let all = [
                    "attn_q",
                    "attn_k",
                    "attn_v",
                    "ssm_beta",
                    "ssm_alpha",
                    "attn_gate",
                ];
                // The heads of a tensor group have their planes from the cards that hold them ([`NanoHeadPlanes`]).
                let own = if arenas.owned { &all[3..] } else { &all[..] };
                add(Projection::Attention, own)?;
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
            let coded = names.iter().all(|name| integer(name));
            let codes = [prompt.codes.is_some() && coded, turns.is_some() && coded];
            let [up, down] = names;
            let shape = tensors.iter().find(|t| t.name == down);
            let shape = shape.and_then(|t| t.nano_row_geometry().ok());
            let turned = arenas.copies.turned && shape.is_some_and(|g| turned_down(&down, &g));
            let up = product(up, Int8Out::Activated, codes)?;
            let down = product(down, Int8Out::Plain, codes)?;
            if [up.columns, up.rows, down.columns, down.rows]
                != [WIDTH as u32, mid, mid, WIDTH as u32]
            {
                return Err("invalid Nano product shapes".into());
            }
            let mut pair = [merge(vec![up])?, merge(vec![down])?];
            if turned {
                copied.push((id, copies));
                copies += turned_room(pair[1].list[0].bytes);
            }
            // The activation between them lies in FP32 where such a launch stores or reads it.
            for i in 0..pair[0].few.len() {
                if pair.iter().any(|m| m.few[i].is_empty()) {
                    pair.iter_mut().for_each(|m| m.few[i].clear());
                }
            }
            blocks.insert(id, pair);
        }
        if copies != 0 {
            left = (copies as u64)
                .checked_next_multiple_of(CLASS_GRANULE)
                .and_then(|bytes| left.checked_sub(bytes))
                .ok_or("insufficient Nano projection room")?;
            let room = Arc::new(card.alloc(copies)?);
            for (id, at) in copied {
                let [_, down] = blocks.get_mut(&id).ok_or("missing Nano block")?;
                let copy = Turned::copy(&arenas.buffers[0], (&room, at), &modules, &down.list[0])?;
                down.turned = Some(copy);
            }
        }
        let extra = (largest as u64).next_multiple_of(CLASS_GRANULE)
            - (WORK_BYTES as u64).next_multiple_of(CLASS_GRANULE);
        left = left
            .checked_sub(extra)
            .ok_or("insufficient Nano projection room")?;
        let scratch = card.alloc(largest)?;
        let several = [
            block::Block::prompt(card, prompt)?,
            block::Block::rows(card, turns)?,
        ];
        let norms = norms::Norms::bind(&arenas, tensors, card, &modules)?;
        let handoff = RouterHandoff::bind(card, prompt.rows)?;
        let means = SideRoad::new(card)?;
        Ok((
            Self {
                projections,
                blocks,
                scratch,
                several,
                norms,
                means,
                handoff,
                arenas,
                staged: None,
                routed: None,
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
            NanoTurn::Rows(_) | NanoTurn::Block(_) => &self.several[pass.place()].scratch,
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
    pub(super) fn stage_gdp(
        &mut self,
        layer: usize,
        side: &SideRoad,
    ) -> Result<GdpRow<'_>, EngineError> {
        let matrices = self
            .projections
            .get(&(layer, Projection::Attention))
            .filter(|m| shaped(m, WIDTH, &GDP_ROWS))
            .ok_or("missing Nano product group")?;
        if self.failed {
            return Err("invalid Nano product input".into());
        }
        let arena = &self.arenas.buffers[0];
        let group = Group::resolve(matrices, arena, &self.scratch, ROW_AT, PLANES_AT)?;
        let gate = GDP_END - GATE_AT;
        let views = GdpRow {
            qkv: self.scratch.view(PLANES_AT, RATED_AT - PLANES_AT)?,
            rates: self.scratch.view(RATED_AT, GATE_AT - RATED_AT)?,
            gate: self.scratch.view(GATE_AT, gate)?,
            opening: self.scratch.view(OPENING_AT, 2 * gate)?,
            gated: self.scratch.view(0, gate)?,
        };
        self.failed = true;
        let turn = |of: GdpTurn| move |members: &[usize]| gdp_turn(members) == of;
        group.submit_where(None, turn(GdpTurn::Front))?;
        side.fork()?;
        group.submit_where(side.stream()?.as_deref(), turn(GdpTurn::Side))?;
        group.submit_where(None, turn(GdpTurn::Behind))?;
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
        Group::resolve(matrices, arena, &self.scratch, ROW_AT, UPDATE_AT)?.submit()?;
        self.failed = false;
        Ok(UPDATE_AT)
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
        let left = self.coded_rows((layer, false), pass)?.is_some();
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
            NanoTurn::Rows(tokens) | NanoTurn::Block(tokens) => {
                self.several[pass.place()].queue_sparse(arena, sparse, weights, left, tokens)?;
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
    pub(super) fn queue_index_weights(
        &mut self,
        layer: usize,
        pass: NanoTurn,
    ) -> Result<(), EngineError> {
        let weights = self
            .projections
            .get(&(layer, Projection::IndexWeights))
            .filter(|m| shaped(m, WIDTH, &[INDEX_WEIGHTS]))
            .ok_or("missing Nano product group")?;
        if self.failed {
            return Err("invalid Nano product input".into());
        }
        let arena = &self.arenas.buffers[0];
        self.failed = true;
        match pass {
            NanoTurn::Row => {
                Group::resolve(weights, arena, &self.scratch, ROW_AT, WEIGHTS_AT)?.submit()?;
            }
            NanoTurn::Rows(tokens) | NanoTurn::Block(tokens) => {
                self.several[pass.place()].queue_index_weights(arena, weights, tokens)?
            }
        }
        self.failed = false;
        Ok(())
    }

    /// The planes of the last queued sparse call, `[tokens, 256]`, `[tokens, 256]` and `[tokens, 128]`.
    pub(super) fn cache_planes(&self, pass: NanoTurn) -> Result<DeviceView<'_>, EngineError> {
        let (scratch, tokens) = (self.scratch(pass), pass.tokens());
        Ok(scratch.view(tokens * KEY_AT, tokens * (WEIGHTS_AT - KEY_AT))?)
    }

    /// Queue the means that the index queries' norm reads of every row of a decode pass, beside what the default stream runs
    /// up to [`Self::join_index_means`]. A mean is one long sum, which no card does faster for one row than for many, and
    /// the products of the layer read the same rows. No position moves it, so it is part of a recorded pass.
    pub(super) fn fork_index_means(
        &mut self,
        layer: usize,
        pass: NanoTurn,
    ) -> Result<(), EngineError> {
        if self.failed {
            return Err("invalid Nano product input".into());
        }
        self.failed = true;
        let (scratch, tokens) = (self.scratch(pass), pass.tokens());
        let rows = scratch.view(ROW_AT, tokens * ROW_BYTES)?;
        let spread = scratch.view(tokens * MEANS_AT, tokens * SPREAD)?;
        self.means.fork()?;
        let on = self.means.stream()?;
        let norm = (layer, IndexSide::Query);
        self.norms
            .queue_means(norm, &rows, &spread, on.as_deref())?;
        drop(on);
        self.means.end()?;
        self.failed = false;
        Ok(())
    }

    pub(super) fn join_index_means(&self) -> Result<(), EngineError> {
        self.means.join()
    }

    /// Queue the index queries of those rows of the pass that [`Self::queue_sparse`] left which `own` names, from the rows
    /// at its scratch start, which they consume. The means of a decode pass are [`Self::fork_index_means`]'s.
    pub(super) fn queue_index_queries(
        &mut self,
        layer: usize,
        (pass, own): (NanoTurn, Range<usize>),
        raised: &DeviceView<'_>,
    ) -> Result<(), EngineError> {
        let matrices = self
            .projections
            .get(&(layer, Projection::IndexQuery))
            .filter(|m| shaped(m, WIDTH, &[INDEX_QUERIES]))
            .ok_or("missing Nano product group")?;
        let arena = &self.arenas.buffers[0];
        let norm = (layer, IndexSide::Query);
        self.failed = true;
        let (scratch, tokens) = (self.scratch(pass), pass.tokens());
        let rows = scratch.view(ROW_AT + own.start * ROW_BYTES, own.len() * ROW_BYTES)?;
        if let NanoTurn::Block(_) = pass {
            let room = QUERY_AT - ROW_BYTES;
            let spread = tokens * ROW_BYTES + own.start * room;
            let spread = scratch.view(spread, own.len() * room)?;
            self.norms.queue(arena, norm, &rows, &spread, raised)?;
        } else {
            let spread = tokens * MEANS_AT + own.start * SPREAD;
            let spread = scratch.view(spread, own.len() * SPREAD)?;
            self.norms
                .queue_scales(arena, norm, &rows, &spread, raised)?;
        }
        if pass == NanoTurn::Row {
            Group::resolve(matrices, arena, scratch, ROW_AT, ROW_BYTES)?.submit()?;
        } else {
            self.several[pass.place()].queue_index_queries(arena, matrices, (tokens, own))?;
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

    /// Score the shortcut row for the host, which picks the experts under
    /// `bias`, and queue the shared branch of the row at the scratch start
    /// meanwhile. Return the route, the latent row, which may hold no numbers, and
    /// the scratch offset of the shared row, unread and unchecked.
    pub(super) fn route(
        &mut self,
        layer: usize,
        bias: &[f32],
    ) -> Result<(GateRoute, Vec<f32>, usize), EngineError> {
        self.queue_router(layer, None)?;
        let bytes = 4 * (ROUTER_ROWS[0] + ROUTER_ROWS[1]) as usize;
        self.failed = true;
        self.handoff.send(&self.scratch.view(ROUTER_AT, bytes)?)?;
        self.failed = false;
        let shared = self.queue_shared(layer)?;
        self.failed = true;
        let mut words = values_of(self.handoff.take(bytes)?);
        let (scores, latent) = words
            .split_at_mut_checked(ROUTER_ROWS[0] as usize)
            .ok_or("missing Nano scores")?;
        // A row that met no number takes the route of zeros, as in a block. Its streams carry it to its own scores.
        if !is_finite(scores) {
            scores.fill(0.);
        }
        let route = expert_route(scores, bias).ok_or("invalid Nano route")?;
        self.failed = false;
        Ok((route, latent.to_vec(), shared))
    }

    /// Queue the router of the shortcut row and return where its scores and
    /// the latent row behind them lie. Only [`Self::expand`] uses their place
    /// again, so any other operator may run meanwhile.
    pub(super) fn queue_router(
        &mut self,
        layer: usize,
        stream: Option<&Stream>,
    ) -> Result<DeviceView<'_>, EngineError> {
        let router = self
            .projections
            .get(&(layer, Projection::Router))
            .filter(|m| shaped(m, WIDTH, &ROUTER_ROWS))
            .ok_or("missing Nano product group")?;
        if self.failed {
            return Err("invalid Nano product input".into());
        }
        let arena = &self.arenas.buffers[0];
        let router = Group::resolve(router, arena, &self.scratch, SHORTCUT_AT, ROUTER_AT)?;
        self.failed = true;
        router.submit_on(stream)?;
        self.failed = false;
        self.routed = Some(layer);
        Ok(router.output)
    }

    /// Queue the shared branch of the row at the scratch start and return the
    /// scratch offset of its output, unread and unchecked.
    pub(super) fn queue_shared(&mut self, layer: usize) -> Result<usize, EngineError> {
        let [up, down] = self
            .blocks
            .get(&layer)
            .filter(|[up, _]| shaped(up, WIDTH, &[SHARED_ROWS]))
            .ok_or("no Nano projection for layer")?;
        if self.failed {
            return Err("invalid Nano product input".into());
        }
        let arena = &self.arenas.buffers[0];
        let up = Group::resolve(up, arena, &self.scratch, ROW_AT, SHARED_MID)?;
        let down = Group::resolve(down, arena, &self.scratch, SHARED_MID, SHARED_OUT)?;
        self.failed = true;
        up.submit()?;
        down.submit()?;
        self.failed = false;
        Ok(SHARED_OUT)
    }

    /// Where the reduced latent row goes between the router and its expansion.
    pub(super) fn latent(&self) -> Result<DeviceView<'_>, EngineError> {
        Ok(self.scratch.view(REDUCED_AT, 4 * LATENT_ROW as usize)?)
    }

    /// Queue the expansion of the latent row and return the scratch offset of
    /// the expanded row, unread and unchecked.
    pub(super) fn expand(
        &mut self,
        layer: usize,
        stream: Option<&Stream>,
    ) -> Result<usize, EngineError> {
        if self.failed || self.routed.take() != Some(layer) {
            return Err("unrouted Nano latent row".into());
        }
        let matrices = self
            .projections
            .get(&(layer, Projection::Expand))
            .filter(|m| shaped(m, LATENT_ROW as usize, &[WIDTH as u32]))
            .ok_or("missing Nano product group")?;
        let arena = &self.arenas.buffers[0];
        let group = Group::resolve(matrices, arena, &self.scratch, REDUCED_AT, EXPANDED_AT)?;
        self.failed = true;
        group.submit_on(stream)?;
        self.failed = false;
        Ok(EXPANDED_AT)
    }

    /// Name the words of a pass's rows, each raised by an activation of its row with no finite magnitude, where a prompt
    /// reads its rows in codes, or by a value that is not rounded, where it rounds them.
    pub(super) fn raise_into(&mut self, words: DeviceBuffer) {
        if let Some(coding) = &mut self.several[BLOCK].coding {
            coding.raised = Some(words);
        }
    }

    /// Where [`Self::queue_scores`] leaves its row, as a buffer that must not outlive this one.
    pub(super) fn scores(&self) -> Result<DeviceBuffer, EngineError> {
        let bytes = 4 * tenta_core_types::ModelShape::nemochonk_nano().vocabulary;
        Ok(self.scratch.alias(ROW_BYTES, bytes)?)
    }

    /// The output matrix and its encoding, as a buffer that must not outlive this one.
    pub(super) fn vocabulary(&self) -> Result<(DeviceBuffer, u32), EngineError> {
        let model = tenta_core_types::ModelShape::nemochonk_nano();
        let matrices = self
            .projections
            .get(&(model.layers, Projection::Logits))
            .filter(|m| shaped(m, WIDTH, &[model.vocabulary as u32]));
        let own = matrices.and_then(|m| m.list.first());
        let own = own.ok_or("missing Nano output matrix")?;
        Ok((
            self.arenas.buffers[0].alias(own.start, own.bytes)?,
            own.code,
        ))
    }

    /// The readouts of a decode pass, whose scores are the product with the output matrix.
    pub(super) fn readouts(&self, pass: NanoTurn) -> Result<DeviceView<'_>, EngineError> {
        if self.failed {
            return Err("invalid Nano product input".into());
        }
        let scratch = match pass {
            NanoTurn::Row => &self.scratch,
            _ => &self.several[pass.place()].scratch,
        };
        Ok(scratch.view(ROW_AT, pass.tokens() * ROW_BYTES)?)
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

    /// Every way to give six matrices three encodings: what the side road reads is written in front of the fork or on it.
    #[test]
    fn nothing_the_rates_read_is_written_beside_them() {
        for file in 0..3_u32.pow(6) {
            let matrices: [(u32, u32); 6] =
                std::array::from_fn(|i| (file / 3_u32.pow(i as u32) % 3, GDP_ROWS[i]));
            for launch in alike(&matrices) {
                let members: Vec<usize> = launch.iter().map(|member| member.matrix).collect();
                let turn = gdp_turn(&members);
                let read = |m: &usize| RATED.contains(m) || *m == GATE;
                assert_eq!(turn == GdpTurn::Behind, !members.iter().any(read));
                if turn == GdpTurn::Side {
                    assert!(members.iter().all(|m| RATED.contains(m)), "{members:?}");
                }
            }
        }
        assert_eq!(gdp_turn(&[0, 1, 3]), GdpTurn::Front);
        assert_eq!(gdp_turn(&[3, 4]), GdpTurn::Side);
        assert_eq!(gdp_turn(&[0, 1, 2]), GdpTurn::Behind);
    }
}
