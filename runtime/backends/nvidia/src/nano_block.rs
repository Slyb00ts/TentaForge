// =============================================================================
// File: nano_block.rs
// Description: Coordinator Nano products over the consecutive rows of a prompt block.
// Example: let at = products.dense_rows(layer, tokens)?;
// =============================================================================

//! A matrix reads `[tokens, columns]` and answers one `[tokens, rows]` plane, so it crosses the card once for
//! several rows. Under the exact plan every row has the bits of its own one-row call, a block holds two rows up
//! to those of the target's [`PromptShape`], and one row stays with the one-row calls and their scratch.
//!
//! Under the plan's INT8 prompt activations the matrices that [`codes`] names, if [`Int8Weights`] has their encoding,
//! read their input as blocks of INT8 codes on the matrix units (`int8`), and the others keep the exact products. A
//! prompt row then has the same bits alone and in any block, but not those of a decode row, so a block may hold one
//! row. The input is coded on the card once for all the matrices that read it. A block of values with no finite
//! magnitude raises a word that the end of the block reads, so none of them is taken for a finite result.
//!
//! The scratch here is one allocation of [`work`] bytes, apart from the one-row scratch. The residual streams
//! of the block stay at its end, and the rows that they leave for the next operator at its start. An operator
//! reads its rows there and answers where its update lies, unread. That place is the start itself or clear of
//! the rows, because the next rows go there while the update is read. Each call places its planes from the
//! actual row count and resolves every view before the first launch.

use super::super::tables::LaneTable;
use super::{
    GDP_ROWS, GateRoute, INDEX_WEIGHTS, KEY_AT, LATENT_ROW, MERGED_AT, NanoFeedForward, Product,
    Projection, QUERY_AT, ROUTER_ROWS, ROW_AT, ROW_BYTES, SHARED_ROWS, SPARSE_AT, SPARSE_ROWS,
    WEIGHTS_AT, WIDEST, WIDTH, finite, handoff_bytes, row_bytes, shaped,
};
use crate::driver::{Arg, CLASS_GRANULE, Card, DeviceBuffer, DeviceView, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nano_prefill::{prefill_grid, prefill_product, prefill_views};
use crate::emitter::kernels::nemochonk::block::MOST_TOKENS;
use crate::emitter::kernels::nemochonk::int8::{
    Int8Form, Int8Matrix, Int8Out, Int8Weights, int8_dense_grid, int8_dense_tokens, int8_product,
    int8_row_bytes, int8_rows, int8_rows_grid, int8_views,
};
use crate::emitter::kernels::nemochonk::residual::NANO_PACKET_BYTES;
use crate::engine::EngineError;
use crate::kernel::{LaunchConfig, Target};
use crate::nano_sparse::prediction::{SPARSE_QUERY_LANES, host_threads, spread};
use std::slice::from_ref;
use std::sync::Arc;
use tenta_schedule::nemochonk::expert_route;

/// Fewest rows whose routes are worth starting host threads for.
const SPREAD: usize = 64;

/// How a target cuts its prompts. The cut bounds memory and waits, and never a row's bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::nano_arena) struct PromptShape {
    /// Most rows of one block.
    pub(in crate::nano_arena) rows: usize,
    /// Rows of a block whose sparse attention shares its uploads and waits.
    pub(in crate::nano_arena) lanes: usize,
    /// Whether the plan asked for INT8 prompt activations.
    pub(in crate::nano_arena) coded: bool,
}

impl PromptShape {
    /// The exact products cost a row the same in a block of 256 as in a wider one, whose planes only leave the caches.
    /// A block reads every expert that one of its rows picked once, and 256 rows already pick most of the 512.
    pub(in crate::nano_arena) const EXACT: Self = Self {
        rows: 256,
        lanes: SPARSE_QUERY_LANES,
        coded: false,
    };
    /// The experts of a block are read from memory once, and 2,048 rows pick hardly more of the 512 than 1,024 do.
    pub(in crate::nano_arena) const CODED: Self = Self {
        rows: MOST_TOKENS,
        coded: true,
        ..Self::EXACT
    };

    /// The blocks of a whole target or of one whose experts are `cached`. An expert crosses the bus at most once a
    /// block, and the slots do not bound the rows, because a block that names more experts than they hold runs its jobs
    /// in turns. A wider scratch would take room from the slots, so a cached target keeps the exact width.
    pub(in crate::nano_arena) const fn of(cached: bool, coded: bool) -> Self {
        match (cached, coded) {
            (_, false) => Self::EXACT,
            (false, true) => Self::CODED,
            (true, true) => Self {
                coded: true,
                ..Self::EXACT
            },
        }
    }

    /// Fewest rows of a block: one prompt row has a road of its own only where its arithmetic is a decode row's.
    const fn least(self) -> usize {
        if self.coded { 1 } else { 2 }
    }
}

/// The block programs of a matrix that reads rows of codes.
#[derive(Clone)]
pub(super) struct CodedPrograms {
    weights: Int8Weights,
    /// For each entry of [`WIDE`] the program and the eights of tokens of its tile, which may be fewer.
    tiles: [(Arc<LoadedKernel>, u32); WIDE.len()],
}
/// Eights of tokens of those programs' tiles, and whether a block of the entry is one of them. Such a block has one reader
/// of each byte of a matrix and waits for memory, so its programs read ahead. Two readers already lose by that.
const WIDE: [(u32, bool); 5] = [(16, false), (16, true), (8, true), (4, true), (2, true)];

/// The dense form of an entry of [`WIDE`] for weights whose widest tile is `widest`. Where the entry's tile is wider, its
/// blocks are several.
const fn dense_form((tiles, one): (u32, bool), widest: u32) -> Int8Form {
    let whole = tiles <= widest;
    Int8Form::Dense {
        tiles: if whole { tiles } else { widest },
        ahead: one && whole,
    }
}

/// The entry of [`WIDE`] for a block of `tokens`: the first tile that holds them, because every tile reads the whole
/// matrix again and the reads bound the product. A tile past the block's end multiplies rows that nobody stores. The
/// bits of a row are the same in every tile.
const fn wide(tokens: usize) -> usize {
    match tokens {
        0..=16 => 4,
        17..=32 => 3,
        33..=64 => 2,
        65..=128 => 1,
        _ => 0,
    }
}

/// Whether a prompt's `name` may read rows of codes under the plan. The router's scores, the rates of the recurrence, the
/// index of the sparse attention and the vocabulary keep the exact products (ADR-0050 amendment of 2026-12-22).
pub(super) fn codes(name: &str) -> bool {
    [
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_gate",
        "attn_output",
        "ffn_up",
        "ffn_down",
        "ffn_up_shexp",
        "ffn_down_shexp",
        "ffn_latent_down",
        "ffn_latent_up",
    ]
    .contains(&name)
}

/// Token tiles of the loaded programs. A block takes the widest one it fills.
const TOKENS: [u32; 3] = [8, 4, 2];
/// One matrix's program for each entry of [`TOKENS`].
pub(super) type Programs = [Arc<LoadedKernel>; TOKENS.len()];

/// FP32 bytes of one GDP token: the mixed row, the rates, and the result or its gate.
const MIXED: usize = 4 * 16896;
const RATES: usize = 4 * 96;
const RESULT: usize = 4 * 1536;
const _: () = assert!(
    4 * (GDP_ROWS[0] + GDP_ROWS[1] + GDP_ROWS[2]) as usize == MIXED
        && 4 * (GDP_ROWS[3] + GDP_ROWS[4]) as usize == RATES
        && 4 * GDP_ROWS[5] as usize == RESULT
);

// Scratch offsets of one token. A block multiplies each of them by its row count. The mixed rows take the place
// of the consumed input, the result and the gated rows that of the consumed projections, and the update that of
// the consumed mixed rows.
const QKV_AT: usize = MIXED;
const GATED_AT: usize = QKV_AT + RESULT;
const RATES_AT: usize = QKV_AT + MIXED + RATES + RESULT;
/// The router's rows of a routed layer, what the router answers for them while the attention operator runs, and then the
/// streams.
const KEPT_AT: usize = RATES_AT + RATES;
const ROUTED_AT: usize = KEPT_AT + ROW_BYTES;
const STREAMS_AT: usize = ROUTED_AT + 4 * (ROUTER_ROWS[0] + ROUTER_ROWS[1]) as usize;
const TOKEN: usize = STREAMS_AT + 3 * ROW_BYTES;

/// Bytes of the widest input of one token in codes, the merged row of the sparse attention.
const CODES: usize = int8_row_bytes(4096);
const _: () =
    assert!(CODES >= int8_row_bytes(WIDTH) && CODES >= int8_row_bytes(GDP_ROWS[5] as usize));
/// Bytes of the word that a block with no finite magnitude raises, behind everything else.
const RAISED: usize = 16;

/// Scratch bytes of a block of `shape`.
pub(in crate::nano_arena) const fn work(shape: PromptShape) -> usize {
    shape.rows * TOKEN
        + if shape.coded {
            shape.rows * CODES + RAISED
        } else {
            0
        }
}

/// The granules either form's scratch is charged as.
const _: () = assert!(
    (work(PromptShape::CODED) as u64).div_ceil(CLASS_GRANULE) == 197
        && (work(PromptShape::EXACT) as u64).div_ceil(CLASS_GRANULE) == 24
);

/// Scratch offset of the router's rows of a block.
pub(super) const fn kept_at(tokens: usize) -> usize {
    tokens * KEPT_AT
}

// Behind the rows of one token: both dense planes, and the sparse planes up to the update.
const _: () = assert!(2 * ROW_BYTES + 4 * WIDEST <= KEPT_AT);
const _: () = assert!(SPARSE_AT + ROW_BYTES <= KEPT_AT);

/// Load the block programs of one matrix class. A program keeps its row count out of the text, so
/// matrices that differ only there share it.
pub(super) fn programs(
    card: &Arc<Card>,
    target: Target,
    modules: &ModuleMap,
    [code, columns, rows]: [u32; 3],
    bytes: u64,
    up: bool,
) -> Result<Programs, EngineError> {
    let load = |tokens: u32| {
        let named = |e: String| {
            EngineError(format!(
                "Nano block product type {code} [{rows}, {columns}] over {tokens} tokens: {e}"
            ))
        };
        let [input, out] = [columns, rows].map(|n| 4 * u64::from(n) * u64::from(tokens));
        let (kernel, _) = prefill_product(
            target,
            code,
            columns,
            [rows, tokens],
            [bytes, input, out],
            up,
        )
        .map_err(|e| named(format!("{e:?}")))?;
        modules
            .load(card, &kernel.descriptor, &kernel.image)
            .map_err(|e| named(e.to_string()))
    };
    let [eight, four, two] = TOKENS;
    Ok([load(eight)?, load(four)?, load(two)?])
}

/// Load the block programs of a matrix of these weights and columns that reads rows of codes. `up` stores its activation
/// in codes, where the down projection reads it.
pub(super) fn coded_programs(
    card: &Arc<Card>,
    target: Target,
    modules: &ModuleMap,
    (weights, columns): (Int8Weights, u32),
    up: bool,
) -> Result<CodedPrograms, EngineError> {
    let out = coded_out(up);
    let load = |entry: (u32, bool)| {
        let form = dense_form(entry, weights.widest(target));
        let tiles = form.tiles();
        let named = |e: String| {
            EngineError(format!(
                "Nano INT8 product {weights:?} [{columns}] over {tiles}: {e}"
            ))
        };
        let kernel = int8_product(target, Int8Matrix { weights, form }, columns, out)
            .map_err(|e| named(format!("{e:?}")))?;
        modules
            .load(card, &kernel.descriptor, &kernel.image)
            .map(|program| (program, tiles))
            .map_err(|e| named(e.to_string()))
    };
    let [a, b, c, d, e] = WIDE;
    Ok(CodedPrograms {
        weights,
        tiles: [load(a)?, load(b)?, load(c)?, load(d)?, load(e)?],
    })
}

const fn coded_out(up: bool) -> Int8Out {
    if up {
        Int8Out::Activated
    } else {
        Int8Out::Plain
    }
}

/// The program that turns rows into codes, and the word that a block with no finite magnitude raises. The word is never
/// lowered, because a pass that raised it fails and takes its seat along.
pub(in crate::nano_arena) struct RowCoding {
    program: Arc<LoadedKernel>,
    raised: DeviceBuffer,
}

impl RowCoding {
    /// Queue the coding of contiguous FP32 rows of `columns`, whose codes take the lanes' order (`int8_place`).
    pub(in crate::nano_arena) fn queue(
        &self,
        columns: usize,
        from: &DeviceView<'_>,
        to: &DeviceView<'_>,
    ) -> Result<(), EngineError> {
        let tokens = from.len() / (4 * columns).max(1);
        let grid = [columns, tokens].map(u32::try_from);
        let grid = match grid {
            [Ok(columns), Ok(tokens)] => int8_rows_grid([columns, tokens]).map(|g| (columns, g)),
            _ => None,
        };
        let (columns, grid) = grid
            .filter(|_| {
                let aligned = [from, to].iter().all(|v| v.address().is_multiple_of(16));
                let whole = from.len() == 4 * columns * tokens;
                aligned && whole && to.len() == int8_row_bytes(columns) * tokens
            })
            .ok_or("invalid Nano rows to code")?;
        let args = [
            Arg::View(from),
            Arg::View(to),
            Arg::Ptr(&self.raised),
            Arg::U32(columns),
        ];
        self.program
            .launch(&grid, &args, None)
            .map_err(|e| EngineError(e.to_string()))
    }

    /// Wait for the queued work and refuse a pass that met values with no finite magnitude.
    pub(super) fn check(&self) -> Result<(), EngineError> {
        let mut word = [0; 4];
        self.raised.view(0, 4)?.read(&mut word)?;
        if word != [0; 4] {
            return Err("a Nano prompt activation with no finite magnitude".into());
        }
        Ok(())
    }
}

/// The block scratch and the staged call, if one is queued and unread.
pub(super) struct Block {
    pub(super) scratch: DeviceBuffer,
    /// The blocks that the scratch was allocated for.
    shape: PromptShape,
    pub(super) coding: Option<RowCoding>,
    staged: Option<(usize, Projection, usize)>,
    /// The layer and the rows that the router has scored, and the bytes on their way to the host.
    scored: Option<(usize, usize, usize)>,
}

impl Block {
    pub(super) fn new(card: &Arc<Card>, shape: PromptShape) -> Result<Self, EngineError> {
        let scratch = card.alloc(work(shape))?;
        let coding = if shape.coded {
            let kernel =
                int8_rows(super::target_of(card)?).map_err(|e| EngineError(format!("{e:?}")))?;
            let program = ModuleMap::new()
                .load(card, &kernel.descriptor, &kernel.image)
                .map_err(|e| EngineError(e.to_string()))?;
            let raised = scratch.alias(work(shape) - RAISED, RAISED)?;
            raised.write(&[0; RAISED])?;
            Some(RowCoding { program, raised })
        } else {
            None
        };
        Ok(Self {
            scratch,
            shape,
            coding,
            staged: None,
            scored: None,
        })
    }

    /// Queue the queries and the cache planes of a sparse layer, and its index weights where it selects. The last two are
    /// what a host may read.
    pub(super) fn queue_sparse<'a>(
        &'a self,
        arena: &'a DeviceBuffer,
        sparse: &'a [Product],
        weights: Option<&'a [Product]>,
        tokens: usize,
    ) -> Result<(Planes<'a>, Option<Planes<'a>>), EngineError> {
        let planes = |matrices, input: Input, at: usize| {
            Planes::resolve(matrices, arena, self, input, tokens * at, tokens)
        };
        let (queries, rows) = sparse.split_at(1);
        let queries = planes(queries, Input::Rows(ROW_AT), QUERY_AT)?;
        // The query group has coded the rows, unless it reads none in codes itself.
        let input = if queries.codes.is_some() {
            Input::Coded(ROW_AT)
        } else {
            Input::Rows(ROW_AT)
        };
        let rows = planes(rows, input, KEY_AT)?;
        let weights = weights.map(|weights| planes(weights, input, WEIGHTS_AT));
        let weights = weights.transpose()?;
        queries.submit()?;
        rows.submit()?;
        if let Some(weights) = &weights {
            weights.submit()?;
        }
        Ok((rows, weights))
    }

    /// Queue the index queries of a block, from the normalized rows at the scratch start to the place behind them.
    pub(super) fn queue_index_queries(
        &self,
        arena: &DeviceBuffer,
        matrices: &[Product],
        tokens: usize,
    ) -> Result<(), EngineError> {
        let (input, at) = (Input::Rows(ROW_AT), tokens * ROW_BYTES);
        Planes::resolve(matrices, arena, self, input, at, tokens)?.submit()
    }

    /// Where the codes of the input that the block's products read last lie. The place ends behind the widest
    /// block, so a tile that reads past the last token still reads scratch.
    const fn coded_at(tokens: usize) -> usize {
        tokens * TOKEN
    }
}

/// Device views of one staged GDP block, whose projections are planes and whose other rows are contiguous.
/// The caller queues the rates, the mixed rows, the result and the gated rows in that order.
pub(in crate::nano_arena) struct GdpBlock<'a> {
    pub(in crate::nano_arena) qkv: DeviceView<'a>,
    pub(in crate::nano_arena) projected: DeviceView<'a>,
    pub(in crate::nano_arena) gate: DeviceView<'a>,
    pub(in crate::nano_arena) mixed: DeviceView<'a>,
    pub(in crate::nano_arena) rates: DeviceView<'a>,
    pub(in crate::nano_arena) result: DeviceView<'a>,
    pub(in crate::nano_arena) gated: DeviceView<'a>,
}

/// One sparse input block on the host, as `SparseRow` is one row.
pub(in crate::nano_arena) struct SparseBlock {
    /// The key, value and index planes. The query plane stays on the device.
    pub(in crate::nano_arena) planes: Vec<Vec<f32>>,
    /// The rows themselves and the plane of their index weights, where the index selects positions.
    pub(in crate::nano_arena) select: Option<[Vec<f32>; 2]>,
}

/// Scratch offsets of a routed block behind its rows: the shared activation and output, the reduced latent rows, their
/// expansion and the packet of the reduction.
fn routed_places(tokens: usize) -> [usize; 5] {
    let latent = 4 * LATENT_ROW as usize;
    let shared = 4 * SHARED_ROWS as usize;
    let mut end = 0;
    [ROW_BYTES, shared, ROW_BYTES, latent, ROW_BYTES].map(|bytes| {
        end += tokens * bytes;
        end
    })
}

/// Where the input rows of a group lie, as scratch bytes.
#[derive(Clone, Copy)]
enum Input {
    /// FP32 rows, coded first where a matrix of the group reads codes.
    Rows(usize),
    /// FP32 rows whose codes the group before left behind.
    Coded(usize),
    /// The codes of an activation.
    Activated(usize),
}

struct Job<'a> {
    program: &'a LoadedKernel,
    launch: LaunchConfig,
    weights: DeviceView<'a>,
    /// Whether it reads the rows of codes.
    coded: bool,
    output: DeviceView<'a>,
    rows: u32,
    /// The words behind the views, and the lane map of a one-row program.
    words: Vec<u32>,
    table: Option<DeviceView<'a>>,
}

/// Matrices that read one input block and write consecutive planes.
pub(super) struct Planes<'a> {
    jobs: Vec<Job<'a>>,
    /// The FP32 rows, unless the input is an activation's.
    input: Option<DeviceView<'a>>,
    /// The rows of codes, where a matrix reads them, with what a tile reads behind them.
    codes: Option<DeviceView<'a>>,
    /// What codes them first, the columns of a row, and their own place.
    coding: Option<(&'a RowCoding, usize, DeviceView<'a>)>,
    output: DeviceView<'a>,
    scratch: &'a DeviceBuffer,
    tokens: usize,
}

impl<'a> Planes<'a> {
    /// Resolve every view and launch before the first one is queued. Offsets are scratch bytes.
    fn resolve(
        matrices: &'a [Product],
        arena: &'a DeviceBuffer,
        block: &'a Block,
        input: Input,
        start: usize,
        tokens: usize,
    ) -> Result<Self, EngineError> {
        let invalid = || EngineError::from("invalid Nano block product");
        let scratch = &block.scratch;
        let columns = matrices.first().ok_or_else(invalid)?.columns;
        let count = u32::try_from(tokens).map_err(|_| invalid())?;
        let row = columns as usize;
        let tile = wide(tokens);
        let (rows, codes, coding) = match input {
            Input::Rows(at) => (Some(at), Block::coded_at(tokens), block.coding.as_ref()),
            Input::Coded(at) => (Some(at), Block::coded_at(tokens), None),
            Input::Activated(at) => (None, at, None),
        };
        let input = rows
            .map(|at| scratch.view(at, 4 * row * tokens))
            .transpose()?;
        let any = matrices.iter().any(|m| m.coded.is_some());
        let line = int8_row_bytes(row);
        let coding = coding
            .filter(|_| any)
            .map(|coding| Ok((coding, row, scratch.view(codes, line * tokens)?)))
            .transpose()
            .map_err(|e: crate::driver::DriverError| EngineError::from(e))?;
        let reads = line * int8_dense_tokens(WIDE[tile].0, tokens);
        let codes = any.then(|| scratch.view(codes, reads)).transpose()?;
        let mut end = start;
        let mut jobs = Vec::with_capacity(matrices.len());
        for matrix in matrices {
            if matrix.columns != columns {
                return Err(invalid());
            }
            let weights = arena.view(matrix.start, matrix.bytes)?;
            let out = coded_out(matrix.up);
            let len = match &matrix.coded {
                Some(_) => out.line(matrix.rows as usize) * tokens,
                None => 4 * matrix.rows as usize * tokens,
            };
            let output = scratch.view(end, len)?;
            let place = |v: &DeviceView<'_>| (v.address(), v.len() as u64);
            let mut job = Job {
                program: &matrix.function,
                launch: matrix.grid,
                weights,
                coded: false,
                output,
                rows: matrix.rows,
                words: vec![matrix.rows, count],
                table: None,
            };
            if let Some(CodedPrograms { weights, tiles }) = &matrix.coded {
                let from = codes.as_ref().ok_or_else(invalid)?;
                let views = [&job.weights, from, &job.output].map(|v| v.address());
                let (program, wide) = &tiles[tile];
                job.launch = int8_dense_grid(*weights, *wide, out, [matrix.rows, count])
                    .filter(|_| int8_views(out, views))
                    .ok_or_else(invalid)?;
                job.program = program;
                let table = matrix.table.as_ref().filter(|_| weights.tabled());
                job.table = table.map(LaneTable::view).transpose()?;
                job.coded = true;
            } else if tokens == 1 {
                // The decode program, whose bits the block programs repeat.
                if input.is_none() {
                    return Err(invalid());
                }
                job.words = vec![columns];
                job.table = matrix.table.as_ref().map(LaneTable::view).transpose()?;
            } else {
                let from = input.as_ref().ok_or_else(invalid)?;
                let tile = TOKENS
                    .iter()
                    .position(|&t| t <= count)
                    .ok_or_else(invalid)?;
                let views = [&job.weights, from, &job.output].map(place);
                job.launch = prefill_grid(
                    matrix.code,
                    columns,
                    [matrix.rows, count],
                    views.map(|(_, bytes)| bytes),
                )
                .filter(|_| prefill_views(matrix.code, views))
                .ok_or_else(invalid)?;
                job.program = &matrix.block.as_ref().ok_or_else(invalid)?[tile];
            }
            jobs.push(job);
            end += len;
        }
        Ok(Self {
            jobs,
            input,
            codes,
            coding,
            output: scratch.view(start, end - start)?,
            scratch,
            tokens,
        })
    }

    /// Queue every matrix on the default stream. A refused launch waits for the work already queued.
    fn submit(&self) -> Result<(), EngineError> {
        let queued = self.queue();
        if queued.is_err() {
            self.scratch.card().synchronize()?;
        }
        queued
    }

    fn queue(&self) -> Result<(), EngineError> {
        if let (Some(from), Some((coding, columns, to))) = (&self.input, &self.coding) {
            coding.queue(*columns, from, to)?;
        }
        for job in &self.jobs {
            let input = if job.coded {
                self.codes.as_ref()
            } else {
                self.input.as_ref()
            };
            let input = input.ok_or("missing Nano block input")?;
            let mut args = vec![
                Arg::View(&job.weights),
                Arg::View(input),
                Arg::View(&job.output),
            ];
            args.extend(job.words.iter().map(|&word| Arg::U32(word)));
            args.extend(job.table.as_ref().map(Arg::View));
            job.program
                .launch(&job.launch, &args, None)
                .map_err(|e| EngineError(e.to_string()))?;
        }
        Ok(())
    }

    /// Wait for the planes, one `[tokens, rows]` vector a matrix, and refuse a nonfinite value.
    fn read(&self) -> Result<Vec<Vec<f32>>, EngineError> {
        let mut bytes = vec![0u8; self.output.len()];
        self.output.read(&mut bytes)?;
        let mut words = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b));
        let mut planes = Vec::with_capacity(self.jobs.len());
        for job in &self.jobs {
            let count = job.rows as usize * self.tokens;
            let plane: Vec<_> = words.by_ref().take(count).collect();
            if !plane.iter().all(|v| v.is_finite()) {
                return Err("nonfinite Nano projection".into());
            }
            planes.push(plane);
        }
        Ok(planes)
    }

    fn read_one(&self) -> Result<Vec<f32>, EngineError> {
        self.read()?
            .pop()
            .ok_or_else(|| "missing Nano products".into())
    }
}

/// The token count of a block of `shape` that these matrices accept.
fn block_tokens(matrices: &[Product], rows: &[f32], shape: PromptShape) -> Option<usize> {
    let columns = matrices.first()?.columns as usize;
    let tokens = rows.len().checked_div(columns)?;
    (rows.len() == tokens * columns
        && (shape.least()..=shape.rows).contains(&tokens)
        && rows.iter().all(|v| v.is_finite()))
    .then_some(tokens)
}

impl NanoFeedForward {
    /// Whether a block of `tokens` rows may be queued.
    pub(in crate::nano_arena) fn admits(&self, tokens: usize) -> bool {
        let shape = self.block.shape;
        !self.failed && (shape.least()..=shape.rows).contains(&tokens)
    }

    /// `project` for a block of host rows, whose upload overwrites the scratch start. Each matrix answers one
    /// `[tokens, rows]` vector, in the declared order.
    pub(in crate::nano_arena) fn project_rows(
        &mut self,
        layer: usize,
        role: Projection,
        rows: &[f32],
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let matrices = self
            .projections
            .get(&(layer, role))
            .ok_or("missing Nano product group")?;
        let matrices = matrices.list.as_slice();
        let tokens = block_tokens(matrices, rows, self.block.shape)
            .filter(|_| !self.failed)
            .ok_or("invalid Nano product input")?;
        let source = row_bytes(rows);
        let arena = &self.arenas.buffers[0];
        let planes = Planes::resolve(
            matrices,
            arena,
            &self.block,
            Input::Rows(0),
            source.len(),
            tokens,
        )?;
        let input = planes.input.as_ref().ok_or("missing Nano block input")?;
        self.failed = true;
        input.write(&source)?;
        planes.submit()?;
        let outputs = planes.read()?;
        self.failed = false;
        Ok(outputs)
    }

    /// `dense` for a block. Every operator of a block starts from the rows at the scratch start.
    pub(in crate::nano_arena) fn dense_rows(
        &mut self,
        layer: usize,
        tokens: usize,
    ) -> Result<usize, EngineError> {
        let [up, down] = self
            .blocks
            .get(&layer)
            .map(|pair| pair.each_ref().map(|m| &m.list[0]))
            .filter(|[up, _]| self.admits(tokens) && up.rows as usize <= WIDEST)
            .ok_or("invalid Nano feed-forward block")?;
        let arena = &self.arenas.buffers[0];
        let block = &self.block;
        let mid = tokens * ROW_BYTES;
        let last = mid + 4 * up.rows as usize * tokens;
        let [up, down] = pair([up, down], arena, block, [mid, last], tokens)?;
        self.failed = true;
        up.submit()?;
        down.submit()?;
        self.failed = false;
        Ok(last)
    }

    /// Queue the router over the rows that wait for it, and the copy of its scores to the host, with the latent rows where
    /// the host packs the `latents`. The operators up to `route_rows` for the same layer and row count run beside the
    /// copy.
    pub(in crate::nano_arena) fn score_rows(
        &mut self,
        layer: usize,
        tokens: usize,
        latents: bool,
    ) -> Result<(), EngineError> {
        let router = self
            .projections
            .get(&(layer, Projection::Router))
            .filter(|m| self.admits(tokens) && shaped(m, WIDTH, &ROUTER_ROWS))
            .ok_or("invalid Nano routed block")?;
        let arena = &self.arenas.buffers[0];
        let block = &self.block;
        let (kept, at) = (Input::Rows(kept_at(tokens)), tokens * ROUTED_AT);
        let router = Planes::resolve(&router.list, arena, block, kept, at, tokens)?;
        self.failed = true;
        router.submit()?;
        let read = match latents {
            true => handoff_bytes(tokens),
            false => tokens * 4 * ROUTER_ROWS[0] as usize,
        };
        self.handoff.send(&block.scratch.view(at, read)?)?;
        self.block.scored = Some((layer, tokens, read));
        self.failed = false;
        Ok(())
    }

    /// `route` for the block that `score_rows` scored: the route of every row, and the latent rows where the host packs
    /// them. Only `expand_rows` for the same layer and row count may follow.
    pub(in crate::nano_arena) fn route_rows(
        &mut self,
        layer: usize,
        tokens: usize,
        bias: &[f32],
    ) -> Result<(Vec<GateRoute>, Option<Vec<f32>>), EngineError> {
        let read = match self.block.scored.take() {
            Some((scored, rows, read)) if (scored, rows) == (layer, tokens) => read,
            _ => return Err("unscored Nano routed block".into()),
        };
        let [up, down] = self
            .blocks
            .get(&layer)
            .map(|pair| pair.each_ref().map(|m| &m.list[0]))
            .filter(|[up, _]| self.admits(tokens) && up.rows == SHARED_ROWS)
            .ok_or("invalid Nano routed block")?;
        let [mid, last, ..] = routed_places(tokens);
        let [up, down] = pair(
            [up, down],
            &self.arenas.buffers[0],
            &self.block,
            [mid, last],
            tokens,
        )?;
        self.failed = true;
        up.submit()?;
        down.submit()?;
        let row = 4 * ROUTER_ROWS[0] as usize;
        let (rows, latent) = self.handoff.take(read)?.split_at(tokens * row);
        let threads = if tokens < SPREAD { 1 } else { host_threads() };
        let routes = spread(tokens, threads, |token| {
            let scores = finite(&rows[token * row..][..row]).ok_or("nonfinite Nano projection")?;
            expert_route(&scores, bias).ok_or_else(|| "invalid Nano route".into())
        })?;
        let latent = (!latent.is_empty())
            .then(|| finite(latent).ok_or("nonfinite Nano projection"))
            .transpose()?;
        self.block.staged = Some((layer, Projection::Router, tokens));
        Ok((routes, latent))
    }

    /// The latent plane of a routed block, unread and unchecked, and what codes it on the card.
    pub(in crate::nano_arena) fn latents(
        &self,
        tokens: usize,
    ) -> Result<Option<(DeviceView<'_>, &RowCoding)>, EngineError> {
        let [scored, latent] = ROUTER_ROWS.map(|rows| 4 * rows as usize);
        let at = tokens * (ROUTED_AT + scored);
        let plane = self.block.scratch.view(at, tokens * latent)?;
        Ok(self.block.coding.as_ref().map(|coding| (plane, coding)))
    }

    /// Where the packet of a routed block's reduction goes, and then its reduced latent rows.
    pub(in crate::nano_arena) fn reduction(
        &self,
        tokens: usize,
    ) -> Result<[DeviceView<'_>; 2], EngineError> {
        let [.., latent, _, packet] = routed_places(tokens);
        let scratch = &self.block.scratch;
        Ok([
            scratch.view(packet, tokens * NANO_PACKET_BYTES)?,
            scratch.view(latent, tokens * 4 * LATENT_ROW as usize)?,
        ])
    }

    /// `expand` for a block, after the caller queued the reduced latent rows.
    pub(in crate::nano_arena) fn expand_rows(
        &mut self,
        layer: usize,
        tokens: usize,
    ) -> Result<[usize; 2], EngineError> {
        if self.block.staged.take() != Some((layer, Projection::Router, tokens)) {
            return Err("unstaged Nano shared block".into());
        }
        let matrices = self
            .projections
            .get(&(layer, Projection::Expand))
            .filter(|m| shaped(m, LATENT_ROW as usize, &[WIDTH as u32]))
            .ok_or("missing Nano product group")?;
        let arena = &self.arenas.buffers[0];
        let [_, shared, latent, expanded, _] = routed_places(tokens);
        let latent = Input::Rows(latent);
        Planes::resolve(&matrices.list, arena, &self.block, latent, expanded, tokens)?.submit()?;
        self.failed = false;
        Ok([shared, expanded])
    }

    /// `stage_gdp` for a block. Only `finish_gdp_rows` for the same layer and row count may follow, after
    /// the caller queued the gated rows on the default stream.
    pub(in crate::nano_arena) fn stage_gdp_rows(
        &mut self,
        layer: usize,
        tokens: usize,
    ) -> Result<GdpBlock<'_>, EngineError> {
        let matrices = self
            .projections
            .get(&(layer, Projection::Attention))
            .filter(|m| self.admits(tokens) && shaped(m, WIDTH, &GDP_ROWS))
            .ok_or("invalid Nano GDP block")?;
        let arena = &self.arenas.buffers[0];
        let scratch = &self.block.scratch;
        let input = Input::Rows(ROW_AT);
        let planes = Planes::resolve(
            &matrices.list,
            arena,
            &self.block,
            input,
            tokens * QKV_AT,
            tokens,
        )?;
        let rows = |at: usize, bytes: usize| scratch.view(tokens * at, tokens * bytes);
        let views = GdpBlock {
            qkv: rows(QKV_AT, MIXED)?,
            projected: rows(QKV_AT + MIXED, RATES)?,
            gate: rows(QKV_AT + MIXED + RATES, RESULT)?,
            mixed: rows(ROW_AT, MIXED)?,
            rates: rows(RATES_AT, RATES)?,
            result: rows(QKV_AT, RESULT)?,
            gated: rows(GATED_AT, RESULT)?,
        };
        self.failed = true;
        planes.submit()?;
        self.block.staged = Some((layer, Projection::Attention, tokens));
        Ok(views)
    }

    /// `finish_gdp` for a block. The update takes the place of the rows.
    pub(in crate::nano_arena) fn finish_gdp_rows(
        &mut self,
        layer: usize,
        tokens: usize,
    ) -> Result<usize, EngineError> {
        if self.block.staged.take() != Some((layer, Projection::Attention, tokens)) {
            return Err("unstaged Nano GDP block".into());
        }
        let matrices = self
            .projections
            .get(&(layer, Projection::Output))
            .filter(|m| shaped(m, GDP_ROWS[5] as usize, &[WIDTH as u32]))
            .ok_or("missing Nano product group")?;
        let arena = &self.arenas.buffers[0];
        let gated = Input::Rows(tokens * GATED_AT);
        Planes::resolve(&matrices.list, arena, &self.block, gated, ROW_AT, tokens)?.submit()?;
        self.failed = false;
        Ok(ROW_AT)
    }

    /// `sparse` for a block.
    pub(in crate::nano_arena) fn sparse_rows(
        &mut self,
        layer: usize,
        tokens: usize,
        select: bool,
    ) -> Result<SparseBlock, EngineError> {
        let rows = self
            .projections
            .get(&(layer, Projection::Attention))
            .filter(|m| self.admits(tokens) && shaped(m, WIDTH, &SPARSE_ROWS))
            .ok_or("invalid Nano sparse block")?;
        let weights = self
            .projections
            .get(&(layer, Projection::IndexWeights))
            .filter(|m| shaped(m, WIDTH, &[INDEX_WEIGHTS]))
            .ok_or("missing Nano product group")?;
        let arena = &self.arenas.buffers[0];
        let weights = select.then_some(weights.list.as_slice());
        self.failed = true;
        let (rows, weights) = self
            .block
            .queue_sparse(arena, &rows.list, weights, tokens)?;
        let planes = rows.read()?;
        let weights = weights.map(|weights| weights.read_one()).transpose()?;
        self.failed = false;
        let select = match weights {
            Some(weights) => Some([self.fetch_rows(tokens)?, weights]),
            None => None,
        };
        Ok(SparseBlock { planes, select })
    }

    /// `output` for a block of merged sparse rows.
    pub(in crate::nano_arena) fn output_rows(
        &mut self,
        layer: usize,
        tokens: usize,
    ) -> Result<usize, EngineError> {
        let matrices = self
            .projections
            .get(&(layer, Projection::Output))
            .filter(|m| self.admits(tokens) && shaped(m, SPARSE_ROWS[0] as usize, &[WIDTH as u32]))
            .ok_or("invalid Nano sparse block")?;
        let arena = &self.arenas.buffers[0];
        let [merged, update] = [MERGED_AT, SPARSE_AT].map(|at| tokens * at);
        let merged = Input::Rows(merged);
        let planes = Planes::resolve(&matrices.list, arena, &self.block, merged, update, tokens)?;
        self.failed = true;
        planes.submit()?;
        self.failed = false;
        Ok(update)
    }

    /// Row `row` of the block scratch, where token lookups gather a block's embeddings.
    pub(in crate::nano_arena) fn block_row(
        &self,
        row: usize,
    ) -> Result<DeviceView<'_>, EngineError> {
        if self.failed || row >= self.block.shape.rows {
            return Err("invalid Nano block row".into());
        }
        Ok(self
            .block
            .scratch
            .view(ROW_AT + row * ROW_BYTES, ROW_BYTES)?)
    }

    /// The residual streams of a block, `[tokens, 3, hidden]`.
    pub(in crate::nano_arena) fn streams(
        &self,
        tokens: usize,
    ) -> Result<DeviceView<'_>, EngineError> {
        let streams = tokens * STREAMS_AT..tokens * TOKEN;
        Ok(self.block.scratch.view(streams.start, streams.len())?)
    }

    /// [`Self::streams`] as a buffer, which must not outlive this one.
    pub(in crate::nano_arena) fn streams_alias(
        &self,
        tokens: usize,
    ) -> Result<DeviceBuffer, EngineError> {
        let bytes = self.streams(tokens)?.len();
        Ok(self.block.scratch.alias(tokens * STREAMS_AT, bytes)?)
    }

    /// Wait for the block and return the last row at the scratch start. Refuse a nonfinite value of it. One of an earlier
    /// row either reached the state, and so the last row, or nothing that is read again.
    pub(in crate::nano_arena) fn fetch_last(
        &mut self,
        tokens: usize,
    ) -> Result<[f32; WIDTH], EngineError> {
        if !self.admits(tokens) {
            return Err("invalid Nano block rows".into());
        }
        self.failed = true;
        let mut bytes = [0; ROW_BYTES];
        let at = ROW_AT + (tokens - 1) * ROW_BYTES;
        self.block.scratch.view(at, ROW_BYTES)?.read(&mut bytes)?;
        let words = bytes.as_chunks::<4>().0;
        let row: [f32; WIDTH] = std::array::from_fn(|i| f32::from_le_bytes(words[i]));
        if !row.iter().all(|v| v.is_finite()) {
            return Err("nonfinite Nano projection".into());
        }
        if let Some(coding) = &self.block.coding {
            coding.check()?;
        }
        self.failed = false;
        Ok(row)
    }

    /// Wait for the rows at the scratch start and refuse a nonfinite value.
    pub(in crate::nano_arena) fn fetch_rows(
        &mut self,
        tokens: usize,
    ) -> Result<Vec<f32>, EngineError> {
        if !self.admits(tokens) {
            return Err("invalid Nano block rows".into());
        }
        self.failed = true;
        let mut bytes = vec![0; tokens * ROW_BYTES];
        let scratch = &self.block.scratch;
        scratch.view(ROW_AT, bytes.len())?.read(&mut bytes)?;
        let words = bytes.as_chunks::<4>().0;
        let rows: Vec<_> = words.iter().map(|b| f32::from_le_bytes(*b)).collect();
        if !rows.iter().all(|v| v.is_finite()) {
            return Err("nonfinite Nano projection".into());
        }
        self.failed = false;
        Ok(rows)
    }
}

/// An up projection of the rows at the scratch start and the down projection of its activation, at `mid` and `last`.
fn pair<'a>(
    [up, down]: [&'a Product; 2],
    arena: &'a DeviceBuffer,
    block: &'a Block,
    [mid, last]: [usize; 2],
    tokens: usize,
) -> Result<[Planes<'a>; 2], EngineError> {
    let between = match (&up.coded, &down.coded) {
        (Some(_), Some(_)) => Input::Activated(mid),
        (None, None) => Input::Rows(mid),
        _ => return Err("a Nano feed-forward pair in two formats".into()),
    };
    let resolve =
        |matrix, input, at| Planes::resolve(from_ref(matrix), arena, block, input, at, tokens);
    Ok([
        resolve(up, Input::Rows(ROW_AT), mid)?,
        resolve(down, between, last)?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_of_one_tile_reads_ahead_and_a_longer_one_does_not() {
        for (tokens, widest) in (1..=MOST_TOKENS).flat_map(|n| [(n, 8), (n, 16)]) {
            let Int8Form::Dense { tiles, ahead } = dense_form(WIDE[wide(tokens)], widest) else {
                unreachable!()
            };
            let most = 8 * tiles as usize;
            assert_eq!(ahead, tokens <= most, "{tokens} in {widest}");
            // the narrowest tile that holds the block
            assert!(!ahead || tiles == 2 || tokens > most / 2);
        }
    }

    #[test]
    fn every_block_layout_ends_inside_the_scratch() {
        let shapes = [PromptShape::EXACT, PromptShape::CODED];
        assert_eq!(shapes.map(work), [50_266_112, 411_566_096]);
        assert_eq!(
            [GATED_AT, RATES_AT, KEPT_AT, ROUTED_AT, STREAMS_AT, TOKEN],
            [73_728, 141_696, 142_080, 154_368, 159_488, 196_352]
        );
        for tokens in 1..=PromptShape::CODED.rows {
            assert_eq!(
                routed_places(tokens),
                [12_288, 28_672, 40_960, 44_032, 56_320].map(|at| tokens * at)
            );
            let [.., packet] = routed_places(tokens);
            assert!(packet + tokens * NANO_PACKET_BYTES <= kept_at(tokens));
            assert!(packet.is_multiple_of(16));
        }
    }

    /// The next rows of a token go to the scratch start and to the kept place while the updates of the others
    /// may be unread. An update therefore lies row for row on the start or clear of both.
    #[test]
    fn no_update_reaches_another_row() {
        for tokens in 1..=PromptShape::CODED.rows {
            let [_, shared, _, expanded, _] = routed_places(tokens);
            let dense = tokens * (ROW_BYTES + 4 * WIDEST);
            let sparse = tokens * SPARSE_AT;
            for at in [shared, expanded, dense, sparse] {
                assert!(at >= tokens * ROW_BYTES);
                assert!(at + tokens * ROW_BYTES <= kept_at(tokens));
            }
        }
    }
}
