// =============================================================================
// File: nano_block.rs
// Description: Coordinator Nano products over the consecutive rows of a prompt block.
// Example: let at = products.dense_rows(layer, tokens)?;
// =============================================================================

//! A matrix reads `[tokens, columns]` and answers one `[tokens, rows]` plane, so it crosses the card once for
//! several rows. Under the exact plan every row has the bits of its own one-row call, a block holds two rows up
//! to those of the target's [`PromptShape`], and one row stays with the one-row calls and their scratch.
//!
//! Under the plan's FP16 prompt activations the `Q8_0` matrices that [`rounds`] names read their input rounded to
//! FP16 on the matrix units (`half`), and the others keep the exact products. A prompt row then has the same bits
//! alone and in any block, but not those of a decode row, so a block may hold one row. The input is rounded on the
//! card once for all the matrices that read it. A value that FP16 does not hold raises a word that the end of the
//! block reads, so none of them is taken for a finite result.
//!
//! The scratch here is one allocation of [`work`] bytes, apart from the one-row scratch. The residual streams
//! of the block stay at its end, and the rows that they leave for the next operator at its start. An operator
//! reads its rows there and answers where its update lies, unread. That place is the start itself or clear of
//! the rows, because the next rows go there while the update is read. Each call places its planes from the
//! actual row count and resolves every view before the first launch.

use super::{
    GDP_ROWS, GateRoute, INDEX_WEIGHTS, KEY_AT, LATENT_ROW, MERGED_AT, NanoFeedForward, Product,
    Projection, QUERY_AT, ROUTER_ROWS, ROW_AT, ROW_BYTES, SHARED_ROWS, SPARSE_AT, SPARSE_ROWS,
    WEIGHTS_AT, WIDEST, WIDTH, finite, handoff_bytes, row_bytes, shaped,
};
use crate::driver::{Arg, CLASS_GRANULE, Card, DeviceBuffer, DeviceView, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nano_prefill::{prefill_grid, prefill_product, prefill_views};
use crate::emitter::kernels::nemochonk::block::MOST_TOKENS;
use crate::emitter::kernels::nemochonk::half::{
    HalfForm, HalfOut, half_dense_grid, half_dense_tokens, half_product, half_rows, half_rows_grid,
    half_views,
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
    /// Whether the plan asked for FP16 prompt activations.
    pub(in crate::nano_arena) half: bool,
}

impl PromptShape {
    /// The exact products cost a row the same in a block of 256 as in a wider one, whose planes only leave the caches.
    /// A block reads every expert that one of its rows picked once, and 256 rows already pick most of the 512.
    pub(in crate::nano_arena) const EXACT: Self = Self {
        rows: 256,
        lanes: SPARSE_QUERY_LANES,
        half: false,
    };
    /// The matrix units take 64 rows of a dense matrix and 32 of an expert at once, so 1,024 rows keep them full.
    pub(in crate::nano_arena) const HALF: Self = Self {
        rows: MOST_TOKENS,
        half: true,
        ..Self::EXACT
    };

    /// The blocks of a whole target or of one whose experts are `cached`. An expert crosses the bus at most once a
    /// block, and the slots do not bound the rows, because a block that names more experts than they hold runs its jobs
    /// in turns. A wider scratch would take room from the slots, so a cached target keeps the exact width.
    pub(in crate::nano_arena) const fn of(cached: bool, half: bool) -> Self {
        match (cached, half) {
            (_, false) => Self::EXACT,
            (false, true) => Self::HALF,
            (true, true) => Self {
                half: true,
                ..Self::EXACT
            },
        }
    }

    /// Fewest rows of a block: one prompt row has a road of its own only where its arithmetic is a decode row's.
    const fn least(self) -> usize {
        if self.half { 1 } else { 2 }
    }
}

/// The block programs of a matrix that reads FP16 rows, for each entry of [`WIDE`].
pub(super) type Halves = [Arc<LoadedKernel>; WIDE.len()];
/// Eights of tokens of those programs' tiles.
const WIDE: [u32; 3] = [8, 4, 2];

/// The entry of [`WIDE`] for a block of `tokens`, as the GB10 measured them. A tile past the block's end multiplies rows
/// that nobody stores. The bits of a row are the same in every tile.
const fn wide(tokens: usize) -> usize {
    match tokens {
        0..=16 => 2,
        17..=128 => 1,
        _ => 0,
    }
}

/// Whether a prompt's `name` may read FP16 rows under the plan. The router's scores, the rates of the recurrence, the
/// index of the sparse attention and the vocabulary keep the exact products (ADR-0050 amendment of 2026-12-22).
pub(super) fn rounds(name: &str) -> bool {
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
/// The router's rows of a routed layer, which wait here for the attention operator, and then the streams.
const KEPT_AT: usize = RATES_AT + RATES;
const STREAMS_AT: usize = KEPT_AT + ROW_BYTES;
const TOKEN: usize = STREAMS_AT + 3 * ROW_BYTES;

/// FP16 bytes of the widest input of one token, the merged row of the sparse attention.
const ROUNDED: usize = 2 * 4096;
const _: () = assert!(ROUNDED >= 2 * WIDTH && ROUNDED >= 2 * GDP_ROWS[5] as usize);
/// Bytes of the word that a value outside FP16 raises, behind everything else.
const RAISED: usize = 16;

/// Scratch bytes of a block of `shape`.
pub(in crate::nano_arena) const fn work(shape: PromptShape) -> usize {
    shape.rows * TOKEN
        + if shape.half {
            shape.rows * ROUNDED + RAISED
        } else {
            0
        }
}

/// The granules either form's scratch is charged as.
const _: () = assert!(
    (work(PromptShape::HALF) as u64).div_ceil(CLASS_GRANULE) == 98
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

/// Load the block programs of a `Q8_0` matrix of `columns` that reads FP16 rows. `up` stores its activation in FP16,
/// where the down projection reads it.
pub(super) fn halves(
    card: &Arc<Card>,
    target: Target,
    modules: &ModuleMap,
    columns: u32,
    up: bool,
) -> Result<Halves, EngineError> {
    let out = half_out(up);
    let load = |tiles: u32| {
        let named =
            |e: String| EngineError(format!("Nano FP16 product [{columns}] over {tiles}: {e}"));
        let kernel = half_product(target, HalfForm::Dense { tiles }, columns, out)
            .map_err(|e| named(format!("{e:?}")))?;
        modules
            .load(card, &kernel.descriptor, &kernel.image)
            .map_err(|e| named(e.to_string()))
    };
    let [a, b, c] = WIDE;
    Ok([load(a)?, load(b)?, load(c)?])
}

const fn half_out(up: bool) -> HalfOut {
    if up {
        HalfOut::Activated
    } else {
        HalfOut::Plain
    }
}

/// The program that rounds rows to FP16, and the word that a value outside it raises. The word is never lowered, because
/// a block that raised it fails and takes its seat along.
pub(in crate::nano_arena) struct Rounding {
    program: Arc<LoadedKernel>,
    raised: DeviceBuffer,
}

impl Rounding {
    /// Queue the rounding of contiguous FP32 rows, whose FP16 rows take the lanes' order (`half_place`).
    pub(in crate::nano_arena) fn queue(
        &self,
        from: &DeviceView<'_>,
        to: &DeviceView<'_>,
    ) -> Result<(), EngineError> {
        let values = u32::try_from(from.len() / 4).ok();
        let (values, grid) = values
            .and_then(|n| Some((n, half_rows_grid(n)?)))
            .filter(|_| {
                let aligned = [from, to].iter().all(|v| v.address().is_multiple_of(16));
                aligned && from.len() == 2 * to.len()
            })
            .ok_or("invalid Nano rows to round")?;
        let args = [
            Arg::View(from),
            Arg::View(to),
            Arg::Ptr(&self.raised),
            Arg::U32(values),
        ];
        self.program
            .launch(&grid, &args, None)
            .map_err(|e| EngineError(e.to_string()))
    }

    /// Wait for the queued work and refuse a block that met a value outside FP16.
    fn check(&self) -> Result<(), EngineError> {
        let mut word = [0; 4];
        self.raised.view(0, 4)?.read(&mut word)?;
        if word != [0; 4] {
            return Err("a Nano prompt activation outside FP16".into());
        }
        Ok(())
    }
}

/// The block scratch and the staged call, if one is queued and unread.
pub(super) struct Block {
    pub(super) scratch: DeviceBuffer,
    /// The blocks that the scratch was allocated for.
    shape: PromptShape,
    pub(super) rounding: Option<Rounding>,
    staged: Option<(usize, Projection, usize)>,
}

impl Block {
    pub(super) fn new(card: &Arc<Card>, shape: PromptShape) -> Result<Self, EngineError> {
        let scratch = card.alloc(work(shape))?;
        let rounding = if shape.half {
            let kernel =
                half_rows(super::target_of(card)?).map_err(|e| EngineError(format!("{e:?}")))?;
            let program = ModuleMap::new()
                .load(card, &kernel.descriptor, &kernel.image)
                .map_err(|e| EngineError(e.to_string()))?;
            let raised = scratch.alias(work(shape) - RAISED, RAISED)?;
            raised.write(&[0; RAISED])?;
            Some(Rounding { program, raised })
        } else {
            None
        };
        Ok(Self {
            scratch,
            shape,
            rounding,
            staged: None,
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
        // The query group has rounded the rows, unless it reads none in FP16 itself.
        let input = if queries.halves.is_some() {
            Input::Rounded(ROW_AT)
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

    /// Where the FP16 rows of the input that the block's products read last lie. The place ends behind the widest
    /// block, so a tile that reads past the last token still reads scratch.
    const fn rounded_at(tokens: usize) -> usize {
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

/// Scratch offsets of a routed block behind its rows: the router planes, the shared activation and output, the
/// reduced latent rows, their expansion and the packet of the reduction.
fn routed_places(tokens: usize) -> [usize; 6] {
    let router = 4 * (ROUTER_ROWS[0] + ROUTER_ROWS[1]) as usize;
    let latent = 4 * LATENT_ROW as usize;
    let shared = 4 * SHARED_ROWS as usize;
    let mut end = 0;
    [ROW_BYTES, router, shared, ROW_BYTES, latent, ROW_BYTES].map(|bytes| {
        end += tokens * bytes;
        end
    })
}

/// Where the input rows of a group lie, as scratch bytes.
#[derive(Clone, Copy)]
enum Input {
    /// FP32 rows, rounded first where a matrix of the group reads FP16.
    Rows(usize),
    /// FP32 rows whose FP16 rows the group before left behind.
    Rounded(usize),
    /// The FP16 rows of an activation.
    Activated(usize),
}

struct Job<'a> {
    program: &'a LoadedKernel,
    launch: LaunchConfig,
    weights: DeviceView<'a>,
    /// Whether it reads the FP16 rows.
    half: bool,
    output: DeviceView<'a>,
    rows: u32,
    /// The words behind the views, and the lane map of a one-row program.
    words: Vec<u32>,
    table: Option<&'a DeviceBuffer>,
}

/// Matrices that read one input block and write consecutive planes.
pub(super) struct Planes<'a> {
    jobs: Vec<Job<'a>>,
    /// The FP32 rows, unless the input is an activation's.
    input: Option<DeviceView<'a>>,
    /// The FP16 rows, where a matrix reads them, with what a tile reads behind them.
    halves: Option<DeviceView<'a>>,
    /// What rounds them first, and their own place.
    rounding: Option<(&'a Rounding, DeviceView<'a>)>,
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
        let (rows, halves, rounding) = match input {
            Input::Rows(at) => (Some(at), Block::rounded_at(tokens), block.rounding.as_ref()),
            Input::Rounded(at) => (Some(at), Block::rounded_at(tokens), None),
            Input::Activated(at) => (None, at, None),
        };
        let input = rows
            .map(|at| scratch.view(at, 4 * row * tokens))
            .transpose()?;
        let any = matrices.iter().any(|m| m.half.is_some());
        let rounding = rounding
            .filter(|_| any)
            .map(|rounding| Ok((rounding, scratch.view(halves, 2 * row * tokens)?)))
            .transpose()
            .map_err(|e: crate::driver::DriverError| EngineError::from(e))?;
        let reads = 2 * row * half_dense_tokens(WIDE[tile], tokens);
        let halves = any.then(|| scratch.view(halves, reads)).transpose()?;
        let mut end = start;
        let mut jobs = Vec::with_capacity(matrices.len());
        for matrix in matrices {
            if matrix.columns != columns {
                return Err(invalid());
            }
            let weights = arena.view(matrix.start, matrix.bytes)?;
            let out = half_out(matrix.up);
            let value = if matrix.half.is_some() {
                out.bytes()
            } else {
                4
            };
            let len = (value * matrix.rows) as usize * tokens;
            let output = scratch.view(end, len)?;
            let place = |v: &DeviceView<'_>| (v.address(), v.len() as u64);
            let mut job = Job {
                program: &matrix.function,
                launch: matrix.grid,
                weights,
                half: false,
                output,
                rows: matrix.rows,
                words: vec![matrix.rows, count],
                table: None,
            };
            if let Some(programs) = &matrix.half {
                let from = halves.as_ref().ok_or_else(invalid)?;
                let kind = HalfForm::Dense { tiles: WIDE[tile] };
                let views = [&job.weights, from, &job.output].map(|v| v.address());
                job.launch = half_dense_grid(WIDE[tile], out, [matrix.rows, count])
                    .filter(|_| half_views(kind, out, views))
                    .ok_or_else(invalid)?;
                job.program = &programs[tile];
                job.half = true;
            } else if tokens == 1 {
                // The decode program, whose bits the block programs repeat.
                if input.is_none() {
                    return Err(invalid());
                }
                job.words = vec![columns];
                job.table = matrix.table.as_deref();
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
            halves,
            rounding,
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
        if let (Some(from), Some((rounding, to))) = (&self.input, &self.rounding) {
            rounding.queue(from, to)?;
        }
        for job in &self.jobs {
            let input = if job.half {
                self.halves.as_ref()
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
            args.extend(job.table.map(Arg::Ptr));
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

    /// `route` for a block: the route of every row, and the latent rows where the host packs the `latents`. Only
    /// `expand_rows` for the same layer and row count may follow.
    pub(in crate::nano_arena) fn route_rows(
        &mut self,
        layer: usize,
        tokens: usize,
        latents: bool,
        bias: &[f32],
    ) -> Result<(Vec<GateRoute>, Option<Vec<f32>>), EngineError> {
        let router = self
            .projections
            .get(&(layer, Projection::Router))
            .filter(|m| shaped(m, WIDTH, &ROUTER_ROWS))
            .ok_or("missing Nano product group")?;
        let [up, down] = self
            .blocks
            .get(&layer)
            .map(|pair| pair.each_ref().map(|m| &m.list[0]))
            .filter(|[up, _]| self.admits(tokens) && up.rows == SHARED_ROWS)
            .ok_or("invalid Nano routed block")?;
        let arena = &self.arenas.buffers[0];
        let block = &self.block;
        let [scores, mid, last, ..] = routed_places(tokens);
        let kept = Input::Rows(kept_at(tokens));
        let router = Planes::resolve(&router.list, arena, block, kept, scores, tokens)?;
        let [up, down] = pair([up, down], arena, block, [mid, last], tokens)?;
        self.failed = true;
        router.submit()?;
        let row = 4 * ROUTER_ROWS[0] as usize;
        let scored = tokens * row;
        let read = match latents {
            true => handoff_bytes(tokens),
            false => scored,
        };
        self.handoff.send(&block.scratch.view(scores, read)?)?;
        up.submit()?;
        down.submit()?;
        let (rows, latent) = self.handoff.take(read)?.split_at(scored);
        let threads = if tokens < SPREAD { 1 } else { host_threads() };
        let routes = spread(tokens, threads, |token| {
            let scores = finite(&rows[token * row..][..row]).ok_or("nonfinite Nano projection")?;
            expert_route(&scores, bias).ok_or_else(|| "invalid Nano route".into())
        })?;
        let latent = latents
            .then(|| finite(latent).ok_or("nonfinite Nano projection"))
            .transpose()?;
        self.block.staged = Some((layer, Projection::Router, tokens));
        Ok((routes, latent))
    }

    /// The latent plane of a routed block, unread and unchecked, and what rounds it on the card.
    pub(in crate::nano_arena) fn latents(
        &self,
        tokens: usize,
    ) -> Result<Option<(DeviceView<'_>, &Rounding)>, EngineError> {
        let [scores, ..] = routed_places(tokens);
        let [scored, latent] = ROUTER_ROWS.map(|rows| 4 * rows as usize * tokens);
        let plane = self.block.scratch.view(scores + scored, latent)?;
        Ok(self
            .block
            .rounding
            .as_ref()
            .map(|rounding| (plane, rounding)))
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
        let [_, _, shared, latent, expanded, _] = routed_places(tokens);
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
        if let Some(rounding) = &self.block.rounding {
            rounding.check()?;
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
    let between = match (&up.half, &down.half) {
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
    fn every_block_layout_ends_inside_the_scratch() {
        let shapes = [PromptShape::EXACT, PromptShape::HALF];
        assert_eq!(shapes.map(work), [48_955_392, 204_210_192]);
        assert_eq!(
            [GATED_AT, RATES_AT, KEPT_AT, STREAMS_AT, TOKEN],
            [73_728, 141_696, 142_080, 154_368, 191_232]
        );
        for tokens in 1..=PromptShape::HALF.rows {
            assert_eq!(
                routed_places(tokens),
                [12_288, 17_408, 33_792, 46_080, 49_152, 61_440].map(|at| tokens * at)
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
        for tokens in 1..=PromptShape::HALF.rows {
            let [_, _, shared, _, expanded, _] = routed_places(tokens);
            let dense = tokens * (ROW_BYTES + 4 * WIDEST);
            let sparse = tokens * SPARSE_AT;
            for at in [shared, expanded, dense, sparse] {
                assert!(at >= tokens * ROW_BYTES);
                assert!(at + tokens * ROW_BYTES <= kept_at(tokens));
            }
        }
    }
}
