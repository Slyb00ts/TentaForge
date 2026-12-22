// =============================================================================
// File: nano_block.rs
// Description: Coordinator Nano products over the consecutive rows of a prompt block.
// Example: let at = products.dense_rows(layer, tokens)?;
// =============================================================================

//! A matrix reads `[tokens, columns]` and answers one `[tokens, rows]` plane, so it crosses the card once for
//! up to eight rows. Every row has the bits of its own one-row call. A block holds two rows up to those of the
//! target's [`PromptShape`]. One row stays with the one-row calls and their scratch.
//!
//! The scratch here is one allocation of [`work`] bytes, apart from the one-row scratch. The residual streams
//! of the block stay at its end, and the rows that they leave for the next operator at its start. An operator
//! reads its rows there and answers where its update lies, unread. That place is the start itself or clear of
//! the rows, because the next rows go there while the update is read. Each call places its planes from the
//! actual row count and resolves every view before the first launch.

use super::{
    GDP_ROWS, INDEX_WEIGHTS, LATENT_ROW, NanoFeedForward, Product, Projection, ROUTER_ROWS, ROW_AT,
    ROW_BYTES, SHARED_ROWS, SPARSE_ROWS, WEIGHTS_AT, WIDEST, WIDTH, row_bytes, shaped,
};
use crate::driver::{Arg, CLASS_GRANULE, Card, DeviceBuffer, DeviceView, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nano_prefill::{prefill_grid, prefill_product, prefill_views};
use crate::emitter::kernels::nemochonk::block::MOST_TOKENS;
use crate::emitter::kernels::nemochonk::residual::NANO_PACKET_BYTES;
use crate::engine::EngineError;
use crate::kernel::{LaunchConfig, Target};
use crate::nano_sparse::prediction::SPARSE_QUERY_LANES;
use std::slice::from_ref;
use std::sync::Arc;

/// How a target cuts its prompts. The cut bounds memory and waits, and never a row's bits.
#[derive(Clone, Copy)]
pub(in crate::nano_arena) struct PromptShape {
    /// Most rows of one block.
    pub(in crate::nano_arena) rows: usize,
    /// Rows of a block whose sparse attention shares its uploads and waits.
    pub(in crate::nano_arena) lanes: usize,
}

impl PromptShape {
    /// Every matrix stays on its card, so a wider block spreads each read and each wait over more rows.
    pub(in crate::nano_arena) const WHOLE: Self = Self {
        rows: MOST_TOKENS,
        lanes: SPARSE_QUERY_LANES,
    };
    /// The rows of one block share the expert slots, and the scratch competes with them for the card.
    pub(in crate::nano_arena) const CACHED: Self = Self { rows: 16, lanes: 1 };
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

/// Scratch bytes of a block of `rows`.
pub(in crate::nano_arena) const fn work(rows: usize) -> usize {
    rows * TOKEN
}

/// The scratch is charged as six granules for a whole target and as two for a cached one.
const _: () = assert!(
    (work(PromptShape::WHOLE.rows) as u64).div_ceil(CLASS_GRANULE) == 6
        && (work(PromptShape::CACHED.rows) as u64).div_ceil(CLASS_GRANULE) == 2
);

/// Scratch offset of the router's rows of a block.
pub(super) const fn kept_at(tokens: usize) -> usize {
    tokens * KEPT_AT
}

// Behind the rows of one token: both dense planes, and the merged sparse row with its projection.
const _: () = assert!(2 * ROW_BYTES + 4 * WIDEST <= KEPT_AT);
const _: () = assert!(WEIGHTS_AT + 4 * INDEX_WEIGHTS as usize <= KEPT_AT);
const _: () = assert!(4 * SPARSE_ROWS[0] as usize + ROW_BYTES <= KEPT_AT);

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

/// The block scratch and the staged call, if one is queued and unread.
pub(super) struct Block {
    pub(super) scratch: DeviceBuffer,
    /// Most rows of one block, which the scratch was allocated for.
    rows: usize,
    staged: Option<(usize, Projection, usize)>,
}

impl Block {
    pub(super) fn new(card: &Arc<Card>, rows: usize) -> Result<Self, EngineError> {
        Ok(Self {
            scratch: card.alloc(work(rows))?,
            rows,
            staged: None,
        })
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
    /// The query, key, value and index planes.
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

struct Job<'a> {
    program: &'a LoadedKernel,
    launch: LaunchConfig,
    weights: DeviceView<'a>,
    output: DeviceView<'a>,
    rows: u32,
}

/// Matrices that read one input block and write consecutive planes.
struct Planes<'a> {
    jobs: Vec<Job<'a>>,
    input: DeviceView<'a>,
    output: DeviceView<'a>,
    scratch: &'a DeviceBuffer,
    tokens: usize,
}

impl<'a> Planes<'a> {
    /// Resolve every view and launch before the first one is queued. Offsets are scratch bytes.
    fn resolve(
        matrices: &'a [Product],
        arena: &'a DeviceBuffer,
        scratch: &'a DeviceBuffer,
        input: usize,
        start: usize,
        tokens: usize,
    ) -> Result<Self, EngineError> {
        let invalid = || EngineError::from("invalid Nano block product");
        let columns = matrices.first().ok_or_else(invalid)?.columns;
        let count = u32::try_from(tokens).map_err(|_| invalid())?;
        let tile = TOKENS
            .iter()
            .position(|&t| t <= count)
            .ok_or_else(invalid)?;
        let input = scratch.view(input, 4 * columns as usize * tokens)?;
        let mut end = start;
        let mut jobs = Vec::with_capacity(matrices.len());
        for matrix in matrices {
            let weights = arena.view(matrix.start, matrix.bytes)?;
            let len = 4 * matrix.rows as usize * tokens;
            let output = scratch.view(end, len)?;
            let views = [&weights, &input, &output].map(|v| (v.address(), v.len() as u64));
            let launch = prefill_grid(
                matrix.code,
                columns,
                [matrix.rows, count],
                views.map(|(_, bytes)| bytes),
            )
            .filter(|_| matrix.columns == columns && prefill_views(matrix.code, views))
            .ok_or_else(invalid)?;
            let program = &matrix.block.as_ref().ok_or_else(invalid)?[tile];
            jobs.push(Job {
                program,
                launch,
                weights,
                output,
                rows: matrix.rows,
            });
            end += len;
        }
        Ok(Self {
            jobs,
            input,
            output: scratch.view(start, end - start)?,
            scratch,
            tokens,
        })
    }

    /// Queue every matrix on the default stream. A refused launch waits for the work already queued.
    fn submit(&self) -> Result<(), EngineError> {
        for job in &self.jobs {
            let args = [
                Arg::View(&job.weights),
                Arg::View(&self.input),
                Arg::View(&job.output),
                Arg::U32(job.rows),
                Arg::U32(self.tokens as u32),
            ];
            if let Err(e) = job.program.launch(&job.launch, &args, None) {
                self.scratch.card().synchronize()?;
                return Err(EngineError(e.to_string()));
            }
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

/// The token count of a block of at most `most` rows that these matrices accept.
fn block_tokens(matrices: &[Product], rows: &[f32], most: usize) -> Option<usize> {
    let columns = matrices.first()?.columns as usize;
    let tokens = rows.len().checked_div(columns)?;
    (rows.len() == tokens * columns
        && (2..=most).contains(&tokens)
        && rows.iter().all(|v| v.is_finite()))
    .then_some(tokens)
}

impl NanoFeedForward {
    /// Whether a block of `tokens` rows may be queued.
    pub(in crate::nano_arena) fn admits(&self, tokens: usize) -> bool {
        !self.failed && (2..=self.block.rows).contains(&tokens)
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
        let tokens = block_tokens(matrices, rows, self.block.rows)
            .filter(|_| !self.failed)
            .ok_or("invalid Nano product input")?;
        let source = row_bytes(rows);
        let arena = &self.arenas.buffers[0];
        let planes = Planes::resolve(
            matrices,
            arena,
            &self.block.scratch,
            0,
            source.len(),
            tokens,
        )?;
        self.failed = true;
        planes.input.write(&source)?;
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
        let (up, down) = self
            .blocks
            .get(&layer)
            .filter(|(up, _)| self.admits(tokens) && up.rows as usize <= WIDEST)
            .ok_or("invalid Nano feed-forward block")?;
        let arena = &self.arenas.buffers[0];
        let scratch = &self.block.scratch;
        let mid = tokens * ROW_BYTES;
        let last = mid + 4 * up.rows as usize * tokens;
        let up = Planes::resolve(from_ref(up), arena, scratch, ROW_AT, mid, tokens)?;
        let down = Planes::resolve(from_ref(down), arena, scratch, mid, last, tokens)?;
        self.failed = true;
        up.submit()?;
        down.submit()?;
        self.failed = false;
        Ok(last)
    }

    /// `route` for a block: the router's score and latent planes, with the shared branch queued behind
    /// them. Only `expand_rows` for the same layer and row count may follow.
    pub(in crate::nano_arena) fn route_rows(
        &mut self,
        layer: usize,
        tokens: usize,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let router = self
            .projections
            .get(&(layer, Projection::Router))
            .filter(|m| shaped(m, WIDTH, &ROUTER_ROWS))
            .ok_or("missing Nano product group")?;
        let (up, down) = self
            .blocks
            .get(&layer)
            .filter(|(up, _)| self.admits(tokens) && up.rows == SHARED_ROWS)
            .ok_or("invalid Nano routed block")?;
        let arena = &self.arenas.buffers[0];
        let scratch = &self.block.scratch;
        let [scores, mid, last, ..] = routed_places(tokens);
        let router = Planes::resolve(router, arena, scratch, kept_at(tokens), scores, tokens)?;
        let up = Planes::resolve(from_ref(up), arena, scratch, ROW_AT, mid, tokens)?;
        let down = Planes::resolve(from_ref(down), arena, scratch, mid, last, tokens)?;
        self.failed = true;
        router.submit()?;
        let outputs = router.read()?;
        up.submit()?;
        down.submit()?;
        self.block.staged = Some((layer, Projection::Router, tokens));
        Ok(outputs)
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
        let scratch = &self.block.scratch;
        let [_, _, shared, latent, expanded, _] = routed_places(tokens);
        Planes::resolve(matrices, arena, scratch, latent, expanded, tokens)?.submit()?;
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
        let planes = Planes::resolve(matrices, arena, scratch, ROW_AT, tokens * QKV_AT, tokens)?;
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
        let scratch = &self.block.scratch;
        let gated = tokens * GATED_AT;
        Planes::resolve(matrices, arena, scratch, gated, ROW_AT, tokens)?.submit()?;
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
        let scratch = &self.block.scratch;
        let [planes, last] = [ROW_BYTES, WEIGHTS_AT].map(|at| tokens * at);
        let rows = Planes::resolve(rows, arena, scratch, ROW_AT, planes, tokens)?;
        let weights = Planes::resolve(weights, arena, scratch, ROW_AT, last, tokens)?;
        self.failed = true;
        rows.submit()?;
        if select {
            weights.submit()?;
        }
        let planes = rows.read()?;
        let weights = select.then(|| weights.read_one()).transpose()?;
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
        rows: &[f32],
    ) -> Result<usize, EngineError> {
        let matrices = self
            .projections
            .get(&(layer, Projection::Output))
            .filter(|m| shaped(m, SPARSE_ROWS[0] as usize, &[WIDTH as u32]))
            .ok_or("missing Nano product group")?;
        let tokens = block_tokens(matrices, rows, self.block.rows)
            .filter(|_| !self.failed)
            .ok_or("invalid Nano product input")?;
        let source = row_bytes(rows);
        let arena = &self.arenas.buffers[0];
        let scratch = &self.block.scratch;
        let planes = Planes::resolve(matrices, arena, scratch, 0, source.len(), tokens)?;
        self.failed = true;
        planes.input.write(&source)?;
        planes.submit()?;
        self.failed = false;
        Ok(source.len())
    }

    /// Row `row` of the block scratch, where token lookups gather a block's embeddings.
    pub(in crate::nano_arena) fn block_row(
        &self,
        row: usize,
    ) -> Result<DeviceView<'_>, EngineError> {
        if self.failed || row >= self.block.rows {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_block_layout_ends_inside_the_scratch() {
        let shapes = [PromptShape::CACHED, PromptShape::WHOLE];
        assert_eq!(
            shapes.map(|shape| work(shape.rows)),
            [3_059_712, 12_238_848]
        );
        assert_eq!(
            [GATED_AT, RATES_AT, KEPT_AT, STREAMS_AT, TOKEN],
            [73_728, 141_696, 142_080, 154_368, 191_232]
        );
        for tokens in 2..=PromptShape::WHOLE.rows {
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
        for tokens in 2..=PromptShape::WHOLE.rows {
            let [_, _, shared, _, expanded, _] = routed_places(tokens);
            let dense = tokens * (ROW_BYTES + 4 * WIDEST);
            let sparse = tokens * 4 * SPARSE_ROWS[0] as usize;
            for at in [shared, expanded, dense, sparse] {
                assert!(at >= tokens * ROW_BYTES);
                assert!(at + tokens * ROW_BYTES <= kept_at(tokens));
            }
        }
    }
}
