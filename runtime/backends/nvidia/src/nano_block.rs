// =============================================================================
// File: nano_block.rs
// Description: Coordinator Nano products over the consecutive rows of a prompt block.
// Example: let updates = products.run_rows(layer, &rows)?;
// =============================================================================

//! A block upload is `[tokens, columns]` and each matrix answers one `[tokens, rows]` plane, so a matrix
//! crosses the card once for up to eight rows. Every row has the bits of its own one-row call. A block holds
//! two rows up to those of the target's [`PromptShape`]. One row stays with the one-row calls and their scratch.
//!
//! The scratch here is one allocation of [`work`] bytes, apart from the one-row scratch. Each call places its
//! inputs and planes from the actual row count and resolves every view before the first launch.

use super::{
    GDP_ROWS, NanoFeedForward, Product, Projection, ROUTER_ROWS, ROW_BYTES, SHARED_ROWS, WIDEST,
    WIDTH, row_bytes,
};
use crate::driver::{Arg, Card, DeviceBuffer, DeviceView, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nano_prefill::{prefill_grid, prefill_product, prefill_views};
use crate::emitter::kernels::nemochonk::block::MOST_TOKENS;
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

/// FP32 bytes of one GDP token after its planes: the mixed row, the rates, the result and the gated row.
const MIXED: usize = 4 * 16896;
const RATES: usize = 4 * 96;
const RESULT: usize = 4 * 1536;
const GDP_PLANES: usize = MIXED + RATES + RESULT;
const GDP_TOKEN: usize = ROW_BYTES + GDP_PLANES + MIXED + RATES + 2 * RESULT + ROW_BYTES;

/// Scratch bytes of the widest use, a GDP block of `rows`.
pub(in crate::nano_arena) const fn work(rows: usize) -> usize {
    rows * GDP_TOKEN
}

const ROUTED_TOKEN: usize =
    3 * ROW_BYTES + 4 * (ROUTER_ROWS[0] + ROUTER_ROWS[1]) as usize + 4 * SHARED_ROWS as usize;
const _: () = assert!(2 * ROW_BYTES + 4 * WIDEST <= GDP_TOKEN);
const _: () = assert!(ROUTED_TOKEN <= GDP_TOKEN);
const _: () = assert!(
    4 * (GDP_ROWS[0] + GDP_ROWS[1] + GDP_ROWS[2]) as usize == MIXED
        && 4 * (GDP_ROWS[3] + GDP_ROWS[4]) as usize == RATES
        && 4 * GDP_ROWS[5] as usize == RESULT
);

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
    scratch: DeviceBuffer,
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
/// The caller queues mixed, rates, result and gated in that order.
pub(in crate::nano_arena) struct GdpBlock<'a> {
    pub(in crate::nano_arena) qkv: DeviceView<'a>,
    pub(in crate::nano_arena) projected: DeviceView<'a>,
    pub(in crate::nano_arena) gate: DeviceView<'a>,
    pub(in crate::nano_arena) mixed: DeviceView<'a>,
    pub(in crate::nano_arena) rates: DeviceView<'a>,
    pub(in crate::nano_arena) result: DeviceView<'a>,
    pub(in crate::nano_arena) gated: DeviceView<'a>,
}

/// Scratch offsets of a GDP block's gated rows and output rows.
fn gdp_output(tokens: usize) -> [usize; 2] {
    let gated = tokens * (ROW_BYTES + GDP_PLANES + MIXED + RATES + RESULT);
    [gated, gated + tokens * RESULT]
}

/// Scratch offsets of a routed block: its rows after the shortcuts, the router planes, the shared
/// activation and the shared output.
fn routed_places(tokens: usize) -> [usize; 4] {
    let router = 4 * (ROUTER_ROWS[0] + ROUTER_ROWS[1]) as usize;
    let mut end = 0;
    [ROW_BYTES, ROW_BYTES, router, 4 * SHARED_ROWS as usize].map(|bytes| {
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
    /// Most rows of one block on this target.
    pub(in crate::nano_arena) fn most_rows(&self) -> usize {
        self.block.rows
    }

    /// `project` for a block. Each matrix answers one `[tokens, rows]` vector, in the declared order.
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

    /// `run` for a block, `[tokens, hidden]` in and out.
    pub(in crate::nano_arena) fn run_rows(
        &mut self,
        layer: usize,
        rows: &[f32],
    ) -> Result<Vec<f32>, EngineError> {
        let (up, down) = self
            .blocks
            .get(&layer)
            .ok_or("no Nano projection for layer")?;
        let (up, down) = (from_ref(up), from_ref(down));
        let tokens = block_tokens(up, rows, self.block.rows)
            .filter(|_| !self.failed)
            .ok_or("invalid Nano feed-forward input")?;
        let arena = &self.arenas.buffers[0];
        let scratch = &self.block.scratch;
        let mid = tokens * ROW_BYTES;
        let last = mid + 4 * up[0].rows as usize * tokens;
        let up = Planes::resolve(up, arena, scratch, 0, mid, tokens)?;
        let down = Planes::resolve(down, arena, scratch, mid, last, tokens)?;
        self.failed = true;
        up.input.write(&row_bytes(rows))?;
        up.submit()?;
        down.submit()?;
        let result = down.read_one()?;
        self.failed = false;
        Ok(result)
    }

    /// `route` for a block: the router's score and latent planes, with the shared branch queued behind
    /// them. Only `shared_rows` for the same layer and row count may follow.
    pub(in crate::nano_arena) fn route_rows(
        &mut self,
        layer: usize,
        shortcuts: &[f32],
        rows: &[f32],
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
        let tokens = block_tokens(router, shortcuts, self.block.rows)
            .filter(|&tokens| {
                !self.failed
                    && block_tokens(up, rows, self.block.rows) == Some(tokens)
                    && rows.len() == tokens * WIDTH
                    && shortcuts.len() == rows.len()
                    && router.iter().map(|m| m.rows).eq(ROUTER_ROWS)
                    && up[0].rows == SHARED_ROWS
            })
            .ok_or("invalid Nano product input")?;
        let arena = &self.arenas.buffers[0];
        let scratch = &self.block.scratch;
        let [input, scores, mid, last] = routed_places(tokens);
        let router = Planes::resolve(router, arena, scratch, 0, scores, tokens)?;
        let up = Planes::resolve(up, arena, scratch, input, mid, tokens)?;
        let down = Planes::resolve(down, arena, scratch, mid, last, tokens)?;
        let inputs = scratch.view(0, scores)?;
        let mut source = row_bytes(shortcuts);
        source.extend(row_bytes(rows));
        self.failed = true;
        inputs.write(&source)?;
        router.submit()?;
        let outputs = router.read()?;
        up.submit()?;
        down.submit()?;
        self.block.staged = Some((layer, Projection::Router, tokens));
        Ok(outputs)
    }

    /// Wait for the shared branch that `route_rows` queued.
    pub(in crate::nano_arena) fn shared_rows(
        &mut self,
        layer: usize,
        tokens: usize,
    ) -> Result<Vec<f32>, EngineError> {
        if self.block.staged.take() != Some((layer, Projection::Router, tokens)) {
            return Err("unstaged Nano shared block".into());
        }
        let (_, down) = self
            .blocks
            .get(&layer)
            .ok_or("no Nano projection for layer")?;
        let [_, _, mid, last] = routed_places(tokens);
        let arena = &self.arenas.buffers[0];
        let scratch = &self.block.scratch;
        let result =
            Planes::resolve(from_ref(down), arena, scratch, mid, last, tokens)?.read_one()?;
        self.failed = false;
        Ok(result)
    }

    /// `stage_gdp` for a block. Only `finish_gdp_rows` for the same layer and row count may follow, after
    /// the caller queued the gated rows on the default stream.
    pub(in crate::nano_arena) fn stage_gdp_rows(
        &mut self,
        layer: usize,
        rows: &[f32],
    ) -> Result<GdpBlock<'_>, EngineError> {
        let matrices = self
            .projections
            .get(&(layer, Projection::Attention))
            .ok_or("missing Nano product group")?;
        let tokens = block_tokens(matrices, rows, self.block.rows)
            .filter(|&tokens| {
                !self.failed
                    && rows.len() == tokens * WIDTH
                    && matrices.iter().map(|m| m.rows).eq(GDP_ROWS)
            })
            .ok_or("invalid Nano product input")?;
        let arena = &self.arenas.buffers[0];
        let scratch = &self.block.scratch;
        let mut end = tokens * ROW_BYTES;
        let planes = Planes::resolve(matrices, arena, scratch, 0, end, tokens)?;
        let mut next = |bytes: usize| {
            let start = end;
            end += tokens * bytes;
            scratch.view(start, tokens * bytes)
        };
        let views = GdpBlock {
            qkv: next(MIXED)?,
            projected: next(RATES)?,
            gate: next(RESULT)?,
            mixed: next(MIXED)?,
            rates: next(RATES)?,
            result: next(RESULT)?,
            gated: next(RESULT)?,
        };
        self.failed = true;
        planes.input.write(&row_bytes(rows))?;
        planes.submit()?;
        self.block.staged = Some((layer, Projection::Attention, tokens));
        Ok(views)
    }

    /// Project the gated rows of a staged GDP block, the block's only wait. A nonfinite value anywhere in
    /// the staged chain reaches these rows and is refused here.
    pub(in crate::nano_arena) fn finish_gdp_rows(
        &mut self,
        layer: usize,
        tokens: usize,
    ) -> Result<Vec<f32>, EngineError> {
        if self.block.staged.take() != Some((layer, Projection::Attention, tokens)) {
            return Err("unstaged Nano GDP block".into());
        }
        let matrices = self
            .projections
            .get(&(layer, Projection::Output))
            .filter(|m| m.len() == 1 && m[0].columns == GDP_ROWS[5])
            .ok_or("missing Nano product group")?;
        let arena = &self.arenas.buffers[0];
        let [gated, out] = gdp_output(tokens);
        let planes = Planes::resolve(matrices, arena, &self.block.scratch, gated, out, tokens)?;
        planes.submit()?;
        let rows = planes.read_one()?;
        self.failed = false;
        Ok(rows)
    }

    /// Row `row` of the block scratch, where token lookups gather a block's embeddings.
    pub(in crate::nano_arena) fn block_row(
        &self,
        row: usize,
    ) -> Result<DeviceView<'_>, EngineError> {
        if self.failed || row >= self.block.rows {
            return Err("invalid Nano block row".into());
        }
        Ok(self.block.scratch.view(row * ROW_BYTES, ROW_BYTES)?)
    }

    /// Wait for the first `rows` rows of the block scratch.
    pub(in crate::nano_arena) fn block_rows(&self, rows: usize) -> Result<Vec<f32>, EngineError> {
        if self.failed || !(1..=self.block.rows).contains(&rows) {
            return Err("invalid Nano block rows".into());
        }
        let mut bytes = vec![0; rows * ROW_BYTES];
        self.block.scratch.view(0, bytes.len())?.read(&mut bytes)?;
        let words = bytes.as_chunks::<4>().0;
        Ok(words.iter().map(|b| f32::from_le_bytes(*b)).collect())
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
            [2_863_104, 11_452_416]
        );
        for tokens in 2..=PromptShape::WHOLE.rows {
            let [input, scores, mid, last] = routed_places(tokens);
            assert_eq!(
                [input, scores],
                [tokens * ROW_BYTES, 2 * tokens * ROW_BYTES]
            );
            assert_eq!(mid - scores, tokens * 5120);
            assert_eq!(last - mid, tokens * 16384);
            assert!(last + tokens * ROW_BYTES <= work(tokens));
            let [gated, out] = gdp_output(tokens);
            assert_eq!(out - gated, tokens * RESULT);
            assert_eq!(out + tokens * ROW_BYTES, work(tokens));
        }
    }
}
