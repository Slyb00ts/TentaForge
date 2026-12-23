// =============================================================================
// File: nano/turns.rs
// Description: What a NemoChonk Nano pass decides on the device, a dispatch a call: the routes, the experts' job lists and
//              their sums, the sparse blocks' cache rows, their index and picks, and their attention.
// Example: let job = turns.route(rows, scores, [order, weights, counts, status], &routed.bias, site)?;
// =============================================================================

//! The numbers are `f32`: sums over a SIMD group are the butterfly at distances 16, 8, 4, 2 and 1, and every other sum
//! runs over its channels or positions in order. The exact pass takes the same decisions on the host from the same
//! scores, its attention in binary64.

use crate::device::{
    MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline, MetalView,
};
use crate::error::MetalError;
use crate::nano_price::{
    CHANNELS, EXPERTS, EXTENT_BYTES, INDEX, INDEX_PLANE_BYTES, INDEX_SIDES, LATENT_CHANNELS, LIMIT,
    LISTED, MODEL_WIDTH, ROUTE_PICKS, SIDE_WIDTH, SIDES, SPARSE_BLOCKS, TILE_WORDS, WAVE, WIDE,
    index_at, plane_at,
};

use super::rows::{admit_rows, hold};
use super::words;

/// What a pick's sigmoid is scaled by over the sum of its row's ten.
const SCALE: f32 = tenta_execution_artifact::NEMOCHONK_EXPERT_SCALE;
/// Matrix rows of a listed tile's threadgroup, and the bytes of a grid's three words.
const TALL: usize = 64;
const GRID: usize = 12;
/// Heads one threadgroup attends for, and its threads, which score as many positions a turn.
const HEADS: usize = 8;
const TURN_THREADS: usize = 128;
/// Four channels a thread of the sums a threadgroup joins.
const JOINED: usize = 256;
/// The channels of a row's query, and of its answer.
const ROW: usize = SIDES * SIDE_WIDTH;
/// Positions a threadgroup scores for the index, and the rows it scores them for.
const SCORED: usize = 128;
const ASKING: usize = 4;

/// The four grids [`NanoTurns::start`] writes, by the byte they begin at: an up and a down projection's, each in tiles of
/// thirty-two jobs, then of sixteen.
pub(super) const GRIDS: [[usize; 2]; 2] = [[0, GRID], [2 * GRID, 3 * GRID]];

/// **Which products read a pass's rows**: a prompt's go to the matrix units in FP16, a decode row to the exact products
/// in `f32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RowKind {
    Prompt,
    Decode,
}

/// The compiled kernels of one load.
pub(super) struct NanoTurns {
    /// By [`RowKind`].
    route: [MetalPipeline; 2],
    start: MetalPipeline,
    lay: MetalPipeline,
    merge: MetalPipeline,
    cache: MetalPipeline,
    norm: MetalPipeline,
    score: MetalPipeline,
    pick: MetalPipeline,
    /// A prompt's attention over every position a row sees, and over those picked for it.
    attend: [MetalPipeline; 2],
    /// A decode row's, in the same order: a turn's scores and its sums, then every turn's together.
    weigh: [MetalPipeline; 2],
    gather: [MetalPipeline; 2],
    join: MetalPipeline,
}

/// The rows of a pass over a sparse block's extents.
#[derive(Clone, Copy, Debug)]
pub(super) struct PassSpan {
    pub(super) base: usize,
    pub(super) rows: usize,
}

impl PassSpan {
    /// Turns of [`TURN_THREADS`] positions its last row attends in.
    fn turns(self) -> usize {
        self.end().min(LIMIT).div_ceil(TURN_THREADS)
    }

    /// The words of a decode pass's attention.
    fn parts<'a>(self, block: usize, site: u32) -> MetalBinding<'a> {
        let words = [self.base, plane_at(block), self.turns()].map(|word| word as u32);
        MetalBinding::Inline(super::words(words.into_iter().chain([site])))
    }

    pub(super) const fn end(self) -> usize {
        self.base + self.rows
    }

    /// **The index's waves**: the extents each scores, in order. A row may see less than its wave holds.
    pub(super) fn waves(self) -> impl Iterator<Item = std::ops::Range<usize>> {
        let extents = self.end().div_ceil(LIMIT);
        (0..extents)
            .step_by(WAVE)
            .map(move |first| first..(first + WAVE).min(extents))
    }
}

impl NanoTurns {
    /// # Errors
    ///
    /// A device that compiles no such kernel, or not at the threads its groups have.
    pub(super) fn compile(device: &MetalDevice) -> Result<Self, MetalError> {
        let library = device.compile(concat!(
            include_str!("../nano_math.metal"),
            "\n",
            include_str!("../nano_turns.metal")
        ))?;
        let kernel = |name: &str, threads: usize, constants: &[u32]| {
            let pipeline = device.pipeline_with(&library, name, constants)?;
            let maximum = pipeline.max_threads_per_threadgroup();
            if maximum < threads {
                return Err(MetalError::InvalidThreadgroup {
                    requested: threads,
                    maximum,
                });
            }
            Ok(pipeline)
        };
        Ok(Self {
            route: [
                kernel("nano_route_rows", 32, &[0, 0])?,
                kernel("nano_route_rows", 32, &[0, 1])?,
            ],
            start: kernel("nano_start_jobs", 1, &[])?,
            lay: kernel("nano_lay_jobs", 32, &[])?,
            merge: kernel("nano_merge_rows", 256, &[])?,
            cache: kernel("nano_cache_rows", 32, &[])?,
            norm: kernel("nano_norm_rows", 32, &[])?,
            score: kernel("nano_score_rows", SCORED, &[])?,
            pick: kernel("nano_pick_rows", 256, &[])?,
            attend: [
                kernel("nano_attend_rows", TURN_THREADS, &[0])?,
                kernel("nano_attend_rows", TURN_THREADS, &[1])?,
            ],
            weigh: [
                kernel("nano_weigh_turns", TURN_THREADS, &[0])?,
                kernel("nano_weigh_turns", TURN_THREADS, &[1])?,
            ],
            gather: [
                kernel("nano_gather_turns", TURN_THREADS, &[0])?,
                kernel("nano_gather_turns", TURN_THREADS, &[1])?,
            ],
            join: kernel("nano_join_turns", JOINED, &[])?,
        })
    }

    /// **Every row's ten experts and their weights.** A prompt's experts lie in `order`, and the count of each one's jobs is
    /// added to `counts`; a decode row's are the tiles of [`super::products::Run::single`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn route<'a>(
        &'a self,
        rows: usize,
        scores: &'a MetalBuffer,
        [order, weights, counts, status]: [&'a mut MetalBuffer; 4],
        bias: &[f32],
        site: u32,
        kind: RowKind,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_route_rows";
        admit_rows(NAME, rows)?;
        let words_a_pick = match kind {
            RowKind::Prompt => 1,
            RowKind::Decode => TILE_WORDS,
        };
        hold(
            NAME,
            &[
                ("scores", scores.byte_len(), rows * EXPERTS * 4),
                (
                    "order",
                    order.byte_len(),
                    rows * ROUTE_PICKS * words_a_pick * 4,
                ),
                ("weights", weights.byte_len(), rows * ROUTE_PICKS * 4),
                ("counts", counts.byte_len(), EXPERTS * 4),
                ("bias", bias.len(), EXPERTS),
            ],
        )?;
        let bias = bias.iter().map(|value| value.to_bits());
        Ok(MetalDispatch::checked(
            &self.route[kind as usize],
            vec![
                MetalBinding::Read(scores),
                MetalBinding::Write(order),
                MetalBinding::Write(weights),
                MetalBinding::Write(counts),
                MetalBinding::Write(status),
                MetalBinding::Inline(words(bias.chain([SCALE.to_bits(), site]))),
            ],
            [rows, 1, 1],
            [32, 1, 1],
        ))
    }

    /// **Where every expert's jobs begin, their tiles and the grids that answer them** ([`GRIDS`]).
    pub(super) fn start<'a>(
        &'a self,
        counts: &'a MetalBuffer,
        [starts, tiles, grids]: [&'a mut MetalBuffer; 3],
    ) -> Result<MetalDispatch<'a>, MetalError> {
        hold(
            "nano_start_jobs",
            &[
                ("counts", counts.byte_len(), EXPERTS * 4),
                ("starts", starts.byte_len(), EXPERTS * 4),
                ("tiles", tiles.byte_len(), 2 * LISTED * 12),
                ("grids", grids.byte_len(), 4 * GRID),
            ],
        )?;
        let across = [LISTED, WIDE / TALL, LATENT_CHANNELS / TALL].map(|word| word as u32);
        Ok(MetalDispatch::checked(
            &self.start,
            vec![
                MetalBinding::Read(counts),
                MetalBinding::Write(starts),
                MetalBinding::Write(tiles),
                MetalBinding::Write(grids),
                MetalBinding::Inline(words(across)),
            ],
            [1, 1, 1],
            [1, 1, 1],
        ))
    }

    /// **Every job's input behind the others of its expert**, and where it lies. `counts` goes back to zero.
    pub(super) fn lay<'a>(
        &'a self,
        rows: usize,
        [order, starts, latent]: [&'a MetalBuffer; 3],
        [counts, inputs, places, status]: [&'a mut MetalBuffer; 4],
        site: u32,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_lay_jobs";
        admit_rows(NAME, rows)?;
        let jobs = rows * ROUTE_PICKS;
        hold(
            NAME,
            &[
                ("order", order.byte_len(), jobs * 4),
                ("starts", starts.byte_len(), EXPERTS * 4),
                ("latent", latent.byte_len(), rows * LATENT_CHANNELS * 4),
                ("counts", counts.byte_len(), EXPERTS * 4),
                ("inputs", inputs.byte_len(), jobs * LATENT_CHANNELS * 2),
                ("places", places.byte_len(), jobs * 4),
            ],
        )?;
        Ok(MetalDispatch::checked(
            &self.lay,
            vec![
                MetalBinding::Read(order),
                MetalBinding::Read(starts),
                MetalBinding::Write(counts),
                MetalBinding::Read(latent),
                MetalBinding::Write(inputs),
                MetalBinding::Write(places),
                MetalBinding::Write(status),
                MetalBinding::Inline(words([site])),
            ],
            [jobs, 1, 1],
            [32, 1, 1],
        ))
    }

    /// **A row's ten answers summed in its pick order**, normalized and gained, in FP16.
    pub(super) fn merge<'a>(
        &'a self,
        rows: usize,
        [reduced, places, weights]: [&'a MetalBuffer; 3],
        gain: MetalView<'a>,
        [merged, status]: [&'a mut MetalBuffer; 2],
        site: u32,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_merge_rows";
        admit_rows(NAME, rows)?;
        let jobs = rows * ROUTE_PICKS;
        hold(
            NAME,
            &[
                ("reduced", reduced.byte_len(), jobs * LATENT_CHANNELS * 4),
                ("places", places.byte_len(), jobs * 4),
                ("weights", weights.byte_len(), jobs * 4),
                ("gain", gain.byte_len(), LATENT_CHANNELS * 4),
                ("merged", merged.byte_len(), rows * LATENT_CHANNELS * 2),
            ],
        )?;
        Ok(MetalDispatch::checked(
            &self.merge,
            vec![
                MetalBinding::Read(reduced),
                MetalBinding::Read(places),
                MetalBinding::Read(weights),
                MetalBinding::ReadAt(gain),
                MetalBinding::Write(merged),
                MetalBinding::Write(status),
                MetalBinding::Inline(words([site])),
            ],
            [rows, 1, 1],
            [256, 1, 1],
        ))
    }

    /// **Stores the codes of the rows of `span`** in `extent`, which holds all of them, as sparse block `block`'s. `norm`
    /// is its index's gain, then its bias.
    pub(super) fn cache<'a>(
        &'a self,
        span: PassSpan,
        [keys, values, index]: [&'a MetalBuffer; 3],
        (extent, block): (&'a mut MetalBuffer, usize),
        norm: &[Vec<f64>; 2],
        status: &'a mut MetalBuffer,
        site: u32,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_cache_rows";
        let rows = span.rows;
        admit_rows(NAME, rows)?;
        let position = span.base % LIMIT;
        hold(
            NAME,
            &[
                ("keys", keys.byte_len(), rows * SIDE_WIDTH * 4),
                ("values", values.byte_len(), rows * SIDE_WIDTH * 4),
                ("index", index.byte_len(), rows * INDEX * 4),
                ("extent", extent.byte_len(), EXTENT_BYTES),
                ("positions", LIMIT, position + rows),
                ("blocks", SPARSE_BLOCKS, block + 1),
                ("gain", norm[0].len(), INDEX),
                ("bias", norm[1].len(), INDEX),
            ],
        )?;
        let norm = norm.iter().flatten().map(|&value| (value as f32).to_bits());
        let places = [position, plane_at(block), index_at(block)].map(|word| word as u32);
        Ok(MetalDispatch::checked(
            &self.cache,
            vec![
                MetalBinding::Read(keys),
                MetalBinding::Read(values),
                MetalBinding::Read(index),
                MetalBinding::Write(extent),
                MetalBinding::Write(status),
                MetalBinding::Inline(words(norm.chain(places).chain([site]))),
            ],
            [rows, 1, 1],
            [32, 1, 1],
        ))
    }

    /// **The index's norm of every row**: `norms` holds each sparse block's gain and bias behind one another.
    pub(super) fn norm<'a>(
        &'a self,
        rows: usize,
        input: &'a MetalBuffer,
        (norms, block): (&'a MetalBuffer, usize),
        normed: &'a mut MetalBuffer,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_norm_rows";
        const ROW: usize = MODEL_WIDTH * 4;
        admit_rows(NAME, rows)?;
        hold(
            NAME,
            &[
                ("rows", input.byte_len(), rows * ROW),
                ("normed", normed.byte_len(), rows * ROW),
            ],
        )?;
        Ok(MetalDispatch::checked(
            &self.norm,
            vec![
                MetalBinding::Read(input),
                MetalBinding::ReadAt(MetalView::new(norms, 2 * block * ROW, ROW)?),
                MetalBinding::ReadAt(MetalView::new(norms, (2 * block + 1) * ROW, ROW)?),
                MetalBinding::Write(normed),
            ],
            [rows, 1, 1],
            [32, 1, 1],
        ))
    }

    /// **The index scores of the rows of `span`** over extent `at` of the seat, the `place`th of its wave.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn score<'a>(
        &'a self,
        span: PassSpan,
        (extent, block): (&'a MetalBuffer, usize),
        [query, gate]: [&'a MetalBuffer; 2],
        scores: &'a mut MetalBuffer,
        at: usize,
        place: usize,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_score_rows";
        admit_rows(NAME, span.rows)?;
        let start = at * LIMIT;
        let count = span.end().saturating_sub(start).min(LIMIT);
        let column = (1 + place) * LIMIT;
        hold(
            NAME,
            &[
                (
                    "query",
                    query.byte_len(),
                    span.rows * INDEX_SIDES * INDEX * 4,
                ),
                ("gate", gate.byte_len(), span.rows * INDEX_SIDES * 4),
                (
                    "scores",
                    scores.byte_len(),
                    span.rows * (1 + WAVE) * LIMIT * 4,
                ),
                ("columns", (1 + WAVE) * LIMIT, column + LIMIT),
                ("positions", count, 1),
                ("blocks", SPARSE_BLOCKS, block + 1),
            ],
        )?;
        let args = [span.base, span.rows, start, count, column].map(|word| word as u32);
        let index = MetalView::new(extent, index_at(block), INDEX_PLANE_BYTES)?;
        Ok(MetalDispatch::checked(
            &self.score,
            vec![
                MetalBinding::ReadAt(index),
                MetalBinding::Read(query),
                MetalBinding::Read(gate),
                MetalBinding::Write(scores),
                MetalBinding::Inline(words(args)),
            ],
            [count.div_ceil(SCORED), span.rows.div_ceil(ASKING), 1],
            [SCORED, 1, 1],
        ))
    }

    /// **A wave merged into the best positions of the rows of `span`**: `wave` is its extents ([`PassSpan::waves`]).
    pub(super) fn pick<'a>(
        &'a self,
        span: PassSpan,
        wave: &std::ops::Range<usize>,
        [scores, picked, status]: [&'a mut MetalBuffer; 3],
        site: u32,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_pick_rows";
        admit_rows(NAME, span.rows)?;
        let start = wave.start * LIMIT;
        // the first wave alone gives every row its positions
        let least = if start == 0 { span.base + 1 } else { LIMIT };
        hold(
            NAME,
            &[
                (
                    "scores",
                    scores.byte_len(),
                    span.rows * (1 + WAVE) * LIMIT * 4,
                ),
                ("picked", picked.byte_len(), span.rows * LIMIT * 4),
                ("wave", WAVE, wave.len()),
                ("positions", least, LIMIT),
            ],
        )?;
        let args = [span.base, start, wave.len() * LIMIT, usize::from(start > 0)];
        let args = args.map(|word| word as u32);
        Ok(MetalDispatch::checked(
            &self.pick,
            vec![
                MetalBinding::Write(scores),
                MetalBinding::Write(picked),
                MetalBinding::Write(status),
                MetalBinding::Inline(words(args.into_iter().chain([site]))),
            ],
            [span.rows, 1, 1],
            [256, 1, 1],
        ))
    }

    /// The extents a pass attends over, by address, where it may: past [`LIMIT`] every row's positions are picked.
    fn places<'a>(
        name: &'static str,
        span: PassSpan,
        extents: Vec<&'a mut MetalBuffer>,
        listed: bool,
    ) -> Result<MetalBinding<'a>, MetalError> {
        let held = crate::nano_price::extents(span.end());
        hold(name, &[("extents", extents.len(), held)])?;
        if !listed && span.end() > LIMIT {
            return Err(MetalError::InvalidShape {
                kernel: name,
                reason: format!("{} positions with none picked", span.end()),
            });
        }
        MetalBinding::places(extents).ok_or_else(|| MetalError::InvalidShape {
            kernel: name,
            reason: format!("{held} extents by address"),
        })
    }

    /// **A prompt's rows of `span` attend** to every position up to their own, or to those `picked` for them, in FP16.
    pub(super) fn attend<'a>(
        &'a self,
        span: PassSpan,
        [query, picked]: [&'a MetalBuffer; 2],
        (extents, block): (Vec<&'a mut MetalBuffer>, usize),
        listed: bool,
        [out, status]: [&'a mut MetalBuffer; 2],
        site: u32,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_attend_rows";
        admit_rows(NAME, span.rows)?;
        hold(
            NAME,
            &[
                ("query", query.byte_len(), span.rows * ROW * 4),
                ("picked", picked.byte_len(), span.rows * LIMIT * 4),
                ("out", out.byte_len(), span.rows * ROW * 2),
                ("blocks", SPARSE_BLOCKS, block + 1),
            ],
        )?;
        Ok(MetalDispatch::checked(
            &self.attend[usize::from(listed)],
            vec![
                MetalBinding::Read(query),
                Self::places(NAME, span, extents, listed)?,
                MetalBinding::Read(picked),
                MetalBinding::Write(out),
                MetalBinding::Write(status),
                MetalBinding::Inline(words([span.base as u32, plane_at(block) as u32, site])),
            ],
            [SIDES / HEADS, span.rows, 1],
            [TURN_THREADS, 1, 1],
        ))
    }

    /// **Every head's scores of a decode pass**, a turn of positions a threadgroup, and the best of each turn.
    pub(super) fn weigh<'a>(
        &'a self,
        span: PassSpan,
        [query, picked]: [&'a MetalBuffer; 2],
        (extents, block): (Vec<&'a mut MetalBuffer>, usize),
        listed: bool,
        scores: &'a mut MetalBuffer,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_weigh_turns";
        admit_rows(NAME, span.rows)?;
        let turns = span.turns();
        hold(
            NAME,
            &[
                ("query", query.byte_len(), span.rows * ROW * 4),
                ("picked", picked.byte_len(), span.rows * LIMIT * 4),
                (
                    "scores",
                    scores.byte_len(),
                    span.rows * turns * SIDES * (TURN_THREADS + 1) * 4,
                ),
                ("blocks", SPARSE_BLOCKS, block + 1),
            ],
        )?;
        Ok(MetalDispatch::checked(
            &self.weigh[usize::from(listed)],
            vec![
                MetalBinding::Read(query),
                Self::places(NAME, span, extents, listed)?,
                MetalBinding::Read(picked),
                MetalBinding::Write(scores),
                span.parts(block, 0),
            ],
            [SIDES / HEADS * turns, span.rows, 1],
            [TURN_THREADS, 1, 1],
        ))
    }

    /// **Every turn's sums** against the best score of its row and head, and what the turn's shares come to.
    pub(super) fn gather<'a>(
        &'a self,
        span: PassSpan,
        [scores, picked]: [&'a MetalBuffer; 2],
        (extents, block): (Vec<&'a mut MetalBuffer>, usize),
        listed: bool,
        sums: &'a mut MetalBuffer,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_gather_turns";
        admit_rows(NAME, span.rows)?;
        let turns = span.turns();
        hold(
            NAME,
            &[
                (
                    "scores",
                    scores.byte_len(),
                    span.rows * turns * SIDES * (TURN_THREADS + 1) * 4,
                ),
                ("picked", picked.byte_len(), span.rows * LIMIT * 4),
                (
                    "sums",
                    sums.byte_len(),
                    span.rows * turns * SIDES * (SIDE_WIDTH + 1) * 4,
                ),
                ("blocks", SPARSE_BLOCKS, block + 1),
            ],
        )?;
        Ok(MetalDispatch::checked(
            &self.gather[usize::from(listed)],
            vec![
                MetalBinding::Read(scores),
                Self::places(NAME, span, extents, listed)?,
                MetalBinding::Read(picked),
                MetalBinding::Write(sums),
                span.parts(block, 0),
            ],
            [2 * turns, span.rows, 1],
            [TURN_THREADS, 1, 1],
        ))
    }

    /// **A decode pass's answers**: its turns' sums in order over their shares, in `f32`.
    pub(super) fn join<'a>(
        &'a self,
        span: PassSpan,
        sums: &'a MetalBuffer,
        [out, status]: [&'a mut MetalBuffer; 2],
        site: u32,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_join_turns";
        admit_rows(NAME, span.rows)?;
        hold(
            NAME,
            &[
                (
                    "sums",
                    sums.byte_len(),
                    span.rows * span.turns() * SIDES * (SIDE_WIDTH + 1) * 4,
                ),
                ("out", out.byte_len(), span.rows * ROW * 4),
            ],
        )?;
        Ok(MetalDispatch::checked(
            &self.join,
            vec![
                MetalBinding::Read(sums),
                MetalBinding::Write(out),
                MetalBinding::Write(status),
                span.parts(0, site),
            ],
            [ROW / 4 / JOINED, span.rows, 1],
            [JOINED, 1, 1],
        ))
    }
}

const _: () = {
    // the kernels' own words
    assert!(EXPERTS == 512 && ROUTE_PICKS == 10 && LATENT_CHANNELS == 768 && LIMIT == 2048);
    assert!((1 + WAVE) * LIMIT == 10_240 && 10_240 <= CHANNELS);
    assert!(SIDES == 16 && plane_at(1).is_multiple_of(16));
    assert!(SIDES * SIDE_WIDTH == 4096 && INDEX_SIDES * INDEX == 512 && MODEL_WIDTH == 3072);
};
