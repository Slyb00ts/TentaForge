// =============================================================================
// File: nano/turns.rs
// Description: What a NemoChonk Nano pass takes on the device between its products, a dispatch a call: its streams, the
//              routes, the experts' job lists and their sums, the sparse blocks' cache rows, their picks and attention.
// Example: let job = turns.route(rows, scores, [order, weights, counts, status], &routed.bias, site)?;
// =============================================================================

//! The numbers are `f32`: sums over a SIMD group are the butterfly at distances 16, 8, 4, 2 and 1, and every other sum
//! runs over its channels or positions in order. The exact pass takes the same decisions on the host from the same
//! scores, its attention in binary64.

use crate::device::{
    MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline, MetalView, MetalViewMut,
};
use crate::error::MetalError;
use crate::nano_price::{
    CHANNELS, EXPERTS, EXTENT_BYTES, INDEX, INDEX_PLANE_BYTES, INDEX_SIDES, LATENT_CHANNELS, LIMIT,
    LISTED, MODEL_WIDTH, ROUTE_PICKS, SIDE_WIDTH, SIDES, SPARSE_BLOCKS, STREAMS, TILE_JOBS,
    TILE_WORDS, WAVE, index_at, plane_at,
};

use super::plan::{NanoPlace, StreamsWrite};
use super::rows::{admit_rows, hold};
use super::units::{across, crossed};
use super::words;

/// Threads of a row's streams, and of its experts' sum: four channels each.
const STREAMED: usize = 128;
const MERGED: usize = 64;
/// What a pick's sigmoid is scaled by over the sum of its row's ten.
const SCALE: f32 = tenta_execution_artifact::NEMOCHONK_EXPERT_SCALE;
/// The bytes of a grid's three words.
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

/// **Where [`NanoTurns::start`] lists the tiles of height `at` of [`TILE_JOBS`]**, and the byte their grid begins at for an
/// expert bank, `down` the second.
pub(super) const fn listed(down: bool, at: usize) -> (usize, usize) {
    let grid = down as usize * TILE_JOBS.len() + at;
    (at * LISTED, grid * GRID)
}

/// **Which products read a pass's rows**: a prompt's go to the matrix units in FP16, a decode row to the exact products
/// in `f32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RowKind {
    Prompt,
    Decode,
}

impl RowKind {
    /// The bytes of a value the products behind it read.
    const fn bytes(self) -> usize {
        match self {
            Self::Prompt => 2,
            Self::Decode => 4,
        }
    }
}

/// **What advances the streams**: one update, or the sum of two, from row `first` of theirs on.
pub(super) struct Advanced<'a> {
    pub(super) residual: StreamsWrite,
    pub(super) updates: Vec<&'a MetalBuffer>,
    pub(super) first: usize,
    pub(super) site: u32,
}

/// A row read from the streams, into `out` from its start on.
pub(super) struct ResidualReading<'a> {
    pub(super) mix: [f32; STREAMS],
    pub(super) gain: MetalView<'a>,
    pub(super) out: &'a mut MetalBuffer,
    pub(super) site: u32,
}

/// The compiled kernels of one load. A pair is by [`RowKind`] where nothing else is said.
pub(super) struct NanoTurns {
    /// By the updates that advance the streams, then the rows read from them less one, then [`RowKind`].
    advance: [[[MetalPipeline; 2]; 2]; 3],
    route: [MetalPipeline; 2],
    start: MetalPipeline,
    /// Laid in channel order, and as MXFP4 codes lie.
    lay: [MetalPipeline; 2],
    merge: [MetalPipeline; 2],
    cache: MetalPipeline,
    norm: [MetalPipeline; 2],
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
        let both = |name: &str, threads: usize, [updates, reads]: [u32; 2]| {
            Ok::<_, MetalError>([
                kernel(name, threads, &[0, 0, updates, reads])?,
                kernel(name, threads, &[0, 1, updates, reads])?,
            ])
        };
        let advance = |updates: u32| {
            let own = |reads: u32| both("nano_advance_rows", STREAMED, [updates, reads]);
            Ok::<_, MetalError>([own(1)?, own(2)?])
        };
        Ok(Self {
            advance: [advance(0)?, advance(1)?, advance(2)?],
            route: [
                kernel("nano_route_rows", 32, &[0, 0])?,
                kernel("nano_route_rows", 32, &[0, 1])?,
            ],
            start: kernel("nano_start_jobs", 32, &[])?,
            lay: [
                kernel("nano_lay_jobs", 32, &[0, 0, 0, 0, 0])?,
                kernel("nano_lay_jobs", 32, &[0, 0, 0, 0, 1])?,
            ],
            merge: both("nano_merge_rows", MERGED, [0; 2])?,
            cache: kernel("nano_cache_rows", 32, &[])?,
            norm: both("nano_norm_rows", 32, [0; 2])?,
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

    /// **`rows` of the streams from row `first` on advanced**, where an update is given, and one or two rows read from each.
    pub(super) fn advance<'a>(
        &'a self,
        (first, rows): (usize, usize),
        streams: &'a mut MetalBuffer,
        status: &'a mut MetalBuffer,
        advanced: Option<Advanced<'a>>,
        readings: Vec<ResidualReading<'a>>,
        kind: RowKind,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_advance_rows";
        const ROW: usize = MODEL_WIDTH * 4;
        admit_rows(NAME, rows)?;
        let updates = advanced.as_ref().map_or(0, |own| own.updates.len());
        let known = advanced.is_none() || updates > 0;
        let (Some(pipeline), true) = (
            self.advance
                .get(updates)
                .and_then(|own| own.get(readings.len().wrapping_sub(1))),
            known && (updates > 0 || readings.len() == 1),
        ) else {
            return Err(MetalError::InvalidShape {
                kernel: NAME,
                reason: format!("{} rows read behind {updates} updates", readings.len()),
            });
        };
        let mut words = [0u32; 21];
        let mut bindings = vec![
            MetalBinding::WriteAt(MetalViewMut::new(
                streams,
                first * STREAMS * ROW,
                rows * STREAMS * ROW,
            )?),
            MetalBinding::Write(status),
        ];
        let mut own = Vec::with_capacity(6);
        if let Some(advanced) = advanced {
            let residual = advanced.residual;
            let factors = residual.mix.iter().chain(&residual.gain);
            for (word, value) in words.iter_mut().zip(factors) {
                *word = value.to_bits();
            }
            words[18] = advanced.site;
            // the second is read only where there are two
            let one = advanced.updates[0];
            for update in [one, advanced.updates.get(1).copied().unwrap_or(one)] {
                let view = MetalView::new(update, advanced.first * ROW, rows * ROW)?;
                own.push(MetalBinding::ReadAt(view));
            }
        }
        for (at, reading) in readings.into_iter().enumerate() {
            hold(
                NAME,
                &[
                    ("gain", reading.gain.byte_len(), ROW),
                    (
                        "out",
                        reading.out.byte_len(),
                        rows * MODEL_WIDTH * kind.bytes(),
                    ),
                ],
            )?;
            for (word, value) in words[12 + STREAMS * at..].iter_mut().zip(reading.mix) {
                *word = value.to_bits();
            }
            words[19 + at] = reading.site;
            let sides = [
                MetalBinding::ReadAt(reading.gain),
                MetalBinding::Write(reading.out),
            ];
            // the first read's come before the updates
            let place = if at == 0 { 0 } else { own.len() };
            own.splice(place..place, sides);
        }
        bindings.push(MetalBinding::Inline(super::words(words)));
        bindings.extend(own);
        Ok(MetalDispatch::checked(
            &pipeline[kind as usize],
            bindings,
            [rows, 1, 1],
            [STREAMED, 1, 1],
        ))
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

    /// **Where every expert's jobs begin**, their tiles, and the grids that answer them for the up and the down bank
    /// ([`listed`]).
    pub(super) fn start<'a>(
        &'a self,
        counts: &'a MetalBuffer,
        [starts, tiles, grids]: [&'a mut MetalBuffer; 3],
        banks: [NanoPlace; 2],
    ) -> Result<MetalDispatch<'a>, MetalError> {
        hold(
            "nano_start_jobs",
            &[
                ("counts", counts.byte_len(), EXPERTS * 4),
                ("starts", starts.byte_len(), EXPERTS * 4),
                ("tiles", tiles.byte_len(), TILE_JOBS.len() * LISTED * 12),
                ("grids", grids.byte_len(), 2 * TILE_JOBS.len() * GRID),
            ],
        )?;
        let own = [LISTED].into_iter().chain(banks.map(across));
        Ok(MetalDispatch::checked(
            &self.start,
            vec![
                MetalBinding::Read(counts),
                MetalBinding::Write(starts),
                MetalBinding::Write(tiles),
                MetalBinding::Write(grids),
                MetalBinding::Inline(words(own.map(|word| word as u32))),
            ],
            [1, 1, 1],
            [32, 1, 1],
        ))
    }

    /// **Every job's input behind the others of its expert** as the up bank `up` reads it, and where it lies. `counts` goes
    /// back to zero.
    pub(super) fn lay<'a>(
        &'a self,
        rows: usize,
        [order, starts, latent]: [&'a MetalBuffer; 3],
        [counts, inputs, places, status]: [&'a mut MetalBuffer; 4],
        up: NanoPlace,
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
            &self.lay[usize::from(crossed(up))],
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

    /// **A row's ten answers summed in its pick order**, normalized and gained: a prompt's answers lie where `places` says
    /// and are summed in FP16, a decode row's lie in its own slots.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn merge<'a>(
        &'a self,
        rows: usize,
        [reduced, weights]: [&'a MetalBuffer; 2],
        places: &'a MetalBuffer,
        gain: MetalView<'a>,
        [merged, status]: [&'a mut MetalBuffer; 2],
        site: u32,
        kind: RowKind,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_merge_rows";
        admit_rows(NAME, rows)?;
        let jobs = rows * ROUTE_PICKS;
        hold(
            NAME,
            &[
                ("reduced", reduced.byte_len(), jobs * LATENT_CHANNELS * 4),
                ("weights", weights.byte_len(), jobs * 4),
                ("gain", gain.byte_len(), LATENT_CHANNELS * 4),
                (
                    "merged",
                    merged.byte_len(),
                    rows * LATENT_CHANNELS * kind.bytes(),
                ),
            ],
        )?;
        let mut bindings = vec![
            MetalBinding::Read(reduced),
            MetalBinding::Read(weights),
            MetalBinding::ReadAt(gain),
            MetalBinding::Write(merged),
            MetalBinding::Write(status),
            MetalBinding::Inline(words([site])),
        ];
        if kind == RowKind::Prompt {
            hold(NAME, &[("places", places.byte_len(), jobs * 4)])?;
            bindings.push(MetalBinding::Read(places));
        }
        Ok(MetalDispatch::checked(
            &self.merge[kind as usize],
            bindings,
            [rows, 1, 1],
            [MERGED, 1, 1],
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

    /// **The index's norm of every row**, read and written as `kind`'s products read: `norms` holds each sparse block's gain
    /// and bias behind one another.
    pub(super) fn norm<'a>(
        &'a self,
        rows: usize,
        input: &'a MetalBuffer,
        (norms, block): (&'a MetalBuffer, usize),
        normed: &'a mut MetalBuffer,
        kind: RowKind,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_norm_rows";
        const ROW: usize = MODEL_WIDTH * 4;
        admit_rows(NAME, rows)?;
        let bytes = rows * MODEL_WIDTH * kind.bytes();
        hold(
            NAME,
            &[
                ("rows", input.byte_len(), bytes),
                ("normed", normed.byte_len(), bytes),
            ],
        )?;
        Ok(MetalDispatch::checked(
            &self.norm[kind as usize],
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
