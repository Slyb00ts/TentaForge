// =============================================================================
// File: nano/turns.rs
// Description: What a NemoChonk Nano pass takes on the device between its products, a dispatch a call: its streams, the
//              routes, the experts' job lists and their sums, the sparse blocks' cache rows, their picks and attention.
// Example: let job = turns.route(rows, scores, [order, weights, counts, status], (&routed.bias, site), kind)?;
// =============================================================================

//! The numbers are `f32`: sums over a SIMD group are the butterfly at distances 16, 8, 4, 2 and 1, and every other sum
//! runs over its channels or positions in order. The exact pass takes the same decisions on the host from the same
//! scores, its attention in binary64.

use std::ops::Range;

use crate::device::{
    MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline, MetalView, MetalViewMut,
    SIMD_WIDTH,
};
use crate::error::MetalError;
use crate::nano_price::{
    CHANNELS, EXPERTS, EXTENT_BYTES, INDEX, INDEX_PLANE_BYTES, INDEX_SIDES, LATENT_CHANNELS, LIMIT,
    LISTED, MODEL_WIDTH, RING_BYTES, ROUTE_PICKS, SHARED_JOBS, SIDE_WIDTH, SIDES, SPARSE_BLOCKS,
    STEP_ROWS, STREAMS, TILE_JOBS, TILE_WORDS, WAVE, index_at, plane_at, wide, wide_bytes,
};

use super::coded::{CodedForm, CodedRows, NanoCoded};
use super::plan::{NanoPlace, StreamsWrite};
use super::products::Run;
use super::rows::{admit_rows, fault_words, hold, rows_at, rows_at_mut};
use super::units::{across, crossed};
use super::words;

pub(super) mod picked;

/// Threads of a row's streams, and of its experts' sum: four channels each.
const STREAMED: usize = MODEL_WIDTH / 4;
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
/// Bytes of a decode row's scores, and of its sums, over one turn of positions.
const WEIGHED_TURN: usize = SIDES * (TURN_THREADS + 1) * 4;
const GATHERED_TURN: usize = SIDES * (SIDE_WIDTH + 1) * 4;
/// Bytes of a row's index scores: the best before a wave, then the wave's.
const SCORED_ROW: usize = (1 + WAVE) * LIMIT * 4;
/// The room of a decode row in the slot of the sums, with every turn full.
pub(super) const TURNED: usize = LIMIT / TURN_THREADS * GATHERED_TURN;
/// **The room of a wave of a decode row**: its [`SCORED_ROW`], then the places of its best; the waves a row has room for
/// beside one another, and all their bytes, where the scores of its positions lie afterwards.
const WAVE_ROOM: usize = SCORED_ROW + LIMIT * 4;
const WAVES: usize = 64;
pub(super) const DECODE_ROOM: usize = WAVES * WAVE_ROOM;
/// The lists of best positions one step merges into one.
const MERGED_LISTS: usize = 5;
/// **The extents an attention names by address**: those of the longest window served, as many addresses as a command
/// carries inline.
pub(super) const PLACES: usize = 512;
/// Positions a threadgroup scores for the index, and the rows it scores them for.
const SCORED: usize = 128;
const ASKING: usize = 4;

/// **Where [`NanoTurns::start`] lists the tiles of height `at` of [`TILE_JOBS`]**, and the byte their grid begins at for an
/// expert bank, `down` the second.
pub(super) const fn listed(down: bool, at: usize) -> (usize, usize) {
    let grid = down as usize * TILE_JOBS.len() + at;
    (at * LISTED, grid * GRID)
}

/// **The first of [`TILE_JOBS`] the jobs of the experts' `banks` fill**: 64 jobs, but 32 where both banks are MXFP4. Lower tiles
/// leave fewer rows empty behind an expert's last job, and an MXFP4 product costs no more a row in them; one that decodes its
/// blocks first does (`evidence/TF-P02-142/apple-long-prompts-20261225.md`).
pub(super) fn tallest(banks: [NanoPlace; 2]) -> usize {
    usize::from(banks.into_iter().all(crossed))
}

/// The most jobs of a decode pass.
const STEP_JOBS: usize = STEP_ROWS * ROUTE_PICKS;

/// The byte where [`NanoTurns::share`] counts the threadgroups that code the up bank's inputs for those tiles.
pub(super) const fn coder_grid(at: usize) -> usize {
    (2 * SHARED_JOBS.len() + at) * GRID
}

/// The byte where [`NanoTurns::share`] counts the tiles of height `at` of [`SHARED_JOBS`] for an expert bank, `down` the
/// second.
pub(super) const fn shared_grid(down: bool, at: usize) -> usize {
    (down as usize * SHARED_JOBS.len() + at) * GRID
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

    /// The bytes a row's index scores have to themselves.
    const fn scored(self) -> usize {
        match self {
            Self::Prompt => SCORED_ROW,
            Self::Decode => DECODE_ROOM,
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

/// Rows read from the streams, into `out` from its row `at` on.
pub(super) struct ResidualReading<'a> {
    pub(super) mix: [f32; STREAMS],
    pub(super) gain: MetalView<'a>,
    pub(super) out: &'a mut MetalBuffer,
    pub(super) at: usize,
    pub(super) site: u32,
    /// The codes a decode pass's units read of these rows, and the byte of `out` they begin at.
    pub(super) codes: Option<(CodedRows, usize)>,
}

/// The bit beside the reads' own that has `nano_advance_rows` leave whole codes.
const WHOLE_CODES: u32 = 4;

/// The compiled kernels of one load. A pair is by [`RowKind`] where nothing else is said.
pub(super) struct NanoTurns {
    /// By the updates that advance the streams, then the rows read from them less one: a prompt's, then a decode pass's by a
    /// bit a read whose codes are written beside it, in halves, and then whole.
    advance: [[Vec<MetalPipeline>; 2]; 3],
    route: [MetalPipeline; 2],
    share: MetalPipeline,
    start: MetalPipeline,
    /// Laid in channel order, and as MXFP4 codes lie.
    lay: [MetalPipeline; 2],
    merge: [MetalPipeline; 2],
    /// Rows with an index, and without one.
    cache: [MetalPipeline; 2],
    norm: [MetalPipeline; 2],
    score: [MetalPipeline; 2],
    /// By [`PickStep`].
    pick: [MetalPipeline; 4],
    /// A prompt's attention over every position a row sees, and over those picked for it.
    attend: [MetalPipeline; 2],
    /// A decode row's, in the same order: a turn's scores and its sums, then every turn's together.
    weigh: [MetalPipeline; 2],
    gather: [MetalPipeline; 2],
    join: MetalPipeline,
}

/// **One seat's rows of a pass**: they lie there from row `first` on, behind `base` positions of the seat.
#[derive(Clone, Copy, Debug)]
pub(super) struct PassSpan {
    pub(super) kind: RowKind,
    pub(super) first: usize,
    pub(super) base: usize,
    pub(super) rows: usize,
}

/// **Where a kernel reads the words of a seat's rows**: as the host states them, or at a byte of a buffer an earlier dispatch
/// of the batch laid them in.
#[derive(Clone, Copy)]
pub(super) enum Stated<'a> {
    Host,
    Laid(&'a MetalBuffer, usize),
}

impl<'a> Stated<'a> {
    fn bind(self, own: Vec<u8>) -> Result<MetalBinding<'a>, MetalError> {
        match self {
            Self::Host => Ok(MetalBinding::Inline(own)),
            Self::Laid(laid, at) => MetalView::new(laid, at, own.len()).map(MetalBinding::ReadAt),
        }
    }
}

impl PassSpan {
    pub(super) const fn placed(self) -> Range<usize> {
        self.first..self.first + self.rows
    }

    /// Its rows of `slot`, `bytes` each.
    fn of(self, slot: &MetalBuffer, bytes: usize) -> Result<MetalBinding<'_>, MetalError> {
        rows_at(slot, self.placed(), bytes).map(MetalBinding::ReadAt)
    }

    fn of_mut(self, slot: &mut MetalBuffer, bytes: usize) -> Result<MetalBinding<'_>, MetalError> {
        rows_at_mut(slot, self.placed(), bytes).map(MetalBinding::WriteAt)
    }

    /// The words its rows report to, one each.
    fn reports(self, status: &mut MetalBuffer) -> Result<MetalBinding<'_>, MetalError> {
        fault_words(status, self.placed())
    }

    /// Its rows' index scores: a decode row's in the room the scores of its positions take afterwards ([`Self::turned`]).
    fn scored(self, scores: &mut MetalBuffer) -> Result<MetalBinding<'_>, MetalError> {
        let own = self.kind.scored();
        MetalViewMut::new(scores, self.first * own, self.rows * own).map(MetalBinding::WriteAt)
    }

    /// Its room for its positions' scores, and for the sums. Every seat's begins where its first row's does, for one may
    /// score its index while another weighs its positions in the same slot.
    fn weighed(self) -> (usize, usize) {
        (
            self.first * DECODE_ROOM,
            self.rows * self.turns() * WEIGHED_TURN,
        )
    }

    fn gathered(self) -> (usize, usize) {
        (
            self.first * TURNED,
            self.rows * self.turns() * GATHERED_TURN,
        )
    }

    /// Turns of [`TURN_THREADS`] positions its last row attends in.
    fn turns(self) -> usize {
        self.end().min(LIMIT).div_ceil(TURN_THREADS)
    }

    /// The words of a decode row's attention, how many positions it sees before its own first.
    pub(super) fn parts(self, block: usize, site: u32) -> Vec<u8> {
        let own = [self.base, plane_at(block), self.turns()].map(|word| word as u32);
        words(own.into_iter().chain([site]))
    }

    /// The words of rows that join a ring with no index: a norm nobody reads, then the first one's place.
    pub(super) fn ring_words(self, site: u32) -> Vec<u8> {
        let place = [self.base as u32, 0, 0, site];
        words([0; 2 * INDEX].into_iter().chain(place))
    }

    pub(super) const fn end(self) -> usize {
        self.base + self.rows
    }

    /// **The index's waves**: the extents each scores, in order. A row may see less than its wave holds.
    pub(super) fn waves(self) -> impl Iterator<Item = Range<usize>> {
        let extents = self.end().div_ceil(LIMIT);
        (0..extents)
            .step_by(WAVE)
            .map(move |first| first..(first + WAVE).min(extents))
    }

    /// **The steps that pick a row's best positions**: what each scores, by extent and column, and then picks. A prompt's rows
    /// fill the device and take one wave behind the other. A decode row's few groups leave it idle, so its waves are scored
    /// and picked beside one another, and the whole ones' lists merged [`MERGED_LISTS`] at a time until so many are left, which
    /// one step merges with the last wave, of which a row may see a part. A best score is one of the best of every set that holds it, and
    /// among equals the lists keep the earlier first, so both ways pick the same positions.
    pub(super) fn picking(self) -> Vec<(Vec<(usize, usize)>, PickStep)> {
        let extents = self.end().div_ceil(LIMIT);
        let waves = extents.div_ceil(WAVE);
        if self.kind == RowKind::Prompt || !(2..=WAVES).contains(&waves) {
            let steps = self.waves().map(|wave| {
                let first = wave.start;
                let scored = wave
                    .clone()
                    .map(|extent| (extent, (1 + extent - first) * LIMIT));
                (scored.collect(), PickStep::Wave(wave))
            });
            return steps.collect();
        }
        let column = |extent: usize| extent / WAVE * (WAVE_ROOM / 4) + (1 + extent % WAVE) * LIMIT;
        let whole = waves - 1;
        let scored = (0..extents).map(|extent| (extent, column(extent)));
        let mut steps = vec![(scored.collect(), PickStep::Each { whole })];
        let mut apart = std::iter::successors(Some(1), |apart| Some(apart * MERGED_LISTS));
        let more = |apart: &usize| whole > apart * MERGED_LISTS;
        let merged = apart.clone().take_while(more);
        steps.extend(merged.map(|apart| (Vec::new(), PickStep::Lists { apart, whole })));
        let apart = apart.find(|apart| !more(apart)).unwrap_or(1);
        let wave = whole * WAVE..extents;
        steps.push((Vec::new(), PickStep::Last { wave, apart }));
        steps
    }
}

/// **What a step of the index picks from** ([`PassSpan::picking`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum PickStep {
    /// A wave's extents, and the best of the waves before it.
    Wave(Range<usize>),
    /// Every one of the first `whole` waves alone.
    Each { whole: usize },
    /// The lists of [`MERGED_LISTS`] of them that stand `apart` waves from one another.
    Lists { apart: usize, whole: usize },
    /// The last wave's extents, and the lists of those before it, [`MERGED_LISTS`] at most, that stand `apart` waves from one another.
    Last { wave: Range<usize>, apart: usize },
}

impl NanoTurns {
    /// # Errors
    ///
    /// A device that compiles no such kernel, or not at the threads its groups have, or whose matrix units answer a prompt's
    /// index or attention otherwise than the definition ([`picked`]).
    pub(super) fn compile(device: &MetalDevice) -> Result<Self, MetalError> {
        let source = [
            &format!("#define NANO_STEP_JOBS {STEP_JOBS}\n#define NANO_PLACES {PLACES}\n"),
            include_str!("../nano_math.metal"),
            include_str!("../nano_turns.metal"),
            include_str!("../nano_picked.metal"),
        ];
        let library = device.compile_packed_numeric(&source.concat())?;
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
        let both = |name: &str, threads: usize| {
            Ok::<_, MetalError>([
                kernel(name, threads, &[0, 0, 0, 0])?,
                kernel(name, threads, &[0, 1, 0, 0])?,
            ])
        };
        let advance = |updates: u32| {
            let own = |reads: u32| {
                let whole = (1..1 << reads).map(|codes| WHOLE_CODES | codes);
                let decode = (0..1 << reads).chain(whole).map(|codes| [1, codes]);
                let ways = [[0, 0]].into_iter().chain(decode);
                let way = |[kind, codes]: [u32; 2]| {
                    let constants = [0, kind, updates, reads, 0, 0, codes];
                    kernel("nano_advance_rows", STREAMED, &constants)
                };
                ways.map(way).collect::<Result<Vec<_>, _>>()
            };
            Ok::<_, MetalError>([own(1)?, own(2)?])
        };
        let own = Self {
            advance: [advance(0)?, advance(1)?, advance(2)?],
            route: [
                kernel("nano_route_rows", 32, &[0, 0])?,
                kernel("nano_route_rows", 32, &[0, 1])?,
            ],
            share: kernel("nano_route_shared", STEP_ROWS * SIMD_WIDTH, &[0, 1])?,
            start: kernel("nano_start_jobs", 32, &[])?,
            lay: [
                kernel("nano_lay_jobs", 32, &[0, 0, 0, 0, 0])?,
                kernel("nano_lay_jobs", 32, &[0, 0, 0, 0, 1])?,
            ],
            merge: both("nano_merge_rows", MERGED)?,
            cache: [
                kernel("nano_cache_rows", 32, &[0])?,
                kernel("nano_cache_rows", 32, &[1])?,
            ],
            norm: both("nano_norm_rows", 32)?,
            score: [
                kernel("nano_score_tiles", TURN_THREADS, &[])?,
                kernel("nano_score_rows", SCORED, &[])?,
            ],
            pick: [
                kernel("nano_pick_rows", 256, &[0; 6])?,
                kernel("nano_pick_rows", 256, &[0, 0, 0, 0, 0, 1])?,
                kernel("nano_pick_rows", 256, &[0, 0, 0, 0, 0, 2])?,
                kernel("nano_pick_rows", 256, &[0, 0, 0, 0, 0, 3])?,
            ],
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
        };
        own.answers_the_definition(device)?;
        Ok(own)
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
        let mut words = [0u32; 23];
        let mut coded = 0;
        let mut whole = None;
        let reads = readings.len();
        let mut bindings = vec![
            MetalBinding::WriteAt(MetalViewMut::new(
                streams,
                first * STREAMS * ROW,
                rows * STREAMS * ROW,
            )?),
            fault_words(status, first..first + rows)?,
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
            hold(NAME, &[("gain", reading.gain.byte_len(), ROW)])?;
            let read = MODEL_WIDTH * kind.bytes();
            let (from, slot) = (reading.at * read, reading.out.byte_len());
            let mut bytes = rows * read;
            if let Some((own, to)) = reading.codes.filter(|_| kind == RowKind::Decode) {
                let places = own.beside((rows, MODEL_WIDTH), (from, to), slot)?;
                let same = *whole.get_or_insert(own.are_whole()) == own.are_whole();
                if !same || coded != 0 && words[21..] != places {
                    return Err(MetalError::InvalidShape {
                        kernel: NAME,
                        reason: "codes of two reads that lie apart".to_owned(),
                    });
                }
                words[21..].copy_from_slice(&places);
                bytes = slot - from;
                coded |= 1 << at;
            }
            let out = MetalViewMut::new(reading.out, from, bytes)?;
            for (word, value) in words[12 + STREAMS * at..].iter_mut().zip(reading.mix) {
                *word = value.to_bits();
            }
            words[19 + at] = reading.site;
            let sides = [
                MetalBinding::ReadAt(reading.gain),
                MetalBinding::WriteAt(out),
            ];
            // the first read's come before the updates
            let place = if at == 0 { 0 } else { own.len() };
            own.splice(place..place, sides);
        }
        bindings.push(MetalBinding::Inline(super::words(words)));
        bindings.extend(own);
        // the ways of whole codes lie behind those of halves
        let behind = if whole == Some(true) {
            (1 << reads) - 1
        } else {
            0
        };
        Ok(MetalDispatch::checked(
            &pipeline[kind as usize + coded + behind],
            bindings,
            [rows, 1, 1],
            [STREAMED, 1, 1],
        ))
    }

    /// **Every row's ten experts and their weights.** A prompt's experts lie in `order`, and the count of each one's jobs is
    /// added to `counts`; a lone decode row's are the tiles of [`super::products::Run::single`].
    pub(super) fn route<'a>(
        &'a self,
        rows: usize,
        scores: &'a MetalBuffer,
        [order, weights, counts, status]: [&'a mut MetalBuffer; 4],
        (bias, site): (&[f32], u32),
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
                fault_words(status, 0..rows)?,
                MetalBinding::Inline(words(bias.chain([SCALE.to_bits(), site]))),
            ],
            [rows, 1, 1],
            [32, 1, 1],
        ))
    }

    /// **[`Self::route`] of a decode pass of several rows, and the tiles their experts are answered in**, which rows that name one
    /// expert share ([`Run::shared`]), and the grids of those for the up and the down bank ([`shared_grid`]).
    pub(super) fn share<'a>(
        &'a self,
        rows: usize,
        scores: &'a MetalBuffer,
        [tiles, weights, grids, status]: [&'a mut MetalBuffer; 4],
        (bias, site): (&[f32], u32),
        banks: [NanoPlace; 2],
        coded: bool,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_route_shared";
        admit_rows(NAME, rows)?;
        let jobs = rows * ROUTE_PICKS;
        let listed = SHARED_JOBS.len() * jobs * TILE_WORDS * 4;
        hold(
            NAME,
            &[
                ("jobs", STEP_JOBS, jobs),
                ("scores", scores.byte_len(), rows * EXPERTS * 4),
                ("tiles", tiles.byte_len(), listed),
                ("weights", weights.byte_len(), jobs * 4),
                ("grids", grids.byte_len(), 3 * SHARED_JOBS.len() * GRID),
                ("bias", bias.len(), EXPERTS),
            ],
        )?;
        let bias = bias.iter().map(|value| value.to_bits());
        let across = [false, true]
            .into_iter()
            .zip(banks)
            .flat_map(|(down, bank)| {
                (0..SHARED_JOBS.len()).map(move |height| {
                    if coded {
                        // the up bank leaves the codes of its answers
                        let tall = CodedForm::of_jobs(bank, SHARED_JOBS[height]).tall(!down);
                        (bank.rows / EXPERTS).div_ceil(tall)
                    } else {
                        Run::shared(jobs, height).across(bank)
                    }
                })
            });
        let coders = SHARED_JOBS.map(|_| NanoCoded::banded_groups(banks[0].width));
        let across = across.chain(coders).map(|groups| groups as u32);
        Ok(MetalDispatch::checked(
            &self.share,
            vec![
                MetalBinding::Read(scores),
                MetalBinding::Write(tiles),
                MetalBinding::Write(weights),
                MetalBinding::Write(grids),
                fault_words(status, 0..rows)?,
                MetalBinding::Inline(words(bias.chain([SCALE.to_bits(), site]))),
                MetalBinding::Inline(words(across)),
            ],
            [1, 1, 1],
            [rows * SIMD_WIDTH, 1, 1],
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
        let own = own.chain([tallest(banks)]);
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
                fault_words(status, 0..rows)?,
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
            fault_words(status, 0..rows)?,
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
            &self.cache[0],
            vec![
                span.of(keys, SIDE_WIDTH * 4)?,
                span.of(values, SIDE_WIDTH * 4)?,
                span.of(index, INDEX * 4)?,
                MetalBinding::Write(extent),
                span.reports(status)?,
                MetalBinding::Inline(words(norm.chain(places).chain([site]))),
            ],
            [rows, 1, 1],
            [32, 1, 1],
        ))
    }

    /// **Stores the codes of the rows of `span`** in `ring`, rows of [`LIMIT`] with no index, `span.base` the first one's.
    pub(super) fn cache_unlisted<'a>(
        &'a self,
        span: PassSpan,
        [keys, values]: [&'a MetalBuffer; 2],
        ring: &'a mut MetalBuffer,
        status: &'a mut MetalBuffer,
        (stated, site): (Stated<'a>, u32),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_cache_rows";
        admit_rows(NAME, span.rows)?;
        hold(
            NAME,
            &[
                ("ring", ring.byte_len(), RING_BYTES),
                ("rows", LIMIT, span.end()),
            ],
        )?;
        Ok(MetalDispatch::checked(
            &self.cache[1],
            vec![
                span.of(keys, SIDE_WIDTH * 4)?,
                span.of(values, SIDE_WIDTH * 4)?,
                // the index's, which this form does not read
                span.of(values, INDEX * 4)?,
                MetalBinding::Write(ring),
                span.reports(status)?,
                stated.bind(span.ring_words(site))?,
            ],
            [span.rows, 1, 1],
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

    /// **The index scores of the rows of `span`** over extent `at` of the seat, from `column` of a row's room on
    /// ([`PassSpan::picking`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn score<'a>(
        &'a self,
        span: PassSpan,
        (extent, block): (&'a MetalBuffer, usize),
        [query, gate]: [&'a MetalBuffer; 2],
        scores: &'a mut MetalBuffer,
        at: usize,
        column: usize,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_score_rows";
        admit_rows(NAME, span.rows)?;
        let start = at * LIMIT;
        let count = span.end().saturating_sub(start).min(LIMIT);
        let room = span.kind.scored() / 4;
        hold(
            NAME,
            &[
                ("columns", room, column + LIMIT),
                ("positions", count, 1),
                ("blocks", SPARSE_BLOCKS, block + 1),
            ],
        )?;
        let args = [span.base, span.rows, start, count, column, room].map(|word| word as u32);
        let index = MetalView::new(extent, index_at(block), INDEX_PLANE_BYTES)?;
        // a prompt's rows go to the matrix units, a tile of them a threadgroup
        let [positions, asking] = match span.kind {
            RowKind::Prompt => [SCORED / 2, 2 * ASKING],
            RowKind::Decode => [SCORED, ASKING],
        };
        Ok(MetalDispatch::checked(
            &self.score[span.kind as usize],
            vec![
                MetalBinding::ReadAt(index),
                span.of(query, INDEX_SIDES * INDEX * 4)?,
                span.of(gate, INDEX_SIDES * 4)?,
                span.scored(scores)?,
                MetalBinding::Inline(words(args)),
            ],
            [count.div_ceil(positions), span.rows.div_ceil(asking), 1],
            [SCORED, 1, 1],
        ))
    }

    /// **The best positions of the rows of `span`** by one of the steps of [`PassSpan::picking`].
    pub(super) fn pick<'a>(
        &'a self,
        span: PassSpan,
        picks: &PickStep,
        [scores, picked, status]: [&'a mut MetalBuffer; 3],
        site: u32,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_pick_rows";
        admit_rows(NAME, span.rows)?;
        let full = WAVE * LIMIT;
        let (form, across, wave, apart, whole) = match picks {
            PickStep::Wave(wave) => (0, 1, wave.clone(), 1, 1),
            &PickStep::Each { whole } => (1, whole, 0..WAVE, 1, whole),
            &PickStep::Lists { apart, whole } => (
                2,
                whole.div_ceil(MERGED_LISTS * apart),
                0..WAVE,
                apart,
                whole,
            ),
            PickStep::Last { wave, apart } => (3, 1, wave.clone(), *apart, wave.start / WAVE),
        };
        let start = wave.start * LIMIT;
        // the first wave alone gives every row its positions, and a whole one all of its own to pick from
        let least = match picks {
            PickStep::Wave(_) if start == 0 => span.base + 1,
            PickStep::Wave(_) | PickStep::Last { .. } => LIMIT,
            _ => (span.base + 1).saturating_sub((whole - 1) * full),
        };
        let rooms = if form == 0 {
            1
        } else {
            span.kind.scored() / WAVE_ROOM
        };
        hold(
            NAME,
            &[
                ("wave", WAVE, wave.len()),
                ("positions", least, LIMIT),
                ("waves", rooms, whole + usize::from(form != 0)),
            ],
        )?;
        let args = [span.base, start, wave.len() * LIMIT, usize::from(start > 0)];
        let args = args.map(|word| word as u32);
        let rest = [span.kind.scored(), whole * WAVE_ROOM].map(|bytes| (bytes / 4) as u32);
        let rest = rest.into_iter().chain([apart as u32, whole as u32]);
        Ok(MetalDispatch::checked(
            &self.pick[form],
            vec![
                span.scored(scores)?,
                span.of_mut(picked, LIMIT * 4)?,
                span.reports(status)?,
                MetalBinding::Inline(words(args.into_iter().chain([site]).chain(rest))),
            ],
            [across, span.rows, 1],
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
        MetalBinding::places(extents, PLACES).ok_or_else(|| MetalError::InvalidShape {
            kernel: name,
            reason: format!("{held} extents by address"),
        })
    }

    /// **A prompt's rows of `span` attend** on the matrix units to every position up to their own, or to those `picked` for
    /// them, their queries and their answers in FP16.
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
        hold(NAME, &[("blocks", SPARSE_BLOCKS, block + 1)])?;
        Ok(MetalDispatch::checked(
            &self.attend[usize::from(listed)],
            vec![
                span.of(query, ROW * 2)?,
                Self::places(NAME, span, extents, listed)?,
                span.of(picked, LIMIT * 4)?,
                span.of_mut(out, ROW * 2)?,
                span.reports(status)?,
                MetalBinding::Inline(words([span.base as u32, plane_at(block) as u32, site])),
            ],
            [span.rows, 1, 1],
            [TURN_THREADS, 1, 1],
        ))
    }

    /// **Every head's scores of a seat's decode rows**, a turn of positions a threadgroup, and the best of each turn.
    pub(super) fn weigh<'a>(
        &'a self,
        span: PassSpan,
        [query, picked]: [&'a MetalBuffer; 2],
        (extents, block): (Vec<&'a mut MetalBuffer>, usize),
        listed: bool,
        scores: &'a mut MetalBuffer,
        stated: Stated<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_weigh_turns";
        admit_rows(NAME, span.rows)?;
        hold(NAME, &[("blocks", SPARSE_BLOCKS, block + 1)])?;
        let (at, bytes) = span.weighed();
        Ok(MetalDispatch::checked(
            &self.weigh[usize::from(listed)],
            vec![
                span.of(query, ROW * 4)?,
                Self::places(NAME, span, extents, listed)?,
                span.of(picked, LIMIT * 4)?,
                MetalBinding::WriteAt(MetalViewMut::new(scores, at, bytes)?),
                stated.bind(span.parts(block, 0))?,
            ],
            [SIDES / HEADS * span.turns(), span.rows, 1],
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
        stated: Stated<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_gather_turns";
        admit_rows(NAME, span.rows)?;
        hold(NAME, &[("blocks", SPARSE_BLOCKS, block + 1)])?;
        let (at, bytes) = span.weighed();
        let scores = MetalView::new(scores, at, bytes)?;
        let (at, bytes) = span.gathered();
        Ok(MetalDispatch::checked(
            &self.gather[usize::from(listed)],
            vec![
                MetalBinding::ReadAt(scores),
                Self::places(NAME, span, extents, listed)?,
                span.of(picked, LIMIT * 4)?,
                MetalBinding::WriteAt(MetalViewMut::new(sums, at, bytes)?),
                stated.bind(span.parts(block, 0))?,
            ],
            [2 * span.turns(), span.rows, 1],
            [TURN_THREADS, 1, 1],
        ))
    }

    /// **A seat's decode rows' answers**: its turns' sums in order over their shares, in `f32`.
    pub(super) fn join<'a>(
        &'a self,
        span: PassSpan,
        sums: &'a MetalBuffer,
        [out, status]: [&'a mut MetalBuffer; 2],
        (stated, site): (Stated<'a>, u32),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_join_turns";
        admit_rows(NAME, span.rows)?;
        let (at, bytes) = span.gathered();
        Ok(MetalDispatch::checked(
            &self.join,
            vec![
                MetalBinding::ReadAt(MetalView::new(sums, at, bytes)?),
                span.of_mut(out, ROW * 4)?,
                span.reports(status)?,
                stated.bind(span.parts(0, site))?,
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
    assert!(PLACES * LIMIT == tenta_core_types::ModelShape::nemochonk_nano().context);
    assert!(SIDES == 16 && plane_at(1).is_multiple_of(16));
    // a decode row's scores of either kind lie in its own room, which a `float4` begins
    assert!(TURNED.is_multiple_of(16) && DECODE_ROOM.is_multiple_of(16));
    assert!(LIMIT / TURN_THREADS * WEIGHED_TURN <= DECODE_ROOM && WAVE_ROOM == 12_288 * 4);
    assert!(STEP_ROWS * DECODE_ROOM <= wide_bytes(wide::SCORED));
    assert!(STEP_ROWS * TURNED <= wide_bytes(wide::GATHERED));
    assert!(SIDES * SIDE_WIDTH == 4096 && INDEX_SIDES * INDEX == 512 && MODEL_WIDTH == 3072);
};
