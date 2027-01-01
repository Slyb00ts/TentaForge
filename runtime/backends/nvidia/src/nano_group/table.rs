// =============================================================================
// File: table.rs
// Description: The jobs of a Nano tensor group's pass on one card, in an order in which none waits for a later one.
// Example: let table = Table::new(&share, &work, base, rows)?;
// =============================================================================

use super::places::*;
use crate::emitter::kernels::nano_chain::jobs::{
    Activate, CacheSlice, FoldRecords, Folded, Folds, Head, Job, Leaves, Planes, Product, Steps,
    Turn,
};
use crate::emitter::kernels::nano_chain::{
    ANSWER, BATCH, BLOCK_POSITIONS, CHOICE, CHUNK, CHUNK_HEADS, CONSTANTS, CUTS, FLAG, HEAD, JOB,
    LAYER_BLOCK, LINE, MOST_ROWS, PICK_ROW, PICKS, READ, RECORD, ReadPlaces, RowForm, SHARES,
    SLICES, TILE, TURN_TILES, turn_flag,
};
use crate::engine::EngineError;
use std::collections::HashMap;
use std::ops::Range;
use tenta_tensor_parallel::nemochonk::group::{SUM_PARTS, group_parts, part_columns};

/// What every counter comes to. It begins as far below as there are jobs that count, so a job says the same in a pass of any rows.
const FULL: usize = 1 << 24;

/// Jobs that others wait for, by their counter. Nobody waits for a stage of none.
#[derive(Clone, Copy, Debug)]
struct Stage {
    counter: usize,
    none: bool,
}

/// The jobs of a pass of so many rows.
pub(super) struct Table {
    pub jobs: Vec<Job>,
    /// Where every counter begins.
    pub counters: Vec<u32>,
    /// The exchanges of a pass. The number of its first is the pass's stamp.
    pub exchanges: usize,
    /// The first of the jobs of a choice in every sparse layer, and how many each has.
    pub cuts: [usize; CUTS],
    pub cut: usize,
    /// How many jobs there are up to the end of every stage.
    #[cfg(test)]
    pub ends: Vec<usize>,
}

/// The jobs of a card's passes, each of them once, and those of every pass in their order. The passes of all numbers of rows have
/// most jobs in common.
#[derive(Default)]
pub(super) struct JobBook {
    pub jobs: Vec<Job>,
    numbers: HashMap<Job, u32>,
}

impl JobBook {
    /// Take the jobs of a pass, and answer their numbers.
    pub fn take(&mut self, table: &Table) -> Vec<u32> {
        let number = |job: &Job| {
            *self.numbers.entry(*job).or_insert_with(|| {
                self.jobs.push(*job);
                self.jobs.len() as u32 - 1
            })
        };
        table.jobs.iter().map(number).collect()
    }

    /// The bytes of a pass on the card beside the jobs: its list, then where its counters begin.
    pub const fn list_bytes(table: &Table) -> usize {
        4 * (table.jobs.len() + table.counters.len())
    }

    /// The bytes of the jobs.
    pub const fn bytes(&self) -> usize {
        self.jobs.len() * JOB
    }
}

/// Where the rows of a read lie for a product.
#[derive(Clone, Copy)]
struct Rows {
    form: RowForm,
    codes: u64,
    scales: u64,
    steps: Steps,
    tiles: usize,
}

impl Rows {
    /// So many tiles from one on.
    fn part(self, tile: usize, tiles: usize) -> Self {
        Self {
            codes: self.codes + (tile * self.form.tile()) as u64,
            scales: self.scales + (tile * self.form.scales()) as u64,
            tiles,
            ..self
        }
    }
}

struct Builder<'a> {
    share: &'a Share,
    work: &'a Work,
    /// The address of the card's work.
    base: u64,
    rows: usize,
    parts: Range<usize>,
    cache: Cache,
    jobs: Vec<Job>,
    counters: Vec<u32>,
    exchanges: usize,
    /// How many sums went to the streams and how many of the experts, whose slots take turns.
    sums: usize,
    latents: usize,
    /// The jobs of a choice, by sparse layer.
    choices: Vec<Range<usize>>,
    #[cfg(test)]
    ends: Vec<usize>,
}

/// How the pass's cache lies on the cards.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Cache {
    /// Every card keeps its slices of the positions, over all sparse layers.
    Divided,
    /// Every card keeps all positions of the one layer.
    Whole,
}

impl Table {
    /// The pass of a card whose work lies at `base`. It takes fewer rows too: the jobs of a row that is not there end at once.
    pub fn new(share: &Share, work: &Work, base: u64, rows: usize) -> Result<Self, EngineError> {
        Self::of(share, work, base, rows, Cache::Divided, |b| b.pass())
    }

    /// The pass of the prediction head, whose only layer the share has. Without answers its rows only go into the cache.
    pub fn head(
        share: &Share,
        join: &Join,
        work: &Work,
        base: u64,
        rows: usize,
        answers: bool,
    ) -> Result<Self, EngineError> {
        Self::of(share, work, base, rows, Cache::Whole, |builder| {
            builder.head(join, answers)
        })
    }

    fn of(
        share: &Share,
        work: &Work,
        base: u64,
        rows: usize,
        cache: Cache,
        build: impl FnOnce(&mut Builder<'_>) -> Result<(), EngineError>,
    ) -> Result<Self, EngineError> {
        if share.form() != work.form {
            return Err("a Nano share of matrices that its rows do not meet".into());
        }
        let parts = group_parts(share.ranks).map_err(|e| EngineError(e.to_string()))?;
        let parts = parts.get(share.rank).cloned();
        let mut b = Builder {
            share,
            work,
            base,
            rows,
            parts: parts.ok_or("a rank outside its Nano group")?,
            cache,
            jobs: Vec::new(),
            counters: Vec::new(),
            exchanges: 0,
            sums: 0,
            latents: 0,
            choices: Vec::new(),
            #[cfg(test)]
            ends: Vec::new(),
        };
        build(&mut b)?;
        if b.counters.len() > COUNTERS {
            return Err("too many counters for a Nano pass".into());
        }
        let cut = b.choices.first().map_or(0, Range::len);
        let mut cuts: Vec<_> = b.choices.iter().map(|jobs| jobs.start).collect();
        if b.choices.iter().any(|jobs| jobs.len() != cut) {
            return Err("sparse Nano layers of different choices".into());
        }
        // a layer that a head does not have begins behind the last job
        cuts.resize(cuts.len().max(CUTS), b.jobs.len());
        Ok(Self {
            cuts: cuts
                .try_into()
                .map_err(|_| "a Nano model of other sparse layers")?,
            cut,
            jobs: b.jobs,
            counters: b.counters,
            exchanges: b.exchanges,
            #[cfg(test)]
            ends: b.ends,
        })
    }
}

impl Builder<'_> {
    fn at(&self, place: usize) -> u64 {
        self.base + place as u64
    }

    /// A counter of so many jobs.
    fn counter(&mut self, jobs: usize) -> usize {
        self.counters.push((FULL - jobs) as u32);
        self.counters.len() - 1
    }

    /// Add jobs that wait for up to two stages.
    fn stage(&mut self, behind: &[Stage], jobs: impl IntoIterator<Item = Job>) -> Stage {
        let jobs: Vec<_> = jobs.into_iter().collect();
        let none = jobs.is_empty();
        let counter = self.counter(jobs.len());
        self.jobs.extend(jobs.into_iter().map(|job| {
            let waits = behind.iter().enumerate().filter(|(_, stage)| !stage.none);
            waits.fold(job.counts(counter), |job, (i, stage)| {
                job.behind(i, stage.counter, FULL)
            })
        }));
        #[cfg(test)]
        self.ends.push(self.jobs.len());
        Stage { counter, none }
    }

    fn batches(&self) -> impl Iterator<Item = usize> + Clone + use<> {
        (0..self.rows).step_by(BATCH)
    }

    /// The first or the second read of the last turn.
    fn read(&self, side: usize) -> Rows {
        let form = self.work.form;
        let places = ReadPlaces::of(form);
        let at = self.at(self.work.reads + side * places.bytes);
        let tiles = WIDTH / TILE;
        Rows {
            form,
            codes: at,
            scales: at + places.scales as u64,
            steps: Codes { form, at: 0, tiles }.steps(),
            tiles,
        }
    }

    fn energies(&self, side: usize) -> u64 {
        let places = ReadPlaces::of(self.work.form);
        self.at(self.work.reads + side * places.bytes + places.energies)
    }

    /// The first row of numbers that the first or the second read of the last turn left.
    fn numbers(&self, side: usize) -> u64 {
        let places = ReadPlaces::of(self.work.form);
        self.at(self.work.reads + side * places.bytes + places.rows)
    }

    fn rows_of(&self, codes: &Codes) -> Rows {
        let [at, scales] = codes.tile(0);
        Rows {
            form: codes.form,
            codes: self.at(at),
            scales: self.at(scales),
            steps: codes.steps(),
            tiles: codes.tiles,
        }
    }

    /// Every job of a matrix over all rows of the pass, `leaves` by the job's number.
    fn product(
        &self,
        matrix: Matrix,
        first_tile: usize,
        rows: Rows,
        leaves: impl Fn(usize) -> Leaves,
    ) -> Vec<Job> {
        (0..matrix.jobs())
            .map(|job| {
                Job::product(
                    matrix.kind,
                    &Product {
                        weights: matrix.job(job, first_tile),
                        unit: matrix.unit,
                        tiles: rows.tiles,
                        codes: rows.codes,
                        scales: rows.scales,
                        steps: rows.steps,
                        pick: 0,
                        expert: 0,
                        row: None,
                        leaves: leaves(job),
                    },
                )
            })
            .collect()
    }

    /// [`Self::product`] over the streams' columns in [`PIECES`] pieces, which go to `to`, behind one another, `columns` numbers
    /// a row.
    fn pieces(&self, matrix: Matrix, rows: Rows, to: u64, columns: usize) -> Vec<Job> {
        let tiles = rows.tiles / PIECES;
        let step = 4 * columns;
        (0..PIECES)
            .flat_map(|piece| {
                let to = to + (piece * step * MOST_ROWS) as u64;
                self.product(
                    matrix,
                    piece * tiles,
                    rows.part(piece * tiles, tiles),
                    move |job| Leaves::Rows {
                        to: to + (job * JOB_ROWS * 4) as u64,
                        step,
                    },
                )
            })
            .collect()
    }

    /// The card's parts of a sum that every rank adds to its streams, behind `wait`. The answer is the exchange's slot and number.
    fn sum(
        &mut self,
        wait: Stage,
        parts: &[Matrix],
        codes: Codes,
        columns: usize,
    ) -> Result<Sum, EngineError> {
        let cuts = part_columns(columns).map_err(|e| EngineError(e.to_string()))?;
        let slot = self.work.sums[self.sums % 2];
        self.sums += 1;
        let number = self.exchanges;
        self.exchanges += 1;
        let rows = self.rows_of(&codes);
        let mut jobs = Vec::new();
        for (index, part) in self.parts.clone().enumerate() {
            let (cut, matrix) = cuts
                .get(part)
                .zip(parts.get(index))
                .ok_or("missing part of a Nano sum")?;
            let tiles = cut.own.len() / TILE;
            let skipped = (cut.own.start - cut.stored.start) / TILE;
            // the jobs of a part count themselves, for the last of them to send it
            let counter = self.counter(matrix.jobs());
            let made = self.product(*matrix, skipped, rows.part(index * tiles, tiles), |job| {
                Leaves::Sent {
                    to: slot.row(part, 0) + job * JOB_ROWS * 4,
                    step: 4 * WIDTH,
                    part: slot.part(part),
                    counter,
                    jobs: FULL,
                }
            });
            jobs.extend(made.into_iter().map(|job| job.tells(number)));
        }
        self.stage(&[wait], jobs);
        Ok(Sum { slot, number })
    }

    /// Take a sum into the streams, `extra` too, and read them by the constants at `constants`.
    fn turn(&mut self, sum: &Sum, extra: Option<Stage>, constants: u64, twice: bool) -> Stage {
        let flags = turn_flag::WRITES | if twice { turn_flag::TWICE } else { 0 };
        let Sum { slot, number } = *sum;
        let jobs = self.turns(|b, row, tile| {
            Job::turn(&Turn {
                flags,
                row,
                tile,
                parts: b.at(slot.row(0, 0)),
                part_step: slot.apart(),
                row_step: 4 * WIDTH,
                extra: if extra.is_some() { b.at(b.work.up) } else { 0 },
                ..b.reads(constants)
            })
            .hears(number, slot.part(0), slot.apart())
        });
        self.stage(extra.as_slice(), jobs)
    }

    fn turns(&self, job: impl Fn(&Self, usize, usize) -> Job) -> Vec<Job> {
        let tiles = (0..WIDTH / TILE).step_by(TURN_TILES);
        self.batches()
            .flat_map(|row| tiles.clone().map(move |tile| (row, tile)))
            .map(|(row, tile)| job(self, row, tile))
            .collect()
    }

    /// A turn that begins with the embeddings.
    fn reads(&self, constants: u64) -> Turn {
        Turn {
            flags: turn_flag::BEGINS,
            row: 0,
            tile: 0,
            streams: self.at(self.work.streams),
            parts: 0,
            part_step: 0,
            row_step: 0,
            mix: constants,
            reads: constants + 64,
            places: self.at(self.work.reads),
            extra: self.at(self.work.embeddings),
            extra_step: 4 * WIDTH,
        }
    }

    fn pass(&mut self) -> Result<(), EngineError> {
        let layers = &self.share.layers;
        let routed = |layer: usize| {
            let feed = layers.get(layer).and_then(|layer| layer.feed.as_ref());
            feed.is_some_and(|feed| feed.routed.is_some())
        };
        let first = self.share.first;
        let twice = if routed(0) { turn_flag::TWICE } else { 0 };
        let jobs = self.turns(|b, row, tile| {
            let turn = b.reads(first);
            Job::turn(&Turn {
                flags: turn.flags | twice,
                row,
                tile,
                ..turn
            })
        });
        let mut ready = self.stage(&[], jobs);
        for (index, layer) in layers.iter().enumerate() {
            ready = self.layer(ready, layer, routed(index + 1))?;
        }
        self.leaves(ready);
        self.words(ready, self.at(self.work.logits));
        Ok(())
    }

    /// The readouts of the rows for the prediction head, from the read behind the last layer.
    fn leaves(&mut self, ready: Stage) {
        let numbers = self.numbers(0);
        let energies = self.energies(0);
        let jobs: Vec<_> = (0..self.rows)
            .map(|row| Job::leave(numbers, energies, row))
            .collect();
        self.stage(&[ready], jobs);
    }

    /// A pass of the prediction head: what its rows read joined and projected, the first of the streams from that, its layer and
    /// the words. Rows that answer nothing end in the cache.
    fn head(&mut self, join: &Join, answers: bool) -> Result<(), EngineError> {
        let codes = self.work.joined;
        let embeddings = self.at(self.work.embeddings);
        let jobs: Vec<_> = (0..self.rows)
            .flat_map(|row| [(row, 0), (row, 1)])
            .map(|(row, side)| {
                let to = codes.row(side * WIDTH / TILE, row).map(|at| self.at(at));
                Job::join([embeddings, join.gains[side]], to, row, side)
            })
            .collect();
        let joined = self.stage(&[], jobs);
        let raw = self.at(self.work.projected);
        let jobs = self.pieces(join.matrix, self.rows_of(&codes), raw, WIDTH);
        let projected = self.stage(&[joined], jobs);
        let first = self.share.first;
        let twice = if answers { turn_flag::TWICE } else { 0 };
        let jobs = self.turns(|b, row, tile| {
            Job::turn(&Turn {
                flags: turn_flag::FRESH | turn_flag::WRITES | twice,
                row,
                tile,
                parts: raw,
                part_step: 4 * WIDTH * MOST_ROWS,
                row_step: 4 * WIDTH,
                extra: 0,
                ..b.reads(first)
            })
        });
        let ready = self.stage(&[projected], jobs);
        let [layer] = self.share.layers.as_slice() else {
            return Err("a Nano head of other layers".into());
        };
        if answers {
            let ready = self.layer(ready, layer, false)?;
            self.leaves(ready);
            self.words(ready, self.at(self.work.drafted));
            return Ok(());
        }
        let Mixer::Sparse {
            inputs,
            norm,
            number,
            ..
        } = &layer.mixer
        else {
            return Err("a Nano head without a cache".into());
        };
        // the queries are for rows that attend
        let columns = self.columns(true);
        let (jobs, _) = self.inputs(&inputs[..3], columns);
        let products = self.stage(&[ready], jobs);
        self.keep(products, columns, *norm, *number);
        Ok(())
    }

    /// The products in front of a mixer, and where each matrix's numbers begin in a row.
    fn inputs(&self, inputs: &[Matrix], columns: usize) -> (Vec<Job>, Vec<usize>) {
        let (raw, read) = (self.at(self.work.mixer), self.read(0));
        let mut jobs = Vec::new();
        let mut before = Vec::with_capacity(inputs.len());
        let mut offset = 0;
        for &matrix in inputs {
            before.push(4 * offset);
            jobs.extend(self.pieces(matrix, read, raw + 4 * offset as u64, columns));
            offset += matrix.rows;
        }
        (jobs, before)
    }

    /// Where a sparse layer lies in a block of the cache.
    fn planes(&self, number: usize) -> Planes {
        let (block, cards) = match self.cache {
            Cache::Divided => (BLOCK, self.share.ranks),
            Cache::Whole => (LAYER_BLOCK, 1),
        };
        Planes {
            at: number * LAYER_BLOCK,
            block,
            bits: (cards * BLOCK_POSITIONS).trailing_zeros(),
        }
    }

    /// The numbers of a row's products in front of a mixer.
    fn columns(&self, sparse: bool) -> usize {
        match (sparse, self.cache) {
            (false, _) => mixer_columns(self.share.ranks),
            (true, Cache::Divided) => sparse_columns(1),
            (true, Cache::Whole) => sparse_columns(self.share.ranks),
        }
    }

    /// The slices of a divided cache that the card keeps.
    fn slices(&self) -> impl Iterator<Item = usize> + Clone + use<> {
        (self.share.rank..SLICES).step_by(self.share.ranks)
    }

    /// Take the rows into the cache of a sparse layer.
    fn keep(&mut self, wait: Stage, columns: usize, norm: u64, number: usize) -> Stage {
        let (raw, energies) = (self.at(self.work.mixer), self.energies(0));
        let step = 4 * columns;
        let layer = self.planes(number);
        let choices = self.at(self.work.choices);
        let kept: Vec<_> = (0..self.rows)
            .map(|row| {
                let line = raw + (row * step) as u64;
                let own = energies + (row * WIDTH / TILE * 4) as u64;
                let choice = choices + (row * CHOICE) as u64;
                Job::keep([line, own, norm, choice], step * MOST_ROWS, layer, row)
            })
            .collect();
        self.stage(&[wait], kept)
    }

    fn layer(&mut self, ready: Stage, layer: &Layer, next: bool) -> Result<Stage, EngineError> {
        let read = self.read(0);
        let columns = self.columns(matches!(layer.mixer, Mixer::Sparse { .. }));
        let inputs: &[Matrix] = match &layer.mixer {
            Mixer::Heads { inputs, .. } => inputs,
            Mixer::Sparse { inputs, .. } => inputs,
        };
        let (jobs, before) = self.inputs(inputs, columns);
        if inputs.iter().map(|matrix| matrix.rows).sum::<usize>() != columns {
            return Err("a Nano mixer of other inputs".into());
        }
        // The router goes in front of the mixer's products, which are more than the card runs at once: the experts then run
        // beside the mixer.
        let routed = layer.feed.as_ref().and_then(|feed| feed.routed.as_ref());
        let front = routed.map(|routed| self.route(ready, routed));
        let products = self.stage(&[ready], jobs);
        let (mixed, output, width) = match &layer.mixer {
            Mixer::Heads {
                output,
                constants,
                record,
                ..
            } => (
                self.heads(products, &before, columns, *constants, *record),
                output,
                HEADS * VALUE,
            ),
            Mixer::Sparse {
                output,
                norm,
                number,
                queries,
                asks,
                ..
            } => (
                self.attention(
                    [ready, products],
                    &before,
                    columns,
                    *norm,
                    (*queries, *asks),
                    *number,
                )?,
                output,
                QUERY_HEADS * CHANNELS,
            ),
        };
        let codes = Codes {
            tiles: width / self.share.ranks / TILE,
            ..self.work.mixed
        };
        // What the pass's end waits for goes in front of the experts, who have more jobs than the card runs at once: a job that
        // found no room would begin only behind them.
        let sum = self.sum(mixed, output, codes, width)?;
        let Some(feed) = &layer.feed else {
            return Ok(self.turn(&sum, None, layer.turns[0], next));
        };
        let ready = self.turn(&sum, None, layer.turns[0], false);
        let units = routed
            .zip(front)
            .map(|(routed, front)| (routed, self.units(front, routed)));
        let columns = feed.up.rows;
        let raw = self.at(self.work.pair);
        let jobs = self.pieces(feed.up, read, raw, columns);
        let raised = self.stage(&[ready], jobs);
        let hidden = Codes {
            tiles: columns / TILE,
            ..self.work.hidden
        };
        let jobs = self.activated(true, raw, columns, self.energies(0), &hidden);
        let hot = self.stage(&[raised], jobs);
        let latent = units.map(|(routed, units)| self.answers(units, routed));
        let extra = latent.transpose()?.map(|(ready, matrix)| {
            let to = self.at(self.work.up);
            let rows = self.rows_of(&self.work.routed);
            let jobs = self.product(matrix, 0, rows, |job| Leaves::Rows {
                to: to + (job * JOB_ROWS * 4) as u64,
                step: 4 * WIDTH,
            });
            self.stage(&[ready], jobs)
        });
        let sum = self.sum(hot, &feed.down, hidden, columns * self.share.ranks)?;
        Ok(self.turn(&sum, extra, layer.turns[1], next))
    }

    /// The sums of `columns` rows of a product in [`PIECES`] pieces, rounded to codes, activated if asked.
    fn activated(
        &self,
        active: bool,
        raw: u64,
        columns: usize,
        energies: u64,
        to: &Codes,
    ) -> Vec<Job> {
        let step = 4 * columns;
        self.batches()
            .flat_map(|row| (0..columns / (2 * TILE)).map(move |job| (row, job)))
            .map(|(row, job)| {
                let [codes, scales] = to.tile(2 * job);
                Job::activate(&Activate {
                    active,
                    row,
                    pieces: raw + (job * 2 * TILE * 4) as u64,
                    piece_step: step * MOST_ROWS,
                    row_step: step,
                    energies,
                    codes: self.at(codes),
                    scales: self.at(scales),
                    steps: to.steps(),
                })
            })
            .collect()
    }

    fn heads(
        &mut self,
        wait: Stage,
        before: &[usize],
        columns: usize,
        constants: u64,
        record: usize,
    ) -> Stage {
        let own = HEADS / self.share.ranks;
        let [query, key, value, gate, rate] = std::array::from_fn(|i| before[i]);
        let codes = Codes {
            tiles: HEADS * VALUE / self.share.ranks / TILE,
            ..self.work.mixed
        };
        let jobs: Vec<_> = (0..self.rows)
            .flat_map(|run| (0..own).map(move |head| (run, head)))
            .map(|(run, head)| {
                let [codes_at, scales] = codes.tile(head * VALUE / TILE);
                Job::head(&Head {
                    run,
                    raw: self.at(self.work.mixer),
                    piece_step: 4 * columns * MOST_ROWS,
                    row_step: 4 * columns,
                    energies: self.energies(0),
                    constants: constants + (head * CONSTANTS) as u64,
                    record: record + head * HEAD,
                    codes: self.at(codes_at),
                    scales: self.at(scales),
                    steps: codes.steps(),
                    inputs: [
                        query + 4 * KEY * head,
                        key + 4 * KEY * head,
                        4 * KEY * own,
                        value + 4 * VALUE * head,
                        4 * VALUE * own,
                        gate + 4 * VALUE * head,
                        rate + 4 * (self.share.rank * own + head),
                    ],
                })
            })
            .collect();
        self.stage(&[wait], jobs)
    }

    /// Choose the positions of every row that sees more than it attends to: jobs that a pass without such a row leaves out, and
    /// `behind` them those of the attention that only such a row has.
    fn choose(
        &mut self,
        ready: Stage,
        kept: Stage,
        (matrix, asks): (Matrix, u64),
        layer: Planes,
        behind: Vec<Job>,
    ) -> Result<[Stage; 2], EngineError> {
        let begins = self.jobs.len();
        let numbers = self.numbers(0);
        let energies = self.energies(0);
        let choice = self.at(self.work.choices);
        let seen = self.work.seen;
        let apart = seen.apart();
        let [first, flags] = seen.slice(0);
        let scores = self.at(first);
        let of = move |row: usize| [choice + (row * CHOICE) as u64, scores];
        let asks: Vec<_> = (0..self.rows)
            .map(|row| {
                let numbers = numbers + (row * 4 * WIDTH) as u64;
                let own = energies + (row * WIDTH / TILE * 4) as u64;
                let codes = self.work.asked.row(0, row).map(|place| self.at(place));
                Job::ask([numbers, own, asks, of(row)[0]], codes, row)
            })
            .collect();
        let asked = self.stage(&[ready], asks);
        let (raw, step) = (self.at(self.work.queries), 4 * ASKED);
        let jobs = self.pieces(matrix, self.rows_of(&self.work.asked), raw, ASKED);
        if matrix.rows != ASKED {
            return Err("a Nano selection of other queries".into());
        }
        let queries = self.stage(&[asked], jobs);
        // one row alone wants all of the card
        let count = self.rows;
        let slices = self.slices();
        let shares = (256 / count).max(16) * self.share.ranks / SLICES;
        let rows = 0..count;
        let scans = rows.clone().flat_map(|row| {
            let places = slices
                .clone()
                .flat_map(move |slice| (0..shares).map(move |share| (slice, share)));
            places.map(move |(slice, share)| {
                let [choice, scores] = of(row);
                Job::scan(
                    [
                        raw + (row * step) as u64,
                        choice,
                        scores + (slice * apart) as u64,
                    ],
                    step * MOST_ROWS,
                    layer,
                    slice,
                    [row, share, shares],
                )
            })
        });
        let scans: Vec<_> = scans.collect();
        let scanned = self.stage(&[kept, queries], scans);
        // every card has all scores behind the exchange
        let number = self.exchanges;
        self.exchanges += 1;
        let tells = slices.map(|slice| Job::tell(seen.slice(slice), 0, None, slice).tells(number));
        self.stage(&[scanned], tells);
        let pairs = rows
            .clone()
            .flat_map(|row| (0..SHARES / 2).map(move |pair| (row, pair)));
        let counts = pairs
            .clone()
            .map(|(row, pair)| Job::count(of(row), apart, row, pair).hears(number, flags, FLAG));
        let counted = self.stage(&[], counts);
        let marks = pairs
            .clone()
            .map(|(row, pair)| Job::mark(of(row), apart, row, pair));
        let marked = self.stage(&[counted], marks);
        let settles = rows.clone().map(|row| Job::settle(of(row), apart, row));
        let settled = self.stage(&[marked], settles);
        let lists = pairs.map(|(row, pair)| Job::list(of(row), apart, row, pair));
        let listed = self.stage(&[settled], lists);
        let dealt = self.stage(&[listed], rows.map(|row| Job::deal(of(row)[0], row)));
        let behind = self.stage(&[kept, dealt], behind);
        self.choices.push(begins..self.jobs.len());
        Ok([dealt, behind])
    }

    fn attention(
        &mut self,
        [ready, wait]: [Stage; 2],
        before: &[usize],
        columns: usize,
        norm: u64,
        asks: (Matrix, u64),
        number: usize,
    ) -> Result<Stage, EngineError> {
        let raw = self.at(self.work.mixer);
        let first = self.energies(0);
        let energies = move |row: usize| first + (row * WIDTH / TILE * 4) as u64;
        let (step, piece) = (4 * columns, 4 * columns * MOST_ROWS);
        let layer = self.planes(number);
        let line = move |row: usize| raw + (row * step) as u64;
        let kept = self.keep(wait, columns, norm, number);
        let choices = self.at(self.work.choices);
        let choice = move |row: usize| choices + (row * CHOICE) as u64;
        let own = QUERY_HEADS / self.share.ranks;
        let (slices, heads): (Vec<_>, _) = match self.cache {
            Cache::Divided => (
                self.slices()
                    .map(|index| CacheSlice { index, of: SLICES })
                    .collect(),
                QUERY_HEADS,
            ),
            Cache::Whole => (vec![CacheSlice { index: 0, of: 1 }], own),
        };
        let records = self.at(self.work.records);
        let count = slices.len();
        let record = move |row: usize, slice: usize, head: usize| {
            records + (((row * count + slice) * heads + head) * RUNS * RECORD) as u64
        };
        let queries = before[3];
        let runs = |runs: Range<usize>| {
            let mut jobs = Vec::new();
            for row in 0..self.rows {
                for (place, &slice) in slices.iter().enumerate() {
                    for head in (0..heads).step_by(CHUNK_HEADS) {
                        let raw = line(row) + (queries + 4 * CHANNELS * head) as u64;
                        jobs.extend(runs.clone().map(|run| {
                            let to = record(row, place, head) + (run * RECORD) as u64;
                            Job::attend(
                                [raw, energies(row), to, choice(row)],
                                piece,
                                layer,
                                slice,
                                [row, run * CHUNK, RUNS * RECORD],
                            )
                        }));
                    }
                }
            }
            jobs
        };
        // a row without a choice has no more runs in a slice than an equal part of what a row attends to
        let most = RUNS / slices[0].of;
        let (few, more) = (runs(0..most), runs(most..RUNS));
        let few: Vec<_> = few.into_iter().map(Job::chooses).collect();
        let [chosen, more] = self.choose(ready, kept, asks, layer, more)?;
        let seen = [self.stage(&[kept, chosen], few), more];
        let codes = Codes {
            tiles: QUERY_HEADS * CHANNELS / self.share.ranks / TILE,
            ..self.work.mixed
        };
        let coded = |b: &Self, head: usize| Folded::Codes {
            to: codes.tile(head * CHANNELS / TILE).map(|place| b.at(place)),
            steps: codes.steps(),
        };
        let runs_of = |row: usize, place: usize, head: usize| {
            let values = record(row, place, head);
            FoldRecords {
                values,
                heads: values + (4 * CHANNELS) as u64,
                step: RECORD,
                count: Folds::Runs(slices[place]),
            }
        };
        let of_row = |row: usize| (0..own).map(move |head| (row, head));
        if self.cache == Cache::Whole {
            let jobs = (0..self.rows).flat_map(of_row).map(|(row, head)| {
                Job::fold(&runs_of(row, 0, head), choice(row), coded(self, head), row).chooses()
            });
            let jobs: Vec<_> = jobs.collect();
            return Ok(self.stage(&seen, jobs));
        }
        // every slice's record goes to the card that has the head's output
        let slot = self.work.slices;
        let place_of = |card: usize, slice: usize, row: usize, head: usize| {
            let line = slot.row(slice, row) + card * slot.bytes();
            (line + head * LINE, line + own * LINE + 16 * head)
        };
        let mut jobs = Vec::new();
        for row in 0..self.rows {
            for (place, slice) in slices.iter().enumerate() {
                jobs.extend((0..heads).map(|head| {
                    let (values, top) = place_of(head / own, slice.index, row, head % own);
                    let to = Folded::Record {
                        values: self.at(values),
                        head: self.at(top),
                    };
                    Job::fold(&runs_of(row, place, head), choice(row), to, row).chooses()
                }));
            }
        }
        let folded = self.stage(&seen, jobs);
        let number = self.exchanges;
        self.exchanges += 1;
        let lines = slice_lines(self.share.ranks);
        let tells = slices.iter().map(|slice| {
            let part = slot.part(slice.index);
            let places = [part + FLAG, part];
            Job::tell(places, slot.bytes(), Some(lines), slice.index).tells(number)
        });
        let tells: Vec<_> = tells.collect();
        self.stage(&[folded], tells);
        let rank = self.share.rank;
        let jobs = (0..self.rows).flat_map(of_row).map(|(row, head)| {
            let (values, top) = place_of(rank, 0, row, head);
            let from = FoldRecords {
                values: self.at(values),
                heads: self.at(top),
                step: slot.apart(),
                count: Folds::Slices,
            };
            Job::fold(&from, choice(row), coded(self, head), row).hears(
                number,
                slot.part(0) + rank * slot.bytes(),
                slot.apart(),
            )
        });
        let jobs: Vec<_> = jobs.collect();
        Ok(self.stage(&[], jobs))
    }

    /// Choose the experts of every row and round what goes into them.
    fn route(&mut self, ready: Stage, routed: &Routed) -> [Stage; 2] {
        let numbers = self.numbers(1);
        let scores = self.at(self.work.scores);
        let line = 4 * EXPERTS;
        let raw = self.at(self.work.down);
        let batches = self.batches();
        let jobs = batches.flat_map(|row| (0..EXPERTS).step_by(2).map(move |expert| (row, expert)));
        let jobs = jobs.map(|(row, expert)| {
            Job::route(
                routed.router + (expert * 2 * WIDTH) as u64,
                numbers + (row * 4 * WIDTH) as u64,
                scores + (row * line + 4 * expert) as u64,
                row,
            )
        });
        let scored = self.stage(&[ready], jobs);
        let jobs = self.pieces(routed.down, self.read(1), raw, LATENT);
        let down = self.stage(&[ready], jobs);
        let (energies, picks) = (self.energies(1), self.at(self.work.picks));
        let jobs = (0..self.rows).map(|row| {
            Job::pick(
                scores + (row * line) as u64,
                energies + (row * WIDTH / TILE * 4) as u64,
                routed.biases,
                picks + (row * PICK_ROW) as u64,
                row,
            )
        });
        let picked = self.stage(&[scored], jobs);
        let jobs = self.activated(false, raw, LATENT, energies, &self.work.latent);
        [self.stage(&[down], jobs), picked]
    }

    /// Where a row's record has the expert of a pick.
    fn pick(&self, row: usize, pick: usize) -> u64 {
        self.at(self.work.picks + row * PICK_ROW + 4 * pick)
    }

    /// Every row's picks.
    fn picks(&self) -> impl Iterator<Item = (usize, usize)> + Clone + use<> {
        (0..self.rows).flat_map(|row| (0..PICKS).map(move |own| (row, own)))
    }

    /// Job `job` of the `rows` rows that a matrix has for an expert, for a row's pick, over a row of codes.
    fn expert(
        &self,
        matrix: Matrix,
        [job, rows]: [usize; 2],
        tiles: usize,
        [codes, scales]: [usize; 2],
        (row, own): (usize, usize),
        leaves: Leaves,
    ) -> Job {
        Job::product(
            matrix.kind,
            &Product {
                weights: matrix.job(job, 0),
                unit: matrix.unit,
                tiles,
                codes: self.at(codes),
                scales: self.at(scales),
                steps: Steps {
                    codes: 0,
                    scales: 0,
                },
                pick: self.pick(row, own),
                expert: rows / 16 * matrix.unit,
                row: Some(row),
                leaves,
            },
        )
    }

    /// The hidden units of every row's experts.
    fn units(&mut self, front: [Stage; 2], routed: &Routed) -> Stage {
        let work = self.work;
        let units = HIDDEN / self.share.ranks;
        let mut ups = Vec::new();
        for (row, own) in self.picks() {
            let from = work.latent.row(0, row);
            ups.extend((0..units / JOB_ROWS).map(|job| {
                let [to, scale] = work.units(own).row(job, row).map(|place| self.at(place));
                let leaves = Leaves::Codes { to, scale };
                let tiles = LATENT / TILE;
                self.expert(routed.units, [job, units], tiles, from, (row, own), leaves)
            }));
        }
        self.stage(&front, ups)
    }

    /// Add the experts of every row and norm their sum. The answer waits with the matrix that widens it.
    fn answers(&mut self, units: Stage, routed: &Routed) -> Result<(Stage, Matrix), EngineError> {
        let work = self.work;
        let answer = |index: usize, row: usize, own: usize| {
            work.answers + ((index * MOST_ROWS + row) * PICKS + own) * LATENT * 4
        };
        let mut downs = Vec::new();
        for (index, _) in self.parts.clone().enumerate() {
            let matrix = *routed
                .answers
                .get(index)
                .ok_or("missing part of the Nano experts")?;
            for (row, own) in self.picks() {
                let from = work.units(own).row(index * matrix.tiles, row);
                downs.extend((0..LATENT / JOB_ROWS).map(|job| {
                    let to = self.at(answer(index, row, own) + job * JOB_ROWS * 4);
                    let leaves = Leaves::Rows { to, step: 0 };
                    let tiles = matrix.tiles;
                    self.expert(matrix, [job, LATENT], tiles, from, (row, own), leaves)
                }));
            }
        }
        let slot = work.latents[self.latents % 2];
        let number = self.exchanges;
        let parts = self.parts.clone().enumerate();
        let parts: Vec<_> = parts
            .map(|(index, part)| (index, part, self.counter(self.rows)))
            .collect();
        let weighed: Vec<_> = parts
            .into_iter()
            .flat_map(|(index, part, counter)| {
                (0..self.rows).map(move |row| (index, part, counter, row))
            })
            .map(|(index, part, counter, row)| {
                Job::weigh(
                    [self.at(answer(index, row, 0)), self.pick(row, 0)],
                    LATENT * 4,
                    [slot.row(part, row), slot.part(part)],
                    [counter, FULL],
                    row,
                )
                .tells(number)
            })
            .collect();
        let latents: Vec<_> = (0..self.rows)
            .map(|row| {
                let parts = self.at(slot.row(0, row));
                let to = work.routed.row(0, row).map(|place| self.at(place));
                Job::latent(parts, slot.apart(), routed.gains, to, row).hears(
                    number,
                    slot.part(0),
                    slot.apart(),
                )
            })
            .collect();
        self.latents += 1;
        self.exchanges += 1;
        let answered = self.stage(&[units], downs);
        self.stage(&[answered], weighed);
        Ok((self.stage(&[], latents), routed.up))
    }

    /// The sums of the output matrix, which go to `logits`, and the best word of every row.
    fn words(&mut self, ready: Stage, logits: u64) {
        let ranks = self.share.ranks;
        let own = VOCABULARY / ranks;
        let best = self.at(self.work.candidates);
        let first = (self.share.rank * own) as u32;
        let jobs = self.product(self.share.output, 0, self.read(0), |job| Leaves::Best {
            to: logits + (job * JOB_ROWS * 4) as u64,
            step: 4 * own,
            best: best + (job * JOB_ROWS / 16 * 8) as u64,
            each: 8 * candidates(ranks),
            first: first + (job * JOB_ROWS) as u32,
        });
        let summed = self.stage(&[ready], jobs);
        let (to, energies) = (self.at(self.work.best), self.energies(0));
        let jobs = (0..self.rows).map(|row| {
            let from = best + (row * 8 * candidates(ranks)) as u64;
            let own = energies + (row * WIDTH / TILE * 4) as u64;
            let sums = logits + (row * 4 * VOCABULARY / ranks) as u64;
            let to = to + (ANSWER * row) as u64;
            let count = [candidates(ranks), first as usize];
            Job::best([from, own, sums, to], count, row)
        });
        self.stage(&[summed], jobs);
    }
}

/// A sum on its way to every rank.
#[derive(Clone, Copy)]
struct Sum {
    slot: Slot,
    number: usize,
}

/// The parts of a sum that every rank waits for, and a head's values in the lines of a slice's part.
const _: () = assert!(SUM_PARTS == 4 && READ.is_multiple_of(16));
const _: () = assert!(4 * CHANNELS == LINE && 16 * QUERY_HEADS <= LINE && FLAG.is_multiple_of(16));

#[cfg(test)]
mod tests;
