// =============================================================================
// File: table.rs
// Description: The jobs of a Nano tensor group's pass on one card, in an order in which none waits for a later one.
// Example: let table = Table::new(&share, &work, base, rows)?;
// =============================================================================

use super::places::*;
use crate::emitter::kernels::nano_chain::jobs::{
    Activate, Head, Job, Leaves, Planes, Product, Steps, Turn,
};
use crate::emitter::kernels::nano_chain::{
    ANSWER, BATCH, CHOICE, CHUNK, CHUNK_HEADS, CONSTANTS, CUTS, HEAD, LAYER_BLOCK, PICK_ROW, PICKS,
    READ, RECORD, ReadPlaces, SHARES, TILE, TURN_TILES, turn_flag,
};
use crate::engine::EngineError;
use std::ops::Range;
use tenta_tensor_parallel::nemochonk::group::{SUM_PARTS, group_parts, part_columns};

/// Jobs that others wait for: their counter, and how many they are.
#[derive(Clone, Copy, Debug)]
struct Stage {
    counter: usize,
    jobs: usize,
}

/// The jobs of a pass of so many rows.
pub(super) struct Table {
    pub jobs: Vec<Job>,
    pub counters: usize,
    /// The exchanges of a pass. The number of its first is the pass's stamp.
    pub exchanges: usize,
    /// The first of the jobs of a choice in every sparse layer, and how many each has.
    pub cuts: [usize; CUTS],
    pub cut: usize,
    /// How many jobs there are up to the end of every stage.
    #[cfg(test)]
    pub ends: Vec<usize>,
}

/// Where the rows of a read lie for a product.
#[derive(Clone, Copy)]
struct Rows {
    codes: u64,
    scales: u64,
    steps: Steps,
    tiles: usize,
}

impl Rows {
    /// So many tiles from one on.
    fn part(self, tile: usize, tiles: usize) -> Self {
        use crate::emitter::kernels::nano_chain::{TILE_CODES, TILE_SCALES};
        Self {
            codes: self.codes + (tile * TILE_CODES) as u64,
            scales: self.scales + (tile * TILE_SCALES) as u64,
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
    /// The bytes of a block of the cache over all the layers that it has.
    block: usize,
    jobs: Vec<Job>,
    counters: usize,
    exchanges: usize,
    /// How many sums went to the streams and how many of the experts, whose slots take turns.
    sums: usize,
    latents: usize,
    /// The jobs of a choice, by sparse layer.
    choices: Vec<Range<usize>>,
    #[cfg(test)]
    ends: Vec<usize>,
}

impl Table {
    /// The pass of a card whose work lies at `base`. It takes fewer rows too: the jobs of a row that is not there end at once.
    pub fn new(share: &Share, work: &Work, base: u64, rows: usize) -> Result<Self, EngineError> {
        Self::of(share, work, base, rows, BLOCK, |builder| builder.pass())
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
        Self::of(share, work, base, rows, LAYER_BLOCK, |builder| {
            builder.head(join, answers)
        })
    }

    fn of(
        share: &Share,
        work: &Work,
        base: u64,
        rows: usize,
        block: usize,
        build: impl FnOnce(&mut Builder<'_>) -> Result<(), EngineError>,
    ) -> Result<Self, EngineError> {
        let parts = group_parts(share.ranks).map_err(|e| EngineError(e.to_string()))?;
        let parts = parts.get(share.rank).cloned();
        let mut b = Builder {
            share,
            work,
            base,
            rows,
            parts: parts.ok_or("a rank outside its Nano group")?,
            block,
            jobs: Vec::new(),
            counters: 0,
            exchanges: 0,
            sums: 0,
            latents: 0,
            choices: Vec::new(),
            #[cfg(test)]
            ends: Vec::new(),
        };
        build(&mut b)?;
        if b.counters > COUNTERS {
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

    /// Add jobs that wait for up to two stages.
    fn stage(&mut self, behind: &[Stage], jobs: impl IntoIterator<Item = Job>) -> Stage {
        let counter = self.counters;
        self.counters += 1;
        let before = self.jobs.len();
        self.jobs.extend(jobs.into_iter().map(|job| {
            behind
                .iter()
                .enumerate()
                .fold(job.counts(counter), |job, (i, stage)| {
                    job.behind(i, stage.counter, stage.jobs)
                })
        }));
        #[cfg(test)]
        self.ends.push(self.jobs.len());
        Stage {
            counter,
            jobs: self.jobs.len() - before,
        }
    }

    fn batches(&self) -> impl Iterator<Item = usize> + Clone + use<> {
        (0..self.rows).step_by(BATCH)
    }

    /// The first or the second read of the last turn.
    fn read(&self, side: usize) -> Rows {
        let at = self.at(self.work.reads + side * ReadPlaces::BYTES);
        let tiles = WIDTH / TILE;
        Rows {
            codes: at + ReadPlaces::CODES as u64,
            scales: at + ReadPlaces::SCALES as u64,
            steps: Codes { at: 0, tiles }.steps(),
            tiles,
        }
    }

    fn energies(&self, side: usize) -> u64 {
        self.at(self.work.reads + side * ReadPlaces::BYTES + ReadPlaces::ENERGIES)
    }

    fn rows_of(&self, codes: &Codes) -> Rows {
        let [at, scales] = codes.tile(0);
        Rows {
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
                    matrix.fp4,
                    &Product {
                        weights: matrix.job(job, first_tile),
                        unit: matrix.unit(),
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
                let to = to + (piece * step * self.rows) as u64;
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
        // the jobs of a part count themselves, for the last of them to send it
        let counters = self.counters;
        self.counters += self.parts.len();
        let mut jobs = Vec::new();
        for (index, part) in self.parts.clone().enumerate() {
            let (cut, matrix) = cuts
                .get(part)
                .zip(parts.get(index))
                .ok_or("missing part of a Nano sum")?;
            let tiles = cut.own.len() / TILE;
            let skipped = (cut.own.start - cut.stored.start) / TILE;
            let made = self.product(*matrix, skipped, rows.part(index * tiles, tiles), |job| {
                Leaves::Sent {
                    to: slot.row(part, 0) + job * JOB_ROWS * 4,
                    step: 4 * WIDTH,
                    part: slot.part(part),
                    counter: counters + index,
                    jobs: matrix.jobs(),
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

    /// The readouts of the rows for the prediction head, by the read behind the last layer.
    fn leaves(&mut self, ready: Stage) {
        let last = self.share.layers.last().map_or(0, |layer| layer.turns[1]);
        let reads = self.reads(last).reads;
        let streams = self.at(self.work.streams);
        let jobs: Vec<_> = (0..self.rows)
            .map(|row| Job::leave(streams, reads, row))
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
                part_step: 4 * WIDTH * b.rows,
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
        let columns = mixer_columns(self.share.ranks, true);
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
        Planes {
            at: number * LAYER_BLOCK,
            block: self.block,
        }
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
                Job::keep([line, own, norm, choice], step * self.rows, layer, row)
            })
            .collect();
        self.stage(&[wait], kept)
    }

    fn layer(&mut self, ready: Stage, layer: &Layer, next: bool) -> Result<Stage, EngineError> {
        let read = self.read(0);
        let columns = mixer_columns(
            self.share.ranks,
            matches!(layer.mixer, Mixer::Sparse { .. }),
        );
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
                    piece_step: step * self.rows,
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
                    piece_step: 4 * columns * self.rows,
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

    /// Choose the positions of every row that sees more than it attends to: jobs that a pass without such a row leaves out.
    fn choose(
        &mut self,
        ready: Stage,
        kept: Stage,
        (matrix, asks): (Matrix, u64),
        layer: Planes,
    ) -> Result<Stage, EngineError> {
        let begins = self.jobs.len();
        let places = self.at(self.work.reads);
        let energies = self.energies(0);
        let choice = self.at(self.work.choices);
        let scores = self.at(self.work.seen);
        let window = 4 * self.work.window;
        let of = move |row: usize| {
            [
                choice + (row * CHOICE) as u64,
                scores + (row * window) as u64,
            ]
        };
        let asks: Vec<_> = (0..self.rows)
            .map(|row| {
                let numbers = places + (ReadPlaces::ROWS + row * 4 * WIDTH) as u64;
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
        let shares = (256 / count).max(16);
        let rows = 0..count;
        let scans = rows.clone().flat_map(|row| {
            (0..shares).map(move |share| {
                let [choice, scores] = of(row);
                Job::scan(
                    [raw + (row * step) as u64, choice, scores],
                    step * count,
                    layer,
                    [row, share, shares],
                )
            })
        });
        let scans: Vec<_> = scans.collect();
        let scanned = self.stage(&[kept, queries], scans);
        let pairs = rows
            .clone()
            .flat_map(|row| (0..SHARES / 2).map(move |pair| (row, pair)));
        let marks = pairs
            .clone()
            .map(|(row, pair)| Job::mark(of(row), row, pair));
        let marked = self.stage(&[scanned], marks);
        let settled = self.stage(&[marked], rows.map(|row| Job::settle(of(row), row)));
        let lists = pairs.map(|(row, pair)| Job::list(of(row), row, pair));
        let listed = self.stage(&[settled], lists);
        self.choices.push(begins..self.jobs.len());
        Ok(listed)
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
        let (step, piece) = (4 * columns, 4 * columns * self.rows);
        let layer = self.planes(number);
        let line = move |row: usize| raw + (row * step) as u64;
        let kept = self.keep(wait, columns, norm, number);
        let chosen = self.choose(ready, kept, asks, layer)?;
        let choices = self.at(self.work.choices);
        let choice = move |row: usize| choices + (row * CHOICE) as u64;
        let own = QUERY_HEADS / self.share.ranks;
        let chunks = ATTENDED / CHUNK;
        let of_head = ATTENDED / CHUNK * RECORD;
        let records = self.at(self.work.records);
        let record = move |row: usize, head: usize| records + ((row * own + head) * of_head) as u64;
        let queries = before[3];
        let mut jobs = Vec::new();
        for row in 0..self.rows {
            for head in (0..own).step_by(CHUNK_HEADS) {
                let raw = line(row) + (queries + 4 * CHANNELS * head) as u64;
                jobs.extend((0..chunks).map(|chunk| {
                    let to = record(row, head) + (chunk * RECORD) as u64;
                    Job::attend(
                        [raw, energies(row), to, choice(row)],
                        piece,
                        layer,
                        [row, chunk * CHUNK, of_head],
                    )
                    .chooses()
                }));
            }
        }
        let seen = self.stage(&[kept, chosen], jobs);
        let codes = Codes {
            tiles: QUERY_HEADS * CHANNELS / self.share.ranks / TILE,
            ..self.work.mixed
        };
        let mut jobs = Vec::new();
        for row in 0..self.rows {
            jobs.extend((0..own).map(|head| {
                let places = codes
                    .tile(head * CHANNELS / TILE)
                    .map(|place| self.at(place));
                Job::fold([record(row, head), choice(row)], places, codes.steps(), row)
            }));
        }
        Ok(self.stage(&[seen], jobs))
    }

    /// Choose the experts of every row and round what goes into them.
    fn route(&mut self, ready: Stage, routed: &Routed) -> [Stage; 2] {
        let numbers = self.at(self.work.reads + ReadPlaces::BYTES + ReadPlaces::ROWS);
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
            matrix.fp4,
            &Product {
                weights: matrix.job(job, 0),
                unit: matrix.unit(),
                tiles,
                codes: self.at(codes),
                scales: self.at(scales),
                steps: Steps {
                    codes: 0,
                    scales: 0,
                },
                pick: self.pick(row, own),
                expert: rows / 16 * matrix.unit(),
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
            work.answers + ((index * self.rows + row) * PICKS + own) * LATENT * 4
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
        let counters = self.counters;
        self.counters += self.parts.len();
        let weighed: Vec<_> = self
            .parts
            .clone()
            .enumerate()
            .flat_map(|(index, part)| (0..self.rows).map(move |row| (index, part, row)))
            .map(|(index, part, row)| {
                Job::weigh(
                    [self.at(answer(index, row, 0)), self.pick(row, 0)],
                    LATENT * 4,
                    [slot.row(part, row), slot.part(part)],
                    [counters + index, self.rows],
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

/// The parts of a sum that every rank waits for.
const _: () = assert!(SUM_PARTS == 4 && READ.is_multiple_of(16));

#[cfg(test)]
mod tests;
