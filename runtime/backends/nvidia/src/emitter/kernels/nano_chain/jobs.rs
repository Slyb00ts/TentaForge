// =============================================================================
// File: jobs.rs
// Description: The jobs of a Nano chain as its table has them.
// Example: let job = Job::product(TileKind::Fp4, &product).behind(0, counter, 96).counts(done);
// =============================================================================

use super::{JOB, Op, field};

/// One line of a chain's table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Job([u8; JOB]);

/// The bytes from one of a kind to the next, in the order in which the kernel names them.
#[derive(Clone, Copy, Debug)]
pub struct Steps {
    pub codes: usize,
    pub scales: usize,
}

/// 32 rows of a matrix by rows of the pass.
#[derive(Clone, Copy, Debug)]
pub struct Product {
    /// The matrix's tiles at the job's first row and column, the bytes of all tiles of 16 rows and the tiles to multiply.
    pub weights: u64,
    pub unit: usize,
    pub tiles: usize,
    pub codes: u64,
    pub scales: u64,
    pub steps: Steps,
    /// Where the pick of a row names the expert, and the bytes of an expert. None: zero.
    pub pick: u64,
    pub expert: usize,
    /// The one row that the job is for, else all of the pass.
    pub row: Option<usize>,
    pub leaves: Leaves,
}

/// Where a product's sums go.
#[derive(Clone, Copy, Debug)]
pub enum Leaves {
    /// The rows of numbers `step` bytes apart.
    Rows { to: u64, step: usize },
    /// As [`Self::Rows`] at a place of the card's work, in the `part` of a sum. The last of the `jobs` that count themselves at
    /// `counter` sends it to every rank.
    Sent {
        to: usize,
        step: usize,
        part: usize,
        counter: usize,
        jobs: usize,
    },
    /// One row, activated, in the form of the pass's rows, and the scale of its codes.
    Codes { to: u64, scale: u64 },
    /// As [`Self::Rows`], and the best word of each warp's sixteen, `each` bytes from row to row. `first` is the job's first word.
    Best {
        to: u64,
        step: usize,
        best: u64,
        each: usize,
        first: u32,
    },
}

/// A turn of the streams.
#[derive(Clone, Copy, Debug)]
pub struct Turn {
    /// The [`super::turn_flag`]s.
    pub flags: u32,
    pub row: usize,
    pub tile: usize,
    pub streams: u64,
    /// The first part.
    pub parts: u64,
    pub part_step: usize,
    pub row_step: usize,
    pub mix: u64,
    pub reads: u64,
    pub places: u64,
    /// The rows to begin with, or a second update.
    pub extra: u64,
    pub extra_step: usize,
}

/// The activation of 64 rows' sums.
#[derive(Clone, Copy, Debug)]
pub struct Activate {
    pub active: bool,
    pub row: usize,
    pub pieces: u64,
    pub piece_step: usize,
    pub row_step: usize,
    pub energies: u64,
    pub codes: u64,
    pub scales: u64,
    pub steps: Steps,
}

/// A head of the recurrence over a run.
#[derive(Clone, Copy, Debug)]
pub struct Head {
    pub run: usize,
    pub raw: u64,
    pub piece_step: usize,
    pub row_step: usize,
    pub energies: u64,
    pub constants: u64,
    /// The place of the head in a seat's record.
    pub record: usize,
    pub codes: u64,
    pub scales: u64,
    pub steps: Steps,
    /// The bytes in a row's products before the head's query, its first key, the next key, its first value, the next value, its
    /// gate and its rate.
    pub inputs: [usize; 7],
}

/// Where a sparse layer lies in a block of the cache, the bytes of the block over all of them, and the bits of a position below
/// the number of its block, of which a card has a piece.
#[derive(Clone, Copy, Debug)]
pub struct Planes {
    pub at: usize,
    pub block: usize,
    pub bits: u32,
}

/// One of the slices that the positions of a cache go round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheSlice {
    pub index: usize,
    pub of: usize,
}

/// Where a fold has a head's records from: the values and the maximum of the first and the bytes between two of them.
#[derive(Clone, Copy, Debug)]
pub struct FoldRecords {
    pub values: u64,
    pub heads: u64,
    pub step: usize,
    pub count: Folds,
}

/// How many records a fold takes.
#[derive(Clone, Copy, Debug)]
pub enum Folds {
    /// As many as the row has runs of [`super::CHUNK`] positions in the slice.
    Runs(CacheSlice),
    /// One of every slice.
    Slices,
}

/// Where a fold leaves a head.
#[derive(Clone, Copy, Debug)]
pub enum Folded {
    /// As codes, from the first tile's on, with their scales.
    Codes { to: [u64; 2], steps: Steps },
    /// As one record.
    Record { values: u64, head: u64 },
}

impl Job {
    fn new(op: Op, addresses: &[u64], numbers: &[usize]) -> Self {
        let mut job = Self([0; JOB]);
        job.number(field::OP, op as u32);
        for (at, value) in field::A.into_iter().zip(addresses) {
            job.0[at..at + 8].copy_from_slice(&value.to_le_bytes());
        }
        for (at, &value) in field::N.into_iter().zip(numbers) {
            job.number(at, word(value));
        }
        job
    }

    fn number(&mut self, at: usize, value: u32) {
        self.0[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }

    #[must_use]
    pub const fn bytes(&self) -> &[u8; JOB] {
        &self.0
    }

    /// Word `at` of the job.
    #[must_use]
    pub fn word(&self, at: usize) -> u32 {
        self.0
            .get(at..at + 4)
            .and_then(|bytes| bytes.try_into().ok())
            .map_or(0, u32::from_le_bytes)
    }

    /// Wait, first or second, until a counter has `need`.
    #[must_use]
    pub fn behind(mut self, wait: usize, counter: usize, need: usize) -> Self {
        self.number(field::WAITS[wait], word(counter));
        self.number(field::WAITS[wait] + 4, word(need));
        self
    }

    /// The second wait is for a choice, which a pass may do without.
    #[must_use]
    pub fn chooses(mut self) -> Self {
        self.number(field::OP, self.word(field::OP) | field::CHOOSES);
        self
    }

    /// Wait for the flag of every part of an exchange, the first part's at a place of the card's work.
    #[must_use]
    pub fn hears(mut self, exchange: usize, flags: usize, apart: usize) -> Self {
        self.number(field::OP, self.word(field::OP) | field::HEARS);
        self.number(field::EXCHANGE, word(exchange));
        self.number(field::FLAGS, word(flags));
        self.number(field::N[11], word(apart));
        self
    }

    /// Tell the other ranks under the number of this exchange.
    #[must_use]
    pub fn tells(mut self, exchange: usize) -> Self {
        self.number(field::EXCHANGE, word(exchange));
        self
    }

    /// Add one to a counter at the end.
    #[must_use]
    pub fn counts(mut self, counter: usize) -> Self {
        self.number(field::DONE, word(counter));
        self
    }

    #[cfg(any(test, target_os = "linux", target_os = "windows"))]
    #[must_use]
    pub(crate) fn product(kind: super::TileKind, p: &Product) -> Self {
        use super::leave;
        let (mode, to, step, second, first, each) = match p.leaves {
            Leaves::Rows { to, step } => (leave::ROWS, to, step, 0, 0, 0),
            Leaves::Sent {
                to,
                step,
                part,
                counter,
                jobs,
            } => (
                leave::SENT,
                to as u64,
                step,
                part as u64,
                word(counter),
                jobs,
            ),
            Leaves::Codes { to, scale } => (leave::CODES, to, 0, scale, 0, 0),
            Leaves::Best {
                to,
                step,
                best,
                each,
                first,
            } => (leave::BEST, to, step, best, first, each),
        };
        Self::new(
            kind.op(),
            &[p.weights, p.codes, p.scales, to, p.pick, second],
            &[
                p.unit,
                p.tiles / 4,
                p.steps.codes,
                p.steps.scales,
                mode as usize,
                step,
                p.expert,
                p.row.map_or(0, |row| row + 1),
                first as usize,
                each,
            ],
        )
    }

    #[must_use]
    pub fn turn(t: &Turn) -> Self {
        Self::new(
            Op::Turn,
            &[t.streams, t.parts, t.mix, t.reads, t.places, t.extra],
            &[
                t.flags as usize,
                t.row,
                t.tile,
                t.part_step,
                t.row_step,
                t.extra_step,
            ],
        )
    }

    #[must_use]
    pub fn activate(a: &Activate) -> Self {
        Self::new(
            Op::Activate,
            &[a.pieces, a.energies, a.codes, a.scales],
            &[
                usize::from(a.active),
                a.row,
                a.piece_step,
                a.row_step,
                a.steps.codes,
                a.steps.scales,
            ],
        )
    }

    #[must_use]
    pub fn head(h: &Head) -> Self {
        let [query, key, key_step, value, value_step, gate, rate] = h.inputs;
        Self::new(
            Op::Head,
            &[
                h.raw,
                h.energies,
                h.constants,
                h.record as u64,
                h.codes,
                h.scales,
            ],
            &[
                h.run,
                h.piece_step,
                h.row_step,
                query,
                key,
                key_step,
                value,
                value_step,
                gate,
                rate,
                h.steps.codes,
                h.steps.scales,
            ],
        )
    }

    /// The scores of two experts for the rows from `row` on, by the first one's weights and the pass's first row of numbers.
    #[must_use]
    pub fn route(weights: u64, numbers: u64, scores: u64, row: usize) -> Self {
        Self::new(Op::Route, &[weights, numbers, scores], &[row])
    }

    #[must_use]
    pub fn pick(scores: u64, energies: u64, biases: u64, record: u64, row: usize) -> Self {
        Self::new(Op::Pick, &[scores, energies, biases, record], &[row])
    }

    /// The sum of a row's experts, `step` bytes apart, into a place of the card's work, in the `part` of a sum that the last of
    /// the `jobs` at `counter` sends to every rank.
    #[must_use]
    pub fn weigh(
        [answers, record]: [u64; 2],
        step: usize,
        [to, part]: [usize; 2],
        [counter, jobs]: [usize; 2],
        row: usize,
    ) -> Self {
        Self::new(
            Op::Weigh,
            &[answers, record, to as u64, part as u64],
            &[row, step, counter, jobs],
        )
    }

    #[must_use]
    pub fn latent(
        parts: u64,
        step: usize,
        gains: u64,
        [codes, scales]: [u64; 2],
        row: usize,
    ) -> Self {
        Self::new(Op::Latent, &[parts, gains, codes, scales], &[row, step])
    }

    /// The best of `count` candidates of a row, one of every sixteen of its `sums`, into an answer of [`super::ANSWER`] bytes. The
    /// first of the sums is that of the word `first`.
    #[must_use]
    pub fn best(
        [candidates, energies, sums, to]: [u64; 4],
        [count, first]: [usize; 2],
        row: usize,
    ) -> Self {
        Self::new(
            Op::Best,
            &[candidates, energies, sums, to],
            &[count, row, first],
        )
    }

    /// A row's products into its cache, by the row's choice, which knows of a value that is no number.
    #[must_use]
    pub fn keep(
        [raw, energies, norm, choice]: [u64; 4],
        piece_step: usize,
        layer: Planes,
        row: usize,
    ) -> Self {
        Self::new(
            Op::Keep,
            &[raw, energies, norm, layer.at as u64, choice],
            &[row, piece_step, layer.block, layer.bits as usize],
        )
    }

    /// The attention of a row's first heads at `raw` to the positions of a slice from number `first` on, their records `step` bytes
    /// apart, by the row's choice.
    #[must_use]
    pub fn attend(
        [raw, energies, record, choice]: [u64; 4],
        piece_step: usize,
        layer: Planes,
        slice: CacheSlice,
        [row, first, step]: [usize; 3],
    ) -> Self {
        Self::new(
            Op::Attend,
            &[raw, energies, layer.at as u64, record, choice],
            &[
                row,
                piece_step,
                first,
                step,
                layer.block,
                slice.index,
                slice.of,
                layer.bits as usize,
            ],
        )
    }

    /// The records of a head as one, by the row's choice.
    #[must_use]
    pub fn fold(from: &FoldRecords, choice: u64, to: Folded, row: usize) -> Self {
        let ([first, second], steps) = match to {
            Folded::Codes { to, steps } => (to, [steps.codes, steps.scales]),
            Folded::Record { values, head } => ([values, head], [0, 0]),
        };
        let (count, slice) = match from.count {
            Folds::Runs(slice) => (0, slice),
            Folds::Slices => (super::SLICES, CacheSlice { index: 0, of: 1 }),
        };
        Self::new(
            Op::Fold,
            &[from.values, from.heads, first, second, choice],
            &[
                row,
                steps[0],
                steps[1],
                from.step,
                count,
                slice.index,
                slice.of,
            ],
        )
    }

    /// Tell the other cards, by the flag at `flag`, the `lines` of each row of a slice's part for each of them, whose regions lie
    /// `regions` bytes apart, or what the rows have scored of the slice. Those lines begin at `to`.
    #[must_use]
    pub fn tell(
        [to, flag]: [usize; 2],
        regions: usize,
        lines: Option<usize>,
        slice: usize,
    ) -> Self {
        Self::new(
            Op::Tell,
            &[to as u64, flag as u64],
            &[regions, lines.unwrap_or(0), slice],
        )
    }

    /// A row's input to the queries of its choice: its numbers and energies, the norm's constants and where the codes go.
    #[must_use]
    pub fn ask(
        [numbers, energies, constants, choice]: [u64; 4],
        [codes, scales]: [u64; 2],
        row: usize,
    ) -> Self {
        Self::new(
            Op::Ask,
            &[numbers, energies, constants, choice, codes, scales],
            &[row],
        )
    }

    /// The scores of one of the shares of a slice's positions, by the row's queries, among those of the slice at `scores`.
    #[must_use]
    pub fn scan(
        [queries, choice, scores]: [u64; 3],
        piece_step: usize,
        layer: Planes,
        slice: usize,
        [row, share, shares]: [usize; 3],
    ) -> Self {
        Self::new(
            Op::Scan,
            &[queries, choice, scores, layer.at as u64],
            &[
                row,
                piece_step,
                share,
                shares,
                layer.block,
                slice,
                layer.bits as usize,
            ],
        )
    }

    /// How many of a row's scores each bin has, over two of the [`super::SHARES`] shares. The scores of a slice lie `apart` bytes from
    /// those of the next. All rows name the first of all scores: the header says which of them are a row's.
    #[must_use]
    pub fn count([choice, scores]: [u64; 2], apart: usize, row: usize, pair: usize) -> Self {
        Self::new(Op::Count, &[choice, scores], &[row, pair, apart])
    }

    /// Two of the [`super::SHARES`] shares of a row's scores in front of its last one.
    #[must_use]
    pub fn mark([choice, scores]: [u64; 2], apart: usize, row: usize, pair: usize) -> Self {
        Self::new(Op::Mark, &[choice, scores], &[row, pair, apart])
    }

    /// One side of what a row of the prediction head reads: zero the embedding, one the readout that its header names.
    #[must_use]
    pub fn join(
        [embeddings, gains]: [u64; 2],
        [codes, scales]: [u64; 2],
        row: usize,
        side: usize,
    ) -> Self {
        Self::new(Op::Join, &[embeddings, gains, codes, scales], &[row, side])
    }

    /// A row's readout for the head, from the numbers of the last read and the energies that norm them.
    #[must_use]
    pub fn leave(numbers: u64, energies: u64, row: usize) -> Self {
        Self::new(Op::Leave, &[numbers, energies], &[row])
    }

    #[must_use]
    pub fn settle([choice, scores]: [u64; 2], apart: usize, row: usize) -> Self {
        Self::new(Op::Settle, &[choice, scores], &[row, apart])
    }

    /// The part of a row's list that two shares have.
    #[must_use]
    pub fn list([choice, scores]: [u64; 2], apart: usize, row: usize, pair: usize) -> Self {
        Self::new(Op::List, &[choice, scores], &[row, pair, apart])
    }

    /// A row's list by the slices that the card keeps.
    #[must_use]
    pub fn deal(choice: u64, row: usize) -> Self {
        Self::new(Op::Deal, &[choice], &[row])
    }
}

/// A number of a job. All of them lie far below four billion: they are places inside one card's buffers.
fn word(value: usize) -> u32 {
    debug_assert!(u32::try_from(value).is_ok());
    value as u32
}
