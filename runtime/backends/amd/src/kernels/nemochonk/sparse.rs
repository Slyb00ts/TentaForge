// =============================================================================
// File: sparse.rs
// Description: The packets of NemoChonk's sparse attention: the index's query, its scores and the choice of 2,048 positions, and the attention of rows over their lists of one card's stored positions.
// Example: plan.extend(ListedAttention { queries, home, listed, planes, rows, waves }.packets()?);
// =============================================================================

//! A row attends to every position it sees while they are no more than [`NANO_CHOSEN_POSITIONS`]. Past that the index picks as many:
//! four heads of a normed query against a key of 128 codes a position, the positive dots weighed by a second
//! projection of the row. The prompt blocks and the coded steps ask it with E4M3 queries on the matrix unit, as the model
//! states its index, and the exact chain and the exact step with FP32 ones ([`Sought`]). So do the coded steps of a file whose
//! index has its query matrix in BF16. The other programs are the same for all. `sparse_device_tests` states each as a host
//! function and holds it to the same bits, but for the matrix unit's sums: their rounding is the card's, so a test holds them
//! to a bound and a row to its own bits in any crowd.
//!
//! The index keys of all positions lie on the second card, which chooses for both. The keys and values lie on the card
//! that owns the position, so each card walks its own list and leaves its heads' sums, peaks and masses, which
//! [`super::rows::folded`] joins. A list names positions by their *slots* in the pool ([`super::seats::CacheBlock::slot`]),
//! so every address here is the one a layer's codes would have in the pool's first block.
//! The sums of a few rows are made in runs beside one another, which the card joins in their order.

use super::matrix::low_high;
use super::plan::{BlockBuffers, HIDDEN_WORDS, RESULT_WORDS, SparseHome, Stages, past, tile_magic};
use super::rows::ExpertSums;
use super::seats::{CacheBlock, ENTRY_BYTES};
use super::{BLOCK_ROWS, PAIR_CARDS, QUERY_WORDS, STREAM_WORDS, WINDOW, refused};
use crate::kernels::program::{Dispatch, Program};
use std::io;
use std::ops::Range;

/// The most positions a row attends to.
pub(super) const NANO_CHOSEN_POSITIONS: usize = 2048;
/// Bytes of one row's list, and of its dots with sixteen heads, which become its weights.
pub(super) const LIST_BYTES: usize = NANO_CHOSEN_POSITIONS * 4;
pub(super) const DOT_BYTES: usize = NANO_CHOSEN_POSITIONS * HEADS * 4;
/// Heads and columns of the attention's query and of the index's.
pub(super) const HEADS: usize = 16;
pub(super) const NANO_INDEX_HEADS: usize = 4;
pub(super) const NANO_INDEX_COLUMNS: usize = 128;
/// Words of the index's query.
pub(super) const INDEX_WORDS: usize = NANO_INDEX_HEADS * NANO_INDEX_COLUMNS;
/// The most positions of one launch of the scores, which is the matrix unit's, and its rows. The index and a row's scores
/// end at a multiple of these positions.
pub(super) const SCORED_POSITIONS: usize = 512;
pub(super) const NANO_MATCHED_ROWS: usize = 32;
/// Positions whose scores have their largest beside them.
pub(super) const SCORE_TILE: usize = 16;
/// Listed positions of one chain of a sum.
pub(super) const NANO_SUM_RUN: usize = 128;
/// Bytes of one row's weights as [`WeighedAttention`] leaves them, sixteen heads in BF16.
pub(super) const WEIGHT_BYTES: usize = NANO_CHOSEN_POSITIONS * HEADS * 2;
/// Positions of a list one wave of the dots takes.
const DOT_POSITIONS: usize = 64;
/// Words a wave of [`turned`] moves.
const TURNED_WORDS: usize = 1024;

fn packet(
    program: Program,
    workgroups: usize,
    arguments: Vec<(usize, u64)>,
) -> io::Result<Dispatch> {
    if workgroups == 0 {
        return Err(refused("a sparse packet over no rows"));
    }
    Ok(Dispatch {
        program,
        barrier: true,
        workgroups: u32::try_from(workgroups).map_err(super::other)?,
        arguments,
    })
}

/// The norm of `rows` residual rows in front of the index's query matrix.
pub(super) fn normed(
    from: u64,
    [gain, bias]: [u64; 2],
    to: u64,
    rows: usize,
) -> io::Result<Dispatch> {
    packet(
        Program::NanoSparseNorm,
        rows,
        vec![(0x00, from), (0x08, gain), (0x10, bias), (0x18, to)],
    )
}

/// `[rows][heads][columns]` as `[rows][columns][heads]`.
pub(super) fn turned(
    from: u64,
    to: u64,
    (heads, columns): (usize, usize),
    rows: usize,
) -> io::Result<Dispatch> {
    if !heads.is_power_of_two() || !columns.is_power_of_two() || heads < 4 {
        return Err(refused("queries no wave turns"));
    }
    let logs = low_high(
        heads.trailing_zeros() as usize,
        columns.trailing_zeros() as usize,
    )?;
    packet(
        Program::NanoSparseTurn,
        (rows * heads * columns).div_ceil(TURNED_WORDS),
        vec![(0x00, from), (0x08, to), (0x10, logs)],
    )
}

/// The words of a row's scores with room for `stride` positions: the score of each, then the largest of every
/// [`SCORE_TILE`].
pub(super) const fn scored_words(stride: usize) -> usize {
    stride + stride / SCORE_TILE
}

/// What the index is asked with.
#[derive(Clone, Copy, Debug)]
pub(super) enum Sought {
    /// Turned FP32 queries, and the four weights of each row, which are their product's.
    Rows { queries: u64, weights: u64 },
    /// For the matrix unit: the E4M3 codes of a row's query, and the factors of their dots.
    Codes { codes: u64, factors: u64 },
}

impl Sought {
    /// Rows whose codes and factors a launch reads behind the last one's.
    pub(super) const BEHIND: usize = 3;
    /// Leaves here what `rows` queries, `[rows][4][128]` in FP32, and the weights of their heads ask the index with.
    pub(super) fn packet(self, asked: u64, weighed: u64, rows: usize) -> io::Result<Dispatch> {
        match self {
            Self::Rows { queries, .. } => {
                turned(asked, queries, (NANO_INDEX_HEADS, NANO_INDEX_COLUMNS), rows)
            }
            Self::Codes { codes, factors } => packet(
                Program::NanoSparseSeek,
                rows,
                vec![
                    (0x00, asked),
                    (0x08, weighed),
                    (0x10, codes),
                    (0x18, factors),
                ],
            ),
        }
    }
    /// The same from row `row` on.
    pub(super) const fn behind(self, row: usize) -> Self {
        let head = row * NANO_INDEX_HEADS;
        match self {
            Self::Rows { queries, weights } => Self::Rows {
                queries: past(queries, row * INDEX_WORDS),
                weights: past(weights, head),
            },
            Self::Codes { codes, factors } => Self::Codes {
                codes: codes + (row * INDEX_WORDS) as u64,
                factors: past(factors, head),
            },
        }
    }
    /// The rows and the positions of a launch of the scores.
    const fn launch(self) -> [usize; 2] {
        match self {
            Self::Rows { .. } => [2, 128],
            Self::Codes { .. } => [NANO_MATCHED_ROWS, SCORED_POSITIONS],
        }
    }
    /// The workgroups that score `positions` for `rows`.
    pub(super) const fn groups(self, rows: usize, positions: usize) -> usize {
        let [abreast, run] = self.launch();
        rows.div_ceil(abreast) * positions.div_ceil(run)
    }
}

/// The lists of rows on one card, and how long each is.
#[derive(Clone, Copy, Debug)]
pub(super) struct Listed {
    pub(super) lists: u64,
    /// Bytes from one row's list to the next. Zero where every row reads the same one, the positions in order.
    pub(super) stride: usize,
    pub(super) counts: u64,
}

impl Listed {
    /// The lists of the rows from `row` on.
    pub(super) const fn behind(self, row: usize) -> Self {
        Self {
            lists: self.lists + (row * self.stride) as u64,
            counts: self.counts + (row * 4) as u64,
            ..self
        }
    }
}

/// Whose positions the rows of a choice see.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SeatsSeen {
    /// All rows those of one seat, which the first entry is.
    OneSeat,
    /// Each row those of a seat of its own, an entry a row.
    SeatEach,
}

/// The choice of positions for `rows` rows.
#[derive(Clone, Copy, Debug)]
pub(super) struct Choice {
    /// The layer's index codes in the first block of the pool, 128 a position.
    pub(super) index: u64,
    /// The entries of the seats on this card.
    pub(super) entries: u64,
    pub(super) seen: SeatsSeen,
    pub(super) sought: Sought,
    /// The scores, [`scored_words`] of the stride a row.
    pub(super) scores: u64,
    pub(super) stride: usize,
    /// How many positions each row sees, over both cards.
    pub(super) visible: u64,
    /// Where each card finds its lists, [`LIST_BYTES`] a row.
    pub(super) lists: [Listed; 2],
    /// The parts of a block the lists name positions of: [`PAIR_PARTS`], or the head's for its two runs.
    pub(super) parts: [CacheBlock; PAIR_CARDS],
    /// A word a row.
    pub(super) fault: u64,
    pub(super) rows: usize,
}

/// The parts of a block on the two cards of a pair. The second one has the index rows.
pub(super) const PAIR_PARTS: [CacheBlock; PAIR_CARDS] =
    [CacheBlock::of(0, PAIR_CARDS), CacheBlock::of(1, PAIR_CARDS)];

impl Choice {
    /// The scores of the choice's rows. Those of one seat are one packet, of whose workgroups [`Sought::groups`] tells.
    /// Rows of several seats have a packet each.
    fn scored(&self, positions: usize) -> io::Result<Vec<Dispatch>> {
        let (packets, rows) = match self.seen {
            SeatsSeen::OneSeat => (1, self.rows),
            SeatsSeen::SeatEach => (self.rows, 1),
        };
        let bands = rows.div_ceil(self.sought.launch()[0]);
        let of = |first: usize| {
            let (program, asked, weights) = match self.sought.behind(first) {
                Sought::Rows { queries, weights } => (Program::NanoSparseScores, queries, weights),
                Sought::Codes { codes, factors } => (Program::NanoSparseMatch, codes, factors),
            };
            packet(
                program,
                self.sought.groups(rows, positions),
                vec![
                    (0x00, self.index),
                    (0x08, asked),
                    (0x10, weights),
                    (0x18, past(self.scores, first * scored_words(self.stride))),
                    (0x20, low_high(rows, self.stride)?),
                    (0x28, bands as u64 | (tile_magic(bands) << 32)),
                    (0x30, self.entries + (first * ENTRY_BYTES) as u64),
                    (0x38, self.parts[1].bytes() as u64),
                ],
            )
        };
        (0..packets).map(of).collect()
    }
    /// The packets of `positions` stored positions: the scores, which may run beside each other, then the choice. Only the
    /// workgroups of the scores follow the positions, [`Sought::groups`].
    pub(super) fn packets(&self, positions: usize) -> io::Result<(Vec<Dispatch>, Dispatch)> {
        if self.rows == 0 {
            return Err(refused("a choice for no rows"));
        }
        let bands = self.rows.div_ceil(self.sought.launch()[0]);
        let groups = self.sought.groups(self.rows, positions);
        if positions > self.stride
            || !self.stride.is_multiple_of(SCORED_POSITIONS)
            || groups as u64 * bands as u64 > u64::from(u32::MAX)
            || (self.rows * scored_words(self.stride) * 4) as u64 > u64::from(u32::MAX)
            || self.lists.iter().any(|listed| listed.stride != LIST_BYTES)
        {
            return Err(refused("a choice among too many positions"));
        }
        let [near, far] = self.lists;
        let units = self.parts.map(CacheBlock::units);
        let entry = match self.seen {
            SeatsSeen::OneSeat => 0,
            SeatsSeen::SeatEach => ENTRY_BYTES,
        };
        let choice = packet(
            Program::NanoSparseSelect,
            self.rows,
            vec![
                (0x00, self.scores),
                (0x08, self.visible),
                (0x10, near.lists),
                (0x18, far.lists),
                (0x20, near.counts),
                (0x28, far.counts),
                (0x30, self.fault),
                (0x38, low_high(self.stride, units[0] | (units[1] << 16))?),
                (0x40, self.entries),
                (0x48, entry as u64),
            ],
        )?;
        Ok((self.scored(positions)?, choice))
    }
}

/// The attention of rows over their lists of one card's stored positions.
#[derive(Clone, Copy, Debug)]
pub(super) struct ListedAttention {
    /// Turned queries.
    pub(super) queries: u64,
    /// The layer's keys and values on the card in the first block of the pool, 256 codes a position.
    pub(super) home: (u64, u64),
    pub(super) listed: Listed,
    /// [`DOT_BYTES`] a row, which nothing reads behind the packets.
    pub(super) dots: u64,
    pub(super) to: ExpertSums,
    pub(super) rows: usize,
    /// The longest a list can be.
    pub(super) longest: usize,
    /// Where the runs of [`NANO_SUM_RUN`] positions are summed beside one another, [`Self::parts`] rows of sums a row, before
    /// they are joined in `to`. A few rows are done sooner so. None where a wave walks all runs of its row.
    pub(super) runs: Option<u64>,
}

impl ListedAttention {
    /// The runs a row's sums take rows for.
    pub(super) const fn parts(longest: usize) -> usize {
        longest.div_ceil(NANO_SUM_RUN).next_power_of_two()
    }
    /// [`Self::packets`], each a stage, and the join of the runs where they lie apart.
    pub(super) fn stages(&self) -> io::Result<Vec<Dispatch>> {
        let mut stages = Vec::from(self.packets()?);
        if let Some(runs) = self.runs {
            let parts = Self::parts(self.longest) as u64;
            stages.push(packet(
                Program::NanoSparseJoin,
                self.rows * HEADS,
                vec![(0x00, runs), (0x08, parts), (0x10, self.to.values)],
            )?);
        }
        Ok(stages)
    }
    /// The dots, the weights, and the sums. Each waits for the one before it.
    pub(super) fn packets(&self) -> io::Result<[Dispatch; 3]> {
        let Self {
            listed, dots, rows, ..
        } = *self;
        if !(1..=NANO_CHOSEN_POSITIONS).contains(&self.longest) {
            return Err(refused("a list of no or too many positions"));
        }
        let (parts, sums) = match self.runs {
            Some(runs) => (Self::parts(self.longest), runs),
            None => (1, self.to.values),
        };
        let waves = self.longest.div_ceil(DOT_POSITIONS).next_power_of_two();
        Ok([
            packet(
                Program::NanoSparseDots,
                rows * waves,
                vec![
                    (0x00, self.queries),
                    (0x08, self.home.0),
                    (0x10, listed.lists),
                    (0x18, listed.counts),
                    (0x20, dots),
                    (
                        0x28,
                        low_high(listed.stride, waves.trailing_zeros() as usize)?,
                    ),
                ],
            )?,
            packet(
                Program::NanoSparseShares,
                rows * HEADS / 2,
                vec![(0x00, dots), (0x08, listed.counts), (0x10, self.to.marks)],
            )?,
            packet(
                Program::NanoSparseSums,
                rows * parts * 2,
                vec![
                    (0x00, self.home.1),
                    (0x08, listed.lists),
                    (0x10, listed.counts),
                    (0x18, dots),
                    (0x20, sums),
                    (
                        0x28,
                        low_high(listed.stride, parts.trailing_zeros() as usize)?,
                    ),
                ],
            )?,
        ])
    }
}

/// The attention of a prompt's rows over their lists of one card's stored positions, on the matrix unit: the query and the
/// weights in BF16, which holds every stored code. What it leaves is read as [`ListedAttention`]'s.
#[derive(Clone, Copy, Debug)]
pub(super) struct WeighedAttention {
    /// The queries as their product leaves them, `[rows][16][256]`.
    pub(super) asked: u64,
    /// The layer's keys and values on the card in the first block of the pool, 256 codes a position.
    pub(super) home: (u64, u64),
    pub(super) listed: Listed,
    /// [`WEIGHT_BYTES`] a row, which nothing reads behind the packets.
    pub(super) weights: u64,
    pub(super) to: ExpertSums,
    pub(super) rows: usize,
}

impl WeighedAttention {
    /// The weights, and the sums, which wait for them.
    pub(super) fn packets(&self) -> io::Result<[Dispatch; 2]> {
        let Self {
            listed,
            weights,
            to,
            rows,
            ..
        } = *self;
        let stride = listed.stride as u64;
        Ok([
            packet(
                Program::NanoSparseWeigh,
                rows,
                vec![
                    (0x00, self.asked),
                    (0x08, self.home.0),
                    (0x10, listed.lists),
                    (0x18, listed.counts),
                    (0x20, weights),
                    (0x28, to.marks),
                    (0x30, stride),
                ],
            )?,
            packet(
                Program::NanoSparseGather,
                rows * 2,
                vec![
                    (0x00, self.home.1),
                    (0x08, listed.lists),
                    (0x10, listed.counts),
                    (0x18, weights),
                    (0x20, to.values),
                    (0x28, stride),
                ],
            )?,
        ])
    }
}

const _: () = assert!(QUERY_WORDS == HEADS * 256 && STREAM_WORDS == 3072);

// The words of an attention the host leads in a card's activations, which no expert uses while it runs: the dots, then
// each row's list, how many positions it names, how many the row sees, and what the index is asked with.
const LISTS: usize = BLOCK_ROWS * DOT_BYTES / 4;
const COUNTS: usize = LISTS + BLOCK_ROWS * NANO_CHOSEN_POSITIONS;
const VISIBLE: usize = COUNTS + BLOCK_ROWS;
const WEIGHTS: usize = VISIBLE + BLOCK_ROWS;
const SOUGHT: usize = WEIGHTS + BLOCK_ROWS * NANO_INDEX_HEADS;
const SCORES: usize = SOUGHT + BLOCK_ROWS * INDEX_WORDS;
/// Room for the scores of the longest seat's row.
const SCORE_WORDS: usize = HIDDEN_WORDS - SCORES;
const _: () = assert!(
    SCORE_WORDS >= scored_words(WINDOW.next_multiple_of(SCORED_POSITIONS))
        && attended_words(BLOCK_ROWS) <= RESULT_WORDS
);

/// The words an attention of `rows` rows leaves in a card's results: each head's peak and mass, then its sums.
pub(super) const fn attended_words(rows: usize) -> usize {
    rows * (2 * HEADS + QUERY_WORDS)
}

/// Where the lists begin in the results of a choice for `rows` rows. How many positions each names lies before them.
pub(super) const fn listed_at(rows: usize) -> usize {
    rows.next_multiple_of(16)
}

/// The planes of an attention the host leads, for the rows of a prompt's block or for the one of a step. The turned
/// queries are the launch's input rows, and what the attention and the choice leave are its results.
#[derive(Clone, Copy, Debug)]
pub(super) struct LedPlanes(pub(super) BlockBuffers);

impl LedPlanes {
    /// Where the lists of the rows from `row` on lie among the activations, and how long each is.
    pub(super) const fn lists(row: usize) -> [usize; 2] {
        [LISTS + row * NANO_CHOSEN_POSITIONS, COUNTS + row]
    }
    /// Where a choice finds how many positions each row sees, the weights of its heads and its turned queries.
    pub(super) const fn asked(row: usize) -> [usize; 3] {
        [
            VISIBLE + row,
            WEIGHTS + row * NANO_INDEX_HEADS,
            SOUGHT + row * INDEX_WORDS,
        ]
    }
    fn word(&self, word: usize) -> u64 {
        past(self.0.hidden, word)
    }
    fn listed(&self) -> Listed {
        let [lists, counts] = Self::lists(0).map(|word| self.word(word));
        Listed {
            lists,
            stride: LIST_BYTES,
            counts,
        }
    }
    /// The rows of one choice among `positions` positions.
    pub(super) const fn chosen_at_once(positions: usize) -> usize {
        let rows = SCORE_WORDS / scored_words(positions.next_multiple_of(SCORED_POSITIONS));
        if rows < BLOCK_ROWS { rows } else { BLOCK_ROWS }
    }
    /// The choice of positions for `rows` of the block among the first `positions` of the layer's `index`, on the card that
    /// has it. The lists of that card stay in its planes. The first card's are the results, which take the words that are
    /// answered.
    pub(super) fn choice(
        &self,
        index: u64,
        rows: Range<usize>,
        positions: usize,
        fault: u64,
    ) -> io::Result<(Stages, usize)> {
        let count = rows.len();
        if rows.end > BLOCK_ROWS || count > Self::chosen_at_once(positions) {
            return Err(refused("a choice for too many rows"));
        }
        let [visible, weights, queries] = Self::asked(rows.start).map(|word| self.word(word));
        let near = Listed {
            lists: past(self.0.results, listed_at(count)),
            stride: LIST_BYTES,
            counts: self.0.results,
        };
        let choice = Choice {
            index,
            entries: self.0.entry(),
            seen: SeatsSeen::OneSeat,
            sought: Sought::Rows { queries, weights },
            scores: self.word(SCORES),
            stride: positions.next_multiple_of(SCORED_POSITIONS),
            visible,
            lists: [near, self.listed().behind(rows.start)],
            parts: PAIR_PARTS,
            fault,
            rows: count,
        };
        let (scores, choice) = choice.packets(positions)?;
        Ok((
            vec![scores, vec![choice]],
            listed_at(count) + count * NANO_CHOSEN_POSITIONS,
        ))
    }
    /// The attention of the first `rows` rows over one card's positions, and the words it leaves. No row has more than
    /// `longest` of them. Without a choice a row sees the card's positions of the seat in order, which the launch's input
    /// starts with.
    pub(super) fn attention(
        &self,
        home: SparseHome,
        rows: usize,
        longest: usize,
        chosen: bool,
    ) -> io::Result<(Stages, usize)> {
        if rows > BLOCK_ROWS {
            return Err(refused("an attention of too many rows"));
        }
        let mut listed = self.listed();
        if !chosen {
            (listed.lists, listed.stride) = (self.0.input, 0);
        }
        let attention = ListedAttention {
            queries: self.0.rows(),
            home: (home.keys, home.values),
            listed,
            dots: self.0.hidden,
            to: ExpertSums {
                values: past(self.0.results, rows * 2 * HEADS),
                marks: self.0.results,
            },
            rows,
            longest,
            // The bits of a sum are the same either way. The runs of a lone row lie behind one another in the results, and
            // a wave of their join reads its columns of all of them before it writes those of the first.
            runs: (rows == 1).then_some(past(self.0.results, 2 * HEADS)),
        };
        let stages = attention.stages()?.into_iter();
        Ok((
            stages.map(|packet| vec![packet]).collect(),
            attended_words(rows),
        ))
    }
}
