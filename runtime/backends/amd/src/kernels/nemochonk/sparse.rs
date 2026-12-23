// =============================================================================
// File: sparse.rs
// Description: The packets of NemoChonk's sparse attention: the index's query, its scores and the choice of 2,048 positions, and the attention of rows over their lists of one card's stored positions.
// Example: plan.extend(ListedAttention { queries, home, listed, planes, rows, waves }.packets()?);
// =============================================================================

//! A row attends to every position it sees while they are no more than [`NANO_CHOSEN_POSITIONS`]. Past that the index picks as many:
//! four heads of a normed query against a key of 128 codes a position, the positive dots weighed by a second
//! projection of the row. The prompt blocks, the exact chain and the one-token step all run these programs, and
//! `sparse_device_tests` states each as a host function and holds it to the same bits.
//!
//! The index keys of all positions lie on the second card, which chooses for both. The keys and values lie on the card
//! that owns the position, so each card walks its own list and leaves its heads' sums, peaks and masses, which
//! [`super::rows::folded`] joins.
//! A lone row's sums are made in runs beside one another, which the card joins in their order before the host reads them.

use super::matrix::low_high;
use super::plan::{BlockBuffers, HIDDEN_WORDS, RESULT_WORDS, SparseHome, Stages, past, tile_magic};
use super::rows::ExpertSums;
use super::{BLOCK_ROWS, QUERY_WORDS, STREAM_WORDS, WINDOW, refused};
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
/// Positions of one launch of the scores for two rows. The index and a row's scores end at a multiple of them.
pub(super) const SCORED_POSITIONS: usize = 128;
/// Listed positions of one chain of a sum.
pub(super) const NANO_SUM_RUN: usize = 128;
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

/// The choice of positions for `rows` rows.
#[derive(Clone, Copy, Debug)]
pub(super) struct Choice {
    /// The layer's index codes, 128 a position, all positions in order.
    pub(super) index: u64,
    /// Turned queries of the index, and the four weights of each row.
    pub(super) queries: u64,
    pub(super) weights: u64,
    /// The scores, `stride` words a row.
    pub(super) scores: u64,
    pub(super) stride: usize,
    /// How many positions each row sees, over both cards.
    pub(super) visible: u64,
    /// Where each card finds its lists, [`LIST_BYTES`] a row.
    pub(super) lists: [Listed; 2],
    pub(super) fault: u64,
    pub(super) rows: usize,
}

impl Choice {
    /// The packets of `positions` stored positions: the scores, then the choice. Only the first one's workgroups follow
    /// the positions, [`Self::groups`].
    pub(super) fn packets(&self, positions: usize) -> io::Result<[Dispatch; 2]> {
        if self.rows == 0 {
            return Err(refused("a choice for no rows"));
        }
        let pairs = self.rows.div_ceil(2);
        let groups = Self::groups(self.rows, positions);
        if positions > self.stride
            || !self.stride.is_multiple_of(SCORED_POSITIONS)
            || groups as u64 * pairs as u64 > u64::from(u32::MAX)
            || (self.rows * self.stride * 4) as u64 > u64::from(u32::MAX)
            || self.lists.iter().any(|listed| listed.stride != LIST_BYTES)
        {
            return Err(refused("a choice among too many positions"));
        }
        let [near, far] = self.lists;
        Ok([
            packet(
                Program::NanoSparseScores,
                groups,
                vec![
                    (0x00, self.index),
                    (0x08, self.queries),
                    (0x10, self.weights),
                    (0x18, self.scores),
                    (0x20, low_high(self.rows, self.stride)?),
                    (0x28, pairs as u64 | (tile_magic(pairs) << 32)),
                ],
            )?,
            packet(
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
                    (0x38, self.stride as u64),
                ],
            )?,
        ])
    }
    /// The workgroups that score `positions` for `rows`.
    pub(super) const fn groups(rows: usize, positions: usize) -> usize {
        rows.div_ceil(2) * positions.div_ceil(SCORED_POSITIONS)
    }
}

/// The attention of rows over their lists of one card's stored positions.
#[derive(Clone, Copy, Debug)]
pub(super) struct ListedAttention {
    /// Turned queries.
    pub(super) queries: u64,
    /// The layer's keys and values on the card, 256 codes a position.
    pub(super) home: (u64, u64),
    pub(super) listed: Listed,
    /// [`DOT_BYTES`] a row, which nothing reads behind the packets.
    pub(super) dots: u64,
    pub(super) to: ExpertSums,
    pub(super) rows: usize,
    /// The longest a list can be.
    pub(super) longest: usize,
    /// Whether the runs of [`NANO_SUM_RUN`] positions are summed beside one another ([`Self::parts`]), each to a row of its
    /// own in `to`, and joined in the first one behind that. Only a lone row can be, and it is done sooner so.
    pub(super) apart: bool,
}

impl ListedAttention {
    /// The runs a lone row's sums take rows for.
    pub(super) const fn parts(longest: usize) -> usize {
        longest.div_ceil(NANO_SUM_RUN).next_power_of_two()
    }
    /// [`Self::packets`], each a stage, and the join of the runs where they lie apart.
    pub(super) fn stages(&self) -> io::Result<Stages> {
        let mut stages = Stages::from(self.packets()?.map(|packet| vec![packet]));
        let parts = Self::parts(self.longest);
        if self.apart && parts > 1 {
            stages.push(vec![packet(
                Program::NanoSparseJoin,
                HEADS,
                vec![(0x00, self.to.values), (0x08, parts as u64)],
            )?]);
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
        if self.apart && rows != 1 {
            return Err(refused("the runs of several rows apart"));
        }
        let parts = if self.apart {
            Self::parts(self.longest)
        } else {
            1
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
                    (0x20, self.to.values),
                    (
                        0x28,
                        low_high(listed.stride, parts.trailing_zeros() as usize)?,
                    ),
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
const _: () = assert!(SCORE_WORDS >= WINDOW && attended_words(BLOCK_ROWS) <= RESULT_WORDS);

/// The words an attention of `rows` rows leaves in a card's results: each head's peak and mass, then its sums.
pub(super) const fn attended_words(rows: usize) -> usize {
    rows * (2 * HEADS + QUERY_WORDS)
}

/// The words the attention of a lone row takes of a card's results while it runs.
pub(super) const LONE_ATTENDED_WORDS: usize =
    2 * HEADS + ListedAttention::parts(NANO_CHOSEN_POSITIONS) * QUERY_WORDS;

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
        let rows = SCORE_WORDS / positions.next_multiple_of(SCORED_POSITIONS);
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
            queries,
            weights,
            scores: self.word(SCORES),
            stride: positions.next_multiple_of(SCORED_POSITIONS),
            visible,
            lists: [near, self.listed().behind(rows.start)],
            fault,
            rows: count,
        };
        let stages = choice.packets(positions)?.map(|packet| vec![packet]);
        Ok((
            stages.into(),
            listed_at(count) + count * NANO_CHOSEN_POSITIONS,
        ))
    }
    /// The attention of the first `rows` rows over one card's positions, and the words it leaves. No row has more than
    /// `longest` of them. Without a choice a row sees the card's positions in order.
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
            // The bits of a sum are the same either way.
            apart: rows == 1,
        };
        Ok((attention.stages()?, attended_words(rows)))
    }
}
