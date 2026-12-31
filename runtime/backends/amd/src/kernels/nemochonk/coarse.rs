// =============================================================================
// File: coarse.rs
// Description: The pick of NemoChonk Nano's own prediction head: the output matrix as the head's card holds it, its coarse copy beside it, and the packets from a readout to its token.
// Example: for stage in CoarsePick { vocabulary: &vocabulary, planes, readouts, page, rows }.stages()? { script.stage([stage]); }
// =============================================================================

//! The head's pass would spend four fifths of its time on the whole output matrix. So the card scores every row by one sign a
//! weight first (`tenta_quant::coarse_rows`), on its matrix unit and for all readouts of a pass at once, keeps the best row
//! of every 128, and multiplies the 512 best of those by their stored weights. The target verifies what the head proposes,
//! so a token missed costs a draft and changes no text.

use super::plan::ProductMatrix;
use super::script::Shelf;
use super::step::MOST_STEP_SEATS;
use super::{NANO, STREAM_WORDS, other, refused};
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::selection::PICK_RECORDS_OFFSET;
use std::io;
use tenta_quant::coarse_rows::{self, LISTED, RANKED};

/// Bytes of the codes of sixteen readouts, as the matrix unit reads them, and their totals.
const CODE_TILE_BYTES: usize = 49_216;
const CODE_TILE: usize = 16;
/// The runs of rows a readout names a leader of, and the bytes of the leaders: a row's rank and its number.
const RUNS: usize = NANO.vocabulary / RANKED;
const LEADER_BYTES: usize = RUNS * 8;
/// The candidates of a readout.
pub(super) const CANDIDATES: usize = LISTED;
/// Candidates a wave scores.
const SHARE: usize = 8;
/// The bytes of the coarse copy.
pub(super) const COPY_BYTES: usize = coarse_rows::bytes(NANO.vocabulary, STREAM_WORDS);

/// The parts an output matrix lies in at the most.
const PARTS: usize = 3;

/// The output matrix as one card reaches it: its rows in order, in up to [`PARTS`] parts, and its coarse copy.
#[derive(Clone, Copy, Debug)]
pub(super) struct Vocabulary {
    first: ProductMatrix,
    /// Where the matrix would begin if all of it lay as the middle part does, and as the last one does.
    behind: [u64; 2],
    /// The rows in front of the last part.
    before: usize,
    copy: u64,
    /// The number the program knows the storage by.
    storage: u64,
}

/// The number the exact rows' program has for an output matrix stored in the type `code`.
///
/// # Errors
///
/// A type the program does not read, by its number.
pub(super) fn picked_from(code: u32) -> io::Result<u64> {
    match code {
        8 => Ok(0),
        13 => Ok(1),
        14 => Ok(2),
        code => Err(refused(&format!(
            "the head picks its tokens from an output matrix of type 8, 13 or 14, not of type {code}"
        ))),
    }
}

impl Vocabulary {
    /// # Errors
    ///
    /// Parts that are not the output matrix of one type, or a type the candidates' program does not read, by its number.
    pub(super) fn of(parts: &[ProductMatrix], copy: u64) -> io::Result<Self> {
        let first = parts.first().filter(|_| parts.len() <= PARTS);
        let first = *first.ok_or_else(|| refused("an output matrix of no or too many parts"))?;
        let rows = parts.iter().map(|part| part.rows).sum::<usize>();
        let alike = |part: &ProductMatrix| {
            (part.rank, part.columns, part.storage) == (first.rank, STREAM_WORDS, first.storage)
        };
        if rows != NANO.vocabulary || !parts.iter().all(alike) {
            return Err(refused("an output matrix that is not the target's"));
        }
        let storage = picked_from(first.storage.code)?;
        let last = parts.len() - 1;
        let base = |at: usize| {
            let before = parts[..at].iter().map(|part| part.rows).sum::<usize>();
            let start = parts[at].weights;
            (before, start.wrapping_sub((before * first.stride()) as u64))
        };
        let (before, end) = base(last);
        Ok(Self {
            first,
            behind: [base(last.min(1)).1, end],
            before,
            copy,
            storage,
        })
    }
}

/// The planes of a pick by address.
#[derive(Clone, Copy, Debug)]
pub(super) struct CoarsePlanes {
    codes: u64,
    leaders: u64,
    pub(super) candidates: u64,
    pub(super) scores: u64,
}

impl CoarsePlanes {
    pub(super) fn at(shelf: &mut Shelf) -> Self {
        Self {
            codes: shelf.take(MOST_STEP_SEATS.div_ceil(CODE_TILE) * CODE_TILE_BYTES),
            leaders: shelf.take(MOST_STEP_SEATS * LEADER_BYTES),
            candidates: shelf.take(MOST_STEP_SEATS * CANDIDATES * 4),
            scores: shelf.take(MOST_STEP_SEATS * CANDIDATES * 4),
        }
    }
}

/// The tokens of some readouts.
pub(super) struct CoarsePick<'a> {
    pub(super) vocabulary: &'a Vocabulary,
    pub(super) planes: CoarsePlanes,
    /// The normed rows, side by side.
    pub(super) readouts: u64,
    /// The selection page that takes the records of the picks and their tokens.
    pub(super) page: u64,
    pub(super) rows: usize,
}

impl CoarsePick<'_> {
    /// The packets, each behind the one before it.
    pub(super) fn stages(&self) -> io::Result<[Dispatch; 5]> {
        let Self {
            vocabulary,
            planes,
            rows,
            ..
        } = *self;
        if !(1..=MOST_STEP_SEATS).contains(&rows) {
            return Err(refused("a pick for no or too many readouts"));
        }
        let packet = |program: Program, workgroups: usize, arguments: Vec<(usize, u64)>| {
            Ok::<_, io::Error>(Dispatch {
                program,
                barrier: true,
                workgroups: u32::try_from(workgroups).map_err(other)?,
                arguments,
            })
        };
        let first = vocabulary.first;
        let cut = first.rows as u64 | ((first.stride() as u64) << 32);
        let [middle, last] = vocabulary.behind;
        Ok([
            packet(
                Program::NanoCoarseCodes,
                rows,
                vec![(0x00, self.readouts), (0x08, planes.codes)],
            )?,
            packet(
                Program::NanoCoarseRanks,
                RUNS,
                vec![
                    (0x00, vocabulary.copy),
                    (0x08, planes.codes),
                    (0x10, planes.leaders),
                    (0x18, rows as u64),
                ],
            )?,
            packet(
                Program::NanoCoarseList,
                rows,
                vec![(0x00, planes.leaders), (0x08, planes.candidates)],
            )?,
            packet(
                Program::NanoCoarseRows,
                rows * CANDIDATES / SHARE,
                vec![
                    (0x00, planes.candidates),
                    (0x08, self.readouts),
                    (0x10, first.weights),
                    (0x18, last),
                    (0x20, cut),
                    (0x28, planes.scores),
                    (
                        0x30,
                        vocabulary.storage | ((vocabulary.before as u64) << 32),
                    ),
                    (0x38, middle),
                ],
            )?,
            packet(
                Program::NanoCoarsePick,
                rows,
                vec![
                    (0x00, planes.scores),
                    (0x08, planes.candidates),
                    (0x10, self.page + PICK_RECORDS_OFFSET as u64),
                    (0x18, self.page),
                ],
            )?,
        ])
    }
}
