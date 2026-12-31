// =============================================================================
// File: step.rs
// Description: The packets of a NemoChonk step over rows of several seats: what a card decides for them in the host's place, their recurrent layers, and the rows each expert takes.
// Example: card.script.stage([StepRoute { scores, picks, rows, .. }.packet()?]);
// =============================================================================

//! A row is the next token of a seat of its own. What a program reads or writes of the seat it finds in the row's entry
//! ([`super::seats`]), so a packet does not depend on the seats it runs for. No program reads another row.
//!
//! The bits are the host's own (`tenta_schedule::nemochonk::expert_route`, [`super::host::Decays`],
//! [`super::host::IndexNorm`]) and those of a prompt block of one row. `step_device_tests` holds each program to them.

use super::matrix::{CodeWidth, PART_WORDS, TILE_ROWS, clear_records, low_high};
use super::plan::{DECAYS, HEAD_LANES, HEAD_UNIT, KEY_WORDS, Lines, tile_magic};
use super::seats::CacheBlock;
use super::{GATES, LATENT_WORDS, MOST_EXPERTS, PAIR_WORDS, STREAM_WORDS, refused};
use crate::kernels::program::{Dispatch, NANO_STEP_EMBED_THREADS, Program};
use std::io;
use std::ops::Range;
use tenta_execution_artifact::{NEMOCHONK_EXPERT_SCALE, NEMOCHONK_EXPERTS};

/// The most rows of one round: a next token of as many seats, or of [`MOST_STEP_SEATS`] and three drafts behind each.
pub(crate) const MOST_STEP_ROWS: usize = 128;
/// The most seats of one verify, and of a round whose rows all go to the host whole.
pub(crate) const MOST_STEP_SEATS: usize = 32;
/// Waves of one head in the delta rule.
pub(super) const HEAD_WAVES: usize = 16;

fn packet(
    program: Program,
    workgroups: usize,
    arguments: Vec<(usize, u64)>,
) -> io::Result<Dispatch> {
    if workgroups == 0 {
        return Err(refused("a step over no rows"));
    }
    Ok(Dispatch {
        program,
        barrier: true,
        workgroups: u32::try_from(workgroups).map_err(super::other)?,
        arguments,
    })
}

/// A count of units a row has, and the number by which a program divides a workgroup by it.
pub(super) fn divided(units: usize) -> u64 {
    units as u64 | (tile_magic(units) << 32)
}

/// How far the product lists of a lone row reach: each card's ten ups and ten downs, of which the route writes the
/// matrices and leaves the inputs. A gate whose expert the card does not have gets none.
#[derive(Clone, Copy, Debug)]
pub(super) struct RoutedLists {
    /// The layer's experts: on each card of a pair the address of an up and of a down projection, or zeros.
    pub(super) places: u64,
    /// Zero for a card that is not there.
    pub(super) lists: [u64; 2],
}

/// The ten experts of each row, and their weights in the order they were picked.
#[derive(Clone, Copy, Debug)]
pub(super) struct StepRoute {
    /// 512 scores a row, and the corrections of the layer.
    pub(super) scores: u64,
    pub(super) corrections: u64,
    /// Only a lone row has them.
    pub(super) lists: Option<RoutedLists>,
    pub(super) weights: u64,
    /// The numbers of the experts.
    pub(super) picks: u64,
    pub(super) fault: u64,
    pub(super) powers: u64,
    pub(super) rows: usize,
}

impl StepRoute {
    pub(super) fn packet(&self) -> io::Result<Dispatch> {
        let RoutedLists {
            places,
            lists: [near, far],
        } = self.lists.unwrap_or(RoutedLists {
            places: 0,
            lists: [0; 2],
        });
        if self.lists.is_some() && (self.rows != 1 || near == 0 || places == 0) {
            return Err(refused(
                "the lists of a route without their tables or for more rows",
            ));
        }
        packet(
            Program::NanoStepRoute,
            self.rows,
            vec![
                (0x00, self.scores),
                (0x08, self.corrections),
                (0x10, places),
                (0x18, near),
                (0x20, far),
                (0x28, self.weights),
                (0x30, self.fault),
                (0x38, self.powers),
                (0x40, u64::from(NEMOCHONK_EXPERT_SCALE.to_bits())),
                (0x48, self.picks),
            ],
        )
    }
}

/// The exponents of a card's heads for each row.
#[derive(Clone, Copy, Debug)]
pub(super) struct StepRates {
    pub(super) from: u64,
    /// The weights, the biases and the decays of the heads.
    pub(super) table: [u64; 3],
    /// Where they go, and the words from one row's to the next.
    pub(super) to: u64,
    pub(super) stride: usize,
    pub(super) heads: usize,
    pub(super) rows: usize,
}

impl StepRates {
    pub(super) fn packet(&self) -> io::Result<Dispatch> {
        if !(1..=DECAYS).contains(&self.heads) || !self.heads.is_multiple_of(HEAD_UNIT) {
            return Err(refused("the exponents of no whole units of heads"));
        }
        let [weights, bias, decay] = self.table;
        let fours = self.heads / HEAD_UNIT;
        packet(
            Program::NanoStepRates,
            self.rows * fours,
            vec![
                (0x00, self.from),
                (0x08, weights),
                (0x10, bias),
                (0x18, decay),
                (0x20, self.to),
                (0x28, divided(fours)),
                (0x30, (self.stride * 4) as u64),
            ],
        )
    }
}

/// The codes of each row's position: its key, its value and its normalized index row.
#[derive(Clone, Copy, Debug)]
pub(super) struct StepStore {
    pub(super) codes: [u64; 3],
    /// The gain and the bias of the norm of an index row.
    pub(super) norm: [u64; 2],
    pub(super) entries: u64,
    /// The card's part of a block, and the sparse layer's number.
    pub(super) shape: CacheBlock,
    pub(super) ordinal: usize,
    pub(super) fault: u64,
    pub(super) rows: usize,
}

impl StepStore {
    pub(super) fn packet(&self) -> io::Result<Dispatch> {
        let from = (0..)
            .step_by(8)
            .zip(self.codes.into_iter().chain(self.norm));
        let mut arguments = from.collect::<Vec<_>>();
        let (shape, ordinal) = (self.shape, self.ordinal);
        arguments.extend([
            (0x28, self.entries),
            (0x30, low_high(shape.keys(ordinal), shape.values(ordinal))?),
            (0x38, shape.index(ordinal) as u64),
            (0x40, self.fault),
        ]);
        packet(Program::NanoStepStore, self.rows, arguments)
    }
}

/// The convolution of each row behind the past rows of its seat, and the unit norm of its queries and keys.
#[derive(Clone, Copy, Debug)]
pub(super) struct StepMix {
    pub(super) mixed: u64,
    pub(super) projected: u64,
    pub(super) entries: u64,
    pub(super) taps: u64,
    pub(super) heads: usize,
    /// Where the past rows of the layer begin in a record.
    pub(super) history: usize,
    pub(super) rows: usize,
}

impl StepMix {
    pub(super) fn packet(&self) -> io::Result<Dispatch> {
        let vectors = self.heads * HEAD_LANES / KEY_WORDS;
        packet(
            Program::NanoStepMix,
            self.rows * vectors,
            vec![
                (0x00, self.mixed),
                (0x08, self.projected),
                (0x10, self.entries),
                (0x18, self.taps),
                (0x20, divided(vectors)),
                (0x28, low_high(4 * self.heads, self.history)?),
            ],
        )
    }
}

/// The delta rule of each row over the state of its seat.
#[derive(Clone, Copy, Debug)]
pub(super) struct StepDelta {
    pub(super) mixed: u64,
    pub(super) rates: u64,
    pub(super) entries: u64,
    pub(super) to: u64,
    pub(super) heads: usize,
    /// Where the matrices of the layer begin in a record.
    pub(super) state: usize,
    pub(super) rows: usize,
}

impl StepDelta {
    pub(super) fn packet(&self) -> io::Result<Dispatch> {
        let waves = self.heads * HEAD_WAVES;
        packet(
            Program::NanoStepDelta,
            self.rows * waves,
            vec![
                (0x00, self.mixed),
                (0x08, self.rates),
                (0x10, self.entries),
                (0x18, self.to),
                (0x20, low_high(self.heads, waves)?),
                (0x28, (tile_magic(waves)) | ((self.state as u64) << 32)),
            ],
        )
    }
}

/// The gate and the norm of what the delta rule answered, on the first card's memory from either card.
#[derive(Clone, Debug)]
pub(super) struct StepNorm {
    /// Rows of 64 words for each of the card's heads.
    pub(super) answers: u64,
    pub(super) gates: u64,
    pub(super) gains: u64,
    /// The rows of the card's heads, or zero for tiles alone.
    pub(super) to: Lines,
    /// The token tiles of the rows of all heads, or zero, and the bytes of one.
    pub(super) tiles: (u64, usize),
    pub(super) heads: Range<usize>,
    pub(super) rows: usize,
}

impl StepNorm {
    pub(super) fn packet(&self) -> io::Result<Dispatch> {
        let heads = self.heads.len();
        packet(
            Program::NanoStepNorm,
            self.rows * heads,
            vec![
                (0x00, self.answers),
                (0x08, self.gates),
                (0x10, self.gains),
                (0x18, self.to.first),
                (0x20, low_high(self.to.stride * 4, heads)?),
                (0x28, tile_magic(heads) | ((self.heads.start as u64) << 32)),
                (0x30, self.tiles.0),
                (0x38, self.tiles.1 as u64),
            ],
        )
    }
}

/// The card's own positions of each row's seat in their order, as the list of a row that attends to all it sees.
pub(super) fn ordered(
    entries: u64,
    lists: u64,
    shape: CacheBlock,
    rows: usize,
) -> io::Result<Dispatch> {
    packet(
        Program::NanoStepOrder,
        rows,
        vec![
            (0x00, entries),
            (0x08, lists),
            (
                0x10,
                low_high(shape.places.ilog2() as usize, shape.units())?,
            ),
        ],
    )
}

/// The rows of each expert of a card, however many rows picked it: the records of its two products, and the rows its token
/// tiles take.
#[derive(Clone, Copy, Debug)]
pub(super) struct StepGather {
    /// The ten experts of each row.
    pub(super) picks: u64,
    /// How far behind the lowest one the projections of each own expert lie.
    pub(super) own: u64,
    pub(super) records: GatheredRecords,
    /// Where the place of each pick goes, or zero.
    pub(super) places: u64,
    /// The first of the card's experts, and how many it has.
    pub(super) first: usize,
    pub(super) count: usize,
    pub(super) rows: usize,
    /// The most rows of a record of a down: all of an up's, or [`CodeWidth::turned_rows`].
    pub(super) down_rows: usize,
}

/// Where a gathering leaves its records and the slots of its token tiles.
#[derive(Clone, Copy, Debug)]
pub(super) struct GatheredRecords {
    pub(super) ups: u64,
    pub(super) downs: u64,
    pub(super) slots: u64,
}

/// Bytes of an own expert's entry: how far behind the lowest one its up and its down projection lie.
pub(super) const OWN_EXPERT_BYTES: usize = 16;

/// The most records of a card's `count` experts for a step of so many rows, and their token tiles: an expert has a tile for
/// every sixteen of its rows, and a record for every two of its tiles.
pub(super) const fn gathered(rows: usize, count: usize) -> (usize, usize) {
    let picks = GATES * rows;
    let some = if picks < count { picks } else { count };
    (
        filled(picks, some, CodeWidth::Int16.record_rows()),
        filled(picks, some, TILE_ROWS),
    )
}

/// The most records of up to `most` rows for the downs of the same.
pub(super) const fn gathered_downs(rows: usize, count: usize, most: usize) -> usize {
    let picks = GATES * rows;
    filled(picks, if picks < count { picks } else { count }, most)
}

/// The most groups of `unit` picks that `picks` of `experts` fill: each expert begins one, and only full ones make more.
const fn filled(picks: usize, experts: usize, unit: usize) -> usize {
    let all = experts + (picks - experts) / unit;
    if all < picks { all } else { picks }
}

/// The most records of a product on one card, whole lines of them: a full step's downs in the fuller share of a pair have more
/// than there are experts, for each expert's last one may hold a single row.
pub(super) const MOST_RECORDS: usize = {
    let downs = gathered_downs(MOST_STEP_ROWS, MOST_EXPERTS, CodeWidth::Int16.turned_rows());
    let most = if downs > NEMOCHONK_EXPERTS {
        downs
    } else {
        NEMOCHONK_EXPERTS
    };
    most.next_multiple_of(4)
};
/// Bytes of the records of a step's ups, or of its downs, and of the slots, at the most.
pub(super) const RECORDS_BYTES: usize = MOST_RECORDS * PART_WORDS * 4;
pub(super) const SLOTS_BYTES: usize = NEMOCHONK_EXPERTS * TILE_ROWS * 4;

/// The records of the ups and of the downs of a gathering, those of no rows behind them among them, and its token tiles.
#[derive(Clone, Copy, Debug)]
pub(super) struct GatheredCounts {
    pub(super) ups: usize,
    pub(super) downs: usize,
    pub(super) tiles: usize,
}

impl StepGather {
    pub(super) fn counts(&self) -> GatheredCounts {
        let unit = CodeWidth::Int16.record_rows();
        let (ups, tiles) = gathered(self.rows, self.count);
        let downs = gathered_downs(self.rows, self.count, self.down_rows);
        GatheredCounts {
            ups: clear_records(ups, PAIR_WORDS, unit),
            downs: clear_records(downs, LATENT_WORDS, self.down_rows),
            tiles,
        }
    }

    pub(super) fn packet(&self) -> io::Result<Dispatch> {
        let GatheredCounts { ups, downs, tiles } = self.counts();
        let width = CodeWidth::Int16;
        if !(1..=MOST_STEP_ROWS).contains(&self.rows)
            || self.count == 0
            || self.first + self.count > NEMOCHONK_EXPERTS
            || tiles > NEMOCHONK_EXPERTS
            || ![width.record_rows(), width.turned_rows()].contains(&self.down_rows)
            || ups.max(downs) > MOST_RECORDS
        {
            return Err(refused("the experts of no or too many rows, or of no card"));
        }
        packet(
            Program::NanoStepGather,
            1,
            vec![
                (0x00, self.picks),
                (0x08, self.own),
                (0x10, self.records.ups),
                (0x18, self.records.downs),
                (0x20, self.records.slots),
                (0x28, self.places),
                (0x30, low_high(self.rows, self.first)?),
                (0x38, low_high(self.count, ups)?),
                (0x40, low_high(tiles, width.tile_bytes(PAIR_WORDS))?),
                (0x48, low_high(self.down_rows.ilog2() as usize, downs)?),
            ],
        )
    }
}

/// The program that computes embeddings from the stored rows of a GGUF type.
pub(super) const fn embeds(code: u32) -> Option<Program> {
    match code {
        8 => Some(Program::NanoStepEmbedQ8),
        12 => Some(Program::NanoStepEmbedQ4k),
        13 => Some(Program::NanoStepEmbedQ5k),
        14 => Some(Program::NanoStepEmbedQ6k),
        30 => Some(Program::NanoStepEmbedBf16),
        _ => None,
    }
}

/// The embeddings of the tokens whose numbers lie at `tokens`, from the rows of `stride` bytes at `table`.
pub(super) fn embedded(
    program: Program,
    tokens: u64,
    (table, stride): (u64, usize),
    to: u64,
    rows: usize,
) -> io::Result<Dispatch> {
    packet(
        program,
        rows * STREAM_WORDS / NANO_STEP_EMBED_THREADS as usize,
        vec![
            (0x00, tokens),
            (0x08, table),
            (0x10, to),
            (0x18, stride as u64),
        ],
    )
}

const _: () = assert!(LATENT_WORDS == 768 && HEAD_LANES.is_multiple_of(KEY_WORDS / 2));
