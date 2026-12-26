// =============================================================================
// File: rows.rs
// Description: The packets of a NemoChonk prompt block between its products: the residual streams, the experts' reduction, the dots of the decays, and the fold of an attended row over the cards.
// Example: plan.push(Visit { rows, change, reads, .. }.packet()?);
// =============================================================================

//! Each program walks a row in the order of the host's own steps (`tenta_schedule::nemochonk`, [`super::host`]) with the
//! same rounding, so a row has the bits it has there. No row reads another one.

#[cfg(doc)]
use super::matrix::NO_ROW;
use super::matrix::{TILE_ROWS, low_high};
use super::sparse::HEADS;
use super::{LATENT_WORDS, PAIR_CARDS, QUERY_WORDS, STREAM_WORDS, refused};
use crate::kernels::program::{Dispatch, Program};
use std::io;

/// The rows up to which the visits and the reductions of a step have many waves a row. The programs for more rows have one
/// wave a row, and a row has the same bits under both. A workgroup of many waves starts only once a unit has room for all of
/// them together. On two R9700 a step or a verify of up to 32 rows is 1 to 6 % faster with them, and one of 64 rows or more 1
/// to 1.5 % slower (`evidence/TF-P02-142/amd-nano-prompt-over-spans-20261225.md`).
pub(super) const LONE_ROWS: usize = 32;
/// Rows of one wave of the streams and of the reduction.
const WAVE_ROWS: usize = 8;
/// Bytes a walk may read behind the last row of a plane.
pub(super) const READ_BEHIND: usize = 16 * 1024;
/// Words of the constants of a visit: the mix, the gains of the update, and the coefficients of two reads.
pub(super) const VISIT_WORDS: usize = 9 + 3 + 3 + 3;

/// `2^(i / 32)` in binary64 less its share `i << 47` of the exponent: the table of the C library's `exp2f`, by which the
/// cards of an attended row are weighed.
pub(super) const POWERS: [u64; 32] = [
    0x3ff0_0000_0000_0000,
    0x3fef_d9b0_d315_8574,
    0x3fef_b558_6cf9_890f,
    0x3fef_9301_d012_5b51,
    0x3fef_72b8_3c7d_517b,
    0x3fef_5487_3168_b9aa,
    0x3fef_387a_6e75_6238,
    0x3fef_1e9d_f51f_dee1,
    0x3fef_06fe_0a31_b715,
    0x3fee_f1a7_373a_a9cb,
    0x3fee_dea6_4c12_3422,
    0x3fee_ce08_6061_892d,
    0x3fee_bfda_d536_2a27,
    0x3fee_b42b_569d_4f82,
    0x3fee_ab07_dd48_5429,
    0x3fee_a47e_b03a_5585,
    0x3fee_a09e_667f_3bcd,
    0x3fee_9f75_e8ec_5f74,
    0x3fee_a114_73eb_0187,
    0x3fee_a589_994c_ce13,
    0x3fee_ace5_422a_a0db,
    0x3fee_b737_b0cd_c5e5,
    0x3fee_c491_82a3_f090,
    0x3fee_d503_b23e_255d,
    0x3fee_e89f_995a_d3ad,
    0x3fee_ff76_f2fb_5e47,
    0x3fef_199b_dd85_529c,
    0x3fef_3720_dcef_9069,
    0x3fef_5818_dcfb_a487,
    0x3fef_7c97_337b_9b5f,
    0x3fef_a4af_a2a4_90da,
    0x3fef_d076_5b6e_4540,
];

/// Bytes of the three streams of `rows` of a step, in FP32.
pub(super) const fn stream_bytes(rows: usize) -> usize {
    rows * 3 * STREAM_WORDS * 4
}

/// Bytes of the three streams of `rows` of a prompt block, in BF16.
pub(super) const fn prompt_stream_bytes(rows: usize) -> usize {
    rows * 3 * STREAM_WORDS * 2
}

fn packet(
    program: Program,
    workgroups: usize,
    arguments: Vec<(usize, u64)>,
) -> io::Result<Dispatch> {
    if workgroups == 0 {
        return Err(refused("a packet over no rows"));
    }
    Ok(Dispatch {
        program,
        barrier: true,
        workgroups: u32::try_from(workgroups).map_err(super::other)?,
        arguments,
    })
}

/// What a visit does to the three streams before it reads them.
#[derive(Clone, Copy, Debug)]
pub(super) enum Change {
    /// All three start as the update.
    Start,
    /// They mix, and each adds the update, or the sum of it and another row, by its own gain.
    Update { second: Option<u64> },
}

/// A normalized read of the streams: where it goes, and the gains of its norm.
#[derive(Clone, Copy, Debug)]
pub(super) struct Read {
    pub(super) to: u64,
    pub(super) gain: u64,
}

/// Where a visit also leaves its reads, by address, and zero for a place it does not write.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ReadCopies {
    /// Token tiles of 16-bit codes of the first read, on two cards.
    pub(super) tiles: [u64; 2],
    /// The first read in FP32 on the second card.
    pub(super) row: u64,
    /// Token tiles of the shortcut's read.
    pub(super) shortcut: u64,
}

/// One visit of the residual streams: rows of 3,072 words by address. A step holds its streams in FP32 and has the bits of
/// `tenta_schedule::nemochonk`. **A prompt block holds them in BF16**, as the release computes them: a stream is
/// `fma(gain, update, mix)` in FP32, `mix` one fused chain over the three stored streams; the reads take it before it is
/// rounded to the nearest BF16 for the next visit (`rows_device_tests::HeldRow` is the definition in full).
#[derive(Clone, Copy, Debug)]
pub(super) struct Visit {
    pub(super) streams: u64,
    pub(super) update: u64,
    pub(super) change: Change,
    pub(super) read: Read,
    pub(super) shortcut: Option<Read>,
    /// [`VISIT_WORDS`] words.
    pub(super) constants: u64,
    /// A word a row, which one that is no number sets.
    pub(super) fault: u64,
    pub(super) rows: usize,
}

impl Visit {
    /// The visit of a prompt block's rows. It leaves the token tiles of eight-bit codes of the read and of the shortcut at
    /// `tiles`, and a read's FP32 rows, each where the address is not zero.
    pub(super) fn packet(&self, tiles: [u64; 2]) -> io::Result<Dispatch> {
        // Two workgroups fill a tile, whose slots behind the last row hold zeros.
        let groups = if tiles == [0; 2] {
            self.rows.div_ceil(WAVE_ROWS)
        } else {
            self.rows.div_ceil(TILE_ROWS) * (TILE_ROWS / WAVE_ROWS)
        };
        let mut arguments = self.arguments()?;
        arguments.extend([(0x50, tiles[0]), (0x58, tiles[1])]);
        packet(Program::NanoRowsVisit, groups, arguments)
    }

    /// The visit of a step, a workgroup a row. `third` is one more row to add to the update and its second one, or zero.
    pub(super) fn stepped(&self, copies: ReadCopies, third: u64) -> io::Result<Dispatch> {
        let mut arguments = self.arguments()?;
        arguments.extend([
            (0x50, copies.tiles[0]),
            (0x58, copies.tiles[1]),
            (0x60, copies.shortcut),
            (0x68, third),
            (0x70, copies.row),
        ]);
        let program = match self.rows {
            ..=LONE_ROWS => Program::NanoLoneVisit,
            _ => Program::NanoStepVisit,
        };
        packet(program, self.rows, arguments)
    }

    fn arguments(&self) -> io::Result<Vec<(usize, u64)>> {
        let (start, second) = match self.change {
            Change::Start => (1, 0),
            Change::Update { second } => (0, second.unwrap_or(0)),
        };
        let shortcut = self.shortcut.unwrap_or(Read { to: 0, gain: 0 });
        Ok(vec![
            (0x00, self.streams),
            (0x08, self.update),
            (0x10, second),
            (0x18, self.read.to),
            (0x20, shortcut.to),
            (0x28, self.constants),
            (0x30, self.read.gain),
            (0x38, shortcut.gain),
            (0x40, self.fault),
            (0x48, low_high(self.rows, start)?),
        ])
    }
}

/// One card's part of the weighted sum of each row's experts.
#[derive(Clone, Copy, Debug)]
pub(super) struct ExpertReduction {
    /// Expert rows of 768 words.
    pub(super) picks: u64,
    /// Ten row numbers of `picks` for each token row, or [`NO_ROW`] for an expert of the other card, and as many weights, in
    /// the order they are summed.
    pub(super) places: u64,
    pub(super) weights: u64,
    pub(super) output: u64,
    pub(super) rows: usize,
}

impl ExpertReduction {
    pub(super) fn packet(&self) -> io::Result<Dispatch> {
        let arguments = vec![
            (0x00, self.picks),
            (0x08, self.places),
            (0x10, self.weights),
            (0x18, self.output),
            (0x20, self.rows as u64),
        ];
        let groups = self.rows.div_ceil(WAVE_ROWS);
        packet(Program::NanoRowsCombine, groups, arguments)
    }
}

/// The sum of both cards' parts of each row's experts, normalized once.
#[derive(Clone, Copy, Debug)]
pub(super) struct ExpertJoin {
    pub(super) parts: [u64; PAIR_CARDS],
    pub(super) output: u64,
    pub(super) gain: u64,
    /// A word a row, which one that is no number sets.
    pub(super) fault: u64,
    pub(super) rows: usize,
}

impl ExpertJoin {
    pub(super) fn packet(&self) -> io::Result<Dispatch> {
        let arguments = vec![
            (0x00, self.parts[0]),
            (0x08, self.parts[1]),
            (0x10, self.output),
            (0x18, self.gain),
            (0x20, self.fault),
            (0x28, self.rows as u64),
        ];
        packet(
            Program::NanoRowsJoin,
            self.rows.div_ceil(WAVE_ROWS),
            arguments,
        )
    }
}

/// The reduction of a step's rows to one normalized latent row each, a workgroup a row.
#[derive(Clone, Copy, Debug)]
pub(super) struct StepReduction {
    /// Expert rows of 768 words.
    pub(super) picks: u64,
    /// Ten row numbers of `picks` for each token row, and as many weights, in the order they are summed.
    pub(super) places: u64,
    pub(super) weights: u64,
    pub(super) output: u64,
    pub(super) gain: u64,
    /// A word a row, which one that is no number sets.
    pub(super) fault: u64,
    pub(super) rows: usize,
}

impl StepReduction {
    /// The reduction, which also leaves the rows as token tiles of 16-bit codes, where their address is not zero.
    pub(super) fn packet(&self, tiles: u64) -> io::Result<Dispatch> {
        let arguments = vec![
            (0x00, self.picks),
            (0x08, self.places),
            (0x10, self.weights),
            (0x18, self.output),
            (0x20, self.gain),
            (0x28, self.fault),
            (0x30, self.rows as u64),
            (0x38, tiles),
        ];
        let program = match self.rows {
            ..=LONE_ROWS => Program::NanoLoneCombine,
            _ => Program::NanoStepCombine,
        };
        packet(program, self.rows, arguments)
    }
}

/// What a card leaves of attended rows: each head's sums, `[rows, 4096]`, and its peak and mass, `[rows, 16, 2]`.
#[derive(Clone, Copy, Debug)]
pub(super) struct ExpertSums {
    pub(super) values: u64,
    pub(super) marks: u64,
}

impl ExpertSums {
    pub(super) const ROW_BYTES: usize = QUERY_WORDS * 4;
    pub(super) const MARK_BYTES: usize = HEADS * 8;
}

/// The heads of `count` rows from what one or two cards left, and their token tiles of 16-bit codes where `tiles` is not
/// zero.
pub(super) fn folded(
    first: ExpertSums,
    second: Option<ExpertSums>,
    (heads, tiles): (u64, u64),
    powers: u64,
    count: usize,
) -> io::Result<Dispatch> {
    let second = second.unwrap_or(ExpertSums {
        values: 0,
        marks: 0,
    });
    packet(
        Program::NanoRowsFold,
        count * HEADS,
        vec![
            (0x00, first.values),
            (0x08, first.marks),
            (0x10, second.values),
            (0x18, second.marks),
            (0x20, heads),
            (0x28, powers),
            (0x30, tiles),
        ],
    )
}

const _: () = assert!(LATENT_WORDS == 768 && STREAM_WORDS == 3072 && QUERY_WORDS == 4096);
