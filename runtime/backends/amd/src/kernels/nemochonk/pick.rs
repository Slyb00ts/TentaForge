// =============================================================================
// File: pick.rs
// Description: How a Nano step selects a token from two halves of the vocabulary without sending every logit to the first card.
// Example: cargo test -p tenta-backend-amd --lib nemochonk::pick_device_tests -- --ignored --nocapture
// =============================================================================

//! On two equal coded readouts each card scans its own half. Other layouts scan the same
//! halves of the assembled row on the first card. Both write two sets of 64 eight-byte records
//! into the first card's selection storage. A full row or a pick with restrictions keeps the
//! original transfer of the other half.

use super::plan::{ProductMatrix, past};
use super::step::MOST_STEP_ROWS;
use super::{NANO, refused};
use crate::kernels::program::{Dispatch, Program};
use std::io;

pub(super) const HALF: usize = 131_072;
const GROUPS: usize = 64;
pub(super) const ROW_BYTES: usize = 2 * GROUPS * 8;
const _: () = assert!(NANO.vocabulary == 2 * HALF && MOST_STEP_ROWS <= 128);

/// The bit of each row that asks for this scan. It is an argument of the packets, so different
/// mixtures can reuse the same script. A zero mask uses the ordinary vocabulary transfer.
#[derive(Clone, Copy, Default)]
pub(super) struct PickRows([u64; 2]);

impl PickRows {
    pub(super) fn over(asks: impl Iterator<Item = bool>) -> Self {
        let mut words = [0; 2];
        for (i, pick) in asks.enumerate() {
            if pick {
                words[i / 64] |= 1_u64 << (i % 64);
            }
        }
        Self(words)
    }

    pub(super) fn including(self, other: Self) -> Self {
        Self([self.0[0] | other.0[0], self.0[1] | other.0[1]])
    }

    pub(super) fn has(self, index: usize) -> bool {
        self.0[index / 64] >> (index % 64) & 1 != 0
    }

    pub(super) fn any(self) -> bool {
        self.0 != [0; 2]
    }

    /// The greedy and sampled kernels reserve the same two argument offsets for the mask.
    pub(super) fn set(self, packet: &mut Dispatch) {
        let [lo, hi] = self.0;
        let first = packet.arguments.partition_point(|(offset, _)| *offset < 32);
        packet.arguments[first] = (32, lo);
        packet.arguments[first + 1] = (40, hi);
    }
}

pub(super) fn halved(matrices: &[ProductMatrix]) -> bool {
    matches!(matrices, [a, b] if a.rows == HALF && b.rows == HALF)
}

/// A scan always reads one half. Only a peer with its own local readout has to send whole
/// rows for requests outside the mask.
#[derive(Clone, Copy)]
pub(super) enum PeakSource {
    Lower,
    Upper,
    Peer(u64),
}

pub(super) fn peaks(
    rows: usize,
    first: u64,
    shares: u64,
    source: PeakSource,
) -> io::Result<Dispatch> {
    let (from, stride, base) = match source {
        PeakSource::Lower => (first, NANO.vocabulary, 0),
        PeakSource::Upper => (past(first, HALF), NANO.vocabulary, HALF),
        PeakSource::Peer(there) => (there, HALF, HALF),
    };
    let shape = (stride * 4) as u64 | ((base as u64) << 32);
    let groups = rows
        .checked_mul(GROUPS)
        .ok_or_else(|| refused("too many readout groups"))?;
    Ok(Dispatch {
        program: Program::NanoPickPeaks,
        barrier: true,
        workgroups: u32::try_from(groups).map_err(super::other)?,
        arguments: vec![
            (0, from),
            (8, shares),
            (16, shape),
            (24, past(first, HALF)),
            (32, 0),
            (40, 0),
        ],
    })
}

/// Scan an assembled row after its last writer. The two halves run side by side and neither
/// overwrites any input. The ordinary join already has both sets of results for a split readout.
pub(super) fn local(
    rows: usize,
    first: u64,
    shares: u64,
    which: PickRows,
) -> io::Result<Vec<Dispatch>> {
    [PeakSource::Lower, PeakSource::Upper]
        .into_iter()
        .map(|source| {
            let mut packet = peaks(rows, first, shares, source)?;
            which.set(&mut packet);
            Ok(packet)
        })
        .collect()
}

/// Close the two lists of peaks. Leave the answer in the same
/// place in the selection page as an ordinary greedy pick.
pub(super) fn greedy(
    rows: usize,
    shares: u64,
    words: u64,
    records: u64,
    which: PickRows,
) -> io::Result<Dispatch> {
    let mut packet = Dispatch {
        program: Program::NanoPickGreedy,
        barrier: true,
        workgroups: u32::try_from(rows).map_err(super::other)?,
        arguments: vec![(0, shares), (8, words), (16, records), (32, 0), (40, 0)],
    };
    which.set(&mut packet);
    Ok(packet)
}
