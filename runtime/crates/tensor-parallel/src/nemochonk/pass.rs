// =============================================================================
// File: pass.rs
// Description: How the ranks of a Nano tensor group share a wide prompt pass: its rows, the heads and the experts' hidden units.
// Example: let shares = NanoPassShares::equal(3)?; let lanes = shares.lanes(8000, 2048);
// =============================================================================

//! A row belongs to one rank, which runs for it every matrix that all ranks hold whole. A head of the recurrence belongs to one
//! rank too, and so does a run of the hidden units of every expert: that rank answers for them to the rows of all ranks. The
//! idea of rows with an owner, and of two lanes of them where one's exchange runs beside the other's work, is QEngine's.
//!
//! **A part of a sum.** What a run of hidden units adds to a row is one summand, and the row's owner adds the summands in the
//! order of the units. One, two and four ranks have the runs of [`SUM_PARTS`] parts, so a row has equal bits there. Any other
//! shares have runs of their own, and bits of their own.

use super::group::SUM_PARTS;
use super::refuse;
use crate::TensorParallelResult;
use crate::partition::{MAX_TENSOR_RANKS, floor_partition};
use std::ops::Range;

/// The heads of a recurrent layer and the hidden units of an expert.
pub const PASS_HEADS: usize = 24;
pub const PASS_UNITS: usize = 4096;
/// A run of hidden units has whole spans of so many: a value of the product has a scale for each.
pub const UNIT_SPAN: usize = 128;

/// The runs of a rank: its heads, and those of the hidden units that it answers for, each a summand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NanoPassShare {
    pub heads: Range<usize>,
    pub units: Vec<Range<usize>>,
    /// The number of its first summand among those of all ranks.
    pub first_part: usize,
}

/// What each rank of a group does of a wide pass, in rank order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NanoPassShares(Vec<NanoPassShare>);

impl NanoPassShares {
    /// Shares as even as heads and spans allow.
    ///
    /// # Errors
    /// No rank, or more than there are spans or heads.
    pub fn equal(ranks: usize) -> TensorParallelResult<Self> {
        let heads = floor_partition(PASS_HEADS, ranks)?;
        let scaled = |spans: Range<usize>, of: usize| spans.start * of..spans.end * of;
        let units: Vec<Vec<_>> = if ranks > 0 && SUM_PARTS.is_multiple_of(ranks) {
            let part = PASS_UNITS / SUM_PARTS;
            let own = floor_partition(SUM_PARTS, ranks)?.into_iter();
            own.map(|parts| parts.map(|n| n * part..(n + 1) * part).collect())
                .collect()
        } else {
            let own = floor_partition(PASS_UNITS / UNIT_SPAN, ranks)?.into_iter();
            own.map(|spans| std::iter::once(scaled(spans, UNIT_SPAN)).collect())
                .collect()
        };
        Self::new(heads.into_iter().zip(units).collect())
    }

    /// `heads` and `units` of these numbers on the ranks, each rank's units one run.
    ///
    /// # Errors
    /// A rank without heads or units, units of broken spans, or numbers that are not all of them.
    pub fn of(heads: &[usize], units: &[usize]) -> TensorParallelResult<Self> {
        let runs = |counts: &[usize]| {
            let mut end = 0;
            let next = |&count: &usize| {
                end += count;
                end - count..end
            };
            counts.iter().map(next).collect::<Vec<_>>()
        };
        if heads.len() != units.len() {
            return Err(refuse("Nano heads and units of different ranks"));
        }
        let units = runs(units).into_iter().map(|run| vec![run]);
        Self::new(runs(heads).into_iter().zip(units).collect())
    }

    fn new(shares: Vec<(Range<usize>, Vec<Range<usize>>)>) -> TensorParallelResult<Self> {
        let whole = |runs: &[Range<usize>], all: usize, step: usize| {
            let mut end = 0;
            runs.iter().all(|run| {
                let next = run.start == end && run.end > end && run.len().is_multiple_of(step);
                end = run.end;
                next
            }) && end == all
        };
        let heads: Vec<_> = shares.iter().map(|share| share.0.clone()).collect();
        let units: Vec<_> = shares.iter().flat_map(|share| share.1.clone()).collect();
        if !(1..=MAX_TENSOR_RANKS).contains(&shares.len())
            || shares.iter().any(|share| share.1.is_empty())
            || !whole(&heads, PASS_HEADS, 1)
            || !whole(&units, PASS_UNITS, UNIT_SPAN)
        {
            return Err(refuse("invalid Nano pass shares"));
        }
        let mut first_part = 0;
        let own = |(heads, units): (Range<usize>, Vec<Range<usize>>)| {
            first_part += units.len();
            NanoPassShare {
                heads,
                first_part: first_part - units.len(),
                units,
            }
        };
        Ok(Self(shares.into_iter().map(own).collect()))
    }

    #[must_use]
    pub fn ranks(&self) -> &[NanoPassShare] {
        &self.0
    }

    /// The summands of a row's experts over all ranks.
    #[must_use]
    pub fn parts(&self) -> usize {
        self.0.iter().map(|share| share.units.len()).sum()
    }

    /// The rows of a pass by lane and owner, in the order of the prompt: up to `most` rows an owner, and the lanes as even as
    /// can be. There are two lanes, whose work and exchange alternate, unless the rows are too few for both to have an owner's
    /// block of [`LEAST`] rows, or more where two do not hold the rows. No row has other bits in another lane or on another
    /// owner.
    #[must_use]
    pub fn lanes(&self, rows: usize, most: usize) -> Vec<Vec<Range<usize>>> {
        let ranks = self.0.len();
        let two = if rows >= 2 * ranks * LEAST { 2 } else { 1 };
        let lanes = rows.div_ceil(ranks * most.max(1)).max(two);
        let cut = |from: usize, count: usize, into: usize, n: usize| {
            from + count * n / into..from + count * (n + 1) / into
        };
        let lane = |n: usize| {
            let lane = cut(0, rows, lanes, n);
            (0..ranks).map(move |rank| cut(lane.start, lane.len(), ranks, rank))
        };
        (0..lanes).map(|n| lane(n).collect()).collect()
    }
}

/// The least rows of an owner in one of two lanes.
pub const LEAST: usize = 128;

#[cfg(test)]
mod tests {
    use super::*;

    /// Every head and every unit has one rank, whatever their number, and the ranks of one, two and four share the summands.
    #[test]
    fn every_head_and_unit_has_one_rank() {
        for ranks in 1..=8 {
            let shares = NanoPassShares::equal(ranks).unwrap();
            assert_eq!(shares.ranks().len(), ranks);
            let heads = shares.ranks().iter().flat_map(|share| share.heads.clone());
            assert!(heads.eq(0..PASS_HEADS));
            let units = shares.ranks().iter().flat_map(|share| share.units.clone());
            assert!(units.clone().flatten().eq(0..PASS_UNITS));
            assert_eq!(shares.parts(), units.clone().count());
            if SUM_PARTS.is_multiple_of(ranks) {
                assert!(units.eq((0..4).map(|part| part * 1024..(part + 1) * 1024)));
            } else {
                assert_eq!(shares.parts(), ranks);
            }
            let mut part = 0;
            for share in shares.ranks() {
                assert_eq!(share.first_part, part);
                part += share.units.len();
            }
        }
        let three = NanoPassShares::equal(3).unwrap();
        let widths: Vec<_> = three.ranks().iter().map(|own| own.units[0].len()).collect();
        assert_eq!(widths.iter().sum::<usize>(), PASS_UNITS);
        assert!(
            widths.iter().all(|own| [1280, 1408].contains(own)),
            "{widths:?}"
        );
        assert!(NanoPassShares::equal(0).is_err());
    }

    /// A card may have fewer heads and units than the others. Shares that leave some of them out are refused.
    #[test]
    fn a_rank_may_do_less_than_the_others() {
        let shares = NanoPassShares::of(&[7, 7, 7, 3], &[1152, 1152, 1152, 640]).unwrap();
        assert_eq!(shares.ranks()[3].heads, 21..24);
        assert_eq!(shares.ranks()[3].units, std::slice::from_ref(&(3456..4096)));
        assert_eq!([shares.parts(), shares.ranks()[3].first_part], [4, 3]);
        let equal = NanoPassShares::of(&[6; 4], &[1024; 4]).unwrap();
        assert_eq!(equal, NanoPassShares::equal(4).unwrap());
        for (heads, units) in [
            (&[12, 12][..], &[2048, 1920][..]),
            (&[12, 11], &[2048, 2048]),
            (&[24, 0], &[2048, 2048]),
            (&[12, 12], &[4096, 0]),
            (&[12, 12], &[2000, 2096]),
            (&[12, 12], &[4096]),
        ] {
            assert!(
                NanoPassShares::of(heads, units).is_err(),
                "{heads:?} {units:?}"
            );
        }
    }

    /// The lanes have every row once and in order, no owner more than its block, and all of them nearly as many.
    #[test]
    fn lanes_have_every_row_once() {
        for ranks in 1..=4 {
            let shares = NanoPassShares::equal(ranks).unwrap();
            for rows in [1, 5, 255, 1023, 1024, 4096, 7001, 8192, 16_384] {
                let lanes = shares.lanes(rows, 2048);
                assert!(lanes.iter().flatten().cloned().flatten().eq(0..rows));
                assert!(lanes.iter().all(|lane| lane.len() == ranks));
                let sizes = lanes.iter().flatten().map(Range::len);
                let (least, most) = (sizes.clone().min().unwrap(), sizes.max().unwrap());
                assert!(
                    most <= 2048 && most - least <= 2,
                    "{ranks} {rows}: {least} {most}"
                );
                assert_eq!(lanes.len() == 1, rows < 2 * ranks * LEAST, "{ranks} {rows}");
            }
        }
    }
}
