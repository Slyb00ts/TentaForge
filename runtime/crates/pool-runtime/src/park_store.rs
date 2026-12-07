// =============================================================================
// File: park_store.rs
// Description: The ranges of a parked-seat store (ABI group 16, ADR-0055) reserved once at its budget: parked seats of any
//              size take a free range first fit and give it back when the host drops them, so no park allocates.
// Example: let mut ranges = ParkRanges::new(budget); let range = ranges.take(bytes)?; ranges.give(range);
// =============================================================================

//! **One reservation, ranges inside it.** A device's parked-seat store is host memory the card's
//! copy engine reaches, reserved, touched and registered once when the host sets its budget
//! (`set_prefix_store_budget`, at the start), never while serving: a seat's park is the card's copy
//! into a free range of it, its unpark the copy back. This is the device-free half, the ranges of
//! `[0, bytes)` the store's parked seats hold.
//!
//! - [`ParkRanges::take`] answers the first free range long enough (first fit, the lowest offset),
//!   or `None`: a store whose free bytes lie in no range long enough answers the same miss as one
//!   without the bytes, the ordinary "no room" a park answers.
//! - [`ParkRanges::give`] takes a range back and joins it to the free ranges beside it, so a store
//!   given back whole is one free range again.
//! - A [`ParkRange`] is no copy and no number: the one value [`ParkRanges::take`] made, consumed by
//!   [`ParkRanges::give`]. A range whose copy may still be written by a lost queue is simply never
//!   given back, and the store holds it for its life.

use std::ops::Range;

/// **A range of a parked-seat store** a parked seat holds, from [`ParkRanges::take`] alone.
#[derive(Debug, PartialEq, Eq)]
pub struct ParkRange {
    offset: u64,
    bytes: u64,
}

impl ParkRange {
    /// The range's first byte in the store.
    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    /// The range's bytes (never zero).
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// **The free ranges of a parked-seat store of `bytes`** (the module's doc), ascending, disjoint
/// and never touching: two free ranges side by side are one.
#[derive(Debug, Default)]
pub struct ParkRanges {
    bytes: u64,
    free: Vec<Range<u64>>,
}

impl ParkRanges {
    /// A store of `bytes`, every byte free; zero is a store that holds nothing.
    #[must_use]
    pub fn new(bytes: u64) -> Self {
        Self {
            bytes,
            free: std::iter::once(0..bytes)
                .filter(|range| !range.is_empty())
                .collect(),
        }
    }

    /// The store's bytes.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The bytes no range holds.
    #[must_use]
    pub fn free_bytes(&self) -> u64 {
        self.free.iter().map(|range| range.end - range.start).sum()
    }

    /// **The first free range of `bytes`** (first fit), `None` for no byte or where no free range
    /// is that long.
    pub fn take(&mut self, bytes: u64) -> Option<ParkRange> {
        if bytes == 0 {
            return None;
        }
        let at = self
            .free
            .iter()
            .position(|range| range.end - range.start >= bytes)?;
        let range = self.free.get_mut(at)?;
        let offset = range.start;
        range.start += bytes;
        if range.start == range.end {
            self.free.remove(at);
        }
        Some(ParkRange { offset, bytes })
    }

    /// **Gives `range` back**, joined to the free ranges it touches.
    pub fn give(&mut self, range: ParkRange) {
        let (start, end) = (range.offset, range.offset + range.bytes);
        let at = self.free.partition_point(|free| free.end <= start);
        let joins_before = at > 0 && self.free.get(at - 1).is_some_and(|free| free.end == start);
        let joins_after = self.free.get(at).is_some_and(|free| free.start == end);
        match (joins_before, joins_after) {
            (true, true) => {
                let after = self.free.remove(at).end;
                if let Some(before) = self.free.get_mut(at - 1) {
                    before.end = after;
                }
            }
            (true, false) => {
                if let Some(before) = self.free.get_mut(at - 1) {
                    before.end = end;
                }
            }
            (false, true) => {
                if let Some(after) = self.free.get_mut(at) {
                    after.start = start;
                }
            }
            (false, false) => self.free.insert(at, start..end),
        }
    }
}
