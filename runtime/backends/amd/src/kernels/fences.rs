// =============================================================================
// File: fences.rs
// Description: Which packets of a chain acquire at agent scope: the dispatches' stated read and write ranges, and the proof that a dispatch reads no byte a unit's cache can hold stale since the last acquire.
// Example: let mut fences = Fences::default(); let scope = fences.decide(false, true, Some(&access));
// =============================================================================

//! **An acquire only where a cache can hold a stale line** (2026-12-08). A packet's agent-scope acquire drops every
//! unit's vector and scalar caches before the dispatch starts. That costs about a microsecond a dispatch on the R9700:
//! Gemma 4 31B's GELU gate takes 4.0 µs a call with it and 3.0 without, and the release costs nothing.
//!
//! **The proof.** After an acquire, a unit caches only what it reads, so a line can be stale only where a dispatch
//! read bytes after the last acquire and a dispatch wrote them afterwards. The chain therefore keeps, from the last
//! acquire:
//! - the ranges read;
//! - the ranges written while they overlapped a range already read (the *stale* ranges). A dispatch's own reads count
//!   before its writes, so an in-place write is stale.
//!
//! A dispatch acquires nothing only where it states its ranges and reads no stale range. Every other dispatch acquires:
//! one that states nothing, the chain's first and a gated one (at system scope). After a dispatch that states nothing,
//! every range is stale until the next acquire.
//!
//! **Dispatches still running at an acquire.** A packet without the barrier runs beside the ones since the last packet
//! that waited, and those may read and write after its acquire. An acquire therefore starts the account from them, not
//! from nothing. Beside one another, dispatches read nothing the others write (the beside contract), so no order is
//! assumed between them.

use std::ops::Range;

use crate::aql::FenceScope;

/// **What one dispatch reads and writes**, as byte ranges of the card's address space. A range need not be exact:
/// it must cover every byte the dispatch reads, or writes, through any argument, record or table. A memory the
/// caller cannot bound may be named by a range of its own that no other memory's range overlaps, where every
/// dispatch that reaches that memory names the same range.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Access {
    pub(crate) reads: Vec<Range<u64>>,
    pub(crate) writes: Vec<Range<u64>>,
}

impl Access {
    pub(crate) const fn new(reads: Vec<Range<u64>>, writes: Vec<Range<u64>>) -> Self {
        Self { reads, writes }
    }
}

/// **What one argument of a dispatch reaches**: the whole buffer of the engine's that holds an address, or a span of
/// bytes inside one buffer. A zero address (or a span of no byte) names an argument the dispatch does not have, and
/// reaches nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reach {
    /// The buffer holding the address, whole.
    Buffer(u64),
    /// `bytes` bytes from the address, all inside one buffer.
    Bytes(u64, u64),
}

/// **An engine's own memory, one range a buffer**: how a dispatch's arguments become its stated [`Access`]. An
/// argument reaching outside every buffer, or a span past the end of its buffer, leaves the dispatch unstated, so it
/// acquires.
#[derive(Clone, Debug, Default)]
pub(crate) struct Extents {
    held: Vec<Range<u64>>,
}

impl Extents {
    /// The engine's buffers, each `start..end` in the card's address space.
    pub(crate) fn new(held: impl IntoIterator<Item = Range<u64>>) -> Self {
        Self {
            held: held.into_iter().collect(),
        }
    }

    /// The range `reach` covers: `Some(None)` for an argument the dispatch does not have, `None` where it lies outside
    /// the engine's buffers.
    fn range_of(&self, reach: Reach) -> Option<Option<Range<u64>>> {
        let (at, bytes) = match reach {
            Reach::Buffer(0) | Reach::Bytes(0, _) | Reach::Bytes(_, 0) => return Some(None),
            Reach::Buffer(at) => (at, None),
            Reach::Bytes(at, bytes) => (at, Some(bytes)),
        };
        let buffer = self.held.iter().find(|range| range.contains(&at))?;
        match bytes {
            None => Some(Some(buffer.clone())),
            Some(bytes) => {
                let end = at.checked_add(bytes)?;
                (end <= buffer.end).then_some(Some(at..end))
            }
        }
    }

    /// **The access of a dispatch reading `reads` and writing `writes`**, `None` where any of them lies outside the
    /// engine's buffers.
    pub(crate) fn access(&self, reads: &[Reach], writes: &[Reach]) -> Option<Access> {
        let ranges = |reaches: &[Reach]| -> Option<Vec<Range<u64>>> {
            let mut ranges = Vec::with_capacity(reaches.len());
            for reach in reaches {
                if let Some(range) = self.range_of(*reach)? {
                    ranges.push(range);
                }
            }
            Some(ranges)
        };
        Some(Access::new(ranges(reads)?, ranges(writes)?))
    }
}

fn overlaps(ranges: &[Range<u64>], range: &Range<u64>) -> bool {
    ranges
        .iter()
        .any(|held| held.start < range.end && range.start < held.end)
}

/// **One chain's account since its last acquire** (the module's proof).
#[derive(Debug, Default)]
pub(crate) struct Fences {
    read: Vec<Range<u64>>,
    stale: Vec<Range<u64>>,
    /// A dispatch since the last acquire stated nothing: every range is stale.
    unknown: bool,
    /// The dispatches since the last packet that waited for every one before it, in order: what may still run. The
    /// first `beside` entries are live; the rest keep their allocations for the next packets.
    running: Vec<Option<Access>>,
    beside: usize,
    /// The packets that acquired nothing.
    skipped: u64,
}

impl Fences {
    /// **The acquire of the next packet**: `system` for the chain's first and a gated one, `waits` where it carries
    /// the barrier bit, `access` its stated ranges.
    pub(crate) fn decide(
        &mut self,
        system: bool,
        waits: bool,
        access: Option<&Access>,
    ) -> FenceScope {
        if waits {
            self.beside = 0;
        }
        let fresh = !system
            && !self.unknown
            && access.is_some_and(|access| {
                !access
                    .reads
                    .iter()
                    .any(|range| overlaps(&self.stale, range))
            });
        if fresh {
            self.note(access);
            self.remember(access);
            self.skipped += 1;
            return FenceScope::None;
        }
        self.read.clear();
        self.stale.clear();
        self.unknown = false;
        let running = std::mem::take(&mut self.running);
        for earlier in &running[..self.beside] {
            self.note(earlier.as_ref());
        }
        self.running = running;
        self.note(access);
        self.remember(access);
        if system {
            FenceScope::System
        } else {
            FenceScope::Agent
        }
    }

    /// Keeps `access` among the running dispatches, in a slot an earlier packet left where one is free.
    fn remember(&mut self, access: Option<&Access>) {
        match (self.running.get_mut(self.beside), access) {
            (Some(Some(slot)), Some(access)) => {
                slot.reads.clone_from(&access.reads);
                slot.writes.clone_from(&access.writes);
            }
            (Some(slot), access) => *slot = access.cloned(),
            (None, access) => self.running.push(access.cloned()),
        }
        self.beside += 1;
    }

    /// The packets that acquired nothing so far.
    pub(crate) const fn skipped(&self) -> u64 {
        self.skipped
    }

    fn note(&mut self, access: Option<&Access>) {
        let Some(access) = access else {
            self.unknown = true;
            return;
        };
        // (an engine names the same few buffers again and again: each range is held once)
        for range in &access.reads {
            if !self.read.contains(range) {
                self.read.push(range.clone());
            }
        }
        for range in &access.writes {
            if overlaps(&self.read, range) && !self.stale.contains(range) {
                self.stale.push(range.clone());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Access, Fences};
    use crate::aql::FenceScope;

    fn access(reads: &[(u64, u64)], writes: &[(u64, u64)]) -> Access {
        Access::new(
            reads.iter().map(|(a, b)| *a..*b).collect(),
            writes.iter().map(|(a, b)| *a..*b).collect(),
        )
    }

    /// **A Gemma 4 layer's chain**: the tile `T`, a product's output `O`, the stream `S`. A product after a norm that
    /// wrote the tile unread acquires nothing; the next product over a tile the first read, rewritten since, acquires.
    ///
    /// **Mutation caught.** A write's staleness tested against the ranges read *after* it (the order swapped in `note`)
    /// lets the second product skip; staleness not reset at an acquire makes every later packet acquire.
    #[test]
    fn a_read_of_bytes_read_and_then_written_since_the_last_acquire_acquires() {
        const T: (u64, u64) = (0x1000, 0x2000);
        const O: (u64, u64) = (0x2000, 0x3000);
        const S: (u64, u64) = (0x3000, 0x4000);
        const W: (u64, u64) = (0x10_0000, 0x20_0000);
        let mut fences = Fences::default();
        // the chain's first, a norm of the stream into the tile: system
        let norm = access(&[S], &[T]);
        assert_eq!(fences.decide(true, true, Some(&norm)), FenceScope::System);
        // the product reads the tile the norm wrote (unread before it): fresh
        let product = access(&[T, W], &[O]);
        assert_eq!(fences.decide(false, true, Some(&product)), FenceScope::None);
        // a norm adding the product's output into the stream in place, writing the tile the product read: fresh, and
        // the tile and the stream turn stale
        let norm = access(&[O, S], &[S, T]);
        assert_eq!(fences.decide(false, true, Some(&norm)), FenceScope::None);
        // the next product reads the tile: stale, so it acquires
        assert_eq!(
            fences.decide(false, true, Some(&product)),
            FenceScope::Agent
        );
        // after the acquire, the stream the norm wrote in place is fresh again
        let reader = access(&[S], &[(0x5000, 0x6000)]);
        assert_eq!(fences.decide(false, true, Some(&reader)), FenceScope::None);
        assert_eq!(fences.skipped(), 3);
    }

    /// **Arguments become ranges by the engine's buffers**: an address the whole buffer holding it, a span itself, an
    /// absent argument nothing; an address outside every buffer, or a span past its buffer's end, states nothing.
    #[test]
    fn an_argument_reaches_its_buffer_or_its_span_and_nothing_outside() {
        use super::{Extents, Reach};
        let extents = Extents::new([0x1000..0x2000, 0x4000..0x8000]);
        let access = extents
            .access(
                &[Reach::Buffer(0x1800), Reach::Buffer(0)],
                &[Reach::Bytes(0x4100, 0x100), Reach::Bytes(0x5000, 0)],
            )
            .expect("every argument inside");
        assert_eq!(access.reads, vec![0x1000..0x2000]);
        assert_eq!(access.writes, vec![0x4100..0x4200]);
        assert!(extents.access(&[Reach::Buffer(0x3000)], &[]).is_none());
        assert!(
            extents
                .access(&[], &[Reach::Bytes(0x7f00, 0x200)])
                .is_none()
        );
        assert!(extents.access(&[Reach::Bytes(0x3000, 16)], &[]).is_none());
    }

    /// **Two spans of one buffer are apart**: a reader of one span is fresh after a write of the other in place, as
    /// the post-norm encoder's attention reads its rows and writes its context in one work buffer.
    #[test]
    fn a_write_of_one_span_leaves_another_span_of_the_buffer_fresh() {
        use super::{Extents, Reach};
        let extents = Extents::new([0x1000..0x2000, 0x10_0000..0x20_0000]);
        let state = |reads: &[Reach], writes: &[Reach]| extents.access(reads, writes);
        let (rows, context, weights) = (
            Reach::Bytes(0x1000, 0x800),
            Reach::Bytes(0x1800, 0x800),
            Reach::Buffer(0x10_0000),
        );
        let mut fences = Fences::default();
        let product = state(&[weights], &[rows]).expect("stated");
        assert_eq!(
            fences.decide(true, true, Some(&product)),
            FenceScope::System
        );
        let attention = state(&[rows], &[context]).expect("stated");
        assert_eq!(
            fences.decide(false, true, Some(&attention)),
            FenceScope::None
        );
        let output = state(&[context, weights], &[rows]).expect("stated");
        assert_eq!(fences.decide(false, true, Some(&output)), FenceScope::None);
        // the rows were read by the attention and written since: a reader of them acquires
        let reader = state(&[rows], &[context]).expect("stated");
        assert_eq!(fences.decide(false, true, Some(&reader)), FenceScope::Agent);
    }

    /// **A dispatch that states nothing acquires, and so does the next one**: its writes are unknown.
    #[test]
    fn a_dispatch_without_ranges_acquires_and_spoils_the_account_until_the_next_acquire() {
        let mut fences = Fences::default();
        let reader = access(&[(0, 16)], &[(16, 32)]);
        assert_eq!(fences.decide(true, true, Some(&reader)), FenceScope::System);
        assert_eq!(fences.decide(false, true, None), FenceScope::Agent);
        assert_eq!(fences.decide(false, true, Some(&reader)), FenceScope::Agent);
        assert_eq!(fences.decide(false, true, Some(&reader)), FenceScope::None);
        // a gated packet acquires at system scope whatever it states
        assert_eq!(fences.decide(true, true, Some(&reader)), FenceScope::System);
    }

    /// **An acquire beside running dispatches starts the account from them**: one that reads a range and writes it in
    /// place while a later packet acquires beside it leaves that range stale for the packets beside them both.
    ///
    /// **Mutation caught.** The account at an acquire started from nothing (the running dispatches dropped) lets the
    /// fourth packet skip.
    #[test]
    fn an_acquire_beside_a_running_dispatch_keeps_its_ranges() {
        const A: (u64, u64) = (0, 64);
        const B: (u64, u64) = (64, 128);
        const C: (u64, u64) = (128, 192);
        const D: (u64, u64) = (192, 256);
        let mut fences = Fences::default();
        // B read and written in place: stale
        let first = access(&[B], &[B]);
        assert_eq!(fences.decide(true, true, Some(&first)), FenceScope::System);
        // A read and written in place, behind it: fresh, and A turns stale
        let in_place = access(&[C, A], &[A]);
        assert_eq!(
            fences.decide(false, true, Some(&in_place)),
            FenceScope::None
        );
        // beside it, a reader of B: stale, so it acquires while the in-place dispatch still runs
        let beside = access(&[B], &[D]);
        assert_eq!(
            fences.decide(false, false, Some(&beside)),
            FenceScope::Agent
        );
        // beside both, a reader of A: the running dispatch may have cached A after that acquire and written it since
        let reader = access(&[A], &[(512, 576)]);
        assert_eq!(
            fences.decide(false, false, Some(&reader)),
            FenceScope::Agent
        );
        // a packet that waited for them all, reading what none of them wrote since the last acquire: fresh
        let other = access(&[(256, 320)], &[(576, 640)]);
        assert_eq!(fences.decide(false, true, Some(&other)), FenceScope::None);
    }
}
