// =============================================================================
// File: fences.rs
// Description: Which packets of a chain acquire: only one that waits, for itself and every packet beside it, and only where the dispatches' stated read and write ranges leave a byte a unit's cache can hold stale since the last acquire.
// Example: fences.orders(&mut orders, |index| stated[index].as_ref()); let packet = orders[index].on(packet);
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
//! **One acquire a group, never beside a running dispatch** (2026-12-24,
//! `evidence/TF-P02-142/amd-acquire-beside-20261224.md`). A packet without the barrier runs beside the ones since the
//! last packet that waited: the two are one *group*. The acquire of a packet beside a running dispatch drops the caches
//! that dispatch reads and writes through, and on the R9700 a 64-byte line of it then reached a wrong address about once
//! in 30,000 stages. So only the packet that waits acquires, with nothing running, and it does so for its whole group:
//! - it acquires nothing only where every packet of the group states its ranges and none reads a stale range;
//! - a packet that asks for an acquire of its own (the chain's first, a gated one, one behind a turn to the host) waits;
//! - beside one another, dispatches read nothing the others write (the beside contract), so what the group reads was
//!   written before the acquire, and no order is assumed within it: its reads count before its writes.
//!
//! After a group that states nothing somewhere, every range is stale until the next acquire.

use std::ops::Range;

use crate::aql::{FenceScope, KernelDispatchPacket};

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

/// **How one packet of a chain is published**: whether it waits for every packet before it, and its scopes. What a
/// runner asks goes through [`Fences::orders`], which leaves a packet beside others no acquire.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Order {
    pub(crate) waits: bool,
    pub(crate) acquire: FenceScope,
    pub(crate) release: FenceScope,
}

impl Order {
    /// `packet` with this order's barrier bit and scopes.
    pub(crate) const fn on(self, packet: KernelDispatchPacket) -> KernelDispatchPacket {
        if self.waits {
            packet.with_fence_scopes(self.acquire, self.release)
        } else {
            packet.beside(self.release)
        }
    }
}

/// The bytes a cache holds as one line, at most: a read of one byte of it caches the rest.
const LINE: u64 = 128;

/// Whether `range` shares a line with one of `ranges`.
fn overlaps(ranges: &[Range<u64>], range: &Range<u64>) -> bool {
    let first = |at: u64| at / LINE;
    ranges
        .iter()
        .any(|held| first(held.start) * LINE < range.end && first(range.start) * LINE < held.end)
}

/// **One chain's account since its last acquire** (the module's proof).
#[derive(Debug, Default)]
pub(crate) struct Fences {
    read: Vec<Range<u64>>,
    stale: Vec<Range<u64>>,
    /// A dispatch since the last acquire stated nothing: every range is stale.
    unknown: bool,
    /// The packets that waited and acquired nothing.
    skipped: u64,
}

impl Fences {
    /// **The acquires of a chain**, `orders` as its runner asks for them: in, each packet's least acquire (system for
    /// the chain's first and a gated one, none where the proof decides); out, the scope its packet carries. `stated`
    /// answers a packet's ranges, `None` where it states nothing.
    pub(crate) fn orders<'a>(
        &mut self,
        orders: &mut [Order],
        stated: impl Fn(usize) -> Option<&'a Access>,
    ) {
        for order in orders.iter_mut() {
            order.waits |= order.acquire != FenceScope::None;
        }
        let mut head = 0;
        while head < orders.len() {
            let beside = orders[head + 1..]
                .iter()
                .take_while(|order| !order.waits)
                .count();
            let end = head + 1 + beside;
            // (a chain whose first packet does not wait has none in front that could acquire for it)
            orders[head].waits = true;
            orders[head].acquire = self.group(orders[head].acquire, (head..end).map(&stated));
            head = end;
        }
    }

    /// The acquire of one group's waiting packet, at least `least`, for the packets that state `group`.
    fn group<'a>(
        &mut self,
        least: FenceScope,
        group: impl Iterator<Item = Option<&'a Access>> + Clone,
    ) -> FenceScope {
        let fresh = least == FenceScope::None
            && !self.unknown
            && group.clone().all(|access| {
                access.is_some_and(|access| {
                    !access
                        .reads
                        .iter()
                        .any(|range| overlaps(&self.stale, range))
                })
            });
        if !fresh {
            self.read.clear();
            self.stale.clear();
            self.unknown = false;
        }
        self.note(group);
        if fresh {
            self.skipped += 1;
            return FenceScope::None;
        }
        match least {
            FenceScope::None => FenceScope::Agent,
            asked => asked,
        }
    }

    /// The packets that waited and acquired nothing so far.
    pub(crate) const fn skipped(&self) -> u64 {
        self.skipped
    }

    /// Notes a group's reads, then its writes (an engine names the same few buffers again and again: each range is
    /// held once).
    fn note<'a>(&mut self, group: impl Iterator<Item = Option<&'a Access>> + Clone) {
        for access in group.clone() {
            let Some(access) = access else {
                self.unknown = true;
                return;
            };
            for range in &access.reads {
                if !self.read.contains(range) {
                    self.read.push(range.clone());
                }
            }
        }
        for range in group.flatten().flat_map(|access| &access.writes) {
            if overlaps(&self.read, range) && !self.stale.contains(range) {
                self.stale.push(range.clone());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Access, Fences, LINE, Order};
    use crate::aql::FenceScope::{self, Agent, None as Nothing, System};

    fn access(reads: &[(u64, u64)], writes: &[(u64, u64)]) -> Access {
        Access::new(
            reads.iter().map(|(a, b)| *a..*b).collect(),
            writes.iter().map(|(a, b)| *a..*b).collect(),
        )
    }

    /// A packet that waits, asking for no acquire of its own.
    const WAITS: (bool, FenceScope) = (true, Nothing);
    /// A chain's first packet, or a gated one.
    const FIRST: (bool, FenceScope) = (true, System);
    /// A packet beside the one in front of it.
    const BESIDE: (bool, FenceScope) = (false, Nothing);

    /// The orders of a chain, and how many of its packets waited without an acquire.
    fn orders(chain: &[((bool, FenceScope), Option<&Access>)]) -> (Vec<Order>, u64) {
        let mut orders: Vec<Order> = chain
            .iter()
            .map(|((waits, acquire), _)| Order {
                waits: *waits,
                acquire: *acquire,
                release: Agent,
            })
            .collect();
        let mut fences = Fences::default();
        fences.orders(&mut orders, |index| chain[index].1);
        (orders, fences.skipped())
    }

    fn acquires(chain: &[((bool, FenceScope), Option<&Access>)]) -> Vec<FenceScope> {
        orders(chain).0.iter().map(|order| order.acquire).collect()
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
        let first = access(&[S], &[T]);
        let product = access(&[T, W], &[O]);
        // adds the product's output into the stream in place and writes the tile the product read: both turn stale
        let norm = access(&[O, S], &[S, T]);
        // after the second product's acquire, the stream the norm wrote in place is fresh again
        let reader = access(&[S], &[(0x5000, 0x6000)]);
        let chain = [
            (FIRST, Some(&first)),
            (WAITS, Some(&product)),
            (WAITS, Some(&norm)),
            (WAITS, Some(&product)),
            (WAITS, Some(&reader)),
        ];
        assert_eq!(acquires(&chain), [System, Nothing, Nothing, Agent, Nothing]);
        assert_eq!(orders(&chain).1, 3);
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
    /// the post-norm encoder's attention reads its rows and writes its context in one work buffer. Two spans that
    /// share a line are not: a unit that read the first holds the second's old bytes.
    #[test]
    fn a_write_of_one_span_leaves_another_span_of_the_buffer_fresh() {
        use super::{Extents, Reach};
        let extents = Extents::new([0x1000..0x2000, 0x10_0000..0x20_0000]);
        let state =
            |reads: &[Reach], writes: &[Reach]| extents.access(reads, writes).expect("stated");
        let (rows, context, weights) = (
            Reach::Bytes(0x1000, 0x800),
            Reach::Bytes(0x1800, 0x800),
            Reach::Buffer(0x10_0000),
        );
        let product = state(&[weights], &[rows]);
        let attention = state(&[rows], &[context]);
        let output = state(&[context, weights], &[rows]);
        // the rows were read by the attention and written since: a reader of them acquires
        assert_eq!(
            acquires(&[
                (FIRST, Some(&product)),
                (WAITS, Some(&attention)),
                (WAITS, Some(&output)),
                (WAITS, Some(&attention)),
            ]),
            [System, Nothing, Nothing, Agent]
        );
        let (near, line) = (access(&[(0, 100)], &[(512, 576)]), (100, 200));
        let (writer, reader) = (
            access(&[(1024, 1088)], &[line]),
            access(&[line], &[(2048, 2112)]),
        );
        assert_eq!(
            acquires(&[
                (FIRST, Some(&near)),
                (WAITS, Some(&writer)),
                (WAITS, Some(&reader)),
            ]),
            [System, Nothing, Agent]
        );
    }

    /// **A dispatch that states nothing acquires, and so does the next one**: its writes are unknown.
    #[test]
    fn a_dispatch_without_ranges_acquires_and_spoils_the_account_until_the_next_acquire() {
        let reader = access(&[(0, 16)], &[(1024, 1040)]);
        let chain = [
            (FIRST, Some(&reader)),
            (WAITS, None),
            (WAITS, Some(&reader)),
            (WAITS, Some(&reader)),
            // a gated packet acquires at system scope whatever it states
            (FIRST, Some(&reader)),
        ];
        assert_eq!(acquires(&chain), [System, Agent, Agent, Nothing, System]);
    }

    /// **The packet that waits acquires for the whole group**: for a neighbour that reads a stale range or states
    /// nothing, and none of the neighbours acquires.
    ///
    /// **Mutation caught.** The head decided by its own ranges alone leaves the neighbour's stale read uncovered.
    #[test]
    fn the_packet_that_waits_acquires_for_the_packets_beside_it() {
        const A: (u64, u64) = (0, 256);
        const B: (u64, u64) = (256, 512);
        const C: (u64, u64) = (512, 768);
        let in_place = access(&[A], &[A]);
        let (fresh, stale) = (access(&[B], &[C]), access(&[A], &[(1024, 1280)]));
        for beside in [Some(&stale), None] {
            let chain = [
                (FIRST, Some(&in_place)),
                (WAITS, Some(&fresh)),
                (BESIDE, beside),
                (BESIDE, Some(&fresh)),
            ];
            assert_eq!(acquires(&chain), [System, Agent, Nothing, Nothing]);
        }
        // nothing stale in the group: no acquire at all
        assert_eq!(
            acquires(&[
                (FIRST, Some(&in_place)),
                (WAITS, Some(&fresh)),
                (BESIDE, Some(&fresh)),
            ]),
            [System, Nothing, Nothing]
        );
    }

    /// **A packet that asks for an acquire of its own waits**, and so does a chain's first whatever it asks: what it
    /// reads was written behind the acquire in front of it.
    #[test]
    fn a_packet_that_asks_for_an_acquire_waits() {
        let reader = access(&[(0, 256)], &[(1024, 1280)]);
        let (orders, _) = orders(&[
            (BESIDE, Some(&reader)),
            (BESIDE, Some(&reader)),
            ((false, Agent), Some(&reader)),
            ((false, System), Some(&reader)),
        ]);
        let waits: Vec<bool> = orders.iter().map(|order| order.waits).collect();
        assert_eq!(waits, [true, false, true, true]);
        assert_eq!(orders[1].acquire, Nothing);
        assert_eq!((orders[2].acquire, orders[3].acquire), (Agent, System));
    }

    /// **Over random chains no packet reads a stale line and none acquires beside a running dispatch.** The caches are
    /// the worst a card can hold: every range read stays cached at its oldest version until the next acquire, and a
    /// group's reads all come before its writes. A tenth of the packets state nothing.
    #[test]
    fn no_chain_reads_a_stale_line_or_acquires_beside_a_running_dispatch() {
        const CELLS: usize = 6;
        let cell = |at: usize| (at as u64 * 4 * LINE, (at as u64 * 4 + 1) * LINE);
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut draw = |below: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 20) as usize % below
        };
        let (mut skipped, mut beside) = (0, 0);
        for _ in 0..20_000 {
            // each packet reads up to two cells and writes one; one that breaks the beside contract waits
            let mut packets: Vec<(bool, Vec<usize>, usize, bool)> = Vec::new();
            let mut group = 0;
            for index in 0..12 {
                let reads: Vec<usize> = (0..draw(3)).map(|_| draw(CELLS)).collect();
                let write = draw(CELLS);
                let running = &packets[group..];
                let apart = running
                    .iter()
                    .all(|(_, r, w, _)| !reads.contains(w) && !r.contains(&write) && *w != write);
                let waits = index == 0 || !apart || draw(3) == 0;
                if waits {
                    group = index;
                }
                packets.push((waits, reads, write, draw(10) != 0));
            }
            let stated: Vec<Option<Access>> = packets
                .iter()
                .map(|(_, reads, write, states)| {
                    let reads: Vec<_> = reads.iter().map(|at| cell(*at)).collect();
                    states.then(|| access(&reads, &[cell(*write)]))
                })
                .collect();
            let chain: Vec<_> = packets
                .iter()
                .zip(&stated)
                .enumerate()
                .map(|(index, (packet, access))| {
                    let asked = match (index, packet.0) {
                        (0, _) => FIRST,
                        (_, true) => WAITS,
                        (_, false) => BESIDE,
                    };
                    (asked, access.as_ref())
                })
                .collect();
            let (orders, free) = orders(&chain);
            skipped += free;
            let (mut version, mut cached) = ([0_u32; CELLS], [None; CELLS]);
            let mut head = 0;
            while head < packets.len() {
                let end = (head + 1..packets.len())
                    .find(|index| orders[*index].waits)
                    .unwrap_or(packets.len());
                assert!(orders[head].waits);
                if orders[head].acquire != Nothing {
                    cached = [None; CELLS];
                }
                for (index, (_, reads, _, _)) in packets.iter().enumerate().take(end).skip(head) {
                    assert!(index == head || orders[index].acquire == Nothing);
                    for read in reads {
                        let held = *cached[*read].get_or_insert(version[*read]);
                        assert_eq!(held, version[*read], "packet {index} of {chain:?}");
                    }
                }
                for (_, _, write, _) in &packets[head..end] {
                    version[*write] += 1;
                }
                beside += end - head - 1;
                head = end;
            }
        }
        assert!(skipped > 10_000 && beside > 10_000, "{skipped} {beside}");
    }
}
