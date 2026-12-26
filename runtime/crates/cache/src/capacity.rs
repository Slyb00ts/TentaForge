// =============================================================================
// File: capacity.rs
// Description: The one source of a cache's shape, and the typed position that cannot be built
//              anywhere else.
// Example: let position = geometry.position(31_999)?;
// =============================================================================

//! This file exists because of a specific defect, and the defect is worth stating plainly.
//!
//! The number of positions a key/value cache holds lived twice: once as a constant, and once as a
//! literal where a caller computed its own bound. The two drifted. The bound check then admitted
//! positions the buffers did not have, and a prompt of thirty-two thousand tokens wrote past the
//! end of every layer's cache into the next layer's. It surfaced as a page fault above thirty-one
//! thousand positions and was closed on 19 August 2026.
//!
//! Three things here make that shape unrepresentable rather than unlikely.
//!
//! **The geometry is the only source.** The number of positions, the number of regions, the
//! elements one position occupies and the block size come from [`CacheGeometry`] and nowhere else,
//! and every offset is computed by it. A caller cannot multiply its own way to a region base
//! because the pieces it would multiply are not what it is handed — it is handed
//! [`CacheGeometry::offset`].
//!
//! **A position is a type.** [`CachePosition`] has no public constructor from a raw index:
//! [`CacheGeometry::position`] is the only way to obtain one, and it validates. So "the caller
//! passed a position past the end" is not a case that reaches a dispatch; it is a value that was
//! never made.
//!
//! **A position remembers which cache admitted it.** It carries the fingerprint of the geometry
//! that made it, so a position validated against a 4 096-position cache cannot be used against a
//! 32 768-position one. The two agree on the number and disagree about what it means, which is the
//! same class of mistake one step up.
//!
//! ## What a region is
//!
//! A region is the axis a position must not cross. When one buffer holds every layer, a region is a
//! layer; when there is a buffer per layer and several streams share it, a region is a stream. The
//! arithmetic does not care which, and neither does the defect: both are "the area belonging to
//! somebody else, one stride away".
//!
//! ## Why this module has no dependencies
//!
//! It is linked into the execution path, and the execution path does not need a state runtime to
//! know how big its cache is. Everything here is `std` and this crate's own refusal type, so
//! putting the descriptor where the hot path can reach it costs the hot path nothing.

use std::error::Error;
use std::fmt;
use std::ops::Range;

/// Every refusal the capacity descriptor can produce.
///
/// Separate from [`crate::error::CacheRefusal`] so the execution path can format a capacity refusal
/// without linking anything else. `CacheRefusal` carries this one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CapacityRefusal {
    /// A position past the end of the cache. Refused before any dispatch and before any write —
    /// never truncated, never wrapped, never written into the next region.
    PositionOutsideCache { position: usize, positions: usize },
    /// A region past the end of the cache.
    RegionOutsideCache { region: usize, regions: usize },
    /// A geometry that describes nothing: no positions, no regions, an empty row or a zero block.
    EmptyGeometry { field: GeometryField },
    /// A position built against one geometry and used against another.
    PositionFromAnotherGeometry { expected: u64, observed: u64 },
    /// An offset computation that would overflow. Refused rather than wrapped: a wrapped offset is
    /// a write into somebody else's region with extra steps.
    OffsetOverflow { at: usize },
    /// A claim the pool has too few free blocks for. Refused before anything is spent — never a
    /// partial mapping — and named apart from a position outside the cache, because the fix is
    /// different: this one is a budget an operator declared, not a window a request overran.
    PoolExhausted { wanted: usize, free: usize },
    /// **A change that would leave a region able to write into a block another holder reads**
    /// (ADR-0052): a truncation keeping part of a frozen block, or a share of blocks the region does
    /// not hold. Refused before anything moves.
    FrozenBlock { region: usize, block: usize },
    /// A table that counts no references — the identity permutation — asked to share a block.
    SharingUnsupported,
    /// An attach into a region that already holds blocks: an attached prefix is the beginning of a
    /// seat, so the seat has to be empty first.
    RegionHoldsBlocks { region: usize, held: usize },
    /// **A block that lives in the host store** ([`BlockTable::spill`]): it is streamed into the
    /// card's ring by the step that reads it, and never copied out as a pool block or shared.
    StreamedBlock { region: usize, block: usize },
    /// **A head a ring cannot drop now** ([`BlockTable::drop_head`]): the region's row names a block a planned
    /// spill, fill, sink or rise moves (its index would shift under the plan), or the drop asks past what the row
    /// holds. Nothing moved; the ring drops at a later retirement.
    HeadHeld { region: usize, blocks: usize },
    /// **A promised ring asked to leave the card** ([`BlockTable::hold_ring_on_card`]): a live request's sliding
    /// lane is bounded and promised on the card, so no spill or sink plans it; it moves only whole with its idle seat.
    RingOnCard { region: usize },
    /// **A ring's mark taken for an earlier request of its seat** (ADR-0069 amendment of 2026-12-05, decision 3): the
    /// seat was released and seated again since the pass took it, so its heads name blocks of the new request. Nothing
    /// dropped.
    StaleMark { seat: usize },
    /// **A ring whose head lies past the block an image of its seat begins at** (ADR-0013 amendment of 2026-12-05,
    /// ring images): the lane dropped the window the image's end needs, so no image of that range can be taken. Nothing
    /// moved.
    WindowDropped { region: usize, head: usize },
}

impl fmt::Display for CapacityRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            // The exact sentence. A test asserts it character for character, because a refusal a
            // caller has to interpret is a refusal somebody eventually interprets as a truncation.
            Self::PositionOutsideCache {
                position,
                positions,
            } => write!(
                formatter,
                "position {position} is outside a cache of {positions} positions"
            ),
            Self::RegionOutsideCache { region, regions } => write!(
                formatter,
                "region {region} is outside a cache of {regions} regions"
            ),
            Self::EmptyGeometry { field } => {
                write!(formatter, "a cache of zero {field} holds nothing")
            }
            Self::PositionFromAnotherGeometry { expected, observed } => write!(
                formatter,
                "the position was validated against geometry {observed:#018x} and this is \
                 {expected:#018x}"
            ),
            Self::PoolExhausted { wanted, free } => write!(
                formatter,
                "the block pool has {free} free blocks and this claim needs {wanted}"
            ),
            Self::OffsetOverflow { at } => {
                write!(formatter, "the offset computation overflows at {at}")
            }
            Self::FrozenBlock { region, block } => write!(
                formatter,
                "block {block} of region {region} is shared and frozen; it can be released whole \
                 and never written"
            ),
            Self::SharingUnsupported => {
                formatter.write_str("this block table counts no references and shares no block")
            }
            Self::RegionHoldsBlocks { region, held } => write!(
                formatter,
                "region {region} holds {held} blocks; a prefix is attached to an empty region only"
            ),
            Self::StreamedBlock { region, block } => write!(
                formatter,
                "block {block} of region {region} lives in the host store; it is streamed, never \
                 copied out as a pool block or shared"
            ),
            Self::RingOnCard { region } => write!(
                formatter,
                "region {region} is a promised ring: it stays on the card and is never spilled or sunk"
            ),
            Self::StaleMark { seat } => write!(
                formatter,
                "the mark of seat {seat} was taken for an earlier request of the seat; it drops nothing"
            ),
            Self::WindowDropped { region, head } => write!(
                formatter,
                "region {region} is a ring whose head dropped past block {head}: it no longer holds the window an \
                 image of that range begins at"
            ),
            Self::HeadHeld { region, blocks } => write!(
                formatter,
                "region {region} cannot drop its first {blocks} blocks now: a planned move names its \
                 row, or it holds fewer"
            ),
        }
    }
}

impl Error for CapacityRefusal {}

/// Which field of a geometry was empty.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GeometryField {
    Positions,
    Regions,
    RowElements,
    BlockPositions,
}

impl GeometryField {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Positions => "positions",
            Self::Regions => "regions",
            Self::RowElements => "row elements",
            Self::BlockPositions => "block positions",
        }
    }
}

impl fmt::Display for GeometryField {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The result of every fallible operation on a geometry.
pub type CapacityResult<T> = Result<T, CapacityRefusal>;

/// A position in the cache, validated against the geometry that produced it.
///
/// There is no `From<usize>`, no `new`, and no public field. That is the whole point: the type is
/// the proof that a bound check happened, and it is the only such proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CachePosition {
    index: usize,
    geometry: u64,
}

impl CachePosition {
    /// The index, for the caller that has to print it or pass it to a kernel argument.
    ///
    /// Public because a caller holding a validated position may need the number; what a caller
    /// cannot do is go the other way.
    #[must_use]
    pub const fn index(self) -> usize {
        self.index
    }

    /// Which geometry validated it.
    #[must_use]
    pub const fn geometry(self) -> u64 {
        self.geometry
    }
}

impl fmt::Display for CachePosition {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "position {}", self.index)
    }
}

/// A region of the cache, validated the same way and for the same reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CacheRegion {
    index: usize,
    geometry: u64,
}

impl CacheRegion {
    #[must_use]
    pub const fn index(self) -> usize {
        self.index
    }

    #[must_use]
    pub const fn geometry(self) -> u64 {
        self.geometry
    }
}

impl fmt::Display for CacheRegion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "region {}", self.index)
    }
}

/// The shape of one cache: how many positions, how many regions, how wide a position is, and how
/// many positions a block holds.
///
/// Everything derived from these four numbers is derived here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheGeometry {
    positions: usize,
    regions: usize,
    row_elements: usize,
    block_positions: usize,
    fingerprint: u64,
}

impl CacheGeometry {
    /// Declares a geometry, refusing one that describes nothing.
    ///
    /// Each zero has its own refusal naming the field: a cache of no positions and a cache of rows
    /// with no elements are two different configuration mistakes.
    pub fn new(
        positions: usize,
        regions: usize,
        row_elements: usize,
        block_positions: usize,
    ) -> CapacityResult<Self> {
        for (value, field) in [
            (positions, GeometryField::Positions),
            (regions, GeometryField::Regions),
            (row_elements, GeometryField::RowElements),
            (block_positions, GeometryField::BlockPositions),
        ] {
            if value == 0 {
                return Err(CapacityRefusal::EmptyGeometry { field });
            }
        }
        // A fold of the four numbers, so two geometries that differ anywhere produce positions that
        // cannot be used against each other.
        let mut fingerprint = 0xcbf2_9ce4_8422_2325_u64;
        for value in [positions, regions, row_elements, block_positions] {
            fingerprint ^= value as u64;
            fingerprint = fingerprint.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let geometry = Self {
            positions,
            regions,
            row_elements,
            block_positions,
            fingerprint,
        };
        // A geometry whose total does not fit is refused here rather than at the first offset, so a
        // caller cannot hold one that will fail later.
        geometry.elements()?;
        Ok(geometry)
    }

    /// How many positions this cache holds.
    #[must_use]
    pub const fn positions(self) -> usize {
        self.positions
    }

    /// How many regions — layers, or streams inside a layer's own buffer.
    #[must_use]
    pub const fn regions(self) -> usize {
        self.regions
    }

    /// How many elements one position of one region occupies.
    #[must_use]
    pub const fn row_elements(self) -> usize {
        self.row_elements
    }

    #[must_use]
    pub const fn block_positions(self) -> usize {
        self.block_positions
    }

    #[must_use]
    pub const fn fingerprint(self) -> u64 {
        self.fingerprint
    }

    /// The only way to obtain a [`CachePosition`].
    ///
    /// The refusal carries the position and the capacity, in the exact words a caller prints:
    /// `position 32768 is outside a cache of 32768 positions`.
    pub fn position(self, index: usize) -> CapacityResult<CachePosition> {
        if index >= self.positions {
            return Err(CapacityRefusal::PositionOutsideCache {
                position: index,
                positions: self.positions,
            });
        }
        Ok(CachePosition {
            index,
            geometry: self.fingerprint,
        })
    }

    /// The only way to obtain a [`CacheRegion`].
    pub fn region(self, index: usize) -> CapacityResult<CacheRegion> {
        if index >= self.regions {
            return Err(CapacityRefusal::RegionOutsideCache {
                region: index,
                regions: self.regions,
            });
        }
        Ok(CacheRegion {
            index,
            geometry: self.fingerprint,
        })
    }

    /// A run of `count` positions starting at `first`, all of which must be inside the cache.
    ///
    /// The last one is what a chunk actually writes, and checking only the first is how a chunk
    /// walks off the end one token at a time. An empty run is refused, because a caller asking to
    /// write nothing is a caller that computed a count wrong.
    pub fn span(
        self,
        first: usize,
        count: usize,
    ) -> CapacityResult<(CachePosition, CachePosition)> {
        let last = first
            .checked_add(count)
            .and_then(|end| end.checked_sub(1))
            .ok_or(CapacityRefusal::OffsetOverflow { at: first })?;
        Ok((self.position(first)?, self.position(last)?))
    }

    /// A per-position table of `elements` entries: how many entries it holds.
    ///
    /// A rotary table, a position mask and a block index are all "one of these per position", and
    /// each of them sized by its own multiplication is another place the position count lives. This
    /// is that multiplication, once.
    pub fn per_position(self, elements: usize) -> CapacityResult<usize> {
        self.positions
            .checked_mul(elements)
            .ok_or(CapacityRefusal::OffsetOverflow { at: self.positions })
    }

    /// The elements a run of `blocks` whole blocks occupies in one region.
    ///
    /// `blocks * block_positions * row_elements`. A materialisation that sizes its own dense image
    /// is asking exactly this, and answering it at the call site is the cache's extent derived a
    /// second time from two of this descriptor's accessors — the defect this type exists to
    /// prevent, written with `checked_mul` instead of `*`. So it is answered here, once.
    ///
    /// The run is not bounded against [`Self::blocks`]: like [`Self::per_position`] and
    /// [`Self::elements_with_slack`], this is arithmetic over a count the caller validated, and
    /// what it guarantees is that the arithmetic does not wrap.
    pub fn block_run_elements(self, blocks: usize) -> CapacityResult<usize> {
        let positions = blocks
            .checked_mul(self.block_positions)
            .ok_or(CapacityRefusal::OffsetOverflow { at: blocks })?;
        positions
            .checked_mul(self.row_elements)
            .ok_or(CapacityRefusal::OffsetOverflow { at: positions })
    }

    /// **How many positions a run of `blocks` spans.**
    ///
    /// The block-to-position multiply, in the descriptor that owns the block size, because
    /// `capacity_has_one_source` is right that a caller doing it is a second place the shape lives.
    /// `tenta-backend-amd`'s `Claim::over` is the caller: what an operation claims of a region is
    /// the end of the range of blocks it is about to touch, in positions, and that conversion is
    /// this.
    pub fn block_run_positions(self, blocks: usize) -> CapacityResult<usize> {
        blocks
            .checked_mul(self.block_positions)
            .ok_or(CapacityRefusal::OffsetOverflow { at: blocks })
    }

    /// The elements one region spans. The stride, from the one source.
    pub fn region_stride(self) -> CapacityResult<usize> {
        self.positions
            .checked_mul(self.row_elements)
            .ok_or(CapacityRefusal::OffsetOverflow { at: self.positions })
    }

    /// The first element of a region.
    pub fn region_base(self, region: CacheRegion) -> CapacityResult<usize> {
        self.admit(region.geometry())?;
        region
            .index()
            .checked_mul(self.region_stride()?)
            .ok_or(CapacityRefusal::OffsetOverflow { at: region.index() })
    }

    /// The element offset of one position of one region.
    ///
    /// This is the computation that went wrong, and it is the only copy of it. Both arguments were
    /// validated against this geometry, and the arithmetic is checked.
    pub fn offset(self, region: CacheRegion, position: CachePosition) -> CapacityResult<usize> {
        self.admit(position.geometry())?;
        let base = self.region_base(region)?;
        let within = position.index().checked_mul(self.row_elements).ok_or(
            CapacityRefusal::OffsetOverflow {
                at: position.index(),
            },
        )?;
        base.checked_add(within)
            .ok_or(CapacityRefusal::OffsetOverflow { at: base })
    }

    /// The first element that belongs to the *next* region.
    ///
    /// Named rather than left to a caller to compute, because "where does this region end" is
    /// exactly the question that was answered twice.
    pub fn region_end(self, region: CacheRegion) -> CapacityResult<usize> {
        let base = self.region_base(region)?;
        base.checked_add(self.region_stride()?)
            .ok_or(CapacityRefusal::OffsetOverflow { at: base })
    }

    /// Every element the whole cache occupies.
    pub fn elements(self) -> CapacityResult<usize> {
        self.regions
            .checked_mul(self.region_stride()?)
            .ok_or(CapacityRefusal::OffsetOverflow { at: self.regions })
    }

    /// **Every element a pool of `blocks` physical blocks occupies, plus `slack_rows` rows of
    /// headroom a kernel reads past the end.**
    ///
    /// A pooled cache is addressed by physical block, so its buffer is cut for the pool's blocks and
    /// not for `regions × positions`. A kernel that fetches one step beyond the history it folds
    /// needs the buffer longer than that; the headroom is an allocation detail and never a position.
    /// For a pool of every block of every region this is exactly [`Self::elements_with_slack`].
    pub fn pool_elements_with_slack(
        self,
        blocks: usize,
        slack_rows: usize,
    ) -> CapacityResult<usize> {
        let extra = slack_rows
            .checked_mul(self.row_elements)
            .ok_or(CapacityRefusal::OffsetOverflow { at: slack_rows })?;
        self.block_run_elements(blocks)?
            .checked_add(extra)
            .ok_or(CapacityRefusal::OffsetOverflow { at: extra })
    }

    /// Every element the cache occupies plus `slack` rows of headroom — the whole product of its
    /// regions. See [`Self::pool_elements_with_slack`] for a pool of fewer blocks.
    pub fn elements_with_slack(self, slack_rows: usize) -> CapacityResult<usize> {
        let extra = slack_rows
            .checked_mul(self.row_elements)
            .ok_or(CapacityRefusal::OffsetOverflow { at: slack_rows })?;
        self.elements()?
            .checked_add(extra)
            .ok_or(CapacityRefusal::OffsetOverflow { at: extra })
    }

    /// Which block a position falls in.
    pub fn block_of(self, position: CachePosition) -> CapacityResult<usize> {
        self.admit(position.geometry())?;
        Ok(position.index() / self.block_positions)
    }

    /// How many blocks the cache holds.
    #[must_use]
    pub const fn blocks(self) -> usize {
        self.positions.div_ceil(self.block_positions)
    }

    /// **Every block of every region**: the widest pool a table over this geometry may hold.
    ///
    /// In the descriptor because both engines wanted it and both derived it — one as
    /// `regions * BlockTable::identity(geometry)?.blocks_per_region()`, which builds a whole table
    /// to read one division off it and inherits that constructor's ceiling on the identity
    /// permutation's highest entry. A pool never writes that entry, and `qwen38-27b` over eight
    /// seats was refused because of it.
    ///
    /// **Not "what an identity table maps", which is what this said.** [`Self::blocks`] rounds up,
    /// and `BlockTable::shape` refuses a geometry whose positions are not a whole number of
    /// blocks — so on such a geometry there is no identity table to agree with, and this still
    /// answers. The two agree wherever both exist, which is every geometry either engine builds,
    /// and the refusal now arrives when the table is cut rather than here. That is later than it
    /// was: a fit reads device memory and binary-searches before reaching it.
    pub fn whole_blocks(self) -> CapacityResult<usize> {
        self.regions
            .checked_mul(self.blocks())
            .ok_or(CapacityRefusal::OffsetOverflow { at: self.regions })
    }

    /// Refuses a value validated against another geometry.
    fn admit(self, geometry: u64) -> CapacityResult<()> {
        if geometry != self.fingerprint {
            return Err(CapacityRefusal::PositionFromAnotherGeometry {
                expected: self.fingerprint,
                observed: geometry,
            });
        }
        Ok(())
    }
}

impl fmt::Display for CacheGeometry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} positions x {} regions x {} elements, blocks of {}",
            self.positions, self.regions, self.row_elements, self.block_positions
        )
    }
}

/// **Which physical block holds a region's Nth block, for every region at once.**
///
/// The kernels address a cache position as a block plus an offset inside it, and the block they
/// reach for is not the Nth block of the region — it is whatever this table says the Nth block is.
/// `TF-P02-054` stage one put that indirection into the three kernels that touch the cache and
/// filled the table with the identity permutation, so the addressing changed and the layout did
/// not. Stage two is what makes the permutation mean something: a free list, allocation on demand,
/// and an update at fork and at copy-on-write.
///
/// **It lives here because it was written twice.** Both engines built this table themselves —
/// `kernels/chunk.rs` and `kernels/schedule.rs` — with the same identity permutation, the same
/// entry of slack, the same `region * blocks_per_region + block.min(..)` arithmetic and the same
/// `base + region * entries * 4` row address. Stage two adds a free list to that, and stage three
/// adds sharing; written twice, each is a second place the rule can drift, and the drift would be
/// two regions addressing one block. The geometry that decides the shape already lives in this
/// module and both engines already build one, so the table belongs beside it.
///
/// **The backend keeps the buffer; this keeps the map.** Nothing here allocates device memory or
/// knows what a virtual address is. It answers the bytes a caller uploads and the byte offset of a
/// region's row, and those two answers are the whole of what the two engines had written out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockTable {
    geometry: CacheGeometry,
    entries: Vec<u32>,
    row_entries: usize,
    /// Physical blocks not currently mapped into any row. Empty for an identity table, which maps
    /// every block it has. **Handed out lowest first, always** ([`Self::lowest_free`]): a pool that
    /// spans the card and host memory keeps its low blocks on the card (`SplitArena`), so a block a
    /// request takes is on the card whenever one is free there. A stack handed the last block given
    /// back out first, and after a level of long requests that was the host-memory tail of the last
    /// one released: an 8K request after four 8K ones decoded at half speed on host blocks with the
    /// card's blocks free (window a49-dsone, 2026-11-12).
    free: Vec<u32>,
    /// Whether [`Self::free`] gained blocks since it was last ordered highest first (a pop takes
    /// the lowest from its end).
    free_unordered: bool,
    /// **The run grain** ([`Self::with_run_grain`]): the blocks a row's growth tries to keep
    /// consecutive. Zero (every table by default): a growth takes the lowest free block.
    run_grain: usize,
    /// **How many blocks of each region are genuinely mapped.** Always a prefix: [`Self::
    /// map_through`] maps from block zero and [`Self::release`] clears the whole row.
    ///
    /// It exists because the entry past that prefix is **not** `UNMAPPED` — the slack entry
    /// repeats the region's highest mapped block, so a kernel reading one block past the end lands
    /// inside this region. Without this count `release` would read that repeat as a mapping and
    /// push the same physical block onto the free list twice.
    filled: Vec<usize>,
    /// **One past the last entry of each region's row that may name a block** ([`Self::fill_tail`]): the held blocks,
    /// the [`Self::SLACK_ENTRIES`] past them and, until the next tail is filled, whatever a cut left past those. Every
    /// entry from here to the row's end is `UNMAPPED`, so a tail is filled and a row sent through this end, never
    /// through the window's whole row.
    row_ends: Vec<usize>,
    /// **How many blocks each region has been promised**, whether it has mapped them yet or not.
    ///
    /// A request is admitted against its worst case — its prompt and every token it may generate —
    /// and the blocks between what its region holds and that promise are kept out of every other
    /// region's reach. Without it the pool is first come, first served at the level of a single
    /// block, and a request that was let in can run dry half way through its prefill.
    reserved: Vec<usize>,
    /// **How many holders each physical block has** (ADR-0052): one for every row whose prefix maps
    /// it and one for every prefix handle holding it. A block goes back to the free list only when
    /// this reaches zero, which is what lets two seats map one block. Empty for an identity table,
    /// which maps every block once and shares none.
    refs: Vec<u32>,
    /// **How many leading blocks of each region are frozen**: published as a prefix handle or
    /// attached from one. A frozen block may be read by another holder, so it is never written
    /// again; it can only be given back whole.
    frozen: Vec<usize>,
    /// **One past the highest physical block this table has ever handed out.** A pool's free list
    /// gives blocks out lowest first, so a buffer that backs the pool only has to be cut as far as
    /// this reaches, and can grow when it rises ([`Self::high_water`]).
    high_water: usize,
    /// **The first physical block no row may be handed** ([`Self::limit_blocks`]): a backend whose
    /// pool shares one byte budget with other holdings (a verify checkpoint, a seat's state) keeps
    /// the blocks at and past it out of reach while those hold the bytes. Every block at or past it
    /// is free; the whole pool by default.
    limit: usize,
    /// **The host store's slots not holding a spilled block**, as store ids ([`Self::add_store`]):
    /// handed out lowest first, as [`Self::free`] is. Empty for a table without a store, which never
    /// spills, so every other count of this table is what it was before stores existed.
    store_free: Vec<u32>,
    /// **How many holders each store slot has**, as [`Self::refs`] counts a card block's: the row
    /// that spilled the block into it, every row that attached a prefix naming it and every prefix
    /// handle holding it. A slot goes back to [`Self::store_free`] only when this reaches zero, so a
    /// published prefix may hold blocks its seat spilled (a long context reaches the prefix cache and
    /// its tiers below the device). Empty without a store.
    store_refs: Vec<u32>,
    /// **Whether a spill may move a frozen block** ([`Self::spill_frozen_blocks`]): one this row alone maps and only
    /// prefix handles hold beside it, the handles' lists renamed through [`Self::take_renamed`]. Off by default.
    spill_frozen: bool,
    /// **The lowest card block a spill may pick** ([`Self::spill_from`]): zero, every block, but inside a spill aimed at
    /// whole extents on the host's word, where only the blocks in the extents it empties move.
    spill_floor: usize,
    /// **The frozen blocks a spill moved since the last [`Self::take_renamed`]**, `(card, store)`: the prefix handles
    /// naming `card` name `store` now.
    renamed: Vec<(u32, u32)>,
    /// Whether [`Self::store_free`] gained slots since it was last ordered highest first.
    store_unordered: bool,
    /// **The first store id**: the pool's block count, so an entry at or past it names store slot
    /// `entry - store_base`. Zero with no store.
    store_base: u32,
    /// How many slots the host store has (zero with no store).
    store_slots: usize,
    /// **How many deep slots lie behind the store's** ([`Self::add_deep_store`]): ids
    /// `[store_base + store_slots, store_base + store_slots + deep_slots)`, a level below the
    /// store (a disk tier under a host store). Zero for every table that has none, whose every
    /// other count is what it was before deep slots existed.
    deep_slots: usize,
    /// **The deep slots' free list and the sinks and rises planned**, made with
    /// [`Self::add_deep_store`] (boxed: a table without deep slots carries one word of it).
    deep: Option<Box<ShiftPlans>>,
    /// **How many deep slots the staged regions may hold together** ([`Self::set_stage_window`];
    /// ADR-0069 amendment of 2026-11-23, decision 8): what a device can read below its store during
    /// a pass. Zero on every table whose device stages nothing: no region is ever staged there.
    stage_window: usize,
    /// **The regions staged now**, in ascending order: the one promised request whose rows keep
    /// deep slots while it steps ([`Self::reserve`]: one region; [`Self::reserve_together`]: a
    /// seat's lanes that are not rings, ADR-0069 amendment of 2026-12-05); empty on a table
    /// without a stage window.
    staged: Vec<usize>,
    /// **Whether the store is the device's lowest tier** ([`Self::hold_the_store_for_one_region`]):
    /// a disk under a one-memory device. Its slots are then promised to one region at a time,
    /// the one whose own need passes the card ([`Self::tiered`]).
    store_is_the_tier: bool,
    /// **Whether a promise is the card's alone unless its seat passes the card**
    /// ([`Self::promise_the_store_past_the_card`]): such a pool counts no store slot, deep slot or spill as room for a
    /// seat the card could hold whole, and the store for the regions of [`Self::past_card`] alone.
    card_only: bool,
    /// **The regions promised past the card** on a table that promises from the card ([`Self::card_only`]), in
    /// ascending order: a seat's lanes that are not rings, where the seat's whole need passes the card's range
    /// ([`Self::reserve_together`]); for the life of their promise. Empty on every other table.
    past_card: Vec<usize>,
    /// **The card blocks the last refusal of [`Self::the_cache_before_the_store`] counted**: asked again with no fewer,
    /// the host's road gave nothing (a handle pinned, or none it may drop), and the seat is promised the store.
    cache_refused: Option<usize>,
    /// **The most blocks the pool's budget can ever back on the card**, said with
    /// [`Self::hold_the_store_for_one_region`]: what "the card" is to that rule. A table may
    /// address far more than its budget backs (the Apple GPU's is its whole addressable range,
    /// its limit what the budget's bytes back), so neither its range nor its limit of the moment
    /// is that figure. Zero on every other table.
    tier_card_blocks: usize,
    /// **The card blocks the tiered region steps with at the least**, said with
    /// [`Self::hold_the_store_for_one_region`]: its floor. What it holds on the card above it
    /// gives way to the regions promised from the card alone ([`Self::tier_gives`]). Zero on
    /// every other table.
    tier_floor_blocks: usize,
    /// **The region promised the tier's slots now** ([`Self::reserve`] on a table whose store is
    /// the tier); none on every other table.
    tiered: Option<usize>,
    /// **The blocks the tiered region's request writes at the most**
    /// ([`Self::bound_the_tiered_writes`]), `usize::MAX` where its promise is that figure (every
    /// promise is, until a device says less). Read by [`Self::fill_keeps`] alone.
    tiered_writes: usize,
    /// **The spills planned and not yet committed or cancelled** ([`Self::plan_spill`]), made with
    /// the first plan (boxed: a table that never plans carries one word of it). Without it every other
    /// count of this table is what it was before plans existed.
    spills: Option<Box<SpillPlans>>,
    /// **The fills planned and not yet committed or cancelled** ([`Self::plan_fill`]), made with the
    /// first plan (boxed, as the spills): without it every count of this table is what it was before
    /// fills existed.
    fills: Option<Box<FillPlans>>,
    /// **The write-through copies of published prefixes** ([`Self::plan_handle_mirror`]), made with the first plan
    /// (boxed, as the spills).
    mirrors: Option<Box<mirrors::Mirrors>>,
    /// **The regions that are rings** ([`Self::hold_ring_on_card`]; ADR-0069 amendment of 2026-12-05): a promised
    /// ring is never spilled or sunk. Empty on every table without one.
    rings: Vec<bool>,
    /// **The head blocks each live ring still drops under its promise** ([`Self::note_ring_advance`]): a block a ring
    /// holds beside another holder (a prefix published from its seat) costs the card a block only where the ring drops
    /// it, so [`Self::ring_card_room`] counts no more of them than this. Unset (`usize::MAX`) counts them all.
    ring_advance: Vec<usize>,
}

/// **A table's planned spills**: each plan's record, the plan holding each card block, and the last
/// plan's id.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct SpillPlans {
    /// Each plan: its id, its region and its moves, a move voided (`true`) once its row stops
    /// mapping the card block at that index (a release or a truncation), so a commit never names a
    /// store slot the copy filled from a block the row no longer holds.
    plans: Vec<SpillPlan>,
    /// **The plan id holding each card block** (zero: none): a planned block is neither spilled
    /// again, relocated nor renumbered until its plan ends.
    planned: Vec<u64>,
    /// The id the last plan took (the next takes one more; ids start at one).
    last: u64,
}

/// **A spill a [`BlockTable`] holds between its plan and its commit or cancel**: its moves, each
/// with whether it was voided.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SpillPlan {
    id: u64,
    region: usize,
    moves: Vec<(SpilledBlock, bool)>,
}

/// **A spill planned and not yet committed** ([`BlockTable::plan_spill`]): the store slots its moves
/// name are reserved (no other spill or import takes them) and its card blocks held (still mapped
/// by the region's row, so every pass reads them in place on the card, and neither spilled again,
/// relocated nor renumbered). The caller copies each move's card block into its store slot, then
/// hands it to [`BlockTable::commit_spill`] (the row renamed, the card blocks freed) or
/// [`BlockTable::cancel_spill`] (both put back exactly). Neither `Clone` nor `Copy`: a plan ends
/// once.
#[derive(Debug, PartialEq, Eq)]
#[must_use = "a planned spill holds its store slots and card blocks until it is committed or cancelled"]
pub struct PlannedSpill {
    id: u64,
    region: usize,
    moves: Vec<SpilledBlock>,
}

impl PlannedSpill {
    /// The region whose blocks it moves.
    #[must_use]
    pub const fn region(&self) -> usize {
        self.region
    }

    /// Its moves, `(card, store)` of each block in index order: what the caller copies.
    #[must_use]
    pub fn moves(&self) -> &[SpilledBlock] {
        &self.moves
    }

    /// Whether it moves nothing (a commit or cancel of it changes nothing).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.moves.is_empty()
    }
}

/// **A table's planned fills**: each plan's record (its moves `(block, card, store)`, a move voided
/// once its row stops mapping the store slot), the plan holding each store slot, and the last id.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct FillPlans {
    plans: Vec<SpillPlan>,
    /// **The plan id holding each store slot** (the slot's offset in the store): a planned slot is
    /// not planned again until its plan ends.
    planned: std::collections::BTreeMap<u32, u64>,
    last: u64,
}

/// **What a step would write below the card** ([`BlockTable::writes_below_the_card`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WritesBelow {
    /// The block the step begins inside (its first position is no block boundary), where the row
    /// maps it to a store slot: its index in the row. The positions before the step in it are
    /// kept, so it fills back.
    pub inside: Option<usize>,
    /// The blocks wholly at or past the step's first position the row maps to store slots: dead
    /// once the step writes, so they are cut.
    pub past: usize,
    /// **The card blocks from the one the step begins in that a planned spill holds** (a job in
    /// flight copies them): the step would write a block whose bytes, read before the write,
    /// the spill's commit would then make the row's. The cut voids their moves.
    pub leaving: usize,
}

/// **A fill planned and not yet committed** ([`BlockTable::plan_fill`]), the reverse of a
/// [`PlannedSpill`]: each move names a store slot a region's row maps and a free card block taken
/// for it (off the free list, so nothing else is handed it). The row is unchanged, so every pass
/// keeps reading the slot in place. The caller copies each move's store slot into its card block,
/// then hands it to [`BlockTable::commit_fill`] (the row renamed to the card block, the slot given
/// back) or [`BlockTable::cancel_fill`] (the card block free again). Neither `Clone` nor `Copy`: a
/// plan ends once.
#[derive(Debug, PartialEq, Eq)]
#[must_use = "a planned fill holds its card blocks until it is committed or cancelled"]
pub struct PlannedFill {
    id: u64,
    region: usize,
    moves: Vec<SpilledBlock>,
}

impl PlannedFill {
    /// The region whose store slots it moves to the card.
    #[must_use]
    pub const fn region(&self) -> usize {
        self.region
    }

    /// Its moves, `(card, store)` of each block, in block order: the caller copies each store slot
    /// into its card block.
    #[must_use]
    pub fn moves(&self) -> &[SpilledBlock] {
        &self.moves
    }

    /// Whether it moves nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.moves.is_empty()
    }
}

/// **An entry naming no physical block.** `u32::MAX` rather than zero, because zero is a block.
///
/// A kernel never reads one: a mapped region's slack entries repeat its highest mapped block, every
/// kernel's read past a row is held to them (`TABLE_ENTRIES_READ_PAST`), and a region with no
/// mapping is a region no dispatch addresses. **It is no guard**: a read of one is a read of block
/// `u32::MAX`, which AMD's kernels turn into an address past the arena with no bound (a silent read
/// of other memory, not a fault) and the Apple GPU into an undefined read. It is chosen over zero
/// because zero is a block.
///
/// **The tail fill is not decoration.** The flash attention computes the next tile's block index as
/// `next_position >> LOGKVBLOCK` at the bottom of its loop and only then tests whether there is a
/// next tile, so the entry it reads past the end is at index `needed` — not at the slack entry at
/// the end of the row. Under the identity table that index is a real block of the region and the
/// read is harmless. Under a pool it was `UNMAPPED` for every region that had not filled its whole
/// row, which is what [`BlockTable::SLACK_ENTRIES`] says must never happen.
pub const UNMAPPED: u32 = u32::MAX;

/// **A region's row, and where it is — obtainable only from the call that maps it.**
///
/// The offset comes back from [`BlockTable::map_and_row`] and from nowhere else, which is the whole
/// point of the type. The engine used to compute the address itself after calling the map, and a
/// critic wrapped the mapping in `if false { … }`: the address arithmetic still ran, every
/// structural check still saw the three lines in the right order, and all one hundred and ninety
/// tests passed. On the card each dispatch would then have read a row of `u32::MAX`.
///
/// A text check cannot tell "written in order" from "executed in order". A caller that has no
/// address unless it made the call cannot get it wrong, and cannot be made to by an edit that
/// still compiles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MappedRow {
    at: usize,
    row: Option<Vec<u8>>,
    region: usize,
}

/// **What [`BlockTable::claim_runs`] answers with: the row to send, if the claim moved it, and the
/// runs of physical blocks the copy is to address.**
///
/// A named type because the pair is the whole point of that call — the claim and the copy come out
/// of one range — and because a tuple this shape is not something a reader should have to
/// reconstruct at the call site.
pub type ClaimedRuns = (Option<MappedRow>, Vec<(u32, usize)>);

/// **One block [`BlockTable::spill`] moved**: its index in the region's row, the card block it left
/// (now free) and the store id the row names instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpilledBlock {
    pub block: usize,
    pub card: u32,
    pub store: u32,
}

/// **What lies at or past a card block** ([`BlockTable::blocks_past`]), for a spill aimed at emptying the extents past
/// it: held blocks the seat's spill would pick, those a relocation could move instead among them, the other
/// relocatable blocks, the blocks neither road moves, the free card blocks below the boundary, and the seat's blocks
/// below it its spill would pick (each one spilled frees a block a relocation can land on).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlocksPast {
    pub seat_spills: usize,
    pub seat_relocatable: usize,
    pub relocatable: usize,
    pub stuck: usize,
    pub free_below: usize,
    pub seat_below: usize,
}

/// What [`BlockTable::spill`] answers with: the row to send and every block it moved.
pub type Spilled = (MappedRow, Vec<SpilledBlock>);

/// **One block a sink or a rise moves between the store's two depths**: its index in the region's
/// row, the slot it leaves and the slot the row names once the move is committed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShiftedBlock {
    pub block: usize,
    pub from: u32,
    pub to: u32,
}

/// What [`BlockTable::commit_shift`] answers with: the row to send and every block it moved.
pub type Shifted = (MappedRow, Vec<ShiftedBlock>);

/// **A sink or a rise planned and not yet ended** ([`BlockTable::plan_sink`],
/// [`BlockTable::plan_rise`]): each move names a store slot a region's row maps and a free slot of
/// the other depth taken for it (off its free list, so nothing else is handed it). The row is
/// unchanged, so every pass keeps reading the slot it names. The caller copies each move's `from`
/// into its `to`, then hands the plan to [`BlockTable::commit_shift`] (the row renamed, `from`
/// given back) or [`BlockTable::cancel_shift`] (`to` free again). Neither `Clone` nor `Copy`: a
/// plan ends once.
#[derive(Debug, PartialEq, Eq)]
#[must_use = "a planned shift holds its destination slots until it is committed or cancelled"]
pub struct PlannedShift {
    id: u64,
    region: usize,
    moves: Vec<ShiftedBlock>,
}

impl PlannedShift {
    /// The region whose store slots it moves.
    #[must_use]
    pub const fn region(&self) -> usize {
        self.region
    }

    /// Its moves in block order: the caller copies each `from` into its `to`.
    #[must_use]
    pub fn moves(&self) -> &[ShiftedBlock] {
        &self.moves
    }

    /// Whether it moves nothing (a commit or cancel of it changes nothing).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.moves.is_empty()
    }
}

/// **A table's deep slots and its planned sinks and rises**: the deep slots holding nothing; each
/// plan's id and moves (a move voided once its row stops mapping the slot it leaves), the plan
/// holding each such slot, and the last id.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ShiftPlans {
    /// **The deep slots holding nothing**, handed out lowest first as the store's are. A spill
    /// never takes one: a deep slot is reached by a sink ([`BlockTable::plan_sink`]) alone.
    free: Vec<u32>,
    /// Whether [`Self::free`] gained slots since it was last ordered highest first.
    unordered: bool,
    plans: Vec<(u64, Vec<(ShiftedBlock, bool)>)>,
    planned: std::collections::BTreeMap<u32, u64>,
    last: u64,
}

/// **What [`BlockTable::renumber_below`] answers with**: the moves `(from, to)`, lowest first, and the regions whose rows
/// changed.
pub type Renumbered = (Vec<(u32, u32)>, Vec<usize>);

impl MappedRow {
    /// **A row a table of this crate answers**: where it is, the bytes to send when it moved, and
    /// the region it was mapped for — the [`crate::SlicedTable`]'s append row, which no
    /// [`BlockTable`] holds.
    pub(crate) const fn sent(at: usize, row: Option<Vec<u8>>, region: usize) -> Self {
        Self { at, row, region }
    }

    /// Where this region's row starts, in bytes from the beginning of the table.
    #[must_use]
    pub const fn at(&self) -> usize {
        self.at
    }

    /// The bytes to send, when the row changed; `None` when it did not, which is the common case —
    /// one more position in a block the region already holds changes nothing.
    #[must_use]
    pub fn to_send(&self) -> Option<&[u8]> {
        self.row.as_deref()
    }

    /// **Which region this mapping was made for.**
    ///
    /// It used to be taken by `map_and_row` and thrown away, and that omission was the whole of a
    /// guarantee two commits claimed to have: a backend newtype required a `MappedRow` to build a
    /// row address, on the reasoning that the address "cannot exist without a mapping". True, and
    /// worth nothing — the proof carried no identity, so *any* mapping authorised *any* row for
    /// *any* dispatch, and mapping region zero while dispatching another seat passed every test.
    /// A caller that knows which seat it is dispatching can now check.
    #[must_use]
    pub const fn region(&self) -> usize {
        self.region
    }
}

impl BlockTable {
    /// **One entry of slack a row**, because the flash attention computes the next tile's block at
    /// the bottom of its loop and only then tests whether there is a next tile. The last turn
    /// therefore reads one entry past the region it walked. That entry is never used for data and
    /// repeats the region's last block rather than naming one that does not exist — a table that
    /// named a block outside the region would make the read that is never used into a read of
    /// somebody else's memory.
    ///
    /// **It is the bound every backend's attention is held to** (`T`): each backend states, as a
    /// constant beside its kernels, how many entries past a row's last mapped block its attention
    /// reads, and a host test of that backend holds it at or below this. The index a kernel
    /// computes is `needed`, so a region holding three of two hundred and fifty-six blocks has
    /// that read land at index three: the slack entry is the one at the held count, and this
    /// constant is also what makes the row one entry longer than a full region needs, so a
    /// **full** region has somewhere for the same read to land.
    ///
    /// **Past the slack every entry is [`UNMAPPED`]** (since 2026-12-05; the tail had repeated the
    /// last block to the window's end, which every row change filled and sent whole, 8,192 entries
    /// at a 131,072-position window, and a ring sent it for each of its lanes). **`UNMAPPED` is no
    /// guard**: AMD's kernels build a 32-bit offset from an entry and add it to the arena's base with
    /// no buffer bound, so `u32::MAX` wraps to an address about 4 GiB past the arena, a silent read
    /// of other memory, and on the Apple GPU a read out of a buffer is undefined, not a fault. What
    /// holds every read inside a row is each backend's `TABLE_ENTRIES_READ_PAST`, asserted at compile
    /// time to be at most this constant: no kernel reads an entry past the slack.
    pub const SLACK_ENTRIES: usize = 1;

    /// **How many physical blocks the kernels can address**: `2^32 / 32768`.
    ///
    /// An entry of this table is a physical block index, and the programs that read through it
    /// compute the byte offset of that block in one 32-bit scalar — `entry * 32768` for a plane of
    /// half keys, which is the widest per-block stride any of them uses (sixteen positions of a
    /// two-kibibyte row). At `2^17` blocks that multiply wraps to zero.
    ///
    /// It is a ceiling on the whole table, not on one region: the identity permutation's highest
    /// entry is `regions * blocks - 1`, so sixteen regions of ten thousand blocks reach it while no
    /// single region comes close. A cache this large is far past anything this tree has run — a
    /// pool of `2^17` blocks is two million positions — which is exactly why the refusal is worth
    /// having in words rather than as a wrap nobody would trace back here.
    ///
    /// **A wider block wraps sooner** (2026-12-06): `32768` is not the widest stride. A row of
    /// 2,048 halves is a 64 KiB block, which a 32-bit offset wraps at 65,536 blocks, inside this
    /// ceiling (Gemma 4's 12B read another seat's keys there). A backend whose programs read such
    /// rows cuts its pool to their own reach (AMD's `BlockOffset`); this ceiling is the most any of
    /// them may take.
    pub const MOST_ADDRESSABLE_BLOCKS: usize = 1 << 17;

    /// The identity permutation: region `r`'s block `b` is physical block `r * blocks + b`.
    ///
    /// This is what both engines wrote, and it is what stage one shipped: the address goes through
    /// a table, and the table changes nothing. A caller that wants the layout unchanged asks for
    /// this and gets exactly the bytes it used to build itself.
    pub fn identity(geometry: CacheGeometry) -> CapacityResult<Self> {
        let (blocks, row_entries, total) = Self::shape(geometry)?;
        // **An entry a kernel cannot multiply is refused here, where the entries are made.**
        // The attention and append programs turn an entry into a byte offset in one 32-bit scalar
        // (`s_lshl_b32 entry, 15` for a plane of half keys, the widest stride any of them uses),
        // so an entry at or past [`Self::MOST_ADDRESSABLE_BLOCKS`] wraps and the read lands inside
        // another region — silently, and only on a machine large enough to reach it. The table is
        // the last place that can still say no in words.
        let highest = geometry
            .regions()
            .checked_mul(blocks)
            .ok_or(CapacityRefusal::OffsetOverflow { at: blocks })?;
        if highest > Self::MOST_ADDRESSABLE_BLOCKS {
            return Err(CapacityRefusal::OffsetOverflow { at: highest });
        }
        let mut entries = Vec::with_capacity(total);
        for region in 0..geometry.regions() {
            let base = region
                .checked_mul(blocks)
                .ok_or(CapacityRefusal::OffsetOverflow { at: region })?;
            for block in 0..row_entries {
                // The slack entry repeats the last block of the region.
                let physical = base + block.min(blocks.saturating_sub(1));
                entries.push(
                    u32::try_from(physical)
                        .map_err(|_| CapacityRefusal::OffsetOverflow { at: physical })?,
                );
            }
        }
        let blocks_per_region = row_entries - Self::SLACK_ENTRIES;
        Ok(Self {
            geometry,
            entries,
            row_entries,
            free: Vec::new(),
            free_unordered: false,
            run_grain: 0,
            filled: vec![blocks_per_region; geometry.regions()],
            row_ends: vec![row_entries; geometry.regions()],
            reserved: vec![0; geometry.regions()],
            refs: Vec::new(),
            frozen: vec![0; geometry.regions()],
            high_water: geometry.regions().saturating_mul(blocks_per_region),
            limit: geometry.regions().saturating_mul(blocks_per_region),
            store_free: Vec::new(),
            store_refs: Vec::new(),
            spill_frozen: false,
            spill_floor: 0,
            spills: None,
            fills: None,
            mirrors: None,
            renamed: Vec::new(),
            store_unordered: false,
            store_base: 0,
            store_slots: 0,
            deep_slots: 0,
            deep: None,
            stage_window: 0,
            staged: Vec::new(),
            store_is_the_tier: false,
            card_only: false,
            past_card: Vec::new(),
            cache_refused: None,
            tier_card_blocks: 0,
            tier_floor_blocks: 0,
            tiered: None,
            tiered_writes: usize::MAX,
            rings: Vec::new(),
            ring_advance: Vec::new(),
        })
    }

    /// The geometry this table was cut for.
    #[must_use]
    pub const fn geometry(&self) -> CacheGeometry {
        self.geometry
    }

    /// How many blocks one region holds, without the slack entry.
    #[must_use]
    pub const fn blocks_per_region(&self) -> usize {
        self.geometry.blocks()
    }

    /// How many entries one row holds, slack included. What a kernel's row stride is measured in.
    #[must_use]
    pub const fn row_entries(&self) -> usize {
        self.row_entries
    }

    /// The bytes a caller uploads: every entry little-endian, rows in region order.
    #[must_use]
    pub fn to_le_bytes(&self) -> Vec<u8> {
        let mut raw = Vec::with_capacity(self.entries.len() * 4);
        for entry in &self.entries {
            raw.extend_from_slice(&entry.to_le_bytes());
        }
        raw
    }

    /// **The physical block a region's Nth block is mapped to, or `None` for one not yet given.**
    ///
    /// The identity table maps every block of every region up front, which is why the memory behind
    /// it is a product of four numbers a caller chose. A pooled table maps nothing until a request
    /// reaches that far, which is what `TF-P02-054` stage two is for.
    pub fn mapped(&self, region: usize, block: usize) -> CapacityResult<Option<u32>> {
        let entry = self.entry_index(region, block)?;
        // **Held, not merely written.** Entries past the region's prefix repeat its highest mapped
        // block so a kernel reading one past the end lands inside this region, and answering
        // `Some` for those would report a block this region does not own — and would let `release`
        // hand the same physical block back to the pool more than once.
        let held = self
            .filled
            .get(self.geometry.region(region)?.index())
            .copied();
        if held.is_some_and(|held| block >= held) {
            return Ok(None);
        }
        match self.entries.get(entry) {
            Some(&UNMAPPED) | None => Ok(None),
            Some(&physical) => Ok(Some(physical)),
        }
    }

    /// **A range of a region's blocks as runs of consecutive physical blocks.**
    ///
    /// The answer to "where does this region's prefix physically live", for every caller that has
    /// to touch a **range** of a region rather than dispatch a kernel at it: the prefix store's
    /// copies, a graft, a host-side read of a row. Those are the second roads that kept the pooled
    /// table out of both engines — each of them turned a region into `region_base * stride` and got
    /// away with it only because the map was the identity.
    ///
    /// Runs rather than blocks, because one copy of a hundred and twenty-eight blocks and a hundred
    /// and twenty-eight copies of one block are the same bytes and not the same cost: a packet
    /// costs the command processor four to six microseconds whatever is behind it, and a prefix is
    /// forty layers times two streams. **Under the identity table this returns exactly one run**,
    /// so the caller emits exactly the copy it emits today, byte for byte — which is the property
    /// that lets this be wired without changing what the identity path does.
    ///
    /// **A range rather than a count**, because the two callers ask different questions of the same
    /// rule: the prefix copy wants a region's first `n` blocks, and a graft wants the blocks a span
    /// lands on, which start wherever the span is grafted. Writing that as two functions would be
    /// two places for the coalescing to drift.
    ///
    /// Refuses rather than truncates: a region outside the geometry, an inverted range, and a range
    /// reaching past what the region holds. A caller asking for blocks a region has not been given
    /// is a caller about to read another region's memory, which is the whole failure this type
    /// exists against.
    ///
    /// **An empty range is an empty answer, and that invariant belongs to the caller.** `runs(r,
    /// 0..0)` is `Ok(vec![])` for any region, released or never mapped — which is what an empty
    /// range means, but it is also the shape of a copy that copies nothing and reports success. It
    /// is not reachable from either caller today (`move_prefix` refuses `positions == 0` before it
    /// divides, and a graft's span is a whole number of blocks and at least one), and both of them
    /// refuse an empty dispatch list afterwards anyway. Said here because the check is theirs and
    /// not this function's, so a third caller has to make it too.
    ///
    /// **Crate-private, and that is the point.** It was `pub`, and [`Self::claim_runs`] was written
    /// so that a claim and the copy it pays for could not be given two different ranges — which a
    /// critic answered by calling this one directly, beside `claim_runs`, from the engine:
    ///
    /// ```text
    /// let _paired = self.claim_runs(now_at, positions, PrefixDirection::In)?;
    /// let seat = self.active_sequence;
    /// let runs = self.block_map.runs(seat, 0..positions / block_positions)?;
    /// ```
    ///
    /// The engine's sweep looked for `.runs(self.active_sequence`, and `seat` is a different
    /// string. Every one of its one hundred and ninety tests passed with every graft landing at
    /// its region's beginning. **A `let` is a place to write a second expression too**, so the
    /// answer is not a better needle: there is no second road out of this crate any more, because
    /// this function does not leave it.
    pub(crate) fn runs(
        &self,
        region: usize,
        blocks: Range<usize>,
    ) -> CapacityResult<Vec<(u32, usize)>> {
        let index = self.geometry.region(region)?.index();
        let held = self.filled.get(index).copied().unwrap_or(0);
        if blocks.end > held || blocks.start > blocks.end {
            return Err(CapacityRefusal::PositionOutsideCache {
                position: blocks.end,
                positions: held,
            });
        }
        let mut runs: Vec<(u32, usize)> = Vec::new();
        for block in blocks {
            let physical = self
                .entries
                .get(self.entry_index(region, block)?)
                .copied()
                .ok_or(CapacityRefusal::OffsetOverflow { at: block })?;
            if physical == UNMAPPED {
                return Err(CapacityRefusal::PositionOutsideCache {
                    position: block,
                    positions: held,
                });
            }
            if self.is_store(physical) {
                return Err(CapacityRefusal::StreamedBlock { region, block });
            }
            match runs.last_mut() {
                Some((first, count))
                    if u64::from(*first) + *count as u64 == u64::from(physical) =>
                {
                    *count += 1;
                }
                _ => runs.push((physical, 1)),
            }
        }
        Ok(runs)
    }

    /// **Where one position of a region physically starts, in elements of its layer's cache.**
    ///
    /// The third question the second roads were asking. `CacheGeometry::offset(region, position)`
    /// answers it as `region_base + position * row_elements` — the region's linear base again — and
    /// the host-side readers of the cache still take that road: `scan_cache`, and `cache_row_base`
    /// through which `read_cache_row` and `write_cache_row` both go.
    ///
    /// This is the same offset resolved through the map: the position's block is looked up, and the
    /// position's place inside that block is added. Under the identity table the two are equal —
    /// `a_positions_elements_are_the_geometrys_offset_under_the_identity` is that equality for four
    /// geometries, every region and every block boundary — because `identity` maps region `r`'s
    /// block `b` to `r * blocks_per_region + b`, which is exactly what the linear arithmetic
    /// assumes.
    ///
    /// A position in a block the region does not hold is a **refusal**. That is the whole
    /// difference: the linear road answers with an offset into whatever is there.
    pub fn position_elements(&self, region: usize, position: usize) -> CapacityResult<usize> {
        let block_positions = self.geometry.block_positions();
        if block_positions == 0 {
            return Err(CapacityRefusal::EmptyGeometry {
                field: GeometryField::BlockPositions,
            });
        }
        let position = self.geometry.position(position)?;
        let block = position.index() / block_positions;
        let within = position.index() % block_positions;
        let physical =
            self.mapped(region, block)?
                .ok_or(CapacityRefusal::PositionOutsideCache {
                    position: position.index(),
                    positions: self
                        .filled
                        .get(self.geometry.region(region)?.index())
                        .copied()
                        .unwrap_or(0)
                        .saturating_mul(block_positions),
                })?;
        let row = self.geometry.row_elements();
        (physical as usize)
            .checked_mul(block_positions)
            .and_then(|blocks| blocks.checked_add(within))
            .and_then(|positions| positions.checked_mul(row))
            .ok_or(CapacityRefusal::OffsetOverflow {
                at: position.index(),
            })
    }

    /// **The entry a kernel loads at this index**, repeats included.
    ///
    /// [`Self::mapped`] answers what the region *holds*; this answers what the card *reads*, and
    /// past the region's prefix the two differ on purpose: those entries repeat the highest mapped
    /// block so that the flash attention's read one tile past the end lands inside this region.
    ///
    /// The distinction is not academic. Reporting the repeats as holdings would let [`Self::
    /// release`] return one physical block to the pool once per entry of the tail; reporting them
    /// as nothing would hide the value the kernel actually loads, which is the value that was
    /// `UNMAPPED` on hardware until 2026-09-08.
    pub fn card_entry(&self, region: usize, block: usize) -> CapacityResult<u32> {
        let entry = self.entry_index(region, block)?;
        self.entries
            .get(entry)
            .copied()
            .ok_or(CapacityRefusal::OffsetOverflow { at: entry })
    }

    /// **The lowest free physical block, taken off the free list**: every block a request is
    /// handed is the lowest one free, so a pool whose low blocks are on the card hands out card
    /// blocks while any is free. The list is ordered highest first again only after blocks came back.
    fn lowest_free(&mut self) -> Option<u32> {
        self.order_free();
        self.free.pop()
    }

    /// **Orders the free list highest first again where blocks came back**. The list is still the
    /// ordered run it was with the given-back blocks appended, so a stable sort, which finds that run
    /// and merges the few appended into it, takes linear time, where an unstable one sorts the whole
    /// pool again (131,072 blocks: 2.4 ms against 60 µs), which a ring's drop at every pass asked.
    fn order_free(&mut self) {
        if self.free_unordered {
            self.free.sort_by(|a, b| b.cmp(a));
            self.free_unordered = false;
        }
    }

    /// **A row's growth keeps its blocks in runs of `blocks`** (a device whose kernels read a row
    /// as stretches of consecutive blocks and pay for every stretch: the CPU, where eight rows
    /// growing in turn off the lowest free block interleave one-block stretches). A placement
    /// rule and nothing else: no block is held before it is written, and every count of this
    /// table ([`Self::free_blocks`], the promises, the limit, a spill's order) is what it is
    /// without a grain. [`Self::map_through`] then takes, in this order: the block right after the
    /// row's last one where that is free, below the limit and inside the same grain (ids
    /// `k * blocks..(k + 1) * blocks`); else the first block of the lowest grain wholly free below
    /// the limit; else the lowest free block, as a table without a grain. A fill from the store
    /// and a relocation place as before. The device keeps a grain inside one extent (`blocks`
    /// divides its extent's blocks). Zero or one is no grain.
    #[must_use]
    pub fn with_run_grain(mut self, blocks: usize) -> Self {
        self.run_grain = if blocks < 2 { 0 } else { blocks };
        self
    }

    /// **The free block a row whose last block is `last` grows into** ([`Self::with_run_grain`]),
    /// taken off the free list; [`Self::lowest_free`] for a table without a grain.
    fn free_for_run(&mut self, last: Option<u32>) -> Option<u32> {
        let grain = self.run_grain;
        if grain < 2 {
            return self.lowest_free();
        }
        self.order_free();
        // the block that lengthens the row's last run, inside its grain
        if let Some(next) = last.and_then(|last| last.checked_add(1))
            && !(next as usize).is_multiple_of(grain)
            && (next as usize) < self.limit
            && let Ok(at) = self.free.binary_search_by(|free| next.cmp(free))
        {
            self.free.remove(at);
            return Some(next);
        }
        // the lowest grain wholly free below the limit: the list is ordered highest first with no
        // block twice, so `grain` entries whose ends differ by `grain - 1` are one grain's blocks
        let mut end = self.free.len();
        while end >= grain {
            let start = self.free.get(end - 1).copied()? as usize;
            if start + grain > self.limit {
                break;
            }
            if start.is_multiple_of(grain)
                && self.free.get(end - grain).copied() == u32::try_from(start + grain - 1).ok()
            {
                return Some(self.free.remove(end - 1));
            }
            end -= 1;
        }
        self.lowest_free()
    }

    /// **A table over a pool, mapping nothing until it is asked.**
    ///
    /// The same shape as [`Self::identity`] — same rows, same slack — but every entry starts
    /// unmapped and every physical block starts on the free list. What a caller gets by asking for
    /// this instead of the identity is that the blocks a region never reaches are never spent.
    ///
    /// `blocks` is the pool: how many physical blocks exist behind this table. `identity` implies
    /// `regions * blocks_per_region`; a pool smaller than that is the point of the exercise and a
    /// pool larger than that is refused, because a block nothing can address is a block nobody can
    /// account for.
    pub fn pooled(geometry: CacheGeometry, blocks: usize) -> CapacityResult<Self> {
        let (blocks_per_region, row_entries, total) = Self::shape(geometry)?;
        let ceiling = geometry
            .regions()
            .checked_mul(blocks_per_region)
            .ok_or(CapacityRefusal::OffsetOverflow { at: blocks })?;
        if blocks > ceiling {
            return Err(CapacityRefusal::OffsetOverflow { at: blocks });
        }
        // **The pool's own ceiling, and not the identity table's.**
        //
        // This used to open by building `Self::identity(geometry)` and overwriting it, which meant
        // a pool inherited the identity permutation's refusal: `regions * blocks_per_region >
        // MOST_ADDRESSABLE_BLOCKS`. That product is the highest entry *an identity table* writes,
        // and a pooled table never writes it — the highest physical index this one can hand out is
        // `blocks - 1`, because that is the whole free list. Charging the pool for entries it
        // cannot produce refused exactly the case the pool exists for: `qwen38-27b` at its declared
        // `262160` positions over eight seats is `131_080` identity entries against a ceiling of
        // `131_072`, so a card that could hold a 13_055-block pool a thousand times over was told
        // `OffsetOverflow { at: 131080 }` and did not start.
        // **`UNMAPPED` is not covered by this and never was.** The ceiling is about the highest
        // *physical* index the free list can hand out; `UNMAPPED` is `u32::MAX`, which the kernels'
        // `entry << 15` wraps hard, and it is what an unmapped entry and an empty region's tail
        // hold. What keeps it off the card is that no dispatch is built for a region before it is
        // mapped — a policy, not this arithmetic. Said here because the sentence above talks about
        // the free list as if it were the whole story.
        if blocks > Self::MOST_ADDRESSABLE_BLOCKS {
            return Err(CapacityRefusal::OffsetOverflow { at: blocks });
        }
        let free = (0..blocks)
            .map(|block| {
                u32::try_from(block).map_err(|_| CapacityRefusal::OffsetOverflow { at: block })
            })
            .rev()
            .collect::<CapacityResult<Vec<u32>>>()?;
        Ok(Self {
            geometry,
            entries: vec![UNMAPPED; total],
            row_entries,
            free,
            free_unordered: false,
            run_grain: 0,
            filled: vec![0; geometry.regions()],
            row_ends: vec![0; geometry.regions()],
            reserved: vec![0; geometry.regions()],
            refs: vec![0; blocks],
            frozen: vec![0; geometry.regions()],
            high_water: 0,
            limit: blocks,
            store_free: Vec::new(),
            store_refs: Vec::new(),
            spill_frozen: false,
            spill_floor: 0,
            spills: None,
            fills: None,
            mirrors: None,
            renamed: Vec::new(),
            store_unordered: false,
            store_base: 0,
            store_slots: 0,
            deep_slots: 0,
            deep: None,
            stage_window: 0,
            staged: Vec::new(),
            store_is_the_tier: false,
            card_only: false,
            past_card: Vec::new(),
            cache_refused: None,
            tier_card_blocks: 0,
            tier_floor_blocks: 0,
            tiered: None,
            tiered_writes: usize::MAX,
            rings: Vec::new(),
            ring_advance: Vec::new(),
        })
    }

    /// **The shape of a row, for either table**: how many blocks a region addresses, how many
    /// entries its row holds, and how many entries the whole table holds.
    ///
    /// Split out of [`Self::identity`] when [`Self::pooled`] stopped being "an identity table with
    /// the entries wiped": the two share every geometric refusal and differ only in what they may
    /// address, so the refusals are written once and the ceilings are written where they differ.
    fn shape(geometry: CacheGeometry) -> CapacityResult<(usize, usize, usize)> {
        // `CacheGeometry::blocks` rounds up, which is what the dense engine already did at its own
        // call site; the mixed engine floored, and reaches the same number because it rounds its
        // positions to a whole number of blocks before it builds the geometry. A geometry whose
        // positions are not a whole number of blocks would have differed between the two, so it is
        // refused here rather than resolved silently one way.
        if !geometry
            .positions()
            .is_multiple_of(geometry.block_positions())
        {
            return Err(CapacityRefusal::EmptyGeometry {
                field: GeometryField::BlockPositions,
            });
        }
        let blocks = geometry.blocks();
        let row_entries = blocks
            .checked_add(Self::SLACK_ENTRIES)
            .ok_or(CapacityRefusal::OffsetOverflow { at: blocks })?;
        let total = geometry
            .regions()
            .checked_mul(row_entries)
            .ok_or(CapacityRefusal::OffsetOverflow { at: row_entries })?;
        Ok((blocks, row_entries, total))
    }

    /// **One past the highest physical block this table has handed out**: the blocks of the pool
    /// a backing buffer has to cover so far. An identity table maps every block and answers the
    /// whole of it.
    #[must_use]
    pub fn high_water(&self) -> usize {
        self.high_water
    }

    /// **A copy of the table for a trial**, which maps no region past the positions of `reaches`: every count, holder,
    /// promise and plan, and the rows cut to the blocks they hold or are to hold. What a trial answers on it is what it
    /// answers on a whole copy, by the same code: an entry past a row's end names nothing (`row_ends`), and one past the
    /// cut is refused ([`Self::entry_index`]). Its rows are shorter than a device's, so none is ever sent. **Name in
    /// `reaches` every position the trial reads, not only those it maps**: past the cut a whole copy answers `UNMAPPED`
    /// and this one a refusal.
    ///
    /// A whole copy holds every region's window, 32 MB at 128 seats of 1,048,576 positions, and each decode round in which
    /// two seats grow made one: 3 ms, and 28 ms once the allocator had to take its pages from the system
    /// (`evidence/TF-P02-142/a-trial-copies-no-window-20261225.md`).
    #[must_use]
    pub fn trial_copy(&self, reaches: impl IntoIterator<Item = usize>) -> Self {
        let block = self.geometry.block_positions();
        let reach = reaches.into_iter().max().unwrap_or(0).div_ceil(block);
        let row_entries = self
            .row_ends
            .iter()
            .copied()
            .fold(reach.saturating_add(Self::SLACK_ENTRIES), usize::max)
            .min(self.row_entries);
        let mut entries = vec![UNMAPPED; self.row_ends.len() * row_entries];
        let rows = self.entries.chunks(self.row_entries).zip(&self.row_ends);
        for (cut, (row, &end)) in entries.chunks_mut(row_entries).zip(rows) {
            for (slot, entry) in cut.iter_mut().zip(row).take(end) {
                *slot = *entry;
            }
        }
        Self {
            geometry: self.geometry,
            entries,
            row_entries,
            free: self.free.clone(),
            free_unordered: self.free_unordered,
            run_grain: self.run_grain,
            filled: self.filled.clone(),
            row_ends: self.row_ends.clone(),
            reserved: self.reserved.clone(),
            refs: self.refs.clone(),
            frozen: self.frozen.clone(),
            high_water: self.high_water,
            limit: self.limit,
            store_free: self.store_free.clone(),
            store_refs: self.store_refs.clone(),
            spill_frozen: self.spill_frozen,
            spill_floor: self.spill_floor,
            renamed: self.renamed.clone(),
            store_unordered: self.store_unordered,
            store_base: self.store_base,
            store_slots: self.store_slots,
            deep_slots: self.deep_slots,
            deep: self.deep.clone(),
            stage_window: self.stage_window,
            staged: self.staged.clone(),
            store_is_the_tier: self.store_is_the_tier,
            card_only: self.card_only,
            past_card: self.past_card.clone(),
            cache_refused: self.cache_refused,
            tier_card_blocks: self.tier_card_blocks,
            tier_floor_blocks: self.tier_floor_blocks,
            tiered: self.tiered,
            tiered_writes: self.tiered_writes,
            spills: self.spills.clone(),
            fills: self.fills.clone(),
            mirrors: self.mirrors.clone(),
            rings: self.rings.clone(),
            ring_advance: self.ring_advance.clone(),
        }
    }

    /// How many physical blocks are still unspent, below [`Self::block_limit`].
    #[must_use]
    pub fn free_blocks(&self) -> usize {
        self.free.len().saturating_sub(self.withheld())
    }

    /// **The free blocks at and past the limit**: none of them is held (the limit is never put below
    /// a held block), so they are the pool's blocks past it.
    fn withheld(&self) -> usize {
        self.refs.len().saturating_sub(self.limit)
    }

    /// **Takes free blocks out of every row's reach, wherever they lie**, and answers whether it did: a backend that gives the
    /// memory of a piece of its pool back while blocks behind the piece are held ([`Self::limit_blocks`] reaches the end of the
    /// pool alone). Nothing changes where one of them is not free. No row is handed one before [`Self::hand_back`].
    pub fn keep_back(&mut self, blocks: std::ops::Range<usize>) -> bool {
        let own = |block: &u32| blocks.contains(&(*block as usize));
        if self.free.iter().filter(|block| own(block)).count() != blocks.len() {
            return false;
        }
        self.free.retain(|block| !own(block));
        true
    }

    /// **Has the rows reach blocks again that were kept back** ([`Self::keep_back`]), and answers whether it did: nothing changes
    /// where one of them is free or held.
    pub fn hand_back(&mut self, blocks: std::ops::Range<usize>) -> bool {
        let held = self.refs.get(blocks.clone());
        if held.is_none_or(|held| held.iter().any(|holders| *holders > 0)) || { self.free.iter() }
            .any(|block| blocks.contains(&(*block as usize)))
        {
            return false;
        }
        let own = blocks.filter_map(|block| u32::try_from(block).ok());
        self.free.extend(own);
        self.free_unordered = true;
        true
    }

    /// The first physical block no row may be handed ([`Self::limit_blocks`]).
    #[must_use]
    pub const fn block_limit(&self) -> usize {
        self.limit
    }

    /// **One past the highest physical block any row or prefix handle holds now**: the least limit
    /// [`Self::limit_blocks`] accepts. An identity table holds every block.
    #[must_use]
    pub fn held_extent(&self) -> usize {
        if self.refs.is_empty() {
            return self.high_water;
        }
        self.refs
            .iter()
            .rposition(|holders| *holders > 0)
            .map_or(0, |highest| highest + 1)
            .max(self.fill_reach())
    }

    /// **Keeps the blocks at and past `limit` out of every row's reach**, or refuses by name with
    /// nothing changed: a limit past the pool, or below a block something holds, is
    /// `OffsetOverflow`; one that leaves less than the regions' unmapped promises is
    /// `PoolExhausted`. Raising it gives those blocks back to the free count. What a backend does
    /// whose pool shares one byte budget with other holdings: the blocks those bytes would back are
    /// withheld while the other holdings exist. An identity table maps every block and refuses any
    /// limit below its whole.
    ///
    /// **A limit not below the one in force is never refused for the promises**: it withholds no
    /// block they could take, whatever they rest on now.
    ///
    /// **With deep slots a lower limit holds the promises to what they were granted from**
    /// ([`Self::room_for`]'s rule and the staged region's, over every region): the free blocks
    /// under the limit and in the store, plus what can go below the store (the blocks an
    /// unpromised region's row holds alone, and the staged region's own oldest,
    /// [`Self::stage_gain`]) as far as deep slots are free or will be freed by the promised
    /// regions' rises, against the unmapped promises and those rises (a store slot each). A limit
    /// that counted the free blocks alone refused a promise the table had just granted against
    /// blocks that can sink (the 3090's card script of 2026-11-24: 74 blocks promised, 31 free,
    /// the rest idle seats' blocks).
    pub fn limit_blocks(&mut self, limit: usize) -> CapacityResult<()> {
        let pool = if self.refs.is_empty() {
            self.high_water
        } else {
            self.refs.len()
        };
        if limit > pool || limit < self.held_extent() {
            return Err(CapacityRefusal::OffsetOverflow { at: limit });
        }
        let promised = self.promised_unmapped();
        let free = self.free.len().saturating_sub(pool - limit) + self.store_free();
        let (promised, free) = if self.deep_slots == 0 {
            (promised, free)
        } else {
            // (no region is the asker: every promised region's deep blocks rise but the staged
            // one's, whose own oldest blocks go below the store, as its promise counted them)
            let (_, rising, sinkable) = self.deep_reach(usize::MAX);
            let own = self.stage_gain(None);
            (
                promised + rising,
                free + (own + sinkable).min(self.deep_free() + rising),
            )
        };
        if limit < self.limit && promised > free {
            return Err(CapacityRefusal::PoolExhausted {
                wanted: promised,
                free,
            });
        }
        // **on a table that promises from the card, the card alone holds the promises within it** (the review of
        // 2026-12-08): the store's free slots are room for the regions promised past the card only
        // ([`Self::card_taken`]), so a limit that left a seat the card was promised whole short of its card blocks is
        // refused, as [`Self::promise_room`] would have refused that promise under it
        if self.card_only && limit < self.limit {
            let card = self.free.len().saturating_sub(pool - limit);
            let taken = self.card_taken(usize::MAX);
            if taken > card {
                return Err(CapacityRefusal::PoolExhausted {
                    wanted: taken,
                    free: card,
                });
            }
        }
        self.limit = limit;
        Ok(())
    }

    /// **How many elements a cache buffer this table addresses must hold**, plus `slack_rows` rows
    /// of headroom a kernel reads past the end.
    ///
    /// **Why this is a method on the table and not a call on the geometry.** The buffer must be cut
    /// for the blocks *this table can hand out*, and the table is the only thing that knows that
    /// number: the geometry describes `regions × positions`, which for a fitted pool is a different
    /// and much larger figure. An engine that cut its buffers from the geometry beside a table that
    /// hands out a fraction of it allocated `64.00 GiB` where `13.69 GiB` was wanted; an engine that
    /// cut them from a *smaller* figure would hand the card physical block indices past the end of
    /// its own buffers. Both are the same defect — two counts for one quantity — and the way to not
    /// have it is to have one count, held by the thing that hands the blocks out.
    ///
    /// [`Self::pool_blocks`] is itself counted rather than stored (`free + Σ filled`), so this
    /// cannot drift from the free list even after a region maps, releases and remaps.
    pub fn cache_elements_with_slack(&self, slack_rows: usize) -> CapacityResult<usize> {
        self.geometry
            .pool_elements_with_slack(self.pool_blocks(), slack_rows)
    }

    /// **What a region may still grow into**: the free blocks no other region has been promised and
    /// not yet mapped.
    ///
    /// **With deep slots behind the store, the blocks of the regions nobody promised count as
    /// room as far as they can sink** (ADR-0069 amendment of 2026-11-23, decisions 5 and 6): a
    /// pool's regions together reach the card, the store and the deep slots, and one region's own
    /// reach, and the promised regions' together, stay the card and the store, because a pass maps
    /// no row that names a deep slot. So the room is the card's and the store's free blocks, plus
    /// the blocks an unpromised region's row alone holds on the card or in the store (a spill and
    /// a sink move those; a block a handle or a second row holds stays) as far as deep slots are
    /// free or will be freed, less the deep blocks of the promised regions and of this one, which
    /// rise before their steps and take a store slot each, less every other region's unmapped
    /// promise as before. Every promised region can then be whole on the card and in the store
    /// at once. A table without deep slots answers what it always did.
    pub fn room_for(&self, region: usize) -> CapacityResult<usize> {
        let index = self.geometry.region(region)?.index();
        if self.staged.contains(&index) {
            let needed = self.reserved.get(index).copied().unwrap_or(0);
            return Ok(self.staged_room(index, needed));
        }
        let (room, own) = self.promise_room(index);
        // **a promised region maps beside what the staged promises take below the store** (the switch's card set of
        // 2026-12-05): its promise was granted beside them (a ring of the staged seat's own request), or before they
        // were and counted in their room ([`Self::staged_room`]), so of their unmapped promises only the rest is the
        // card's and the store's. Counted whole, a ring of a staged seat was refused its first block, and a seat
        // promised before the stage its own promise. A region with no promise is promised as before: beside a staged
        // request, requests that together pass the card and the store wait
        let unmapped = self
            .reserved
            .get(index)
            .copied()
            .unwrap_or(0)
            .saturating_sub(self.filled.get(index).copied().unwrap_or(0));
        let beside = if self.staged.is_empty() {
            0
        } else {
            self.staged_gain().min(unmapped)
        };
        Ok((room + beside).saturating_sub(own))
    }

    /// **Lets one region at a time be staged, holding up to `slots` deep slots while it steps**
    /// (ADR-0069 amendment of 2026-11-23, decision 8): what a device whose passes read a seat's
    /// deep blocks through a window states at its load, the window's slots. Set once, on a table
    /// with deep slots; refused without them, for none, for more than the deep slots, and for a
    /// second set.
    pub fn set_stage_window(&mut self, slots: usize) -> CapacityResult<()> {
        if self.deep_slots == 0 {
            return Err(CapacityRefusal::SharingUnsupported);
        }
        if slots == 0 || slots > self.deep_slots || self.stage_window != 0 {
            return Err(CapacityRefusal::OffsetOverflow { at: slots });
        }
        self.stage_window = slots;
        Ok(())
    }

    /// How many deep slots a staged region may hold ([`Self::set_stage_window`]); zero where no
    /// region is ever staged.
    #[must_use]
    pub const fn stage_window(&self) -> usize {
        self.stage_window
    }

    /// **The regions staged now**, ascending ([`Self::reserve`], [`Self::reserve_together`]):
    /// their rows keep deep slots while they step, they never rise, and their own store slots
    /// sink for their own room. One request's: a region, or a seat's lanes that are not rings.
    #[must_use]
    pub fn staged_regions(&self) -> &[usize] {
        &self.staged
    }

    /// **Whether `region` is staged now** ([`Self::staged_regions`]).
    #[must_use]
    pub fn is_staged(&self, region: usize) -> bool {
        self.staged.contains(&region)
    }

    /// **Says the store is the device's lowest tier, promised to one region at a time** (the
    /// owner's decision of 2026-11-23, decision 9 of ADR-0069's amendment of that day, for a
    /// one-memory device: the Apple GPU, the CPU, the GB10, whose store is the disk itself). Live
    /// requests that together pass the card wait in their queue; the tier serves the one request
    /// whose own need passes the card. From here [`Self::reserve`] promises
    /// - a region whose need the card holds (`card_blocks`) from the card alone, the blocks an
    ///   unpromised region's row alone holds there counted as far as the store has free slots
    ///   for them (an idle seat's blocks spill to make its room), its own store blocks and the
    ///   other promised regions' taking a card block each (they fill back);
    /// - one region whose need passes the card from the card and the store together, as every
    ///   region of a store was before: it steps streamed from the tier. One at a time, for the
    ///   life of its promise.
    ///
    /// **`card_blocks` is the most blocks the pool's budget can ever back on the card**, which
    /// the device says because the table cannot know it: a table may address far more blocks
    /// than its budget backs, and its limit is only what is backed now (the Mac's reading of
    /// 2026-11-24: the Apple GPU's table addresses 131,072 blocks where its budget backs 541, so
    /// a rule over the table's own range tiered nothing and the one request past the device
    /// waited for ever). A need within it that the limit keeps short waits for the room road's
    /// extents, as every shortfall does.
    ///
    /// **`floor_blocks` is the least card blocks the tiered region steps with** (the device's
    /// stream keeps that many of its newest blocks resident). **The tiered region gives way to
    /// the others**: its unmapped promise is the store's first and the card's only where the
    /// store cannot take it, and what it holds on the card above its floor can spill for a region
    /// promised from the card alone, as an idle row's blocks do ([`Self::tier_gives`]). So a
    /// request beside the tiered one, live or new, runs as on a card with no tier, and the tiered
    /// one is slower, never refused and never below its floor. (Counted whole against the card,
    /// the tiered region's promise left no other region a block: the Mac's served cell of
    /// 2026-11-24, a live request refused its next block the moment a request past the card was
    /// promised.)
    ///
    /// Set once, on a table with a store and no deep slots (a store with a tier below it has
    /// decision 8's staged region instead), with a card of at least one block and at most the
    /// table's range and a floor of at least one block and at most the card; refused otherwise,
    /// and nothing changes on a refusal.
    pub fn hold_the_store_for_one_region(
        &mut self,
        card_blocks: usize,
        floor_blocks: usize,
    ) -> CapacityResult<()> {
        if self.store_slots == 0 || self.deep_slots != 0 || self.store_is_the_tier {
            return Err(CapacityRefusal::SharingUnsupported);
        }
        if card_blocks == 0 || card_blocks > self.card_range() {
            return Err(CapacityRefusal::OffsetOverflow { at: card_blocks });
        }
        if floor_blocks == 0 || floor_blocks > card_blocks {
            return Err(CapacityRefusal::OffsetOverflow { at: floor_blocks });
        }
        self.store_is_the_tier = true;
        self.tier_card_blocks = card_blocks;
        self.tier_floor_blocks = floor_blocks;
        Ok(())
    }

    /// **Lowers the card of the tier's rule to `card_blocks`**: what the budget backs for one
    /// request shrank after the rule was set (a drafter attached after the pool was cut takes one
    /// seat's ring out of it). It only lowers, since a figure too large is the harmful side: a
    /// request between the real card and the said one is never promised the tier and never
    /// fits.
    ///
    /// Refused, and nothing changes: on a table whose store is not the tier or while a region
    /// holds a promise (it was read against the larger card); for no block, a figure above the
    /// one set, or one below the floor.
    pub fn narrow_tier_card(&mut self, card_blocks: usize) -> CapacityResult<()> {
        if !self.store_is_the_tier || self.promised_regions() != 0 {
            return Err(CapacityRefusal::SharingUnsupported);
        }
        if card_blocks == 0
            || card_blocks > self.tier_card_blocks
            || card_blocks < self.tier_floor_blocks
        {
            return Err(CapacityRefusal::OffsetOverflow { at: card_blocks });
        }
        self.tier_card_blocks = card_blocks;
        Ok(())
    }

    /// Whether the store is the device's lowest tier ([`Self::hold_the_store_for_one_region`]).
    #[must_use]
    pub const fn store_is_the_tier(&self) -> bool {
        self.store_is_the_tier
    }

    /// **The region promised the tier's slots now** ([`Self::hold_the_store_for_one_region`]): the
    /// one request whose own need passes the card.
    #[must_use]
    pub const fn tiered_region(&self) -> Option<usize> {
        self.tiered
    }

    /// **The card blocks the tiered region keeps** ([`Self::hold_the_store_for_one_region`]'s
    /// floor): its newest blocks, which no spill for another region's room takes. Zero on a table
    /// whose store is not the tier.
    #[must_use]
    pub const fn tier_floor_blocks(&self) -> usize {
        self.tier_floor_blocks
    }

    /// The card's whole range, whatever is free or backed now (never the limit, as
    /// [`Self::shallow_range`]).
    fn card_range(&self) -> usize {
        if self.refs.is_empty() {
            self.high_water
        } else {
            self.refs.len()
        }
    }

    /// **What the tier changes of the room region `index` is promised from, on a table whose
    /// store is the tier**, `(own, filling, spillable)`: the store blocks of `index`; those of
    /// the other promised regions but the tiered one (each of both takes a card block: it fills
    /// back, since only the tiered region is promised the tier); and the card blocks the row of
    /// an unpromised region other than `index` holds alone, which a spill can move to the tier.
    /// Counted from the rows, never stored.
    fn tier_reach(&self, index: usize) -> (usize, usize, usize) {
        let (mut own, mut filling, mut spillable) = (0_usize, 0_usize, 0_usize);
        for (region, held) in self.filled.iter().copied().enumerate() {
            let steps = self
                .reserved
                .get(region)
                .is_some_and(|promise| *promise > 0);
            let Some(row) = region
                .checked_mul(self.row_entries)
                .and_then(|base| self.entries.get(base..base + held))
            else {
                continue;
            };
            for &entry in row {
                if self.is_store(entry) {
                    if region == index {
                        own += 1;
                    } else {
                        filling += usize::from(steps && self.tiered != Some(region));
                    }
                } else if !steps && region != index {
                    spillable += usize::from(self.refs.get(entry as usize).copied() == Some(1));
                }
            }
        }
        (own, filling, spillable)
    }

    /// **What the tiered region takes of the card and gives of it, for a region promised from the
    /// card alone**, `(card, store, gives)`, all zero where no region is tiered:
    /// - `card`: the card blocks its promise still takes, which are those its floor lacks (it
    ///   writes its newest blocks on the card, and where it has none left to write its own store
    ///   blocks fill back) and what the store's free slots cannot take of the rest of its
    ///   unmapped promise;
    /// - `store`: the store slots the rest of its unmapped promise takes, no other region's to
    ///   spill into;
    /// - `gives`: the card blocks its row holds alone above its floor, which a spill can move to
    ///   the store for another region's room.
    ///
    /// Counted from its row and its promise, never stored. Public so a device's ledger holds what
    /// the table promises from these figures, never from arithmetic of its own.
    #[must_use]
    pub fn tier_gives(&self) -> (usize, usize, usize) {
        let Some(tiered) = self.tiered else {
            return (0, 0, 0);
        };
        let (promise, held) = (
            self.reserved.get(tiered).copied().unwrap_or(0),
            self.filled.get(tiered).copied().unwrap_or(0),
        );
        let row = tiered
            .checked_mul(self.row_entries)
            .and_then(|base| self.entries.get(base..base + held))
            .unwrap_or_default();
        let (mut on_card, mut alone) = (0_usize, 0_usize);
        for &entry in row {
            if !self.is_store(entry) {
                on_card += 1;
                alone += usize::from(self.refs.get(entry as usize).copied() == Some(1));
            }
        }
        let unmapped = promise.saturating_sub(held);
        let floor = self.tier_floor_blocks.min(promise);
        let lacks = floor.saturating_sub(on_card);
        let rest = unmapped - lacks.min(unmapped);
        let store = rest.min(self.store_free());
        let gives = alone.min(on_card.saturating_sub(floor));
        (lacks + (rest - store), store, gives)
    }

    /// **The card's account beside region `index`, on a table whose store is the tier**,
    /// `(room, taken, own)`: the card blocks there are for the regions promised from the card
    /// (the free ones and what a spill can free: the idle rows' and the tiered region's above its
    /// floor, as far as the store has slots its promise leaves), what the other such regions'
    /// promises and the tiered region's take of them, and the store blocks of `index` itself.
    /// An `index` past the table reads the whole account: every promise is met where
    /// `taken <= room`.
    fn card_account(&self, index: usize) -> (usize, usize, usize) {
        let (own, filling, spillable) = self.tier_reach(index);
        let (tier_card, tier_store, gives) = self.tier_gives();
        let slots = self.store_free() - tier_store;
        let room = self.free_blocks() + (spillable + gives).min(slots);
        let unmapped: usize = self
            .reserved
            .iter()
            .zip(&self.filled)
            .enumerate()
            .filter(|(other, _)| *other != index && Some(*other) != self.tiered)
            .map(|(_, (reserved, filled))| reserved.saturating_sub(*filled))
            .sum();
        (room, unmapped + filling + tier_card, own)
    }

    /// **What the tiered region's floor still lacks under a promise of `needed` blocks, and the
    /// card's room for it**, `(lacks, card)`: the floor's blocks come from the card as every
    /// other region's do (the card's free blocks and what an idle row's spill frees, less the
    /// other regions' unmapped promises and their blocks filling back), so a region is promised
    /// the tier only where `lacks <= card` ([`Self::reserve`]).
    fn tier_floor_room(&self, index: usize, needed: usize) -> (usize, usize) {
        let held = self.filled.get(index).copied().unwrap_or(0);
        let on_card = index
            .checked_mul(self.row_entries)
            .and_then(|base| self.entries.get(base..base + held))
            .unwrap_or_default()
            .iter()
            .filter(|entry| !self.is_store(**entry))
            .count();
        let lacks = self.tier_floor_blocks.min(needed).saturating_sub(on_card);
        let (_, filling, spillable) = self.tier_reach(index);
        let promised: usize = self
            .reserved
            .iter()
            .zip(&self.filled)
            .enumerate()
            .filter(|(other, _)| *other != index)
            .map(|(_, (reserved, filled))| reserved.saturating_sub(*filled))
            .sum();
        let card = (self.free_blocks() + spillable.min(self.store_free()))
            .saturating_sub(promised + filling);
        (lacks, card)
    }

    /// **How many blocks one region can hold at most**: the card's blocks and the store's slots
    /// ([`Self::shallow_range`]), and a stage window's deep slots where the table has one (one
    /// staged region reaches them), at most a region's own window.
    #[must_use]
    pub fn region_reach(&self) -> usize {
        (self.shallow_range() + self.stage_window).min(self.blocks_per_region())
    }

    /// **The card's whole range and the store's slots**: what the promised regions other than a
    /// staged one can hold together, whatever is free or backed now (decision 8: "the table's
    /// whole card and store range, not what is free now"). **Never the limit**: a pool backed on
    /// demand moves its limit with the extents backed so far ([`Self::limit_blocks`]), and a
    /// range read below it staged a request that fits (the 3090's card run of step 6d,
    /// 2026-11-24, before `6df3a1132`: a 23-block seat staged on 128 card blocks and 20 store
    /// slots, few extents backed). A
    /// request within this range that the limit keeps short is refused as every other
    /// shortfall, and the pool's room roads answer it.
    fn shallow_range(&self) -> usize {
        self.card_range() + self.store_slots
    }

    /// **How many blocks of region `index` its row holds beside another holder** (a second row
    /// or a prefix handle): blocks that neither spill nor sink.
    fn held_beside_another(&self, index: usize) -> usize {
        let held = self.filled.get(index).copied().unwrap_or(0);
        index
            .checked_mul(self.row_entries)
            .and_then(|base| self.entries.get(base..base + held))
            .map_or(0, |row| {
                row.iter()
                    .filter(|entry| self.holders(**entry) != 1)
                    .count()
            })
    }

    /// **How many blocks of region `index` are below the store or on their way there**: its
    /// deep blocks and its store slots a sink is planned for (a planned sink is committed by a
    /// later settle whatever the region was promised since). What a stage window holds.
    fn below_the_store(&self, index: usize) -> usize {
        let held = self.filled.get(index).copied().unwrap_or(0);
        index
            .checked_mul(self.row_entries)
            .and_then(|base| self.entries.get(base..base + held))
            .map_or(0, |row| {
                row.iter()
                    .filter(|entry| {
                        self.is_deep(**entry)
                            || (self.is_store(**entry) && self.is_shift_planned(**entry))
                    })
                    .count()
            })
    }

    /// **The deep slots the staged regions may still take together**, each promised what it is
    /// ([`Self::reserved`]) but `with`'s region, promised `with`'s blocks and counted among them: within the stage window
    /// less their blocks below the store (sinks planned among them, [`Self::below_the_store`]),
    /// and within the blocks their rows hold or will hold alone (a block a handle or another row
    /// holds beside it stays where it is). One staged region is the region's own figure.
    fn stage_gain(&self, with: Option<(usize, usize)>) -> usize {
        let (mut own, mut alone) = (0_usize, 0_usize);
        // (`with`'s region among them, whether or not it is staged yet: a promise that stages it asks this first)
        let joining = with
            .map(|(region, _)| region)
            .filter(|region| !self.staged.contains(region));
        for &index in self.staged.iter().chain(joining.iter()) {
            let needed = match with {
                Some((region, needed)) if region == index => needed,
                _ => self.reserved.get(index).copied().unwrap_or(0),
            };
            own += self.below_the_store(index);
            alone += needed.saturating_sub(self.held_beside_another(index));
        }
        self.stage_window
            .saturating_sub(own)
            .min(alone.saturating_sub(own))
    }

    /// **What the staged regions' unmapped promises take of the deep slots, not of the card and
    /// the store** ([`Self::stage_gain`], at most the free deep slots and the promises' unmapped
    /// blocks); zero with no region staged.
    fn staged_gain(&self) -> usize {
        if self.staged.is_empty() {
            return 0;
        }
        let unmapped: usize = self
            .staged
            .iter()
            .map(|&index| {
                self.reserved
                    .get(index)
                    .copied()
                    .unwrap_or(0)
                    .saturating_sub(self.filled.get(index).copied().unwrap_or(0))
            })
            .sum();
        self.stage_gain(None).min(self.deep_free()).min(unmapped)
    }

    /// **The room a staged region is promised from** (decision 8): the card's and the store's
    /// free blocks, plus what can go below the store, the staged regions' own oldest blocks
    /// ([`Self::stage_gain`], `index` promised `needed`) and the sole-held blocks of the regions
    /// nobody promised, as far as deep slots are free or will be freed by the other promised
    /// regions' rises, less those rises (a store slot each) and every other region's unmapped
    /// promise (the other staged regions' among them: one request's lanes share the stage window
    /// and the room). Its own deep blocks take nothing: they stay where they are.
    fn staged_room(&self, index: usize, needed: usize) -> usize {
        let promised: usize = self
            .reserved
            .iter()
            .zip(&self.filled)
            .enumerate()
            .filter(|(other, _)| *other != index)
            .map(|(_, (reserved, filled))| reserved.saturating_sub(*filled))
            .sum();
        let free = self.free_blocks() + self.store_free();
        let (_, rising, sinkable) = self.deep_reach(index);
        let sinks =
            (self.stage_gain(Some((index, needed))) + sinkable).min(self.deep_free() + rising);
        (free + sinks).saturating_sub(promised + rising)
    }

    /// **The room region `index` is promised from, and what its own deep blocks take of it**
    /// ([`Self::room_for`] is the first less the second; [`Self::reserve`] holds a promise's new
    /// blocks and the region's own deep blocks together within the first, so a region whose
    /// blocks lie in deep slots is promised only where they can rise).
    fn promise_room(&self, index: usize) -> (usize, usize) {
        // **a store that is the tier is promised to one region** (decision 9): the tiered region
        // from the card and the store together, every other from the card, an idle row's blocks
        // spilling for it and the promised rows' store blocks filling back. **The tiered region
        // gives way** ([`Self::tier_gives`]): of its unmapped promise only what its floor lacks
        // and what the store cannot take is the card's, and its card blocks above its floor spill
        // for this region as an idle row's do, into the store slots its own promise leaves
        if self.store_is_the_tier && self.tiered != Some(index) {
            let (room, taken, own) = self.card_account(index);
            return (room.saturating_sub(taken), own);
        }
        let promised: usize = self
            .reserved
            .iter()
            .zip(&self.filled)
            .enumerate()
            .filter(|(other, _)| *other != index)
            .map(|(_, (reserved, filled))| reserved.saturating_sub(*filled))
            .sum();
        if self.card_only && self.past_card.binary_search(&index).is_err() {
            return (self.free_blocks().saturating_sub(self.card_taken(index)), 0);
        }
        let free = self.free_blocks() + self.store_free();
        if self.deep_slots == 0 {
            return (free.saturating_sub(promised), 0);
        }
        let (own, rising, sinkable) = self.deep_reach(index);
        // (the deep slots a staged region's promise still takes are not another region's to count)
        let deep_free = self.deep_free().saturating_sub(self.staged_gain());
        let sinks = sinkable.min(deep_free + own + rising);
        ((free + sinks).saturating_sub(promised + rising), own)
    }

    /// **Whether a ring's promise of `needed` blocks passes the card** (ADR-0069 amendment of 2026-12-05, decision 3: a
    /// live request's sliding lanes never leave the card), `Some((wanted, room))` where it does. [`Self::promise_room`]
    /// counts the store's free slots as room, which every other region may spill into, so rings were promised past the
    /// card: Gemma 4 31B's 32 clients on one R9700 (2026-12-07) seated thirteen seats of about 810 ring blocks each on
    /// 8,789 card blocks beside a 16,415-slot host store, and the seats' steps then waited on each other's rings until
    /// the patience refused them (`429`) or capped them. Only a promise that grows is asked (a ring at its bound keeps
    /// its promise whatever the others hold), and only off a table whose store is the tier ([`Self::card_account`]
    /// counts that card alone already).
    ///
    /// The card's room for the rings ([`Self::ring_card_room`]) is its free blocks and what a spill can move to the
    /// store's free slots: the card blocks rows other than the live rings hold alone. The other live rings take of it
    /// their unmapped promise and every card block they hold beside a prefix handle: a drop of their head does not free
    /// it, so their ring grows into a new block instead (a prompt published at its end holds its rings' blocks). Cached
    /// blocks no row maps are no room: the host gives them back ([`CapacityRefusal::PoolExhausted`] is what makes it).
    fn ring_card_short(&self, index: usize, needed: usize) -> Option<(usize, usize)> {
        if self.store_is_the_tier
            || needed == 0
            || !self.rings.get(index).copied().unwrap_or(false)
            || needed <= self.reserved.get(index).copied().unwrap_or(0)
        {
            return None;
        }
        let held = self.filled.get(index).copied().unwrap_or(0);
        let mine = needed.saturating_sub(held);
        let (others, room) = self.ring_card_room(index);
        // (where the others already pass the card, the shortfall is theirs too: the backing asked covers both)
        (others + mine > room).then_some((
            mine + others.saturating_sub(room),
            room.saturating_sub(others),
        ))
    }

    /// **The card's room for the live rings, beside region `index`**, `(taken, room)` ([`Self::ring_card_short`]):
    /// `room` the free blocks and the card blocks a spill can move to the store's free slots (those rows other than the
    /// live rings and `index` hold alone, or map alone beside prefix handles where frozen blocks spill,
    /// [`Self::spill_frozen_blocks`]: a second turn's seat that attached its first turn's prefix past the card spills
    /// that prefix's full lanes for its rings), `taken` what the other live rings take of it (their unmapped promise and
    /// the card blocks they hold beside another holder). Counted from the rows, never stored.
    fn ring_card_room(&self, index: usize) -> (usize, usize) {
        let (mut taken, mut spillable) = (0_usize, 0_usize);
        let rows = self.spill_frozen.then(|| self.row_holders());
        for (region, held) in self.filled.iter().copied().enumerate() {
            if region == index {
                continue;
            }
            let Some(row) = region
                .checked_mul(self.row_entries)
                .and_then(|base| self.entries.get(base..base + held))
            else {
                continue;
            };
            let holders = |entry: u32| self.refs.get(entry as usize).copied().unwrap_or(1);
            if self.live_ring(region) {
                let promised = self.reserved.get(region).copied().unwrap_or(0);
                taken += promised.saturating_sub(held);
                // (a block held beside another holder costs a block only where the ring drops it: no more than it still
                // drops, [`Self::note_ring_advance`])
                let shared = row
                    .iter()
                    .filter(|&&entry| !self.is_store(entry) && holders(entry) > 1)
                    .count();
                taken += shared.min(self.ring_advance.get(region).copied().unwrap_or(usize::MAX));
            } else if !self.card_only || self.past_card.binary_search(&region).is_ok() {
                // (a table that promises from the card spills for a ring only the blocks of the regions promised past
                // it: a seat past the card makes its own rings' room so)
                let row_alone = |entry: u32| {
                    rows.as_ref()
                        .is_some_and(|rows| rows.get(entry as usize).copied() == Some(1))
                };
                spillable += row
                    .iter()
                    .filter(|&&entry| {
                        !self.is_store(entry) && (holders(entry) == 1 || row_alone(entry))
                    })
                    .count();
            }
        }
        (taken, self.free_blocks() + spillable.min(self.store_free()))
    }

    /// **The store slots a sink can free for a spill**: the slots the row of an unpromised region
    /// other than `region` holds alone, and, where `region` is the staged one, its own as far as
    /// its stage window still reaches (decision 8: the one region whose slots sink for itself),
    /// at most the free deep slots; none on a table without deep slots. What a promise's keep
    /// tails count beside the store's free slots: a card block spills into a slot a sink frees.
    #[must_use]
    pub fn sinkable_store_slots(&self, region: Option<usize>) -> usize {
        if self.deep_slots == 0 {
            return 0;
        }
        let index = region.and_then(|region| self.geometry.region(region).ok().map(|r| r.index()));
        let mut slots = 0;
        for (other, held) in self.filled.iter().copied().enumerate() {
            if Some(other) == index || self.reserved.get(other).is_some_and(|promise| *promise > 0)
            {
                continue;
            }
            let Some(row) = other
                .checked_mul(self.row_entries)
                .and_then(|base| self.entries.get(base..base + held))
            else {
                continue;
            };
            slots += row
                .iter()
                .filter(|entry| {
                    self.is_store(**entry)
                        && !self.is_deep(**entry)
                        && self
                            .store_refs
                            .get((**entry - self.store_base) as usize)
                            .copied()
                            == Some(1)
                })
                .count();
        }
        // (the staged request's own: every staged region's, within the window they share)
        if index.is_some_and(|index| self.staged.contains(&index)) {
            let (mut deep, mut own) = (0, 0);
            for &staged in &self.staged {
                let held = self.filled.get(staged).copied().unwrap_or(0);
                let row = staged
                    .checked_mul(self.row_entries)
                    .and_then(|base| self.entries.get(base..base + held))
                    .unwrap_or(&[]);
                deep += row.iter().filter(|entry| self.is_deep(**entry)).count();
                own += row
                    .iter()
                    .filter(|entry| {
                        self.is_store(**entry)
                            && !self.is_deep(**entry)
                            && self.holders(**entry) == 1
                    })
                    .count();
            }
            slots += own.min(self.stage_window.saturating_sub(deep));
        }
        slots.min(self.deep_free())
    }

    /// **What the deep slots change of the room region `index` is promised from**
    /// ([`Self::promise_room`]), `(own, rising, sinkable)`: the deep blocks of `index`; those of
    /// the other promised regions (each of both takes a store slot before its region steps); and
    /// the blocks on the card or in the store that the row of an unpromised region other than
    /// `index` holds alone, which a spill and a sink can move below the store. Counted from the
    /// rows, never stored.
    fn deep_reach(&self, index: usize) -> (usize, usize, usize) {
        let (mut own, mut rising, mut sinkable) = (0_usize, 0_usize, 0_usize);
        for (region, held) in self.filled.iter().copied().enumerate() {
            let steps = self
                .reserved
                .get(region)
                .is_some_and(|promise| *promise > 0);
            // (a staged region's deep blocks stay deep while it steps: they take no store slot)
            let rises = steps && !self.staged.contains(&region);
            let Some(row) = region
                .checked_mul(self.row_entries)
                .and_then(|base| self.entries.get(base..base + held))
            else {
                continue;
            };
            for &entry in row {
                if self.is_deep(entry) {
                    if region == index {
                        own += 1;
                    } else {
                        rising += usize::from(rises);
                    }
                } else if !steps && region != index {
                    let holders = if self.is_store(entry) {
                        self.store_refs
                            .get((entry - self.store_base) as usize)
                            .copied()
                    } else {
                        self.refs.get(entry as usize).copied()
                    };
                    sinkable += usize::from(holders == Some(1));
                }
            }
        }
        (own, rising, sinkable)
    }

    /// **How many blocks a region is promised** ([`Self::reserve`]): what a caller that promises several regions as
    /// one (a seat's lanes) puts back when a later region's promise is refused.
    pub fn promised(&self, region: usize) -> CapacityResult<usize> {
        let index = self.geometry.region(region)?.index();
        Ok(self.reserved.get(index).copied().unwrap_or(0))
    }

    /// How many blocks a region holds now: its mapped prefix.
    pub fn held(&self, region: usize) -> CapacityResult<usize> {
        let index = self.geometry.region(region)?.index();
        Ok(self.filled.get(index).copied().unwrap_or(0))
    }

    /// **Promise a region enough blocks to hold `positions`, or refuse by name.**
    ///
    /// The promise covers what the region does not already hold; the rest comes out of
    /// [`Self::room_for`], and a shortfall is `CapacityRefusal::PoolExhausted` naming what it would
    /// take and what there is — nothing is promised. Zero releases the promise; the blocks the region
    /// holds stay mapped, because they are what a finished request leaves for the next turn.
    ///
    /// **A promise past the region's window is the whole region, not a refusal.** A caller promises
    /// an upper bound, and no claim can ever map past the window — `map_through` refuses that on its
    /// own. The first version refused here, and a one-shot run whose cache is cut for exactly its
    /// reach was refused before it started: `position 768 is outside a cache of 528 positions`.
    pub fn reserve(&mut self, region: usize, positions: usize) -> CapacityResult<()> {
        self.reserve_region(region, positions, (true, false))
    }

    /// [`Self::reserve`], the stage decided here (`decides`) or by the caller that promises several regions as one
    /// ([`Self::reserve_together`]: a region is then staged only where it already is). `its_own_staged`: the staged
    /// regions are this region's own request's (a seat's full lanes beside this ring), so what their promises take below
    /// the store ([`Self::staged_gain`]) is not taken of this region's card and store.
    fn reserve_region(
        &mut self,
        region: usize,
        positions: usize,
        (decides, its_own_staged): (bool, bool),
    ) -> CapacityResult<()> {
        let index = self.geometry.region(region)?.index();
        let needed = positions
            .div_ceil(self.geometry.block_positions())
            .min(self.blocks_per_region());
        let held = self.filled.get(index).copied().unwrap_or(0);
        // **on a table that promises from the card, a region past the card is promised the store** (ADR-0069 amendment
        // of 2026-12-08): decided here for a region promised alone, by its seat where several are promised as one
        // ([`Self::reserve_together`]), for the life of its promise
        let was_past = self.past_card.binary_search(&index).is_ok();
        let past =
            self.card_only && needed != 0 && (was_past || (decides && needed > self.card_blocks()));
        // **one seat past the card at a time**: a region newly past it waits while another's promise is past it
        if past && !was_past && self.another_past_the_card(&[index]) {
            return Err(CapacityRefusal::PoolExhausted {
                wanted: needed,
                free: self.card_blocks(),
            });
        }
        if past
            && !was_past
            && let Some(refusal) = self.the_cache_before_the_store()
        {
            return Err(refusal);
        }
        self.set_past_card(index, past);
        // **one region whose own need passes the card and the store together is staged**
        // (decision 8; only on a table with a stage window, one at a time, for the life of its
        // promise): its oldest blocks are promised deep slots and stay there while it steps
        // (a region whose blocks below the store, sinks planned among them, already pass the
        // window is not staged: it is promised as every other region, its deep blocks rising
        // first)
        let stages = self.stage_window != 0
            && (!self.card_only || past)
            && needed != 0
            && (self.staged.contains(&index)
                || (decides
                    && self.staged.is_empty()
                    && needed > self.shallow_range()
                    && self.below_the_store(index) <= self.stage_window));
        // **on a table whose store is the tier, one region whose own need passes the most the
        // card can back is promised the tier** (decision 9; one at a time, for the life of its
        // promise): [`Self::promise_room`] reads it
        let was_tiered = self.tiered;
        if self.store_is_the_tier {
            if needed == 0 {
                if self.tiered == Some(index) {
                    self.tiered = None;
                }
            } else if self.tiered.is_none() && needed > self.tier_card_blocks {
                self.tiered = Some(index);
            }
        }
        // **a region is promised its new blocks and the rise of its own deep ones together**
        // (none on a table without deep slots): its step maps no row that names a deep slot
        let (room, own) = if stages {
            (self.staged_room(index, needed), 0)
        } else if its_own_staged {
            let (room, own) = self.promise_room(index);
            (room + self.staged_gain(), own)
        } else {
            self.promise_room(index)
        };
        let wanted = if needed == 0 {
            0
        } else {
            needed.saturating_sub(held) + own
        };
        if wanted > room {
            // (nothing changes on a refusal: the tier is whose it was)
            self.tiered = was_tiered;
            self.set_past_card(index, was_past);
            return Err(CapacityRefusal::PoolExhausted { wanted, free: room });
        }
        // **a live ring is promised from the card alone** ([`Self::ring_card_room`]): the room above counts the store's
        // free slots, which a ring never maps
        if let Some((ring_wanted, card)) = self.ring_card_short(index, needed) {
            self.tiered = was_tiered;
            self.set_past_card(index, was_past);
            return Err(CapacityRefusal::PoolExhausted {
                wanted: ring_wanted,
                free: card,
            });
        }
        // **the tiered region is promised only where the card gives it its floor** (the blocks it
        // steps with; the regions promised from the card alone hold the rest)
        if self.store_is_the_tier && needed != 0 && self.tiered == Some(index) {
            let (lacks, card) = self.tier_floor_room(index, needed);
            if lacks > card {
                self.tiered = was_tiered;
                self.set_past_card(index, was_past);
                return Err(CapacityRefusal::PoolExhausted {
                    wanted: lacks,
                    free: card,
                });
            }
        }
        let before = self.reserved.get(index).copied().unwrap_or(0);
        if let Some(promise) = self.reserved.get_mut(index) {
            *promise = needed;
        }
        // **a row's new promise keeps on the card the blocks that were the other regions' room
        // while it was idle** (they could spill): it is refused while the card's whole account
        // does not close with it, by what the account is short (a turn within what its row
        // already holds asks no new block, so no room read above caught it)
        if self.store_is_the_tier && needed != 0 && before == 0 {
            let (room, taken, _) = self.card_account(usize::MAX);
            if taken > room {
                if let Some(promise) = self.reserved.get_mut(index) {
                    *promise = before;
                }
                self.tiered = was_tiered;
                self.set_past_card(index, was_past);
                return Err(CapacityRefusal::PoolExhausted {
                    wanted: wanted + (taken - room),
                    free: wanted,
                });
            }
        }
        if stages {
            if let Err(at) = self.staged.binary_search(&index) {
                self.staged.insert(at, index);
            }
        } else {
            self.staged.retain(|&staged| staged != index);
        }
        // (a new promise of the tiered region, or another region tiered, is its own bound again)
        if self.tiered != was_tiered || self.tiered == Some(index) {
            self.tiered_writes = usize::MAX;
        }
        Ok(())
    }

    /// **Whether `region` is promised past the card** ([`Self::promise_the_store_past_the_card`]): its promise counts the
    /// store, so a pool backed on demand backs the card's part of it itself (a promise from the card alone backed it).
    #[must_use]
    pub fn promised_past_the_card(&self, region: usize) -> bool {
        self.geometry
            .region(region)
            .is_ok_and(|region| self.past_card.binary_search(&region.index()).is_ok())
    }

    /// **Whether this table promises from the card** ([`Self::promise_the_store_past_the_card`]): AMD's Gemma 4 ring
    /// pool, whose rings stay on the card whatever the host's spill word asks.
    #[must_use]
    pub const fn promises_from_the_card(&self) -> bool {
        self.card_only
    }

    /// **Whether `region` holds a promise of the card alone** ([`Self::promise_the_store_past_the_card`]): a promise on
    /// a table that promises from the card that is not past it. No store slot was counted as its room, so the host's
    /// spill word (ABI 56) moves none of its blocks: they would have to fill back to the card before its next step from
    /// room its promise never counted. False on every other table and for a region with no promise.
    #[must_use]
    pub fn promised_from_the_card_alone(&self, region: usize) -> bool {
        self.card_only
            && self.geometry.region(region).is_ok_and(|region| {
                let index = region.index();
                self.reserved.get(index).copied().unwrap_or(0) != 0
                    && self.past_card.binary_search(&index).is_err()
            })
    }

    /// **What the promises of every region but `index` take of the card** on a table that promises from it
    /// ([`Self::promise_the_store_past_the_card`]): every unmapped promise, but of the regions promised past the card
    /// only what the store's free slots cannot hold (taken whole, a seat's own ring found no block beside its full lane's
    /// promise). `usize::MAX` leaves no region out.
    fn card_taken(&self, index: usize) -> usize {
        self.card_taken_beside(&[index])
    }

    /// **What the promises of every region but `regions` take of the card** on a table that promises from it
    /// ([`Self::card_taken`] over several regions, a seat's lanes): the card blocks a step of `regions` must leave free
    /// beside its own, since a region promised past the card maps any free card block while its spills make room.
    #[must_use]
    pub fn card_taken_beside(&self, regions: &[usize]) -> usize {
        let (mut within, mut past) = (0_usize, 0_usize);
        for (other, (reserved, filled)) in self.reserved.iter().zip(&self.filled).enumerate() {
            if regions.contains(&other) {
                continue;
            }
            let unmapped = reserved.saturating_sub(*filled);
            if self.past_card.binary_search(&other).is_ok() {
                past += unmapped;
            } else {
                within += unmapped;
            }
        }
        within + past.saturating_sub(self.store_free())
    }

    /// **Whether a region outside `own` holds a live promise past the card** ([`Self::past_card`] with a promise): one
    /// seat past the card at a time (the four 121K Gemma 4 requests of 2026-12-09). Two seats past the card each read
    /// their stored blocks over the link at every step, and together they decode slower than one after the other.
    fn another_past_the_card(&self, own: &[usize]) -> bool {
        self.past_card.iter().any(|&other| {
            !own.contains(&other) && self.reserved.get(other).copied().unwrap_or(0) != 0
        })
    }

    /// Puts region `index` in or out of [`Self::past_card`].
    fn set_past_card(&mut self, index: usize, past: bool) {
        match (self.past_card.binary_search(&index), past) {
            (Err(at), true) => self.past_card.insert(at, index),
            (Ok(at), false) => {
                self.past_card.remove(at);
            }
            _ => {}
        }
    }

    /// **The card's blocks for a promise past it** ([`Self::promise_the_store_past_the_card`]): its whole range, never
    /// the limit in force. A pool backed on demand starts at a limit of zero and moves it with every extent backed or
    /// given back (the review of 2026-12-08), so a seat read against the limit was past the card at every start and after
    /// every trim, and a 32-client ramp was promised against the store again.
    fn card_blocks(&self) -> usize {
        self.card_range()
    }

    /// **Promises several regions as one** (a seat's lanes, ADR-0069 amendment of 2026-12-05, decision 5): each
    /// `(region, positions)` as [`Self::reserve`]. A refusal puts back every promise and the table's stage
    /// and tier (the staged regions, the tiered region and its bound of writes) exactly as they stood, so a refusal
    /// changes nothing. One region is [`Self::reserve`] itself.
    ///
    /// **A refusal names the seat's whole lack from the refused region's room**: the refused region's wanted blocks and
    /// the growth of every region after it promised from the same room (the card's, for a ring and for a full lane a
    /// table promises from the card; the pool's, for a full lane promised the store). Named by the refused region alone,
    /// the room the host made closed one lane at a time: Gemma 4 31B's 2K after an 8K on a 3090 (2026-12-09) was short of
    /// its seventh ring by 7 blocks, the cached prefix spilled those 7, and the eighth ring's 129 then had no room the
    /// spilled prefix could still give, so the request was refused as one that never fits.
    ///
    /// **The regions are staged together** (decision 8 of the 2026-11-23 amendment by lane, road (3c) of the
    /// 2026-12-05 one): with no region staged, where the regions' needs together pass the card and the store
    /// ([`Self::shallow_range`]) and their blocks below the store fit the stage window, every promised region that is
    /// not a ring ([`Self::hold_ring_on_card`]) is staged; they share the window and the room. The rings are promised
    /// first, from the card, the staged regions after them, each from the room the rings left.
    pub fn reserve_together(&mut self, promises: &[(usize, usize)]) -> CapacityResult<()> {
        if let [(region, positions)] = promises {
            return self.reserve(*region, *positions);
        }
        let (staged, tiered, tiered_writes, past_card) = (
            self.staged.clone(),
            self.tiered,
            self.tiered_writes,
            self.past_card.clone(),
        );
        let mut before = Vec::with_capacity(promises.len());
        let mut needs = Vec::with_capacity(promises.len());
        for &(region, positions) in promises {
            let index = self.geometry.region(region)?.index();
            before.push((index, self.reserved.get(index).copied().unwrap_or(0)));
            let needed = positions
                .div_ceil(self.geometry.block_positions())
                .min(self.blocks_per_region());
            let ring = self.rings.get(index).copied().unwrap_or(false);
            needs.push((index, needed, ring));
        }
        // **a seat whose whole need passes the card is promised the store** (ADR-0069 amendment of 2026-12-08) on a table
        // that promises from the card: its lanes that are not rings, for the life of their promise; the rings stay the
        // card's, and a seat the card could hold whole is promised from it alone, as before
        // **decided once a seat** (the review of 2026-12-08): a seat promised past the card stays so until its release,
        // whatever its later promises ask, so a lowered ring word never puts its full lanes, their store blocks and their
        // stage back under the card's rule, and a seat near the boundary is not read again at every promise
        let promised_past = needs.iter().any(|&(index, needed, ring)| {
            needed != 0 && !ring && self.past_card.binary_search(&index).is_ok()
        });
        let past = self.card_only && {
            let need: usize = needs.iter().map(|&(_, needed, _)| needed).sum();
            if !promised_past && need > self.card_blocks() {
                // **one seat past the card at a time** (the four 121K Gemma 4 requests of 2026-12-09): a seat newly past
                // it waits in the queue while another seat's promise is past it, as requests that together pass the
                // card and the store wait for the disk tier (decision 8 of the 2026-11-23 amendment), so no two seats
                // decode over the link at once
                let own: Vec<usize> = needs.iter().map(|&(index, _, _)| index).collect();
                if self.another_past_the_card(&own) {
                    return Err(CapacityRefusal::PoolExhausted {
                        wanted: need,
                        free: self.card_blocks(),
                    });
                }
            }
            promised_past || need > self.card_blocks()
        };
        if past
            && !promised_past
            && let Some(refusal) = self.the_cache_before_the_store()
        {
            return Err(refusal);
        }
        if self.card_only {
            for &(index, needed, ring) in &needs {
                self.set_past_card(index, past && needed != 0 && !ring);
            }
        }
        // **on a table whose store is the tier, a seat of rings is tiered by its whole need** (ADR-0069 amendment of
        // 2026-12-08, decision 2, on a one-memory device's one-depth tier, the Apple GPU's): where nothing is tiered and
        // the seat's rings and full lanes together pass the card the budget backs, its largest full lane takes the tier,
        // for the life of its promise (a release clears it, [`Self::reserve_region`]), so the choice is made once a seat.
        // Read by one lane's need alone, a full lane the card could hold beside nothing but not beside its own rings was
        // never tiered, and its request waited for room the card never had. **One region is tiered**: a seat of two full
        // lanes (Gemma 4 E4B) tiers the larger, and the other is the card's account's, so such a seat is served past the
        // card only while that lane fits the card beside the rings (a known limit, the coordinator's word of 2026-12-08).
        // A refusal puts `tiered` back below.
        if self.store_is_the_tier
            && self.tiered.is_none()
            && needs.iter().any(|&(_, needed, ring)| ring && needed != 0)
        {
            let need: usize = needs.iter().map(|&(_, needed, _)| needed).sum();
            if need > self.tier_card_blocks
                && let Some(&(index, _, _)) = needs
                    .iter()
                    .filter(|&&(_, needed, ring)| needed != 0 && !ring)
                    .max_by_key(|&&(index, needed, _)| (needed, std::cmp::Reverse(index)))
            {
                self.tiered = Some(index);
            }
        }
        if self.stage_window != 0 && self.staged.is_empty() && (!self.card_only || past) {
            let need: usize = needs.iter().map(|&(_, needed, _)| needed).sum();
            let members: Vec<usize> = needs
                .iter()
                .filter(|&&(_, needed, ring)| needed != 0 && !ring)
                .map(|&(index, _, _)| index)
                .collect();
            let below: usize = members
                .iter()
                .map(|&index| self.below_the_store(index))
                .sum();
            if !members.is_empty() && need > self.shallow_range() && below <= self.stage_window {
                self.staged = members;
                self.staged.sort_unstable();
            }
        }
        // (the rings first: they stay on the card, and a staged region's room is what they leave; a ring of the request
        // whose full lanes are staged is promised beside what those take below the store, never against it)
        let its_own_staged = !self.staged.is_empty()
            && self
                .staged
                .iter()
                .all(|staged| needs.iter().any(|&(index, _, _)| index == *staged));
        let mut order: Vec<usize> = (0..promises.len()).collect();
        order.sort_by_key(|&at| !needs.get(at).is_some_and(|&(_, _, ring)| ring));
        for &at in &order {
            let Some(&(region, positions)) = promises.get(at) else {
                continue;
            };
            if let Err(refusal) = self.reserve_region(region, positions, (false, its_own_staged)) {
                let refusal = self.seats_whole_lack(refusal, &needs, &before, (&order, at), past);
                for &(index, blocks) in &before {
                    if let Some(promise) = self.reserved.get_mut(index) {
                        *promise = blocks;
                    }
                }
                (self.staged, self.tiered, self.tiered_writes, self.past_card) =
                    (staged, tiered, tiered_writes, past_card);
                return Err(refusal);
            }
        }
        Ok(())
    }

    /// **[`Self::reserve_together`]'s refusal widened to the seat's whole lack**: `refusal` is the region at `refused` of
    /// `order` refused, and every region promised after it from the same room adds its growth to the blocks wanted: its
    /// need past the blocks it holds or its promise before the call, whichever is more (the room already left out a
    /// standing promise's unmapped blocks: two rings promised 40 each and holding 10 of 80 free blocks, topped up to 70,
    /// lack 40, not 70), and the rise of its own deep blocks. The card's room is a ring's, and a full lane's where the table promises from the
    /// card and the seat is not `past` it; every other full lane's is the pool's. Any other refusal is answered as it is.
    fn seats_whole_lack(
        &self,
        refusal: CapacityRefusal,
        needs: &[(usize, usize, bool)],
        before: &[(usize, usize)],
        (order, refused): (&[usize], usize),
        past: bool,
    ) -> CapacityRefusal {
        let CapacityRefusal::PoolExhausted { wanted, free } = refusal else {
            return refusal;
        };
        let from_the_card = |ring: bool| ring || (self.card_only && !past);
        let Some(&(_, _, ring)) = needs.get(refused) else {
            return refusal;
        };
        let room = from_the_card(ring);
        let later: usize = order
            .iter()
            .skip_while(|&&at| at != refused)
            .skip(1)
            .filter_map(|&at| needs.get(at).zip(before.get(at)))
            .filter(|&(&(_, _, ring), _)| from_the_card(ring) == room)
            .map(|(&(index, needed, _), &(_, promised))| {
                let held = self.filled.get(index).copied().unwrap_or(0);
                let rise = if needed == 0 {
                    0
                } else {
                    self.promise_room(index).1
                };
                needed.saturating_sub(held.max(promised)) + rise
            })
            .sum();
        CapacityRefusal::PoolExhausted {
            wanted: wanted.saturating_add(later),
            free,
        }
    }

    /// **Says how far the tiered region's request writes**, where its promise says more: a device
    /// that promises a seat its whole window (the CPU, which has no seat image and so no swap
    /// road) holds a promise of the window for a request the host promised `positions`. Counted
    /// by the promise, [`Self::fill_keeps`] kept every block of the window the region does not
    /// hold from its own fill, so a request the card could hold whole decoded from the tier for
    /// its life (the CPU's served cell of 2026-11-25: a seat that kept 144 blocks on the tier
    /// through a rewind, 357 blocks kept of a 512-block window against 181 free, 6.5 against
    /// 12.3 tokens a second). The bound only lowers what the region's own fill keeps, never
    /// below the blocks it holds, and counts in no promise, room or account. It stands until the
    /// region's next promise or the tier's next region ([`Self::reserve`]); nothing where no
    /// region is tiered.
    pub fn bound_the_tiered_writes(&mut self, positions: usize) {
        if self.tiered.is_some() {
            self.tiered_writes = positions.div_ceil(self.geometry.block_positions());
        }
    }

    /// **How many regions hold a promise** ([`Self::reserve`]): the requests admitted and not yet over.
    #[must_use]
    pub fn promised_regions(&self) -> usize {
        self.reserved.iter().filter(|promise| **promise > 0).count()
    }

    /// How many physical blocks the pool holds in all: the free ones and every region's prefix.
    ///
    /// Counted rather than stored, so it cannot drift from the two things it is the sum of.
    ///
    /// **Distinct blocks, once blocks can be shared** (ADR-0052): a block two rows map, or a row and
    /// a prefix handle, is one block of the pool, so a pooled table counts the blocks with any holder
    /// rather than summing the rows' prefixes, which would count a shared block once per holder.
    #[must_use]
    pub fn pool_blocks(&self) -> usize {
        if self.refs.is_empty() {
            return self.free.len() + self.filled.iter().sum::<usize>();
        }
        // a planned fill's card blocks are off the free list and held by no one until its commit
        self.free.len() + self.held_count() + self.reserved_by_fills()
    }

    /// How many blocks have a holder: a pool of 131,072 blocks is counted several times a decode round, so the count is
    /// taken in words as wide as the holders', which the compiler adds many at a time (an M5 Max: 4 to 5 us where one by one took 14 to 18).
    fn held_count(&self) -> usize {
        self.refs
            .chunks(1 << 16)
            .map(|part| {
                part.iter()
                    .map(|holders| u32::from(*holders > 0))
                    .sum::<u32>() as usize
            })
            .sum()
    }

    /// **How many distinct blocks are held now**, by rows or prefix handles: a block several holders map is one block.
    /// Counted, not stored, with nothing allocated.
    #[must_use]
    pub fn blocks_in_use(&self) -> usize {
        if self.refs.is_empty() {
            return self.filled.iter().sum();
        }
        self.held_count()
    }

    /// **How many blocks only prefix handles hold**: blocks no row maps, kept for a later attach.
    /// What dropping every handle would give back to the free list. Counted, not stored.
    #[must_use]
    pub fn cached_only_blocks(&self) -> usize {
        self.cached_only_where(|_, _| true)
    }

    /// **How many card blocks one prefix handle alone holds** (no row, one holder, not a store slot): the card blocks
    /// the host's road gives back by dropping handles one by one (it drops a handle for the blocks it is the last holder
    /// of, [`Self::last_held_of`]); a block two handles share is freed only once one of them is gone, and is counted then.
    #[must_use]
    pub fn cached_only_card_blocks(&self) -> usize {
        self.cached_only_where(|physical, holders| holders == 1 && !self.is_store(physical))
    }

    /// The blocks only prefix handles hold, of those `counts` names by block and holders.
    fn cached_only_where(&self, counts: impl Fn(u32, u32) -> bool) -> usize {
        if self.refs.is_empty() {
            return 0;
        }
        let mut mapped = vec![0_u32; self.refs.len()];
        for (region, held) in self.filled.iter().enumerate() {
            for block in 0..*held {
                if let Ok(index) = self.entry_index(region, block)
                    && let Some(&physical) = self.entries.get(index)
                    && let Some(count) = mapped.get_mut(physical as usize)
                {
                    *count = count.saturating_add(1);
                }
            }
        }
        self.refs
            .iter()
            .zip(&mapped)
            .enumerate()
            .filter(|(physical, (holders, rows))| {
                **holders > 0
                    && **rows == 0
                    && u32::try_from(*physical).is_ok_and(|physical| counts(physical, **holders))
            })
            .count()
    }

    /// **A seat going past the card takes the cached prefixes' card blocks first** (the coordinator's ruling of
    /// 2026-12-08; NVIDIA's Gemma 4 31B on one 3090: a 32K prompt went into the store while a cached 8K prefix held about
    /// 760 of the card's 2,622 blocks, and every pass read the history those blocks would have held over the link): a
    /// promise about to be decided past the card is refused while prefix handles alone hold card blocks, short by those
    /// blocks, so the host's road gives them and asks again. `None` where no card block is one handle's alone, and where
    /// the last refusal counted no more blocks than now (the road gave nothing: the seat takes the store, never waits for
    /// a block no handle it may drop frees).
    fn the_cache_before_the_store(&mut self) -> Option<CapacityRefusal> {
        let cached = self.cached_only_card_blocks();
        if cached == 0 || self.cache_refused.is_some_and(|refused| cached >= refused) {
            self.cache_refused = None;
            return None;
        }
        self.cache_refused = Some(cached);
        Some(CapacityRefusal::PoolExhausted {
            wanted: self.free.len() + cached,
            free: self.free.len(),
        })
    }

    /// **How many of `physical` this holder is the last holder of on the card**: the card blocks giving them back would
    /// return to the free list (ADR-0052, `get_prefix_holding`, read against the card's room). A block named twice counts
    /// once; a store slot is never counted, whatever its holders (it frees no card block).
    #[must_use]
    pub fn last_held_of(&self, physical: &[u32]) -> usize {
        let mut seen = std::collections::BTreeSet::new();
        physical
            .iter()
            .filter(|block| {
                seen.insert(**block) && !self.is_store(**block) && self.holders(**block) == 1
            })
            .count()
    }

    /// **The card's room a prefix handle of `physical` gives back when dropped** (ABI 81, `get_prefix_holding`'s
    /// `handle_freeable`; ADR-0013 amendment of 2026-12-11): the blocks it is the last holder of
    /// ([`Self::last_held_of`]), and on a table of rings, what each live ring's take of the card shrinks by once the
    /// handle no longer holds the blocks it shares with that ring alone. A live ring counts its blocks held beside another
    /// holder as taken up to the head blocks it still drops ([`Self::ring_card_room`], [`Self::note_ring_advance`]), so
    /// a live seat's own published prompt pins its ring's head until the seat writes past it; dropping the handle hands
    /// that room to a waiting seating at once. Without rings, [`Self::last_held_of`] exactly.
    #[must_use]
    pub fn prefix_room_given(&self, physical: &[u32]) -> usize {
        let alone = self.last_held_of(physical);
        if !self.rings.iter().any(|ring| *ring) {
            return alone;
        }
        let named: std::collections::BTreeSet<u32> = physical
            .iter()
            .copied()
            .filter(|block| !self.is_store(*block))
            .collect();
        let holders = |entry: u32| self.refs.get(entry as usize).copied().unwrap_or(1);
        let mut rings = 0_usize;
        for (region, held) in self.filled.iter().copied().enumerate() {
            if !self.live_ring(region) {
                continue;
            }
            let Some(row) = region
                .checked_mul(self.row_entries)
                .and_then(|base| self.entries.get(base..base + held))
            else {
                continue;
            };
            let shared = row
                .iter()
                .filter(|&&entry| !self.is_store(entry) && holders(entry) > 1)
                .count();
            // (the shared blocks this ring and the handle alone hold: they stop being shared with the drop)
            let with_the_handle = row
                .iter()
                .filter(|&&entry| holders(entry) == 2 && named.contains(&entry))
                .count();
            let advance = self.ring_advance.get(region).copied().unwrap_or(usize::MAX);
            rings += shared
                .min(advance)
                .saturating_sub(shared.saturating_sub(with_the_handle).min(advance));
        }
        alone + rings
    }

    /// **How many of a region's card blocks the region is the last holder of**: what cutting it to
    /// nothing would return to the card's free list (store slots not counted). On an identity table, every block it
    /// holds.
    pub fn region_last_held(&self, region: usize) -> CapacityResult<usize> {
        let held = self.held(region)?;
        if self.refs.is_empty() {
            return Ok(held);
        }
        let mut blocks = Vec::with_capacity(held);
        for block in 0..held {
            if let Some(physical) = self.mapped(region, block)? {
                blocks.push(physical);
            }
        }
        Ok(self.last_held_of(&blocks))
    }

    /// **How many holders a physical block has**: rows mapping it and handles holding it. Zero for a
    /// free block, and for every block of an identity table.
    #[must_use]
    pub fn holders(&self, physical: u32) -> u32 {
        self.holder_count(physical).copied().unwrap_or(0)
    }

    /// **The holder count of `physical`**: a card block's ([`Self::refs`]) or a store slot's
    /// ([`Self::store_refs`]); `None` for an id that names neither.
    fn holder_count(&self, physical: u32) -> Option<&u32> {
        if self.is_store(physical) {
            self.store_refs.get((physical - self.store_base) as usize)
        } else {
            self.refs.get(physical as usize)
        }
    }

    /// [`Self::holder_count`], to change it.
    fn holder_count_mut(&mut self, physical: u32) -> Option<&mut u32> {
        if self.is_store(physical) {
            self.store_refs
                .get_mut((physical - self.store_base) as usize)
        } else {
            self.refs.get_mut(physical as usize)
        }
    }

    /// **A block whose last holder went**: a card block back to the free list, a store slot back to
    /// the store's.
    fn give_back_block(&mut self, physical: u32) {
        if self.is_deep(physical) {
            if let Some(deep) = self.deep.as_mut() {
                deep.free.push(physical);
                deep.unordered = true;
            }
        } else if self.is_store(physical) {
            self.store_free.push(physical);
            self.store_unordered = true;
        } else {
            self.void_mirror(physical);
            self.free.push(physical);
            self.free_unordered = true;
        }
    }

    /// **How many leading positions of a region are frozen** (ADR-0052): published as a prefix
    /// handle or attached from one, and so never written again. A step whose first written position
    /// is below this is refused by the engine that holds the table.
    pub fn frozen_positions(&self, region: usize) -> CapacityResult<usize> {
        let index = self.geometry.region(region)?.index();
        self.frozen
            .get(index)
            .copied()
            .unwrap_or(0)
            .checked_mul(self.geometry.block_positions())
            .ok_or(CapacityRefusal::OffsetOverflow { at: region })
    }

    /// **Takes one holder's reference on a region's first `blocks` blocks, and answers them**
    /// (ADR-0052, `publish_prefix`).
    ///
    /// The region keeps mapping them; the answer is what a prefix handle holds, in order, until it
    /// is given back by [`Self::unshare`]. The blocks become frozen in the region: nothing writes
    /// them again, because another seat may read them. Refused, with nothing changed, on an
    /// identity table, for no blocks, for more blocks than the region holds, and **for a prefix
    /// that names a deep slot** ([`Self::add_deep_store`]): a handle is published over blocks
    /// that have risen, so a deep slot keeps its one holder and its row can always raise it.
    pub fn share(&mut self, region: usize, blocks: usize) -> CapacityResult<Vec<u32>> {
        self.share_run(region, 0..blocks)
    }

    /// **[`Self::share`] over the row's entries `run`** (ADR-0069 amendment of 2026-12-05, decision 7): a ring's
    /// sliding lane is shared from its head, the first entry the handle's end reads, never from the row's start. The
    /// region freezes through the run's end, as it does through a prefix: nothing writes below it again. Refused, with
    /// nothing changed, as [`Self::share`] is, and for an empty run.
    pub fn share_run(
        &mut self,
        region: usize,
        run: std::ops::Range<usize>,
    ) -> CapacityResult<Vec<u32>> {
        if self.refs.is_empty() {
            return Err(CapacityRefusal::SharingUnsupported);
        }
        let index = self.geometry.region(region)?.index();
        let held = self.filled.get(index).copied().unwrap_or(0);
        let blocks = run.end;
        if run.is_empty() || blocks > held {
            return Err(CapacityRefusal::FrozenBlock {
                region: index,
                block: blocks,
            });
        }
        let mut shared = Vec::with_capacity(run.len());
        for block in run {
            let physical = self
                .entries
                .get(self.entry_index(region, block)?)
                .copied()
                .ok_or(CapacityRefusal::OffsetOverflow { at: block })?;
            // a store slot is shared as a card block is (its holders counted in `store_refs`)
            let count = self.holders(physical);
            if physical == UNMAPPED || count == 0 || count == u32::MAX || self.is_deep(physical) {
                return Err(CapacityRefusal::FrozenBlock {
                    region: index,
                    block,
                });
            }
            shared.push(physical);
        }
        // Counted only once every block is known to be shareable: a refusal half way would leave
        // references nobody will ever give back.
        for physical in &shared {
            if let Some(count) = self.holder_count_mut(*physical) {
                *count += 1;
            }
        }
        if let Some(frozen) = self.frozen.get_mut(index) {
            *frozen = (*frozen).max(blocks);
        }
        Ok(shared)
    }

    /// **Maps a shared list of blocks as the beginning of an empty region, and answers the row to
    /// send** (ADR-0052, `attach_prefix`).
    ///
    /// Each block gains the region as a holder and the region stands at `physical.len()` blocks,
    /// all of them frozen; the first block it writes is a fresh one from the free list. No free block
    /// is spent. Refused, with nothing changed, for a region holding anything, an empty list, a list
    /// longer than a row, and a block nobody holds (which would be a block the free list may hand to
    /// somebody else).
    pub fn adopt(&mut self, region: usize, physical: &[u32]) -> CapacityResult<MappedRow> {
        if self.refs.is_empty() {
            return Err(CapacityRefusal::SharingUnsupported);
        }
        let index = self.geometry.region(region)?.index();
        let held = self.filled.get(index).copied().unwrap_or(0);
        if held != 0 {
            return Err(CapacityRefusal::RegionHoldsBlocks {
                region: index,
                held,
            });
        }
        if physical.is_empty() || physical.len() > self.blocks_per_region() {
            return Err(CapacityRefusal::PositionOutsideCache {
                position: physical.len(),
                positions: self.blocks_per_region(),
            });
        }
        for (block, block_physical) in physical.iter().enumerate() {
            let count = self.holders(*block_physical);
            // (a deep slot has its one row and no handle, so no list names one: refused all the same)
            if count == 0 || count == u32::MAX || self.is_deep(*block_physical) {
                return Err(CapacityRefusal::FrozenBlock {
                    region: index,
                    block,
                });
            }
        }
        for (block, block_physical) in physical.iter().enumerate() {
            let entry = self.entry_index(region, block)?;
            if let Some(slot) = self.entries.get_mut(entry) {
                *slot = *block_physical;
            }
            if let Some(count) = self.holder_count_mut(*block_physical) {
                *count += 1;
            }
        }
        if let Some(slot) = self.filled.get_mut(index) {
            *slot = physical.len();
        }
        if let Some(frozen) = self.frozen.get_mut(index) {
            *frozen = physical.len();
        }
        let _tail = self.fill_tail(region, physical.len())?;
        let at = self.row_offset_bytes(region)?;
        Ok(MappedRow {
            at,
            row: Some(self.row_le_bytes(region)?),
            region: index,
        })
    }

    /// **Gives one holder's references back, and answers how many blocks went back to the free
    /// list** (ADR-0052, `drop_prefix`). A block another holder still has stays where it is.
    ///
    /// Refused, with nothing changed, for a block that has no holder: giving back a reference that
    /// was never taken is how one block reaches the free list twice.
    pub fn unshare(&mut self, physical: &[u32]) -> CapacityResult<usize> {
        if self.refs.is_empty() {
            return Err(CapacityRefusal::SharingUnsupported);
        }
        let mut owed = std::collections::BTreeMap::<u32, u32>::new();
        for block in physical {
            *owed.entry(*block).or_default() += 1;
        }
        for (block, count) in &owed {
            if self.holders(*block) < *count {
                return Err(CapacityRefusal::FrozenBlock {
                    region: usize::MAX,
                    block: *block as usize,
                });
            }
        }
        let mut freed = 0;
        for block in physical {
            let last = self.holder_count_mut(*block).is_some_and(|count| {
                *count -= 1;
                *count == 0
            });
            if last {
                // a planned spill of a block nobody holds any more is no move
                self.void_planned(*block);
                self.give_back_block(*block);
                freed += 1;
            }
        }
        Ok(freed)
    }

    /// **Map enough of a region's blocks to hold `positions`, taking from the free list.**
    ///
    /// Idempotent over positions already covered: a request that grows from 500 to 700 positions
    /// asks for 700 and pays for the blocks between. The slack entry follows the last mapped block,
    /// as it does in the identity table, so the read past the end that the flash attention performs
    /// still lands on a block this region owns.
    ///
    /// A pool with nothing left is a refusal naming both numbers, not a truncation: a region that
    /// silently held fewer positions than it was told would write the tail of its prompt into
    /// whatever the next region mapped.
    ///
    /// **Answers whether the row moved**, so a caller holding a copy on a device knows whether to
    /// send it again. A caller that re-sent unconditionally would copy a row per token; one that
    /// never re-sent would dispatch against a map the card does not have.
    pub fn map_through(&mut self, region: usize, positions: usize) -> CapacityResult<bool> {
        let needed = positions.div_ceil(self.geometry.block_positions());
        if needed > self.blocks_per_region() {
            return Err(CapacityRefusal::PositionOutsideCache {
                position: positions,
                positions: self.geometry.positions(),
            });
        }
        // **Counted before anything is spent, because a partial mapping is worse than a refusal.**
        // The first version popped as it went and returned the refusal when the pool ran dry, which
        // left the blocks it had already taken mapped into a row the caller was told it could not
        // have. The next `release` then returned fewer blocks than it was given — found by this
        // module's own test, which asked for a region the pool could not hold and then checked the
        // arithmetic of a release that had nothing to do with it.
        //
        // **What a region holds is `filled`, not "the entries that are not `UNMAPPED`".** Those
        // stopped being the same thing when the tail began repeating the highest mapped block: an
        // unmapped entry that carries a repeat is not `UNMAPPED`, so counting the sentinel found
        // nothing to do and this function silently stopped mapping anything at all. The prefix is
        // the authority and the entries follow it.
        let index = self.geometry.region(region)?.index();
        let already = self.filled.get(index).copied().unwrap_or(0);
        let wanted = needed.saturating_sub(already);
        // Not the free list: the part of it no other region has been promised. A block is mapped
        // from the card's free blocks only; the store's slots are reached by a spill. (A claim
        // of no new block asks no room: with deep slots the room is counted from every row.)
        let room = if wanted == 0 {
            0
        } else {
            self.room_for(region)?.min(self.free_blocks())
        };
        if wanted > room {
            return Err(CapacityRefusal::PoolExhausted { wanted, free: room });
        }
        // the row's last block, which a table with a run grain grows next to
        let mut last = match already.checked_sub(1) {
            Some(block) if self.run_grain > 1 => {
                let entry = self.entry_index(region, block)?;
                self.entries.get(entry).copied()
            }
            _ => None,
        };
        for block in already..needed {
            let entry = self.entry_index(region, block)?;
            let Some(physical) = self.free_for_run(last) else {
                // Unreachable: the count above is exactly what this loop takes. A refusal rather
                // than an `expect`, because "unreachable" is a claim and this file refuses instead
                // of making claims about its own arithmetic.
                return Err(CapacityRefusal::PositionOutsideCache {
                    position: positions,
                    positions: self.geometry.positions(),
                });
            };
            last = Some(physical);
            self.high_water = self.high_water.max(physical as usize + 1);
            if let Some(slot) = self.entries.get_mut(entry) {
                *slot = physical;
            }
            // The row is the block's one holder (ADR-0052).
            if let Some(count) = self.refs.get_mut(physical as usize) {
                *count = 1;
            }
        }
        let held = already.max(needed);
        if let Some(slot) = self.filled.get_mut(index) {
            *slot = held;
        }

        // **The slack entry past the region's prefix repeats its highest mapped block.**
        //
        // Two corrections live here. The first: the repeat was computed from `needed`, which moved
        // it *backwards* when a caller asked for fewer positions than the region already held — a
        // request that grew to 48 and then asked again for 16 pointed it at block 0 while blocks 1
        // and 2 were still mapped. It is taken from the prefix instead.
        //
        // The second, and the one that mattered on hardware: only the entry at
        // `blocks_per_region()` was written, and **that is not the entry the kernel reads**. The
        // flash attention computes `next_position >> LOGKVBLOCK` at the bottom of its loop and
        // tests for a next tile afterwards, so the index it reads past the end is `needed` — three,
        // for a region holding three of two hundred and fifty-six blocks. Under the identity table
        // that is a real block of the region; under a pool it was `UNMAPPED`, which is the read
        // [`Self::SLACK_ENTRIES`] exists to prevent. The slack entries past the prefix repeat its
        // last block, and every kernel's read past the prefix is held to them
        // (`TABLE_ENTRIES_READ_PAST`), so wherever that read lands it lands on a block this region
        // owns; an entry past the slack is `UNMAPPED`, which no kernel may read.
        //
        // **It is its own function because the tail follows the prefix down as well as up.**
        // [`Self::truncate`] gives blocks back, and a tail still repeating a block that has
        // returned to the pool is the same fault read from the other end: an entry naming a block
        // the region no longer holds.
        let tail = self.fill_tail(region, held)?;
        Ok(wanted > 0 || tail)
    }

    /// **Points the slack entries past a region's prefix at the highest block the prefix holds,
    /// and clears every entry past them** ([`Self::SLACK_ENTRIES`], `row_ends`): the work is the
    /// slack and the entries the row held past its new end, never the window's whole row.
    ///
    /// `UNMAPPED` when the prefix is empty — the only state in which no entry of the row names a
    /// block, and a region holding nothing is a region no dispatch may be pointed at before it
    /// claims. Answers whether any entry changed.
    /// The repeat is the highest held entry on the card, a store entry never being a block of the
    /// pool a kernel may read past the end into.
    fn fill_tail(&mut self, region: usize, held: usize) -> CapacityResult<bool> {
        let mut repeat = UNMAPPED;
        for block in (0..held).rev() {
            let entry = self
                .entries
                .get(self.entry_index(region, block)?)
                .copied()
                .unwrap_or(UNMAPPED);
            if !self.is_store(entry) {
                repeat = entry;
                break;
            }
        }
        let mut moved = false;
        let end = self.row_end(held);
        let index = self.geometry.region(region)?.index();
        let written = self.row_ends.get(index).copied().unwrap_or(0);
        for block in held..end {
            let entry = self.entry_index(region, block)?;
            if let Some(slot) = self.entries.get_mut(entry) {
                moved |= *slot != repeat;
                *slot = repeat;
            }
        }
        // **past the tail every entry is `UNMAPPED`** (no kernel reads there, [`Self::SLACK_ENTRIES`]): a row that
        // moved down clears what it held past its new end
        for block in end..written.max(end) {
            let entry = self.entry_index(region, block)?;
            if let Some(slot) = self.entries.get_mut(entry)
                && *slot != UNMAPPED
            {
                *slot = UNMAPPED;
                moved = true;
            }
        }
        if let Some(slot) = self.row_ends.get_mut(index) {
            *slot = end;
        }
        Ok(moved)
    }

    /// **One past the last entry of a region's row that names a block** when it holds `held` blocks: the blocks and
    /// the [`Self::SLACK_ENTRIES`] past them a kernel may read, none for a region that holds nothing. Every entry from
    /// there to the row's end is `UNMAPPED`.
    fn row_end(&self, held: usize) -> usize {
        if held == 0 {
            0
        } else {
            held.saturating_add(Self::SLACK_ENTRIES)
                .min(self.row_entries)
        }
    }

    /// **Gives the pool a host store of `slots` slots** ([`Self::spill`]): store ids run from the pool's
    /// block count up, so an entry at or past [`Self::store_base`] names a slot of the store. Set
    /// once, on a pooled table; refused on an identity table (it spills nothing), for a second
    /// store, and for ids past `u32`. A promise may then count the store's free slots beside the
    /// card's free blocks ([`Self::room_for`]); a block is still mapped from the card only.
    pub fn add_store(&mut self, slots: usize) -> CapacityResult<()> {
        if self.refs.is_empty() {
            return Err(CapacityRefusal::SharingUnsupported);
        }
        if self.store_slots != 0 {
            return Err(CapacityRefusal::OffsetOverflow { at: slots });
        }
        let base = u32::try_from(self.refs.len())
            .map_err(|_| CapacityRefusal::OffsetOverflow { at: slots })?;
        let end = self
            .refs
            .len()
            .checked_add(slots)
            .filter(|end| u32::try_from(*end).is_ok() && *end < UNMAPPED as usize)
            .ok_or(CapacityRefusal::OffsetOverflow { at: slots })?;
        self.store_free = (self.refs.len()..end).rev().map(|id| id as u32).collect();
        self.store_refs = vec![0; slots];
        self.store_unordered = false;
        self.store_base = base;
        self.store_slots = slots;
        Ok(())
    }

    /// **Cuts the host store to its first `slots` slots** while it holds nothing (a store reserved at
    /// load, cut to what every rank of a group registered alike): the store's ids past them are no
    /// slot any more. Refused for a store that holds or has reserved a slot, or for more slots than it
    /// has; nothing changes on a refusal. Cutting to zero leaves a table with no store.
    pub fn cut_store(&mut self, slots: usize) -> CapacityResult<()> {
        // (a store with deep slots behind it is not cut: their ids start at its end)
        if slots > self.store_slots
            || self.store_free.len() != self.store_slots
            || self.deep_slots != 0
        {
            return Err(CapacityRefusal::OffsetOverflow { at: slots });
        }
        let base = self.store_base as usize;
        self.store_free = (base..base + slots).rev().map(|id| id as u32).collect();
        self.store_refs.truncate(slots);
        self.store_unordered = false;
        self.store_slots = slots;
        if slots == 0 {
            self.store_base = 0;
        }
        Ok(())
    }

    /// The first store id (the pool's block count); zero with no store.
    #[must_use]
    pub const fn store_base(&self) -> u32 {
        self.store_base
    }

    /// How many slots the host store has.
    #[must_use]
    pub const fn store_slots(&self) -> usize {
        self.store_slots
    }

    /// **How many of the store's slots a plan may take**: those holding no spilled block, and those holding a landed
    /// write-through copy ([`Self::mirrored_slots`]), which a plan takes back when no other is free.
    #[must_use]
    pub fn store_free(&self) -> usize {
        self.store_free.len() + self.mirrored_slots()
    }

    /// **One past the highest store slot a row holds** (counted from the store's first slot; zero when none is held): the
    /// slots a store must keep registered, every one above them free.
    #[must_use]
    pub fn store_extent(&self) -> usize {
        if self.store_slots == 0 || self.store_free.len() == self.store_slots {
            return 0;
        }
        let mut free = vec![false; self.store_slots];
        for slot in &self.store_free {
            if let Some(cell) = free.get_mut((slot - self.store_base) as usize) {
                *cell = true;
            }
        }
        free.iter()
            .rposition(|is_free| !is_free)
            .map_or(0, |highest| highest + 1)
    }

    /// Whether `entry` names a slot below the device: of the host store, or of the deep slots
    /// behind it ([`Self::is_deep`]).
    #[must_use]
    pub const fn is_store(&self, entry: u32) -> bool {
        self.store_slots != 0
            && entry >= self.store_base
            && ((entry - self.store_base) as usize) < self.store_slots + self.deep_slots
    }

    /// **Whether a row maps a slot of the host store or a deep slot behind it** (the disk tier's, which rises into the
    /// store before the row's step): a seat whose history streams from below the card, as [`Self::store_extent`] reads
    /// any slot held. A slot only prefix handles hold (a cached prefix spilled whole, [`Self::plan_handle_spill`]) is no row's, so it
    /// makes nothing stream until a seat attaches it. Counted from the rows, never stored.
    #[must_use]
    pub fn rows_in_the_store(&self) -> bool {
        if self.store_slots == 0 {
            return false;
        }
        self.filled.iter().enumerate().any(|(region, held)| {
            region
                .checked_mul(self.row_entries)
                .and_then(|base| self.entries.get(base..base + held))
                .is_some_and(|row| row.iter().any(|entry| self.is_store(*entry)))
        })
    }

    /// **Gives the store `slots` deep slots behind its own** (a disk tier under a host store,
    /// ADR-0069 amendment of 2026-11-23): their ids run from the store's end up. Set once, on a
    /// table with a store; refused without one, for a second set, for none, and for ids past
    /// `u32`. A spill still takes a store slot only ([`Self::store_free`] counts those alone),
    /// and a deep slot is reached by [`Self::plan_sink`] and left by [`Self::plan_rise`]. **A
    /// promise counts them** ([`Self::room_for`]): the blocks of the regions nobody promised are
    /// room as far as they can sink, and the promised regions together stay within the card and
    /// the store.
    pub fn add_deep_store(&mut self, slots: usize) -> CapacityResult<()> {
        // (a store that is itself the tier has none below it)
        if self.store_slots == 0 || self.store_is_the_tier {
            return Err(CapacityRefusal::SharingUnsupported);
        }
        let first = self.store_base as usize + self.store_slots;
        let end = first
            .checked_add(slots)
            .filter(|end| u32::try_from(*end).is_ok() && *end < UNMAPPED as usize)
            .filter(|_| slots != 0 && self.deep_slots == 0)
            .ok_or(CapacityRefusal::OffsetOverflow { at: slots })?;
        self.deep = Some(Box::new(ShiftPlans {
            free: (first..end).rev().map(|id| id as u32).collect(),
            ..ShiftPlans::default()
        }));
        self.store_refs.resize(self.store_slots + slots, 0);
        self.deep_slots = slots;
        Ok(())
    }

    /// The first deep id (the store's end); zero with no deep slots.
    #[must_use]
    pub const fn deep_base(&self) -> u32 {
        if self.deep_slots == 0 {
            0
        } else {
            self.store_base + self.store_slots as u32
        }
    }

    /// How many deep slots lie behind the store.
    #[must_use]
    pub const fn deep_slots(&self) -> usize {
        self.deep_slots
    }

    /// How many deep slots hold nothing.
    #[must_use]
    pub fn deep_free(&self) -> usize {
        self.deep.as_ref().map_or(0, |deep| deep.free.len())
    }

    /// Whether `entry` names a deep slot.
    #[must_use]
    pub const fn is_deep(&self, entry: u32) -> bool {
        self.deep_slots != 0
            && self.is_store(entry)
            && ((entry - self.store_base) as usize) >= self.store_slots
    }

    /// **How many of a region's blocks are in deep slots**: what must rise before a pass maps
    /// its row.
    pub fn deep_held(&self, region: usize) -> CapacityResult<usize> {
        let index = self.geometry.region(region)?.index();
        let held = self.filled.get(index).copied().unwrap_or(0);
        let mut deep = 0;
        for block in 0..held {
            let entry = self.entry_index(region, block)?;
            if self
                .entries
                .get(entry)
                .is_some_and(|slot| self.is_deep(*slot))
            {
                deep += 1;
            }
        }
        Ok(deep)
    }

    /// **Plans a sink of up to `count` of a region's store slots into deep slots**, oldest block
    /// first, below block `before` (the first block the region's next step writes): the slots its
    /// row alone holds (one holder: **a slot a prefix handle or another row holds never sinks**,
    /// so a deep slot is never attached by a second row and its one row can always raise it) and
    /// no plan holds, each given the lowest free deep slot. The store slots are free for a spill
    /// once the plan is committed. Refused on a table without deep slots; an empty plan where
    /// nothing can move or no deep slot is free.
    pub fn plan_sink(
        &mut self,
        region: usize,
        count: usize,
        before: usize,
    ) -> CapacityResult<PlannedShift> {
        self.plan_shift(region, count, before, true)
    }

    /// **Plans a rise of up to `count` of a region's deep slots into store slots** (the reverse of
    /// [`Self::plan_sink`]), oldest block first, each given the lowest free store slot: what a
    /// seat needs before a pass maps its row. An empty plan where the region holds no deep slot
    /// or the store has no free one (a sink of another region's slots makes them).
    pub fn plan_rise(&mut self, region: usize, count: usize) -> CapacityResult<PlannedShift> {
        self.plan_shift(region, count, usize::MAX, false)
    }

    /// [`Self::plan_sink`] (`down`) and [`Self::plan_rise`].
    fn plan_shift(
        &mut self,
        region: usize,
        count: usize,
        before: usize,
        down: bool,
    ) -> CapacityResult<PlannedShift> {
        if self.deep_slots == 0 {
            return Err(CapacityRefusal::SharingUnsupported);
        }
        let index = self.geometry.region(region)?.index();
        if down && self.live_ring(index) {
            return Err(CapacityRefusal::RingOnCard { region: index });
        }
        let held = self.filled.get(index).copied().unwrap_or(0);
        let rows = self.store_row_holders();
        if self.store_unordered {
            self.store_free.sort_unstable_by(|a, b| b.cmp(a));
            self.store_unordered = false;
        }
        let Some(deep) = self.deep.as_mut() else {
            return Err(CapacityRefusal::SharingUnsupported);
        };
        if deep.unordered {
            deep.free.sort_unstable_by(|a, b| b.cmp(a));
            deep.unordered = false;
        }
        deep.last += 1;
        let id = deep.last;
        // **a staged region's deep slots stay within the stage window** (decision 8: what its
        // device reads below the store during a pass): its own and its sinks already planned
        let count = if down && self.staged.contains(&index) {
            let below: usize = self
                .staged
                .iter()
                .map(|&staged| self.below_the_store(staged))
                .sum();
            count.min(self.stage_window.saturating_sub(below))
        } else {
            count
        };
        let mut moves = Vec::new();
        for block in 0..held.min(before) {
            if moves.len() == count {
                break;
            }
            let from = self
                .entries
                .get(self.entry_index(region, block)?)
                .copied()
                .unwrap_or(UNMAPPED);
            // a sink leaves a store slot, a rise a deep one
            if !self.is_store(from)
                || self.is_deep(from) == down
                || self.is_fill_planned(from)
                || self.is_shift_planned(from)
            {
                continue;
            }
            let offset = (from - self.store_base) as usize;
            let holders = self.store_refs.get(offset).copied().unwrap_or(0);
            if rows.get(offset).copied() != Some(1) || holders != 1 {
                continue;
            }
            let to = if down {
                self.deep.as_mut().and_then(|deep| deep.free.pop())
            } else {
                self.take_store_slot()
            };
            let Some(to) = to else {
                break;
            };
            if let Some(shifts) = self.deep.as_mut() {
                shifts.planned.insert(from, id);
            }
            moves.push(ShiftedBlock { block, from, to });
        }
        if !moves.is_empty()
            && let Some(shifts) = self.deep.as_mut()
        {
            shifts
                .plans
                .push((id, moves.iter().map(|moved| (*moved, false)).collect()));
        }
        Ok(PlannedShift {
            id,
            region: index,
            moves,
        })
    }

    /// **Commits a planned sink or rise whose copies landed**: each move not voided whose `from`
    /// the row still maps at its index and still holds alone (no other row, no prefix handle
    /// taken since the plan) renames its row entry to `to` and gives `from` back to its free
    /// list; every other move gives its `to` back and leaves the row as it was. Answers the row
    /// to send and the moves committed. **The caller sends the row before any pass reads it.**
    pub fn commit_shift(&mut self, plan: PlannedShift) -> CapacityResult<Shifted> {
        let blocks: Vec<usize> = plan.moves.iter().map(|moved| moved.block).collect();
        if let Err(refusal) = self.admit_commit(plan.region, &blocks) {
            self.cancel_shift(plan);
            return Err(refusal);
        }
        let region = plan.region;
        let held = self.filled.get(region).copied().unwrap_or(0);
        let rows = self.store_row_holders();
        let mut committed = Vec::new();
        for (moved, void) in self.take_shift(plan.id) {
            self.unmark_shift(moved.from, plan.id);
            let entry = self.entry_index(region, moved.block)?;
            let offset = (moved.from - self.store_base) as usize;
            let holders = self.store_refs.get(offset).copied().unwrap_or(0);
            let still = !void
                && moved.block < held
                && self.entries.get(entry).copied() == Some(moved.from)
                && rows.get(offset).copied() == Some(1)
                && holders == 1;
            if !still {
                self.give_back_block(moved.to);
                continue;
            }
            if let Some(cell) = self.entries.get_mut(entry) {
                *cell = moved.to;
            }
            if let Some(count) = self.store_refs.get_mut(offset) {
                *count = 0;
            }
            if let Some(count) = self.holder_count_mut(moved.to) {
                *count = 1;
            }
            self.give_back_block(moved.from);
            committed.push(moved);
        }
        let _tail = self.fill_tail(region, held)?;
        let row = MappedRow {
            at: self.row_offset_bytes(region)?,
            row: (!committed.is_empty())
                .then(|| self.row_le_bytes(region))
                .transpose()?,
            region,
        };
        Ok((row, committed))
    }

    /// **Cancels a planned sink or rise**: its destination slots go back to their free list; the
    /// row was never changed.
    pub fn cancel_shift(&mut self, plan: PlannedShift) {
        for (moved, _) in self.take_shift(plan.id) {
            self.unmark_shift(moved.from, plan.id);
            self.give_back_block(moved.to);
        }
    }

    /// **Ends a planned sink or rise whose copies may still write its destination slots** (a copy
    /// queue lost without a certain retirement, ADR-0032): the row keeps the slots it names, and
    /// the destinations stay out of their free list for the table's life.
    pub fn abandon_shift(&mut self, plan: PlannedShift) {
        for (moved, _) in self.take_shift(plan.id) {
            self.unmark_shift(moved.from, plan.id);
        }
    }

    /// **How many sinks and rises are planned and not yet ended.**
    #[must_use]
    pub fn planned_shifts(&self) -> usize {
        self.deep.as_ref().map_or(0, |shifts| shifts.plans.len())
    }

    /// Whether a sink or a rise is planned for store slot `slot`.
    fn is_shift_planned(&self, slot: u32) -> bool {
        self.deep
            .as_ref()
            .is_some_and(|shifts| shifts.planned.contains_key(&slot))
    }

    /// **Voids the planned sink or rise of slot `slot`** (its row stopped mapping it, or its last
    /// holder went): the move gives its destination back at its plan's end.
    fn void_shift(&mut self, slot: u32) {
        let Some(shifts) = self.deep.as_mut() else {
            return;
        };
        let Some(id) = shifts.planned.remove(&slot) else {
            return;
        };
        if let Some((_, moves)) = shifts.plans.iter_mut().find(|(plan, _)| *plan == id)
            && let Some((_, void)) = moves.iter_mut().find(|(moved, _)| moved.from == slot)
        {
            *void = true;
        }
    }

    /// Clears slot `slot`'s mark where shift `id` holds it.
    fn unmark_shift(&mut self, slot: u32, id: u64) {
        if let Some(shifts) = self.deep.as_mut()
            && shifts.planned.get(&slot) == Some(&id)
        {
            shifts.planned.remove(&slot);
        }
    }

    /// Removes shift `id`'s moves, if the table holds them.
    fn take_shift(&mut self, id: u64) -> Vec<(ShiftedBlock, bool)> {
        let Some(shifts) = self.deep.as_mut() else {
            return Vec::new();
        };
        match shifts.plans.iter().position(|(plan, _)| *plan == id) {
            Some(at) => shifts.plans.remove(at).1,
            None => Vec::new(),
        }
    }

    /// **Moves up to `count` of a region's oldest blocks from the card into the host store**: the
    /// region's own (one holder), unfrozen, on-card blocks below block `before` (the first block the
    /// step about to run writes into: the blocks a step writes stay on the card), lowest index first,
    /// each given the lowest free store slot. The card blocks go back to the free list. Answers the
    /// row to send and each move ([`SpilledBlock`]), in index order; fewer than
    /// `count` is everything the region can spill. **The caller copies every attention layer's keys
    /// and values of each card block into its store slot before any step writes a freed block.**
    /// Refused on a table without a store; nothing moves on a refusal.
    pub fn spill(&mut self, region: usize, count: usize, before: usize) -> CapacityResult<Spilled> {
        if self.store_slots == 0 {
            return Err(CapacityRefusal::SharingUnsupported);
        }
        let rows = self.spill_frozen.then(|| self.row_holders());
        self.spill_with(region, count, before, rows.as_deref())
    }

    /// [`Self::spill`] over the row holders `rows` counted once by the caller ([`Self::row_holders`], `None` where
    /// frozen blocks do not spill): a spill moves a block between this row's entries alone, so the counts of every
    /// block still on the card hold across the regions of one [`Self::spill_in_order`].
    fn spill_with(
        &mut self,
        region: usize,
        count: usize,
        before: usize,
        rows: Option<&[u32]>,
    ) -> CapacityResult<Spilled> {
        let index = self.geometry.region(region)?.index();
        if self.live_ring(index) {
            return Err(CapacityRefusal::RingOnCard { region: index });
        }
        let held = self.filled.get(index).copied().unwrap_or(0);
        let frozen = self.frozen.get(index).copied().unwrap_or(0);
        if self.store_unordered {
            self.store_free.sort_unstable_by(|a, b| b.cmp(a));
            self.store_unordered = false;
        }
        let mut moves = Vec::new();
        let first = if self.spill_frozen { 0 } else { frozen };
        for block in first..before.min(held) {
            if moves.len() == count || self.store_free() == 0 {
                break;
            }
            let entry = self.entry_index(region, block)?;
            let physical = self.entries.get(entry).copied().unwrap_or(UNMAPPED);
            if !self.spills(physical, block >= frozen, rows) {
                continue;
            }
            let Some(slot) = self.take_store_slot() else {
                break;
            };
            if let Some(cell) = self.entries.get_mut(entry) {
                *cell = slot;
            }
            // every holder moves with the block: this row, and the prefix handles a frozen block has
            let holders = self
                .refs
                .get_mut(physical as usize)
                .map_or(1, std::mem::take);
            if let Some(count) = self.holder_count_mut(slot) {
                *count = holders;
            }
            if holders > 1 {
                self.note_renamed(physical, slot);
            }
            self.void_mirror(physical);
            self.free.push(physical);
            self.free_unordered = true;
            moves.push(SpilledBlock {
                block,
                card: physical,
                store: slot,
            });
        }
        let _tail = self.fill_tail(region, held)?;
        let row = MappedRow {
            at: self.row_offset_bytes(region)?,
            row: (!moves.is_empty())
                .then(|| self.row_le_bytes(region))
                .transpose()?,
            region: index,
        };
        Ok((row, moves))
    }

    /// **Whether card block `physical` of a row may spill**: on the card, held, and either the row's own unfrozen block
    /// with one holder, or (where [`Self::spill_frozen_blocks`] is on, `rows` the row holders of every card block) a
    /// block no other row maps, whatever prefix handles hold it beside the row.
    fn spills(&self, physical: u32, unfrozen: bool, rows: Option<&[u32]>) -> bool {
        if physical == UNMAPPED
            || self.is_store(physical)
            || self.is_planned(physical)
            || (physical as usize) < self.spill_floor
        {
            return false;
        }
        let holders = self.refs.get(physical as usize).copied().unwrap_or(0);
        if unfrozen && holders == 1 {
            return true;
        }
        holders >= 1 && rows.is_some_and(|rows| rows.get(physical as usize).copied() == Some(1))
    }

    /// **How many rows map each card block** (prefix handles not counted), one count a card block.
    fn row_holders(&self) -> Vec<u32> {
        let mut rows = vec![0_u32; self.refs.len()];
        for (region, held) in self.filled.iter().enumerate() {
            for block in 0..*held {
                if let Ok(index) = self.entry_index(region, block)
                    && let Some(&physical) = self.entries.get(index)
                    && let Some(count) = rows.get_mut(physical as usize)
                {
                    *count = count.saturating_add(1);
                }
            }
        }
        rows
    }

    /// **How many blocks spills of `regions` (each `(region, before)`) would move now**, the store's room aside: the
    /// blocks [`Self::spill`] picks of each, summed, the row holders counted once for the whole call.
    pub fn spillable(&self, regions: &[(usize, usize)]) -> CapacityResult<usize> {
        let rows = self.spill_frozen.then(|| self.row_holders());
        let mut count = 0;
        for &(region, before) in regions {
            let index = self.geometry.region(region)?.index();
            if self.live_ring(index) {
                continue;
            }
            let held = self.filled.get(index).copied().unwrap_or(0);
            let frozen = self.frozen.get(index).copied().unwrap_or(0);
            let first = if self.spill_frozen { 0 } else { frozen };
            for block in first..before.min(held) {
                let physical = self
                    .entries
                    .get(self.entry_index(region, block)?)
                    .copied()
                    .unwrap_or(UNMAPPED);
                if self.spills(physical, block >= frozen, rows.as_deref()) {
                    count += 1;
                }
            }
        }
        Ok(count)
    }

    /// **Plans a spill of up to `count` of a region's oldest blocks into the host store, moving
    /// nothing yet** (the first phase of a spill whose copies run beside the steps): the blocks
    /// [`Self::spill`] would pick (the region's own unfrozen on-card blocks below block `before`, or
    /// frozen ones one row alone maps where [`Self::spill_frozen_blocks`] is on; none another plan
    /// holds), lowest index first, each given the lowest free store slot. The store slots are
    /// reserved and the card blocks held: the row still names the card blocks, so every pass reads
    /// them in place and [`Self::free_blocks`] is unchanged, while no spill, plan, relocation or
    /// renumbering takes them. **The caller copies every attention layer's keys and values of each
    /// card block into its store slot, then commits ([`Self::commit_spill`]) or cancels
    /// ([`Self::cancel_spill`]).** A release or truncation of a planned block before the commit
    /// voids that move (its slot goes back at the end), so a commit never names bytes copied from a
    /// block the row no longer holds. Refused on a table without a store; nothing moves on a
    /// refusal; an empty plan is answered where nothing can spill.
    pub fn plan_spill(
        &mut self,
        region: usize,
        count: usize,
        before: usize,
    ) -> CapacityResult<PlannedSpill> {
        if self.store_slots == 0 {
            return Err(CapacityRefusal::SharingUnsupported);
        }
        let rows = self.spill_frozen.then(|| self.row_holders());
        self.plan_with(region, count, before, rows.as_deref())
    }

    /// **[`Self::plan_spill`] over several regions in the order given** (least recently used first,
    /// each with its own keep tail, as [`Self::spill_in_order`] visits them), up to `count` blocks in
    /// all: one plan a region that has a move. Refused on a table without a store and for a region
    /// the table does not hold, before anything is planned.
    pub fn plan_spill_in_order(
        &mut self,
        regions: &[(usize, usize)],
        count: usize,
    ) -> CapacityResult<Vec<PlannedSpill>> {
        if self.store_slots == 0 {
            return Err(CapacityRefusal::SharingUnsupported);
        }
        for &(region, _) in regions {
            self.geometry.region(region)?;
        }
        let rows = self.spill_frozen.then(|| self.row_holders());
        let mut plans = Vec::new();
        let mut planned = 0;
        for &(region, before) in regions {
            if planned == count || self.store_free() == 0 {
                break;
            }
            if self.live_ring(region) {
                continue;
            }
            let plan = self.plan_with(region, count - planned, before, rows.as_deref())?;
            if plan.is_empty() {
                self.cancel_spill(plan);
            } else {
                planned += plan.moves.len();
                plans.push(plan);
            }
        }
        Ok(plans)
    }

    /// **The region a plan of blocks no row maps names** ([`Self::plan_handle_spill`]): no region of
    /// any geometry.
    pub const NO_REGION: usize = usize::MAX;

    /// **Plans a spill of up to `count` of `blocks` that only prefix handles hold** (a cached prefix
    /// whose seat is gone): each card block of the list, in its order, that is held (by handles alone:
    /// no row maps it), not in the store, not planned already and with no write-through copy (one is
    /// committed by [`Self::commit_mirrors`], or lands as the copy it is), given the lowest free store slot.
    /// The plan names [`Self::NO_REGION`]; its commit ([`Self::commit_spill`]) moves every holder to
    /// the slot and names the move in [`Self::take_renamed`] (the handles naming the card block name
    /// the slot), and a block a row came to map by then, or that every holder gave back, is no move.
    /// **The caller copies each card block into its slot before the commit.** Refused on a table
    /// without a store and where frozen blocks do not spill ([`Self::spill_frozen_blocks`]: the
    /// backend renames no handle's list); an empty plan where nothing can move.
    pub fn plan_handle_spill(
        &mut self,
        blocks: &[u32],
        count: usize,
    ) -> CapacityResult<PlannedSpill> {
        // a prefix's blocks are frozen: they move only where the backend renames its handles' lists
        if self.store_slots == 0 || !self.spill_frozen {
            return Err(CapacityRefusal::SharingUnsupported);
        }
        let rows = self.row_holders();
        if self.store_unordered {
            self.store_free.sort_unstable_by(|a, b| b.cmp(a));
            self.store_unordered = false;
        }
        let total = self.refs.len();
        let spills = self.spills.get_or_insert_with(Box::default);
        if spills.planned.len() < total {
            spills.planned.resize(total, 0);
        }
        spills.last += 1;
        let id = spills.last;
        let mut moves = Vec::new();
        for (index, &physical) in blocks.iter().enumerate() {
            if moves.len() == count || self.store_free() == 0 {
                break;
            }
            let at = physical as usize;
            let movable = !self.is_store(physical)
                && !self.is_planned(physical)
                && !self.is_mirrored(physical)
                && self.refs.get(at).is_some_and(|holders| *holders > 0)
                && rows.get(at).copied() == Some(0);
            if !movable {
                continue;
            }
            let Some(slot) = self.take_store_slot() else {
                break;
            };
            if let Some(mark) = self
                .spills
                .as_mut()
                .and_then(|spills| spills.planned.get_mut(at))
            {
                *mark = id;
            }
            moves.push(SpilledBlock {
                block: index,
                card: physical,
                store: slot,
            });
        }
        if !moves.is_empty()
            && let Some(spills) = self.spills.as_mut()
        {
            spills.plans.push(SpillPlan {
                id,
                region: Self::NO_REGION,
                moves: moves.iter().map(|moved| (*moved, false)).collect(),
            });
        }
        Ok(PlannedSpill {
            id,
            region: Self::NO_REGION,
            moves,
        })
    }

    /// [`Self::plan_spill`] over the row holders `rows` counted once by the caller.
    fn plan_with(
        &mut self,
        region: usize,
        count: usize,
        before: usize,
        rows: Option<&[u32]>,
    ) -> CapacityResult<PlannedSpill> {
        let index = self.geometry.region(region)?.index();
        if self.live_ring(index) {
            return Err(CapacityRefusal::RingOnCard { region: index });
        }
        let held = self.filled.get(index).copied().unwrap_or(0);
        let frozen = self.frozen.get(index).copied().unwrap_or(0);
        if self.store_unordered {
            self.store_free.sort_unstable_by(|a, b| b.cmp(a));
            self.store_unordered = false;
        }
        let blocks = self.refs.len();
        let spills = self.spills.get_or_insert_with(Box::default);
        if spills.planned.len() < blocks {
            spills.planned.resize(blocks, 0);
        }
        spills.last += 1;
        let id = spills.last;
        let mut moves = Vec::new();
        let first = if self.spill_frozen { 0 } else { frozen };
        for block in first..before.min(held) {
            if moves.len() == count || self.store_free() == 0 {
                break;
            }
            let physical = self
                .entries
                .get(self.entry_index(region, block)?)
                .copied()
                .unwrap_or(UNMAPPED);
            if !self.spills(physical, block >= frozen, rows) {
                continue;
            }
            let Some(slot) = self.take_store_slot() else {
                break;
            };
            if let Some(mark) = self
                .spills
                .as_mut()
                .and_then(|spills| spills.planned.get_mut(physical as usize))
            {
                *mark = id;
            }
            moves.push(SpilledBlock {
                block,
                card: physical,
                store: slot,
            });
        }
        if !moves.is_empty()
            && let Some(spills) = self.spills.as_mut()
        {
            spills.plans.push(SpillPlan {
                id,
                region: index,
                moves: moves.iter().map(|moved| (*moved, false)).collect(),
            });
        }
        Ok(PlannedSpill {
            id,
            region: index,
            moves,
        })
    }

    /// **Commits a planned spill whose copies landed**: each move not voided whose block the row
    /// still maps at its index and that may still spill (no other row came to map it) renames its
    /// row entry to the store slot, every holder moving with it (a frozen block's handles named by
    /// [`Self::take_renamed`]), and frees its card block; every other move gives its store slot back.
    /// Answers the row to send and the moves committed, as [`Self::spill`] does. **The caller sends
    /// the row before any pass reads it, and no step writes a freed block before then.**
    pub fn commit_spill(&mut self, plan: PlannedSpill) -> CapacityResult<Spilled> {
        if plan.region == Self::NO_REGION {
            return Ok(self.commit_handle_spill(plan));
        }
        if plan.region == Self::MIRROR_REGION {
            return Ok(self.commit_mirror_plan(plan));
        }
        // every index the commit reads is checked before anything moves: a refusal cancels the whole
        // plan (each slot back, each block the row's), never part of it
        let moves = self
            .spills
            .as_ref()
            .and_then(|spills| spills.plans.iter().find(|record| record.id == plan.id))
            .map(|record| {
                record
                    .moves
                    .iter()
                    .map(|(moved, _)| moved.block)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        if let Err(refusal) = self.admit_commit(plan.region, &moves) {
            self.cancel_spill(plan);
            return Err(refusal);
        }
        let record = self.take_plan(plan.id);
        let region = plan.region;
        let rows = self.spill_frozen.then(|| self.row_holders());
        let held = self.filled.get(region).copied().unwrap_or(0);
        let frozen = self.frozen.get(region).copied().unwrap_or(0);
        let mut committed = Vec::new();
        for (moved, void) in record.map(|record| record.moves).unwrap_or_default() {
            self.unmark(moved.card, plan.id);
            let entry = self.entry_index(region, moved.block)?;
            let still = !void
                && moved.block < held
                && self.entries.get(entry).copied() == Some(moved.card)
                && self.spills(moved.card, moved.block >= frozen, rows.as_deref());
            if !still {
                self.store_free.push(moved.store);
                self.store_unordered = true;
                continue;
            }
            if let Some(cell) = self.entries.get_mut(entry) {
                *cell = moved.store;
            }
            let holders = self
                .refs
                .get_mut(moved.card as usize)
                .map_or(1, std::mem::take);
            if let Some(count) = self.holder_count_mut(moved.store) {
                *count = holders;
            }
            if holders > 1 {
                self.note_renamed(moved.card, moved.store);
            }
            self.void_mirror(moved.card);
            self.free.push(moved.card);
            self.free_unordered = true;
            committed.push(moved);
        }
        let _tail = self.fill_tail(region, held)?;
        let row = MappedRow {
            at: self.row_offset_bytes(region)?,
            row: (!committed.is_empty())
                .then(|| self.row_le_bytes(region))
                .transpose()?,
            region,
        };
        Ok((row, committed))
    }

    /// **[`Self::commit_spill`] of a plan of blocks only handles hold**: each move not voided whose
    /// block no row maps and some handle still holds takes every holder to its slot (named in
    /// [`Self::take_renamed`]) and frees the card block; every other move gives its slot back. The
    /// row answered names no region and carries nothing to send.
    fn commit_handle_spill(&mut self, plan: PlannedSpill) -> Spilled {
        let record = self.take_plan(plan.id);
        let rows = self.row_holders();
        let mut committed = Vec::new();
        for (moved, void) in record.map(|record| record.moves).unwrap_or_default() {
            self.unmark(moved.card, plan.id);
            let at = moved.card as usize;
            let still = !void
                && rows.get(at).copied() == Some(0)
                && self.refs.get(at).is_some_and(|holders| *holders > 0);
            if !still {
                self.store_free.push(moved.store);
                self.store_unordered = true;
                continue;
            }
            let holders = self.refs.get_mut(at).map_or(0, std::mem::take);
            if let Some(count) = self.holder_count_mut(moved.store) {
                *count = holders;
            }
            self.note_renamed(moved.card, moved.store);
            self.void_mirror(moved.card);
            self.free.push(moved.card);
            self.free_unordered = true;
            committed.push(moved);
        }
        (MappedRow::sent(0, None, Self::NO_REGION), committed)
    }

    /// **Cancels a planned spill**: its store slots go back to the store and its card blocks are the
    /// row's as they were (the row was never changed). Nothing else of the table moves. A write-through
    /// plan's card blocks have no copy any more.
    pub fn cancel_spill(&mut self, plan: PlannedSpill) {
        if plan.region == Self::MIRROR_REGION {
            self.end_mirror_plan(&plan, true);
            return;
        }
        for (moved, _) in self
            .take_plan(plan.id)
            .map(|record| record.moves)
            .unwrap_or_default()
        {
            self.unmark(moved.card, plan.id);
            self.store_free.push(moved.store);
            self.store_unordered = true;
        }
    }

    /// **Ends a planned spill whose copies may still write its store slots** (a copy queue lost
    /// without a certain retirement, ADR-0032): its card blocks are the row's as they were (the
    /// copies only read them), and its store slots stay reserved for the table's life, never handed
    /// out again, since a copy may still write them.
    pub fn abandon_spill(&mut self, plan: PlannedSpill) {
        if plan.region == Self::MIRROR_REGION {
            self.end_mirror_plan(&plan, false);
            return;
        }
        for (moved, _) in self
            .take_plan(plan.id)
            .map(|record| record.moves)
            .unwrap_or_default()
        {
            self.unmark(moved.card, plan.id);
        }
    }

    /// **The card blocks planned spills hold and will free at their commits** (moves not voided):
    /// room a commit gives, not free now.
    #[must_use]
    pub fn held_by_spills(&self) -> usize {
        self.spills.as_ref().map_or(0, |spills| {
            spills
                .plans
                .iter()
                .map(|plan| plan.moves.iter().filter(|(_, void)| !void).count())
                .sum()
        })
    }

    /// **The card blocks one planned spill holds and will free at its commit** (its moves not voided):
    /// [`Self::held_by_spills`] of `plan` alone, so a caller can tell its plans apart by what asked
    /// for them (ABI 62's `leaving`); zero for a plan the table no longer holds. A write-through plan
    /// ([`Self::plan_handle_mirror`]) answers the card blocks its commit would free, which
    /// [`Self::held_by_spills`] never counts.
    #[must_use]
    pub fn held_by_spill(&self, plan: &PlannedSpill) -> usize {
        if plan.region == Self::MIRROR_REGION {
            return self.held_by_mirror(plan);
        }
        self.spills
            .as_ref()
            .and_then(|spills| spills.plans.iter().find(|held| held.id == plan.id))
            .map_or(0, |held| {
                held.moves.iter().filter(|(_, void)| !void).count()
            })
    }

    /// **How many spills are planned and not yet ended.**
    #[must_use]
    pub fn planned_spills(&self) -> usize {
        self.spills.as_ref().map_or(0, |spills| spills.plans.len())
    }

    /// Whether card block `physical` is a move of a planned spill.
    fn is_planned(&self, physical: u32) -> bool {
        self.spills.as_ref().is_some_and(|spills| {
            spills
                .planned
                .get(physical as usize)
                .is_some_and(|plan| *plan != 0)
        })
    }

    /// **Voids the planned move of card block `physical`** (its row stopped mapping it): the move
    /// gives its store slot back at its plan's end, and the block is no plan's any more.
    fn void_planned(&mut self, physical: u32) {
        // a store slot is no spill's (spills move card blocks) but may be a fill's, a sink's or a rise's
        if self.is_store(physical) {
            self.void_fill(physical);
            self.void_shift(physical);
            return;
        }
        let Some(spills) = self.spills.as_mut() else {
            return;
        };
        let Some(mark) = spills.planned.get_mut(physical as usize) else {
            return;
        };
        let id = std::mem::take(mark);
        if id == 0 {
            return;
        }
        if let Some(plan) = spills.plans.iter_mut().find(|plan| plan.id == id)
            && let Some((_, void)) = plan
                .moves
                .iter_mut()
                .find(|(moved, _)| moved.card == physical)
        {
            *void = true;
        }
    }

    /// Clears card block `physical`'s mark where plan `id` holds it.
    fn unmark(&mut self, physical: u32, id: u64) {
        if let Some(mark) = self
            .spills
            .as_mut()
            .and_then(|spills| spills.planned.get_mut(physical as usize))
            && *mark == id
        {
            *mark = 0;
        }
    }

    /// Removes plan `id`'s record, if the table holds it.
    fn take_plan(&mut self, id: u64) -> Option<SpillPlan> {
        let spills = self.spills.as_mut()?;
        let at = spills.plans.iter().position(|plan| plan.id == id)?;
        Some(spills.plans.remove(at))
    }

    /// **Plans a fill of up to `count` of a region's store slots back onto the card** (the reverse of
    /// [`Self::plan_spill`]): the slots the region's row maps that no other row maps (prefix handles
    /// may hold them beside it only where [`Self::spill_frozen_blocks`] is on, so the backend renames
    /// their lists), not planned already, **chosen newest block first** (a decode re-reads its newest
    /// positions most: where the room is short the oldest stay in the store), then given the lowest
    /// free card blocks below the limit in block order (a run of slots lands on a run of card blocks,
    /// one copy a run), taken off the free list. **A fill never takes the room the promises still map**: it stops while the free blocks
    /// are no more than [`Self::fill_keeps`], so a promised region never has to spill for a
    /// block a fill took. The row is unchanged: every pass reads the slots in place until the commit.
    /// Refused on a table without a store; an empty plan where nothing can move or no card block is
    /// free past the promises.
    pub fn plan_fill(&mut self, region: usize, count: usize) -> CapacityResult<PlannedFill> {
        if self.store_slots == 0 {
            return Err(CapacityRefusal::SharingUnsupported);
        }
        let index = self.geometry.region(region)?.index();
        let held = self.filled.get(index).copied().unwrap_or(0);
        let rows = self.store_row_holders();
        let fills = self.fills.get_or_insert_with(Box::default);
        fills.last += 1;
        let id = fills.last;
        // the blocks chosen newest first, as many as the card's free blocks past the promises allow
        let room = self
            .free_blocks()
            .saturating_sub(self.fill_keeps(index))
            .min(count);
        let mut chosen = Vec::new();
        for block in (0..held).rev() {
            if chosen.len() == room {
                break;
            }
            let slot = self
                .entries
                .get(self.entry_index(region, block)?)
                .copied()
                .unwrap_or(UNMAPPED);
            // (a deep slot rises into the store first; a slot a sink is moving stays where its plan put it)
            if !self.is_store(slot)
                || self.is_deep(slot)
                || self.is_fill_planned(slot)
                || self.is_shift_planned(slot)
            {
                continue;
            }
            let offset = (slot - self.store_base) as usize;
            let holders = self.store_refs.get(offset).copied().unwrap_or(0);
            if rows.get(offset).copied() != Some(1) || (holders > 1 && !self.spill_frozen) {
                continue;
            }
            chosen.push((block, slot));
        }
        // the card blocks handed out in block order, lowest first, so a run of slots a spill wrote in
        // order lands on a run of card blocks (one copy a run, not a block)
        chosen.reverse();
        let mut moves = Vec::with_capacity(chosen.len());
        for (block, slot) in chosen {
            let Some(card) = self.lowest_free() else {
                break;
            };
            if let Some(fills) = self.fills.as_mut() {
                fills.planned.insert(slot, id);
            }
            moves.push(SpilledBlock {
                block,
                card,
                store: slot,
            });
        }
        if !moves.is_empty()
            && let Some(fills) = self.fills.as_mut()
        {
            fills.plans.push(SpillPlan {
                id,
                region: index,
                moves: moves.iter().map(|moved| (*moved, false)).collect(),
            });
        }
        Ok(PlannedFill {
            id,
            region: index,
            moves,
        })
    }

    /// **What a step of `region` that begins at `positions` would write below the card** (ADR-0069
    /// amendment of 2026-11-25, decision 1: no pass writes a block below the card): of the blocks
    /// the region holds from the one `positions` lies in, which its row maps to a store slot,
    /// shallow or deep, and which are card blocks a planned spill holds (they would be below the
    /// card at that spill's commit, with the bytes of before the write). Nothing for a region that
    /// holds no more than `positions`' own blocks, so for every step of a seat that cannot rewind
    /// (it steps where it stands) and for a table without a store.
    ///
    /// **A deep slot the step begins inside is named like a shallow one**: what fills it back
    /// ([`Self::plan_fill_for_write`]) plans nothing for it, so the caller raises the region's
    /// deep slots first ([`Self::plan_rise`]).
    pub fn writes_below_the_card(
        &self,
        region: usize,
        positions: usize,
    ) -> CapacityResult<WritesBelow> {
        let index = self.geometry.region(region)?.index();
        let held = self.filled.get(index).copied().unwrap_or(0);
        let block_positions = self.geometry.block_positions();
        let first = positions / block_positions;
        let inside = !positions.is_multiple_of(block_positions);
        let mut below = WritesBelow::default();
        for block in first..held {
            let entry = self.entry_index(region, block)?;
            let Some(&slot) = self.entries.get(entry) else {
                continue;
            };
            if !self.is_store(slot) {
                if slot != UNMAPPED && self.is_planned(slot) {
                    below.leaving += 1;
                }
                continue;
            }
            if inside && block == first {
                below.inside = Some(block);
            } else {
                below.past += 1;
            }
        }
        Ok(below)
    }

    /// **Plans the fill of one block a step is about to write** (decision 2 of the same
    /// amendment: the block a rewinding seat's step begins inside comes back before the pass): as
    /// [`Self::plan_fill`] for `block` of `region` alone, and **ahead of the promises' floor**
    /// ([`Self::fill_keeps`] is not kept: the block is one the seat already holds and its step
    /// cannot run without, where a fill ahead of need is a convenience), given the lowest free
    /// card block. An empty plan where the block is not a shallow slot its row alone maps (a deep
    /// slot rises first, [`Self::plan_rise`]), a fill or a sink already holds it, or no card
    /// block is free (the caller's room road spills one). Refused on a table without a store.
    pub fn plan_fill_for_write(
        &mut self,
        region: usize,
        block: usize,
    ) -> CapacityResult<PlannedFill> {
        if self.store_slots == 0 {
            return Err(CapacityRefusal::SharingUnsupported);
        }
        let index = self.geometry.region(region)?.index();
        let held = self.filled.get(index).copied().unwrap_or(0);
        let rows = self.store_row_holders();
        let fills = self.fills.get_or_insert_with(Box::default);
        fills.last += 1;
        let id = fills.last;
        let slot = if block < held {
            self.entries
                .get(self.entry_index(region, block)?)
                .copied()
                .unwrap_or(UNMAPPED)
        } else {
            UNMAPPED
        };
        let movable = self.is_store(slot)
            && !self.is_deep(slot)
            && !self.is_fill_planned(slot)
            && !self.is_shift_planned(slot)
            && {
                let offset = (slot - self.store_base) as usize;
                let holders = self.store_refs.get(offset).copied().unwrap_or(0);
                rows.get(offset).copied() == Some(1) && (holders <= 1 || self.spill_frozen)
            };
        let mut moves = Vec::new();
        if movable && let Some(card) = self.lowest_free() {
            if let Some(fills) = self.fills.as_mut() {
                fills.planned.insert(slot, id);
                fills.plans.push(SpillPlan {
                    id,
                    region: index,
                    moves: vec![(
                        SpilledBlock {
                            block,
                            card,
                            store: slot,
                        },
                        false,
                    )],
                });
            }
            moves.push(SpilledBlock {
                block,
                card,
                store: slot,
            });
        }
        Ok(PlannedFill {
            id,
            region: index,
            moves,
        })
    }

    /// **Whether a planned fill holds the slot `block` of `region` is mapped to** (the write a
    /// step waits for is on its way).
    pub fn fill_planned_of(&self, region: usize, block: usize) -> CapacityResult<bool> {
        let entry = self.entry_index(region, block)?;
        Ok(self
            .entries
            .get(entry)
            .is_some_and(|slot| self.is_store(*slot) && self.is_fill_planned(*slot)))
    }

    /// **Commits a planned fill whose copies landed**: each move not voided whose slot the row still
    /// maps at its index, no other row maps and some holder still holds renames its row entry to the
    /// card block, every holder moving with it (prefix handles naming the slot named by
    /// [`Self::take_renamed`]), and gives the slot back to the store; every other move gives its card
    /// block back to the free list. Answers the row to send and the moves committed. **The caller
    /// sends the row before any pass reads it.**
    pub fn commit_fill(&mut self, plan: PlannedFill) -> CapacityResult<Spilled> {
        // every index the commit reads is checked before anything moves (as `commit_spill`)
        let moves = self
            .fills
            .as_ref()
            .and_then(|fills| fills.plans.iter().find(|record| record.id == plan.id))
            .map(|record| {
                record
                    .moves
                    .iter()
                    .map(|(moved, _)| moved.block)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        if let Err(refusal) = self.admit_commit(plan.region, &moves) {
            self.cancel_fill(plan);
            return Err(refusal);
        }
        let record = self.take_fill(plan.id);
        let region = plan.region;
        let held = self.filled.get(region).copied().unwrap_or(0);
        let rows = self.store_row_holders();
        let mut committed = Vec::new();
        for (moved, void) in record.map(|record| record.moves).unwrap_or_default() {
            self.unmark_fill(moved.store, plan.id);
            let entry = self.entry_index(region, moved.block)?;
            let offset = (moved.store - self.store_base) as usize;
            let holders = self.store_refs.get(offset).copied().unwrap_or(0);
            let still = !void
                && moved.block < held
                && self.entries.get(entry).copied() == Some(moved.store)
                && rows.get(offset).copied() == Some(1)
                && holders > 0;
            if !still {
                self.free.push(moved.card);
                self.free_unordered = true;
                continue;
            }
            if let Some(cell) = self.entries.get_mut(entry) {
                *cell = moved.card;
            }
            if let Some(count) = self.store_refs.get_mut(offset) {
                *count = 0;
            }
            if let Some(count) = self.refs.get_mut(moved.card as usize) {
                *count = holders;
            }
            if holders > 1 {
                self.note_renamed(moved.store, moved.card);
            }
            self.store_free.push(moved.store);
            self.store_unordered = true;
            committed.push(moved);
        }
        let _tail = self.fill_tail(region, held)?;
        let row = MappedRow {
            at: self.row_offset_bytes(region)?,
            row: (!committed.is_empty())
                .then(|| self.row_le_bytes(region))
                .transpose()?,
            region,
        };
        Ok((row, committed))
    }

    /// **Cancels a planned fill**: its card blocks go back to the free list; the row was never
    /// changed. Nothing else of the table moves.
    pub fn cancel_fill(&mut self, plan: PlannedFill) {
        for (moved, _) in self
            .take_fill(plan.id)
            .map(|record| record.moves)
            .unwrap_or_default()
        {
            self.unmark_fill(moved.store, plan.id);
            self.free.push(moved.card);
            self.free_unordered = true;
        }
    }

    /// **Ends a planned fill whose copies may still write its card blocks** (a copy queue lost without
    /// a certain retirement, ADR-0032): the row keeps its slots, and the card blocks stay out of the
    /// free list for the table's life, since a copy may still write them.
    pub fn abandon_fill(&mut self, plan: PlannedFill) {
        for (moved, _) in self
            .take_fill(plan.id)
            .map(|record| record.moves)
            .unwrap_or_default()
        {
            self.unmark_fill(moved.store, plan.id);
        }
    }

    /// **The card blocks planned fills hold**, off the free list until their plans end (a voided
    /// move's included: its copy may still write the block).
    #[must_use]
    pub fn reserved_by_fills(&self) -> usize {
        self.fills.as_ref().map_or(0, |fills| {
            fills.plans.iter().map(|plan| plan.moves.len()).sum()
        })
    }

    /// **How many fills are planned and not yet ended.**
    #[must_use]
    pub fn planned_fills(&self) -> usize {
        self.fills.as_ref().map_or(0, |fills| fills.plans.len())
    }

    /// **The blocks the regions' promises still map** ([`Self::reserve`]): each promise past what its
    /// region holds, summed. The room a fill must leave the promised regions.
    #[must_use]
    pub fn promised_unmapped(&self) -> usize {
        self.reserved
            .iter()
            .zip(&self.filled)
            .map(|(reserved, filled)| reserved.saturating_sub(*filled))
            .sum()
    }

    /// **The blocks the promises of every region but `regions` still map** ([`Self::promised_unmapped`] less those
    /// regions' own): what a staged seat's step leaves the others, since its own map may take any free block while its
    /// sinks make room.
    #[must_use]
    pub fn promised_unmapped_beside(&self, regions: &[usize]) -> usize {
        self.reserved
            .iter()
            .zip(&self.filled)
            .enumerate()
            .filter(|(index, _)| !regions.contains(index))
            .map(|(_, (reserved, filled))| reserved.saturating_sub(*filled))
            .sum()
    }

    /// **The card blocks the regions' promises still map**, the room a fill must leave:
    /// [`Self::promised_unmapped`] on a table that tiers no region. Beside a tiered region
    /// (decision 9 of the amendment of 2026-11-23) its unmapped promise is the store's first, so
    /// of it only the card's part counts ([`Self::tier_gives`]'s first figure: what its floor
    /// lacks and what the store's free slots cannot take). Counted whole, the tiered request's
    /// promise held every fill back for as long as it was promised (the GB10's review of
    /// 2026-11-24).
    #[must_use]
    pub fn promised_card_unmapped(&self) -> usize {
        let Some(tiered) = self.tiered else {
            return self.promised_unmapped();
        };
        let own = self
            .reserved
            .get(tiered)
            .copied()
            .unwrap_or(0)
            .saturating_sub(self.filled.get(tiered).copied().unwrap_or(0));
        self.promised_unmapped() - own + self.tier_gives().0
    }

    /// **The card blocks a fill of `region` must leave the promises**:
    /// [`Self::promised_card_unmapped`], and for the tiered region's own fill every unmapped
    /// block, its own whole promise among them ([`Self::promised_unmapped`]). **The tiered region
    /// writes each block it still maps on the card** (its newest blocks are the card's, and the
    /// older ones leave for the store as it goes), so a card block its own fill takes is one its
    /// next pass spills again: the GB10's served cell of 2026-11-24, a lone request past the
    /// card, filled 574 blocks back after every pass of its prompt and spilled them for the next
    /// (time to first token 106.6 s against 95.0 s). While it has more to write than the card has
    /// free, its writes supply its floor and nothing fills; once what it still maps is small (a
    /// decode's quantum), its fill takes the free blocks past it, newest block first. **What it
    /// still writes is its unmapped promise, or less where its device said how far its request
    /// writes** ([`Self::bound_the_tiered_writes`]: a promise of the whole window is not a
    /// request's writes). For another region's fill only the card's part of its promise counts,
    /// as before.
    #[must_use]
    pub fn fill_keeps(&self, region: usize) -> usize {
        if self.tiered != Some(region) {
            return self.promised_card_unmapped();
        }
        let held = self.filled.get(region).copied().unwrap_or(0);
        let own = self
            .reserved
            .get(region)
            .copied()
            .unwrap_or(0)
            .saturating_sub(held);
        let writes = own.min(self.tiered_writes.saturating_sub(held));
        self.promised_unmapped() - own + writes
    }

    /// **Whether a commit of `blocks` of `region` reads only indices the table holds**: its row's
    /// offset and every block's entry, checked before a commit moves anything.
    fn admit_commit(&self, region: usize, blocks: &[usize]) -> CapacityResult<()> {
        self.row_offset_bytes(region)?;
        for &block in blocks {
            self.entry_index(region, block)?;
        }
        Ok(())
    }

    /// One past the highest card block a planned fill holds (zero with none).
    fn fill_reach(&self) -> usize {
        self.fills.as_ref().map_or(0, |fills| {
            fills
                .plans
                .iter()
                .flat_map(|plan| plan.moves.iter())
                .map(|(moved, _)| moved.card as usize + 1)
                .max()
                .unwrap_or(0)
        })
    }

    /// Whether store slot `slot` is a move of a planned fill.
    fn is_fill_planned(&self, slot: u32) -> bool {
        self.fills
            .as_ref()
            .is_some_and(|fills| fills.planned.contains_key(&slot))
    }

    /// **Voids the planned fill of store slot `slot`** (its row stopped mapping it, or its last
    /// holder went): the move gives its card block back at its plan's end.
    fn void_fill(&mut self, slot: u32) {
        let Some(fills) = self.fills.as_mut() else {
            return;
        };
        let Some(id) = fills.planned.remove(&slot) else {
            return;
        };
        if let Some(plan) = fills.plans.iter_mut().find(|plan| plan.id == id)
            && let Some((_, void)) = plan.moves.iter_mut().find(|(moved, _)| moved.store == slot)
        {
            *void = true;
        }
    }

    /// Clears store slot `slot`'s mark where fill `id` holds it.
    fn unmark_fill(&mut self, slot: u32, id: u64) {
        if let Some(fills) = self.fills.as_mut()
            && fills.planned.get(&slot) == Some(&id)
        {
            fills.planned.remove(&slot);
        }
    }

    /// Removes fill `id`'s record, if the table holds it.
    fn take_fill(&mut self, id: u64) -> Option<SpillPlan> {
        let fills = self.fills.as_mut()?;
        let at = fills.plans.iter().position(|plan| plan.id == id)?;
        Some(fills.plans.remove(at))
    }

    /// **How many rows map each store slot** (prefix handles not counted), one count a slot.
    fn store_row_holders(&self) -> Vec<u32> {
        let mut rows = vec![0_u32; self.store_slots + self.deep_slots];
        for (region, held) in self.filled.iter().enumerate() {
            for block in 0..*held {
                if let Ok(index) = self.entry_index(region, block)
                    && let Some(&physical) = self.entries.get(index)
                    && self.is_store(physical)
                    && let Some(count) = rows.get_mut((physical - self.store_base) as usize)
                {
                    *count = count.saturating_add(1);
                }
            }
        }
        rows
    }

    /// **Names a move of every holder from `old` to `new`** for [`Self::take_renamed`], composing it
    /// with a move not yet taken that ended at `old` (a block spilled and filled back between two
    /// takes is renamed once, from where the handles last read it).
    ///
    /// **A pending pair from `old` already exists only where `old`'s first content left and its id was
    /// handed out again** (a slot a fill gave back and a spill filled, or a card block a spill freed and
    /// a fill took): the handles naming `old` at the last take mean that first content, which the
    /// pending pair already moves, and the content that came to `old` since is followed by composing.
    /// So the later pair is not named: a caller folding the pairs into one map (the last pair for a
    /// key winning) would rename the first content's handles onto the second's.
    fn note_renamed(&mut self, old: u32, new: u32) {
        let pending = self.renamed.iter().any(|pair| pair.0 == old);
        for pair in &mut self.renamed {
            if pair.1 == old {
                pair.1 = new;
            }
        }
        if !pending {
            self.renamed.push((old, new));
        }
    }

    /// **Lets a spill pick only card blocks at or past `floor`** (zero: every block, the default): a spill on the
    /// host's word aimed at whole extents ([`Self::blocks_past`]) sets it, spills, and sets zero again. A planned
    /// spill's commit reads no floor, so one landing after the floor is lifted commits as planned.
    pub fn spill_from(&mut self, floor: usize) {
        self.spill_floor = floor;
    }

    /// **What lies at or past card block `boundary`**, read for a spill aimed at emptying the extents past it: of the
    /// held card blocks there, those the spills of `regions` (each `(region, before)`, as [`Self::spillable`] reads
    /// them) would pick, split by whether a relocation could move them instead, the other relocatable blocks (one row
    /// alone maps them unfrozen, no plan holds them: [`Self::relocate`]'s rule), the blocks neither road moves, the free
    /// card blocks below `boundary` a relocation can land on, and the seat's blocks below `boundary` its spills would
    /// pick. A scan of the table, nothing moved.
    pub fn blocks_past(
        &self,
        boundary: usize,
        regions: &[(usize, usize)],
    ) -> CapacityResult<BlocksPast> {
        let mut past = BlocksPast::default();
        if self.refs.is_empty() {
            return Ok(past);
        }
        let rows = self.spill_frozen.then(|| self.row_holders());
        let blocks = self.refs.len();
        // the card blocks a row maps past its frozen prefix: the blocks `relocate` finds a holder for
        let mut unfrozen = vec![false; blocks];
        for (region, held) in self.filled.iter().enumerate() {
            let frozen = self.frozen.get(region).copied().unwrap_or(0);
            for block in frozen..*held {
                if let Some(&physical) = self.entries.get(self.entry_index(region, block)?)
                    && let Some(mark) = unfrozen.get_mut(physical as usize)
                {
                    *mark = true;
                }
            }
        }
        let mut seat = vec![false; blocks];
        for &(region, before) in regions {
            let index = self.geometry.region(region)?.index();
            if self.live_ring(index) {
                continue;
            }
            let held = self.filled.get(index).copied().unwrap_or(0);
            let frozen = self.frozen.get(index).copied().unwrap_or(0);
            let first = if self.spill_frozen { 0 } else { frozen };
            for block in first..before.min(held) {
                let physical = self
                    .entries
                    .get(self.entry_index(region, block)?)
                    .copied()
                    .unwrap_or(UNMAPPED);
                if !self.spills(physical, block >= frozen, rows.as_deref()) {
                    continue;
                }
                if (physical as usize) < boundary {
                    past.seat_below += 1;
                } else if let Some(mark) = seat.get_mut(physical as usize) {
                    *mark = true;
                }
            }
        }
        for physical in boundary..self.held_extent().min(blocks) {
            if self.refs.get(physical).copied().unwrap_or(0) == 0 {
                continue;
            }
            let relocatable = self.refs.get(physical).copied() == Some(1)
                && unfrozen.get(physical).copied().unwrap_or(false)
                && !self.is_planned(u32::try_from(physical).unwrap_or(UNMAPPED));
            match (seat.get(physical).copied().unwrap_or(false), relocatable) {
                (true, true) => past.seat_relocatable += 1,
                (true, false) => past.seat_spills += 1,
                (false, true) => past.relocatable += 1,
                (false, false) => past.stuck += 1,
            }
        }
        past.free_below = self
            .free
            .iter()
            .filter(|&&block| (block as usize) < boundary.min(self.limit))
            .count();
        Ok(past)
    }

    /// **Lets a spill move a frozen block one row alone maps** (a published prefix of a seat still prefilling, or an
    /// idle seat's published prefix): every holder moves with it, so the prefix handles naming it must name its store
    /// slot after the spill, which [`Self::take_renamed`] answers. For a backend that renames its handles' lists; a
    /// frozen block is never written, so its bytes are the same wherever it lies.
    pub fn spill_frozen_blocks(&mut self) {
        self.spill_frozen = true;
    }

    /// **Whether a spill may move a published prefix's blocks** ([`Self::spill_frozen_blocks`]): the backend then renames its
    /// handles' lists, so a handle may name store slots.
    #[must_use]
    pub const fn spills_frozen_blocks(&self) -> bool {
        self.spill_frozen
    }

    /// **The blocks spills and fills moved since the last call**, `(old, new)` in the order they moved, taken: the
    /// prefix handles naming `old` name `new` now (a spill's `(card, store)`, a fill's `(store, card)`, a block moved
    /// twice between two calls named once from where the handles last read it).
    pub fn take_renamed(&mut self) -> Vec<(u32, u32)> {
        std::mem::take(&mut self.renamed)
    }

    /// **Moves up to `count` blocks from the card into the host store over several regions, in the
    /// order given** (the plain LRU rule of the one-budget pool's host store): `regions` lists each
    /// region with its own keep tail, `(region, before)`, least recently used first; each region in
    /// turn spills what [`Self::spill`] would spill of it below its `before` (its own, unfrozen,
    /// on-card blocks, lowest index first, each given the lowest free store slot) until `count` blocks
    /// moved or the store is full. **Recency is the backend's**: the order in which it last mapped each
    /// region for a step (a seat's last step, or the last prompt chunk it was handed), oldest first;
    /// the table keeps no clock of its own. Answers each region that moved a block, in the order
    /// visited, with its row to send and its moves ([`Spilled`]); fewer than `count` blocks is
    /// everything the regions can spill. **The caller copies every attention layer's keys and values
    /// of each card block into its store slot before any step writes a freed block, and sends every
    /// row before any pass reads it.** Refused on a table without a store and for a region the table
    /// does not hold, before anything moves; a region refused after others moved (which validation
    /// leaves no cause for) ends the visit with the answers of what moved.
    pub fn spill_in_order(
        &mut self,
        regions: &[(usize, usize)],
        count: usize,
    ) -> CapacityResult<Vec<Spilled>> {
        if self.store_slots == 0 {
            return Err(CapacityRefusal::SharingUnsupported);
        }
        for &(region, _) in regions {
            self.geometry.region(region)?;
        }
        let mut answers = Vec::new();
        let mut moved = 0;
        let rows = self.spill_frozen.then(|| self.row_holders());
        for &(region, before) in regions {
            if moved == count || self.store_free() == 0 {
                break;
            }
            if self.live_ring(region) {
                continue;
            }
            // a region refused after others moved ends the visit with what moved, so no moved row
            // is lost unsent; before any move the refusal is the call's
            let (row, moves) = match self.spill_with(region, count - moved, before, rows.as_deref())
            {
                Ok(spilled) => spilled,
                Err(error) if answers.is_empty() => return Err(error),
                Err(_) => break,
            };
            if !moves.is_empty() {
                moved += moves.len();
                answers.push((row, moves));
            }
        }
        Ok(answers)
    }

    /// **Moves physical block `from` onto the lowest free block below it, where one row is its only
    /// holder** (the memory plan's section 3.4, relocation's first version): the row's entries that
    /// named `from` (its prefix entry and the tail that repeats it) name the new block, the new block
    /// is the row's and `from` goes back to the free list. Answers the moved row (to send) and the
    /// new block, or `None` with nothing changed: a block shared or held by a prefix handle, frozen,
    /// free, past the pool, or no free block below it. The caller copies the block's bytes from
    /// `from` to the new block before any pass reads the row.
    pub fn relocate(&mut self, from: u32) -> CapacityResult<Option<(MappedRow, u32)>> {
        let at = from as usize;
        if self.refs.get(at).copied() != Some(1) || self.is_planned(from) {
            return Ok(None);
        }
        self.order_free();
        let Some(&to) = self.free.last() else {
            return Ok(None);
        };
        if to >= from || (to as usize) >= self.limit {
            return Ok(None);
        }
        // the one row whose mapped, unfrozen prefix names it
        let rows = self.filled.len();
        let mut holder = None;
        for region in 0..rows {
            let filled = self.filled.get(region).copied().unwrap_or(0);
            let frozen = self.frozen.get(region).copied().unwrap_or(0);
            for block in 0..filled {
                if self.entries.get(self.entry_index(region, block)?).copied() == Some(from) {
                    holder = (block >= frozen).then_some(region);
                    break;
                }
            }
            if holder.is_some() {
                break;
            }
        }
        let Some(region) = holder else {
            return Ok(None);
        };
        let _ = self.free.pop();
        let first = self.entry_index(region, 0)?;
        let row_entries = self.row_entries;
        for entry in self
            .entries
            .iter_mut()
            .skip(first)
            .take(row_entries)
            .filter(|entry| **entry == from)
        {
            *entry = to;
        }
        if let Some(count) = self.refs.get_mut(to as usize) {
            *count = 1;
        }
        if let Some(count) = self.refs.get_mut(at) {
            *count = 0;
        }
        self.void_mirror(from);
        self.free.push(from);
        self.free_unordered = true;
        let row = MappedRow {
            at: self.row_offset_bytes(region)?,
            row: Some(self.row_le_bytes(region)?),
            region,
        };
        Ok(Some((row, to)))
    }

    /// **Moves every block held at or past `target` onto the lowest free blocks below it, whoever holds them** (the memory
    /// plan's A12: a pool gives bytes back only past its highest held block, so one cached prefix above the blocks an
    /// eviction freed kept them all from the other models of the device). The held blocks past `target`, lowest first,
    /// take the free blocks below it (and below the limit), lowest first, so a moved run stays in order; every row entry
    /// naming a moved block (its mapped prefix, a frozen part included, and the tail that repeats it) names the new one,
    /// the new block takes every holder the old one had, a prefix handle's included, and the old block is free. Answers
    /// the moves `(from, to)` and the regions whose rows changed (to send), or `None` with nothing changed where those
    /// free blocks are fewer than the held ones past `target`, or a planned spill ([`Self::plan_spill`]) holds one of
    /// them. The caller renumbers every prefix handle naming a moved
    /// block and copies each block's bytes to its new block before any pass reads a moved row; a frozen block's bytes are
    /// copied unchanged, so every holder reads what it read before. One pass over the table, whatever the moves: unlike
    /// [`Self::relocate`], which moves one block one row holds.
    pub fn renumber_below(&mut self, target: usize) -> CapacityResult<Option<Renumbered>> {
        if self.refs.is_empty() {
            return Ok(None);
        }
        // a planned fill's card block at or past `target` is written by its copy: nothing moves past it
        if self.fill_reach() > target {
            return Ok(None);
        }
        let past: Vec<u32> = self
            .refs
            .iter()
            .enumerate()
            .skip(target)
            .filter(|(_, holders)| **holders > 0)
            .map(|(block, _)| {
                u32::try_from(block).map_err(|_| CapacityRefusal::OffsetOverflow { at: block })
            })
            .collect::<CapacityResult<_>>()?;
        if past.is_empty() {
            return Ok(Some((Vec::new(), Vec::new())));
        }
        // a planned spill's block moves only by its commit
        if past.iter().any(|block| self.is_planned(*block)) {
            return Ok(None);
        }
        let bound = target.min(self.limit);
        let mut below: Vec<u32> = self
            .free
            .iter()
            .copied()
            .filter(|block| (*block as usize) < bound)
            .collect();
        if below.len() < past.len() {
            return Ok(None);
        }
        below.sort_unstable();
        let moves: Vec<(u32, u32)> = past.into_iter().zip(below).collect();
        // the new number of every block at or past `target`, `UNMAPPED` for one that does not move
        let mut renamed = vec![UNMAPPED; self.refs.len().saturating_sub(target)];
        for (from, to) in &moves {
            if let Some(slot) = renamed.get_mut(*from as usize - target) {
                *slot = *to;
            }
        }
        let mut regions = Vec::new();
        for region in 0..self.filled.len() {
            let first = self.entry_index(region, 0)?;
            let mut named = false;
            for entry in self.entries.iter_mut().skip(first).take(self.row_entries) {
                if let Some(&to) = (*entry as usize)
                    .checked_sub(target)
                    .and_then(|at| renamed.get(at))
                    && to != UNMAPPED
                {
                    *entry = to;
                    named = true;
                }
            }
            if named {
                regions.push(region);
            }
        }
        let taken: std::collections::BTreeSet<u32> = moves.iter().map(|(_, to)| *to).collect();
        self.free.retain(|block| !taken.contains(block));
        for (from, to) in &moves {
            let holders = self.refs.get_mut(*from as usize).map_or(0, std::mem::take);
            if let Some(count) = self.refs.get_mut(*to as usize) {
                *count = holders;
            }
            self.void_mirror(*from);
            self.free.push(*from);
        }
        self.free_unordered = true;
        Ok(Some((moves, regions)))
    }

    /// **A region's whole row to send** ([`Self::renumber_below`]'s changed regions: the caller sends each once the moved
    /// blocks' bytes are in place): its offset and its bytes as the kernels read them.
    pub fn row_to_send(&self, region: usize) -> CapacityResult<MappedRow> {
        Ok(MappedRow {
            at: self.row_offset_bytes(region)?,
            row: Some(self.row_le_bytes(region)?),
            region,
        })
    }

    /// **Map a region through `positions`, and answer with the row to send if it changed.**
    ///
    /// The whole of what a caller has to do before a dispatch touches a region, in one call that a
    /// test can make. It exists because the version that lived in the engine could not be tested at
    /// all: a critic deleted the mapping and the write-back from `NativePrefillEngine::row_for`,
    /// leaving only the address arithmetic, and **all one hundred and eighty-eight tests passed**.
    /// On hardware every dispatch would then read a row of `UNMAPPED`, an address past the arena
    /// (on AMD a silent read of other memory, no fault); in the suite, nothing. The engine still owns the write — it holds the buffer — but the decision and the
    /// bytes are here, where they can be checked by value.
    ///
    /// The answer carries **both** the offset and what to send, because a caller that computed the
    /// offset itself could be made to skip the mapping and keep the address — a critic did exactly
    /// that with `if false { … }` around the map, and every structural check passed. There is no
    /// address here that did not come from a call that mapped.
    ///
    /// [`MappedRow::to_send`] is `Some` when the row moved and `None` when it did not, which is the
    /// common case and the reason this is not "send the row every token": one more position in a
    /// block the region already holds changes nothing.
    pub fn map_and_row(&mut self, region: usize, positions: usize) -> CapacityResult<MappedRow> {
        let before = self.written_end(region)?;
        let moved = self.map_through(region, positions)?;
        let at = self.row_offset_bytes(region)?;
        let row = if moved {
            Some(self.row_le_bytes_since(region, before)?)
        } else {
            None
        };
        Ok(MappedRow { at, row, region })
    }

    /// **Maps several regions as one** (a seat's lanes, ADR-0069 amendment of 2026-12-05): each `(region, positions)`
    /// as [`Self::map_and_row`], in order, answering each region's row. A refusal cuts every region mapped before it
    /// back to the blocks it held ([`Self::truncate`]) and puts the high-water mark back, so its rows, tails, frozen
    /// heads, holders, promises and free blocks are what they were. **The free list holds the same blocks in another
    /// order** (the cut pushes them back and marks the list unordered): every take sorts an unordered list first
    /// (`lowest_free`, `free_for_run`), so the next map takes the same blocks a table that never saw the refusal would
    /// take. The refusal is the region's own; a cut that fails is answered instead (it never does: each cut ends on a
    /// block boundary the region held).
    pub fn map_and_rows(&mut self, maps: &[(usize, usize)]) -> CapacityResult<Vec<MappedRow>> {
        let high_water = self.high_water;
        let mut held = Vec::with_capacity(maps.len());
        for &(region, _) in maps {
            held.push(self.held(region)?);
        }
        let mut rows = Vec::with_capacity(maps.len());
        for (at, &(region, positions)) in maps.iter().enumerate() {
            match self.map_and_row(region, positions) {
                Ok(row) => rows.push(row),
                Err(refusal) => {
                    let block = self.geometry.block_positions();
                    for (&(back, _), &blocks) in maps.iter().zip(&held).take(at) {
                        self.truncate_counted(back, blocks * block)?;
                    }
                    self.high_water = high_water;
                    return Err(refusal);
                }
            }
        }
        Ok(rows)
    }

    /// **A window of a region's row, starting `first_block` blocks in and covering `blocks` that
    /// the region already holds** — the row a stage reads when its own positions begin at that
    /// block (TF-P02-079: a packed encode's inputs each attend over their own blocks of one seat).
    ///
    /// It maps nothing and sends nothing: the window lies inside the row a [`Self::map_and_row`]
    /// call already mapped and sent, and it is refused unless every block it covers — and the one
    /// after it, which the flash attention reads past its last tile — is part of the region's
    /// mapped prefix or its tail fill. The address is the row's own plus whole entries, computed
    /// here, so no caller does arithmetic on a row.
    pub fn window_row(
        &self,
        region: usize,
        first_block: usize,
        blocks: usize,
    ) -> CapacityResult<MappedRow> {
        let held = self.held(region)?;
        let end = first_block
            .checked_add(blocks)
            .ok_or(CapacityRefusal::OffsetOverflow { at: first_block })?;
        if blocks == 0 || end > held || end >= self.row_entries {
            return Err(CapacityRefusal::OffsetOverflow { at: end });
        }
        let at = first_block
            .checked_mul(4)
            .and_then(|bytes| bytes.checked_add(self.row_offset_bytes(region).ok()?))
            .ok_or(CapacityRefusal::OffsetOverflow { at: first_block })?;
        Ok(MappedRow {
            at,
            row: None,
            region: self.geometry.region(region)?.index(),
        })
    }

    /// **Claim a region through the blocks a copy is about to touch, and answer with where those
    /// blocks physically are.**
    ///
    /// The claim and the copy are **one `blocks`**, and it is here rather than in the caller
    /// because a caller holding both halves can always write a second expression for one of them.
    /// That is not hypothetical: `tenta-backend-amd` had these two lines side by side, a critic
    /// wrote `runs(region, 0..blocks.len())` beside a correct claim, and all one hundred and ninety
    /// of that crate's tests stayed green while every graft landed at its region's beginning. The
    /// pairing had no test because it was a pairing of two calls and only the calls had tests.
    ///
    /// Here it has one: `a_claim_covers_exactly_the_blocks_it_answers_with` reads back both what
    /// the region holds and what the runs name, so a mutation to *either* half makes them disagree.
    ///
    /// `claiming` is false for a copy that only reads — a capture of what a region already holds.
    /// It maps nothing, and a region that was never given those blocks refuses rather than
    /// answering with somebody else's.
    pub fn claim_runs(
        &mut self,
        region: usize,
        blocks: Range<usize>,
        claiming: bool,
    ) -> CapacityResult<ClaimedRuns> {
        // **A copy never writes a frozen block** (ADR-0052): a restore or a graft landing below what a
        // published or attached prefix holds would change bytes another seat reads.
        let frozen = self
            .frozen
            .get(self.geometry.region(region)?.index())
            .copied()
            .unwrap_or(0);
        if claiming && blocks.start < frozen {
            return Err(CapacityRefusal::FrozenBlock {
                region,
                block: blocks.start,
            });
        }
        let mapped = if claiming {
            let through = self.geometry.block_run_positions(blocks.end)?;
            Some(self.map_and_row(region, through)?)
        } else {
            None
        };
        let runs = self.runs(region, blocks)?;
        Ok((mapped, runs))
    }

    /// **Give a region's blocks back to the pool.** Truncation to nothing — see [`Self::truncate`].
    /// Answers whether the row moved, for the same reason [`Self::map_through`] does.
    pub fn release(&mut self, region: usize) -> CapacityResult<bool> {
        Ok(self.truncate_counted(region, 0)?.0 > 0)
    }

    /// **Give back every block a region holds above the one `positions` ends in, keeping the prefix
    /// that is still wanted.** This is what makes the memory a function of what is in flight
    /// rather than of what was ever asked for.
    ///
    /// It takes the number rather than assuming zero because a finished request's region is *not*
    /// dead: `ADR-0009` keeps it so the next turn of the same conversation can reuse its prefix.
    /// What is dead is everything above the prefix the **next** request on that seat will reuse,
    /// and that number is only known when that request opens — so that is where the serving
    /// runtime calls this, with it.
    ///
    /// `positions` is rounded up to the block it ends in: a block is the unit the map deals in and
    /// half a block cannot be given away. Asking to keep more than the region holds keeps
    /// everything and changes nothing — not a refusal, because "keep at most this much" is
    /// satisfied by a region that already holds less.
    ///
    /// **Only the prefix goes back.** Every entry past it repeats a block the prefix already holds,
    /// and pushing those too would put one physical block on the free list once per entry of the
    /// tail — which is how two regions come to be handed the same block. After the prefix shrinks,
    /// the tail follows it down (`fill_tail`), so no entry of the row names a block the region gave
    /// back.
    ///
    /// **Highest first, so the lowest comes off the free list first.** The free list is a stack. The
    /// first version pushed the given-back blocks in ascending order, so the region that grew next —
    /// usually the same seat, re-prefilling the tail it had just dropped — was handed them highest
    /// first, and a run of eight contiguous blocks came back as eight runs of one. A critic measured
    /// it: after `truncate(0, 768)` and `map_through(0, 896)` the region was nine runs, and every
    /// park or restore above 768 positions then paid one copy per run per layer. Pushed in reverse,
    /// the same regrowth gets them back in order.
    ///
    /// Answers how many blocks went back to the pool — counted here, where each one is pushed, so
    /// the engine does not have to infer it from the free list's length before and after. The row
    /// moved exactly when that is more than zero.
    pub fn truncate(&mut self, region: usize, positions: usize) -> CapacityResult<usize> {
        Ok(self.truncate_counted(region, positions)?.1)
    }

    /// **[`Self::truncate`], answering both how many entries of the row were unmapped and how many
    /// blocks reached the free list.** The two are equal until a block is shared (ADR-0052): an
    /// unmapped block another holder still has moves the row and frees nothing.
    ///
    /// **A frozen block is kept whole or given back whole.** Keeping part of one would leave the
    /// region writing into a block another seat reads, so a `positions` that ends inside a frozen
    /// block is refused before anything moves.
    fn truncate_counted(
        &mut self,
        region: usize,
        positions: usize,
    ) -> CapacityResult<(usize, usize)> {
        let index = self.geometry.region(region)?.index();
        let held = self.filled.get(index).copied().unwrap_or(0);
        let block_positions = self.geometry.block_positions();
        let frozen = self.frozen.get(index).copied().unwrap_or(0);
        if !positions.is_multiple_of(block_positions) && positions / block_positions < frozen {
            return Err(CapacityRefusal::FrozenBlock {
                region: index,
                block: positions / block_positions,
            });
        }
        let keep = positions.div_ceil(block_positions).min(held);
        if let Some(slot) = self.frozen.get_mut(index) {
            *slot = frozen.min(keep);
        }
        // **a kept block the cut ends inside is written again** (the positions past the cut): a
        // planned spill of it would commit bytes copied before the rewrite, so its move is void
        if !positions.is_multiple_of(block_positions) && keep > 0 && keep <= held {
            let entry = self.entry_index(region, keep - 1)?;
            if let Some(&physical) = self.entries.get(entry) {
                self.void_planned(physical);
            }
        }
        if keep == held {
            return Ok((0, 0));
        }
        let mut unmapped = 0;
        let mut returned = 0;
        for block in (keep..held).rev() {
            let entry = self.entry_index(region, block)?;
            let Some(slot) = self.entries.get_mut(entry) else {
                continue;
            };
            let physical = std::mem::replace(slot, UNMAPPED);
            if physical == UNMAPPED {
                continue;
            }
            unmapped += 1;
            // a planned spill's block this row no longer maps is no move of the plan any more
            self.void_planned(physical);
            // a store slot goes back to the store only with its last holder (a prefix handle, or a
            // row that attached it, may still hold it)
            if self.is_store(physical) {
                let last = self.holder_count_mut(physical).is_none_or(|count| {
                    *count = count.saturating_sub(1);
                    *count == 0
                });
                if last {
                    self.give_back_block(physical);
                }
                continue;
            }
            match self.refs.get_mut(physical as usize) {
                // A pooled table: the block goes back only when this row was its last holder.
                Some(count) => {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        self.void_mirror(physical);
                        self.free.push(physical);
                        self.free_unordered = true;
                        returned += 1;
                    }
                }
                // An identity table counts no holders; its row is the only one.
                None => {
                    self.free.push(physical);
                    self.free_unordered = true;
                    returned += 1;
                }
            }
        }
        if let Some(slot) = self.filled.get_mut(index) {
            *slot = keep;
        }
        let _tail = self.fill_tail(region, keep)?;
        Ok((unmapped, returned))
    }

    /// **Give back what a region holds above `positions`, and answer with the row to send if it
    /// changed.**
    ///
    /// The other half of [`Self::map_and_row`], and it exists in this shape for the same reason:
    /// giving blocks back moves the row, and there is no address here that did not come from the
    /// call that did it. Answers the row and how many blocks went back, both from the one call.
    pub fn truncate_and_row(
        &mut self,
        region: usize,
        positions: usize,
    ) -> CapacityResult<(MappedRow, usize)> {
        let before = self.written_end(region)?;
        let (unmapped, returned) = self.truncate_counted(region, positions)?;
        let at = self.row_offset_bytes(region)?;
        let row = if unmapped > 0 {
            Some(self.row_le_bytes_since(region, before)?)
        } else {
            None
        };
        Ok((MappedRow { at, row, region }, returned))
    }

    /// **Promises a seat the card could hold whole from the card alone, and a seat past the card the store** (AMD's
    /// Gemma 4 ring lanes; ADR-0069 amendment of 2026-12-08). Such a seat's promise counts no store slot, deep slot or
    /// spill as room, and it is staged nowhere, so a seat is admitted only where the card can feed its steps: counted
    /// against the store, Gemma 4 31B's 32 clients on one R9700 (2026-12-07) seated more seats than the card held after a
    /// 1/8/16 ladder, their prompt chunks then waited 171 times for room, and the cell ran at 90 tokens a second where a
    /// cold start ran at 105 to 114. A seat whose whole need (rings and full lanes, [`Self::reserve_together`]) passes
    /// the card's blocks ([`Self::card_blocks`]) is promised its full lanes from the card and the store together (and
    /// the stage below it where a disk tier is), as every region of a table without this rule is, so a request whose own
    /// window passes the card is served from the store where it was refused: its rings stay the card's, and the room road
    /// spills its full lanes' oldest blocks. A ring's room counts the spills of those lanes alone.
    pub fn promise_the_store_past_the_card(&mut self) {
        self.card_only = true;
    }

    /// **Makes `region` a ring** (ADR-0069 amendment of 2026-12-05, decisions 3 and 9): while it holds a promise (a
    /// live request), no spill or sink plans it ([`CapacityRefusal::RingOnCard`] where one region is asked, skipped
    /// where several are visited in order), so a planned move never holds its head and the ring never grows past its
    /// bound. An idle ring (no promise) moves whole with its seat, as every region does, and a fill or a rise brings it
    /// back before its next pass.
    pub fn hold_ring_on_card(&mut self, region: usize) -> CapacityResult<()> {
        let index = self.geometry.region(region)?.index();
        if self.rings.len() < self.geometry.regions() {
            self.rings.resize(self.geometry.regions(), false);
        }
        if let Some(ring) = self.rings.get_mut(index) {
            *ring = true;
        }
        Ok(())
    }

    /// **Says how many head blocks ring `region` still drops under its promise** (the seat's promised reach past the
    /// block its row ends at): a block it holds beside another holder is the card's cost only where it is dropped, so a
    /// live seat's published prefix costs its rings' room no more than the blocks the seat still writes past
    /// (AMD's Gemma 4 31B with the prefix cache on, 2026-12-11: every live seat's whole windows were counted taken, a
    /// waiting 1,804-position seat was asked for up to 4,818 blocks against at most 923 with the cache off, and 32
    /// clients seated 13 to 14 where they seated 16 to 17).
    ///
    /// # Errors
    /// A region outside the table.
    pub fn note_ring_advance(&mut self, region: usize, blocks: usize) -> CapacityResult<()> {
        let index = self.geometry.region(region)?.index();
        if self.ring_advance.len() < self.geometry.regions() {
            self.ring_advance
                .resize(self.geometry.regions(), usize::MAX);
        }
        if let Some(advance) = self.ring_advance.get_mut(index) {
            *advance = blocks;
        }
        Ok(())
    }

    /// **The head blocks ring `region` last said it still drops** ([`Self::note_ring_advance`]), `None` where it said
    /// none.
    #[must_use]
    pub fn ring_advance(&self, region: usize) -> Option<usize> {
        let index = self.geometry.region(region).ok()?.index();
        self.ring_advance
            .get(index)
            .copied()
            .filter(|advance| *advance != usize::MAX)
    }

    /// Whether region `index` is a ring holding a promise.
    fn live_ring(&self, index: usize) -> bool {
        self.rings.get(index).copied().unwrap_or(false)
            && self.reserved.get(index).copied().unwrap_or(0) != 0
    }

    /// **Drops a ring's head** (ADR-0069 amendment of 2026-12-05, decision 3): gives back the first `blocks` blocks
    /// of `region`'s row, as [`Self::truncate`] gives back its last, and moves the rest of the row down to its start.
    /// A sliding lane's row then holds only the blocks its window still reads: the caller keeps the region's
    /// **origin** (the blocks dropped so far) and addresses position `p` at entry `p / block − origin`, so the row's
    /// every other rule (its prefix, its tail repeat, its promise, its frozen head, its spills) is what it was.
    ///
    /// - A block goes back with its last holder: a prefix handle that also holds it keeps it (ADR-0052), and a store
    ///   or deep slot the row named goes back to its own free list.
    /// - The frozen count falls by the blocks dropped. **The promise stays**: the blocks dropped are the room the
    ///   ring grows into, so a promised ring never meets an empty pool in the middle of its window.
    /// - **Refused, with nothing moved, while a planned spill, fill, sink or rise names a block of the row**: the
    ///   plan's moves carry their index in the row, and the shift would move them. The caller drops at a later
    ///   retirement. Refused past the blocks the row holds, and on an identity table (it holds every block).
    ///
    /// Answers **the row to send** and how many blocks reached the card's free list. The row moves whenever a block is
    /// dropped, even where no block reaches the free list (a handle holds them all), so its bytes are `Some` exactly
    /// when `blocks` is not zero: the count is no signal of a move. The device keeps reading the old row and the old
    /// origin until it is sent; a pass already in flight holds them (the amendment's decision 3).
    pub fn drop_head(
        &mut self,
        region: usize,
        blocks: usize,
    ) -> CapacityResult<(MappedRow, usize)> {
        if self.refs.is_empty() {
            return Err(CapacityRefusal::SharingUnsupported);
        }
        let index = self.geometry.region(region)?.index();
        let held = self.filled.get(index).copied().unwrap_or(0);
        let refused = CapacityRefusal::HeadHeld {
            region: index,
            blocks,
        };
        if blocks > held {
            return Err(refused);
        }
        let before = self.written_end(region)?;
        let at = self.row_offset_bytes(region)?;
        if blocks == 0 {
            return Ok((
                MappedRow {
                    at,
                    row: None,
                    region: index,
                },
                0,
            ));
        }
        let start = self.entry_index(region, 0)?;
        let row: Vec<u32> = self
            .entries
            .get(start..start + held)
            .ok_or(CapacityRefusal::OffsetOverflow { at: start })?
            .to_vec();
        let planned = |entry: u32| {
            if self.is_store(entry) {
                self.is_fill_planned(entry) || self.is_shift_planned(entry)
            } else {
                self.is_planned(entry)
            }
        };
        if row.iter().any(|entry| planned(*entry)) {
            return Err(refused);
        }
        let mut returned = 0;
        for physical in row.iter().take(blocks).copied() {
            if physical == UNMAPPED {
                continue;
            }
            let last = self.holder_count_mut(physical).is_none_or(|count| {
                *count = count.saturating_sub(1);
                *count == 0
            });
            if last {
                if !self.is_store(physical) {
                    returned += 1;
                }
                self.give_back_block(physical);
            }
        }
        for (offset, physical) in row.iter().skip(blocks).copied().enumerate() {
            if let Some(slot) = self.entries.get_mut(start + offset) {
                *slot = physical;
            }
        }
        let keep = held - blocks;
        if let Some(slot) = self.filled.get_mut(index) {
            *slot = keep;
        }
        if let Some(slot) = self.frozen.get_mut(index) {
            *slot = slot.saturating_sub(blocks);
        }
        let _tail = self.fill_tail(region, keep)?;
        Ok((
            MappedRow {
                at,
                row: Some(self.row_le_bytes_since(region, before)?),
                region: index,
            },
            returned,
        ))
    }

    /// Where one entry of the table sits, refusing a region or a block outside the geometry.
    fn entry_index(&self, region: usize, block: usize) -> CapacityResult<usize> {
        let region = self.geometry.region(region)?;
        if block >= self.row_entries {
            return Err(CapacityRefusal::PositionOutsideCache {
                position: block,
                positions: self.blocks_per_region(),
            });
        }
        region
            .index()
            .checked_mul(self.row_entries)
            .and_then(|base| base.checked_add(block))
            .ok_or(CapacityRefusal::OffsetOverflow { at: block })
    }

    /// **One past the last entry of `region`'s row that may name a block now** (`row_ends`): what a card that holds
    /// every row this table sent holds past it is `UNMAPPED`.
    fn written_end(&self, region: usize) -> CapacityResult<usize> {
        let index = self.geometry.region(region)?.index();
        Ok(self.row_ends.get(index).copied().unwrap_or(0))
    }

    /// **The part of a region's row an operation changed**, from its first entry: through the farther of the row's end
    /// before the operation (`before`, [`Self::written_end`]) and after it ([`Self::row_end`]). Every entry past both ends was
    /// `UNMAPPED` before and is after, so a card that held the row before holds it whole once these bytes land; a
    /// ring's row is its ring and its tail, not the window's whole row.
    fn row_le_bytes_since(&self, region: usize, before: usize) -> CapacityResult<Vec<u8>> {
        let end = before.max(self.row_end(self.held(region)?));
        let start = self.entry_index(region, 0)?;
        let row = self
            .entries
            .get(start..start + end)
            .ok_or(CapacityRefusal::OffsetOverflow { at: start + end })?;
        Ok(row.iter().flat_map(|entry| entry.to_le_bytes()).collect())
    }

    /// **One region's row, little-endian, ready to be written back on its own.**
    ///
    /// A pooled table changes one row at a time — [`Self::map_through`] says whether it changed —
    /// and a caller that answered by re-uploading [`Self::to_le_bytes`] would push the whole table
    /// across for one entry, on the hot path, on every request that grows. The row is the unit that
    /// changed, [`Self::row_offset_bytes`] says where it goes, and this says what goes there.
    ///
    /// The bytes are the same bytes the whole-table upload would carry for that region; the test
    /// `a_rows_bytes_are_the_rows_bytes_of_the_whole_table` is that equality for every region of
    /// four geometries, so the two roads cannot drift apart.
    pub fn row_le_bytes(&self, region: usize) -> CapacityResult<Vec<u8>> {
        let region = self.geometry.region(region)?;
        let start = region
            .index()
            .checked_mul(self.row_entries)
            .ok_or(CapacityRefusal::OffsetOverflow { at: region.index() })?;
        let end = start
            .checked_add(self.row_entries)
            .ok_or(CapacityRefusal::OffsetOverflow { at: start })?;
        let row = self
            .entries
            .get(start..end)
            .ok_or(CapacityRefusal::OffsetOverflow { at: end })?;
        let mut raw = Vec::with_capacity(self.row_entries * 4);
        for entry in row {
            raw.extend_from_slice(&entry.to_le_bytes());
        }
        Ok(raw)
    }

    /// Where one region's row starts, in bytes from the beginning of the table.
    ///
    /// A region outside the geometry is a refusal and not a wrapped offset, for the reason the rest
    /// of this module gives: a wrapped offset is a read of somebody else's row with extra steps.
    pub fn row_offset_bytes(&self, region: usize) -> CapacityResult<usize> {
        let region = self.geometry.region(region)?;
        region
            .index()
            .checked_mul(self.row_entries)
            .and_then(|entries| entries.checked_mul(4))
            .ok_or(CapacityRefusal::OffsetOverflow { at: region.index() })
    }
}

mod mirrors;

#[cfg(test)]
mod relocation_tests {
    use super::*;

    /// **A block one row holds moves onto the lowest free block below it** and nothing else does:
    /// the row's entries (its tail repeat included) name the new block, the old one is free again,
    /// and a shared block, a frozen block and a block with no lower free one are left as they were.
    ///
    /// **Mutation caught:** a move that leaves the tail naming the old block, one that does not give
    /// the old block back, or one that moves a block a prefix handle also holds.
    #[test]
    fn a_block_one_row_holds_moves_to_the_lowest_free_block_below_it() {
        let geometry = CacheGeometry::new(64, 3, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 12).expect("a pool");
        table.map_through(0, 48).expect("three blocks"); // 0, 1, 2
        table.map_through(1, 32).expect("two blocks"); // 3, 4
        table.map_through(2, 16).expect("one block"); // 5
        assert_eq!(
            table.relocate(4).expect("asked"),
            None,
            "no free block below it"
        );
        table.release(0).expect("released");
        let (row, to) = table.relocate(4).expect("asked").expect("moved");
        assert_eq!(to, 0);
        assert_eq!(table.mapped(1, 1).expect("asked"), Some(0));
        assert_eq!(table.mapped(1, 0).expect("asked"), Some(3));
        let entries: Vec<u32> = row
            .to_send()
            .expect("a row to send")
            .chunks(4)
            .map(|word| u32::from_le_bytes(word.try_into().expect("a word")))
            .collect();
        assert!(
            !entries.contains(&4),
            "the tail repeat names the new block too: {entries:?}"
        );
        assert_eq!(table.holders(4), 0);
        assert_eq!(table.holders(0), 1);
        // a block a prefix handle also holds stays where it is
        let shared = table.share(2, 1).expect("a handle");
        assert_eq!(shared, vec![5]);
        assert_eq!(table.relocate(5).expect("asked"), None);
        // and a free block is nothing to move
        assert_eq!(table.relocate(7).expect("asked"), None);
        // the held extent falls once the high block has moved
        assert_eq!(table.held_extent(), 6);
        let (_, to) = table.relocate(3).expect("asked").expect("moved");
        assert_eq!(to, 1);
    }

    /// **Every block past a target moves with every holder onto the lowest free blocks below it** (`renumber_below`): a
    /// block two rows and a prefix handle hold, frozen in both rows, and a block one row holds move, lowest onto lowest; every row naming them names the new blocks (the tail repeat included), the old blocks are free
    /// and the held extent falls to the target, so a cut there gives the freed blocks back. Too few free blocks below the
    /// target changes nothing.
    ///
    /// **Mutation caught:** a move that rewrites only the first row naming a block, keeps one holder instead of all,
    /// leaves an old block held or leaves a new block on the free list.
    #[test]
    fn blocks_past_a_target_move_with_every_holder_to_the_lowest_free_blocks() {
        let geometry = CacheGeometry::new(64, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 12).expect("a pool");
        table.map_through(0, 32).expect("two blocks"); // 0, 1
        table.map_through(1, 32).expect("two blocks"); // 2, 3
        let handle = table.share(1, 2).expect("a handle"); // 2, 3 frozen
        assert_eq!(handle, vec![2, 3]);
        table.adopt(2, &handle).expect("attached");
        table.map_through(2, 48).expect("a third block"); // 4
        assert_eq!(table.holders(3), 3, "two rows and the handle");
        assert_eq!(
            table.renumber_below(3).expect("asked"),
            None,
            "no free block below the target"
        );
        assert_eq!(table.holders(3), 3, "nothing changed");
        table.release(0).expect("released"); // 0, 1 free
        let (moves, regions) = table.renumber_below(3).expect("asked").expect("moved");
        assert_eq!(
            moves,
            vec![(3, 0), (4, 1)],
            "lowest onto lowest, so a run stays in order"
        );
        assert_eq!(regions, vec![1, 2], "every row naming a moved block");
        let row = |region: usize| -> Vec<u32> {
            table
                .row_le_bytes(region)
                .expect("a row")
                .chunks(4)
                .map(|word| u32::from_le_bytes(word.try_into().expect("a word")))
                .collect()
        };
        assert_eq!(row(1)[..2], [2, 0]);
        assert_eq!(row(1)[2], 0, "the slack entry follows the rename");
        assert!(row(1)[3..].iter().all(|entry| *entry == UNMAPPED));
        assert_eq!(row(2)[..3], [2, 0, 1]);
        assert_eq!(row(2)[3], 1, "the slack entry follows the rename");
        assert!(row(2)[4..].iter().all(|entry| *entry == UNMAPPED));
        assert_eq!((table.holders(0), table.holders(3)), (3, 0));
        assert_eq!((table.holders(1), table.holders(4)), (1, 0));
        assert_eq!(table.frozen_positions(2).expect("asked"), 32);
        assert_eq!(table.held_extent(), 3);
        assert_eq!(
            table.free_blocks(),
            9,
            "the old blocks free, the new ones not"
        );
        // the handle, renumbered by its caller, gives its references back through the new blocks
        assert_eq!(table.unshare(&[2, 0]).expect("given back"), 0);
        assert_eq!(table.holders(0), 2);
        assert_eq!(
            table.renumber_below(3).expect("asked"),
            Some((Vec::new(), Vec::new()))
        );
    }
}

#[cfg(test)]
mod ring_head_tests {
    use super::*;

    fn row(table: &BlockTable, region: usize) -> Vec<u32> {
        table
            .row_le_bytes(region)
            .expect("a row")
            .chunks(4)
            .map(|word| u32::from_le_bytes(word.try_into().expect("a word")))
            .collect()
    }

    /// **A ring drops its head and keeps the rest of its row in order** (ADR-0069 amendment of 2026-12-05): the first
    /// blocks go back to the free list, the kept ones move to the row's start, the tail repeats the highest kept
    /// block, the promise stays whole (the blocks dropped are the room the ring grows into), and the row grows again
    /// from where it stands.
    ///
    /// **Mutation caught:** a drop that keeps the head's blocks off the free list, a row not moved down (the head's
    /// entries still first), a tail left naming a dropped block, or a promise lowered by the drop (its room given to
    /// other requests in the middle of a promised ring).
    #[test]
    fn a_ring_drops_its_head_and_keeps_its_row_in_order() {
        let geometry = CacheGeometry::new(128, 2, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 12).expect("a pool");
        table.reserve(0, 96).expect("six blocks promised");
        table.map_through(0, 64).expect("four blocks"); // 0, 1, 2, 3
        table.map_through(1, 16).expect("one block"); // 4
        let free = table.free_blocks();
        let (sent, freed) = table.drop_head(0, 2).expect("dropped");
        assert_eq!(freed, 2);
        assert_eq!(table.free_blocks(), free + 2);
        assert_eq!(table.held(0).expect("held"), 2);
        let entries = row(&table, 0);
        assert_eq!(&entries[..3], &[2, 3, 3]);
        assert!(
            entries[3..].iter().all(|entry| *entry == UNMAPPED),
            "{entries:?}"
        );
        // through the old end (four blocks and the slack): the old tail's entries are cleared on the card too
        assert_eq!(
            sent.to_send(),
            Some(&table.row_le_bytes(0).expect("a row")[..5 * 4]),
            "the moved row is sent"
        );
        // the promise stays: the two blocks dropped are the room the ring grows into
        assert_eq!(table.reserved.first().copied(), Some(6));
        // the row grows from where it stands, the lowest free block first
        table.map_through(0, 48).expect("a third block");
        assert_eq!(table.mapped(0, 2).expect("asked"), Some(0));
        assert_eq!(row(&table, 1)[0], 4, "the other row is untouched");
        // nothing to drop is no change; past the row is refused with nothing moved
        let (sent, freed) = table.drop_head(0, 0).expect("nothing");
        assert_eq!((sent.to_send(), freed), (None, 0));
        let before = row(&table, 0);
        assert!(matches!(
            table.drop_head(0, 4),
            Err(CapacityRefusal::HeadHeld {
                region: 0,
                blocks: 4
            })
        ));
        assert_eq!(row(&table, 0), before);
    }

    /// **A dropped block a prefix handle holds stays the handle's**: the drop takes the row's hold alone, the frozen
    /// count falls with the head, and the block goes back only with the handle.
    ///
    /// **Mutation caught:** a drop that frees a block a handle still reads, or a frozen count left over the moved row.
    #[test]
    fn a_dropped_block_a_handle_holds_stays_the_handles() {
        let geometry = CacheGeometry::new(128, 2, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 12).expect("a pool");
        table.map_through(0, 48).expect("three blocks"); // 0, 1, 2
        let handle = table.share(0, 2).expect("a handle"); // 0, 1 frozen
        let free = table.free_blocks();
        let (sent, freed) = table.drop_head(0, 1).expect("dropped");
        assert_eq!(freed, 0);
        assert!(
            sent.to_send().is_some(),
            "the row moved though nothing was freed"
        );
        assert_eq!(table.free_blocks(), free);
        assert_eq!(table.holders(0), 1, "the handle's");
        assert_eq!(table.frozen.first().copied(), Some(1));
        assert_eq!(table.unshare(&handle).expect("given back"), 1);
        assert_eq!(table.holders(1), 1, "the row's");
    }

    /// **A planned move holds the head**: while a planned spill names a block of the row, the drop is refused and
    /// nothing moves; once the plan is cancelled the drop goes through. A store slot the head named goes back to the
    /// store.
    ///
    /// **Mutation caught:** a drop that shifts a row a plan indexes, or a store slot of the head kept off the store's
    /// free list.
    #[test]
    fn a_planned_move_holds_the_head_and_a_stored_head_goes_back_to_the_store() {
        let geometry = CacheGeometry::new(128, 2, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 12).expect("a pool");
        table.add_store(4).expect("a store");
        table.map_through(0, 64).expect("four blocks"); // 0, 1, 2, 3
        let plan = table.plan_spill(0, 1, 3).expect("a plan");
        assert!(!plan.is_empty());
        let before = row(&table, 0);
        assert!(matches!(
            table.drop_head(0, 1),
            Err(CapacityRefusal::HeadHeld { .. })
        ));
        assert_eq!(row(&table, 0), before);
        table.cancel_spill(plan);
        let (_, moved) = table.spill(0, 1, 3).expect("a spill");
        assert_eq!(moved.len(), 1);
        let store_free = table.store_free();
        // the head is the stored block 0 and the card block 1: the slot to the store, the block to the pool
        assert_eq!(table.drop_head(0, 2).expect("dropped").1, 1);
        assert_eq!(table.store_free(), store_free + 1);
        assert_eq!(table.held(0).expect("held"), 2);
        assert_eq!(row(&table, 0)[..2], [2, 3]);
    }

    /// **A promised ring stays on the card**: no spill or sink plans it while it holds a promise (refused by name where
    /// it is asked alone, skipped where regions are visited in order); idle, it spills as every region does.
    ///
    /// **Mutation caught:** a live ring planned into the store (its head then held past its bound), or an idle ring
    /// kept from the seat's whole move.
    #[test]
    fn a_promised_ring_stays_on_the_card() {
        let geometry = CacheGeometry::new(128, 2, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 12).expect("a pool");
        table.add_store(8).expect("a store");
        table.hold_ring_on_card(0).expect("a ring");
        table.reserve(0, 64).expect("promised");
        table.map_through(0, 64).expect("four blocks");
        table.map_through(1, 64).expect("four blocks");
        assert!(matches!(
            table.plan_spill(0, 1, 4),
            Err(CapacityRefusal::RingOnCard { region: 0 })
        ));
        assert!(matches!(
            table.spill(0, 1, 4),
            Err(CapacityRefusal::RingOnCard { region: 0 })
        ));
        assert_eq!(table.spillable(&[(0, 4), (1, 4)]).expect("counted"), 4);
        let plans = table
            .plan_spill_in_order(&[(0, 4), (1, 4)], 2)
            .expect("planned");
        assert_eq!(plans.len(), 1);
        assert_eq!(
            plans[0].region(),
            1,
            "the ring skipped, the other region planned"
        );
        for plan in plans {
            table.cancel_spill(plan);
        }
        let moved = table.spill_in_order(&[(0, 4), (1, 4)], 2).expect("spilled");
        assert!(moved.iter().all(|(row, _)| row.region() == 1));
        // idle, the ring moves with its seat
        table.reserve(0, 0).expect("released");
        let (_, moves) = table.spill(0, 1, 4).expect("an idle ring spills");
        assert_eq!(moves.len(), 1);
    }

    /// **Several regions mapped as one put back every region on a refusal** (a seat's lanes): the second region's
    /// refusal cuts the first back to its blocks, its frozen head and tail as they were, the high-water mark back, the
    /// free list the same blocks; the next map of both tables takes the same blocks.
    ///
    /// **Mutation caught:** a refusal that leaves the first region's new blocks mapped, a high-water mark left raised,
    /// or a free list whose next take differs from a table that never saw the refusal.
    #[test]
    fn regions_mapped_as_one_put_every_region_back_on_a_refusal() {
        let geometry = CacheGeometry::new(128, 3, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 10).expect("a pool");
        table.map_through(0, 32).expect("two blocks"); // 0, 1
        let _handle = table.share(0, 1).expect("a frozen head");
        table.map_through(2, 16).expect("one block"); // 2
        let before = table.clone();
        assert!(matches!(
            table.map_and_rows(&[(0, 96), (1, 128)]),
            Err(CapacityRefusal::PoolExhausted { .. })
        ));
        for region in 0..3 {
            assert_eq!(
                table.row_le_bytes(region),
                before.row_le_bytes(region),
                "region {region}"
            );
            assert_eq!(table.held(region), before.held(region));
        }
        assert_eq!(table.frozen, before.frozen);
        assert_eq!(table.refs, before.refs);
        assert_eq!(table.high_water, before.high_water);
        assert_eq!(table.free_blocks(), before.free_blocks());
        let (mut free, mut was) = (table.free.clone(), before.free.clone());
        free.sort_unstable();
        was.sort_unstable();
        assert_eq!(free, was, "the same free blocks");
        let mut never = before;
        let rows = table.map_and_rows(&[(0, 64), (1, 32)]).expect("mapped");
        let again = never.map_and_rows(&[(0, 64), (1, 32)]).expect("mapped");
        assert_eq!(rows, again, "the next map takes the same blocks");
        assert_eq!(table.high_water, never.high_water);
    }

    /// **Several regions promised as one put back every promise and the tier on a refusal** (a seat's lanes): a
    /// tiered region's new promise resets its bound of writes and a region past the card takes the tier; the next
    /// region's refusal puts the promises, the tiered region and its bound back as they stood.
    ///
    /// **Mutation caught:** a put-back that restores the promises alone (the tier left to a region whose promise fell,
    /// or the bound of writes left reset).
    #[test]
    fn regions_promised_as_one_put_the_tier_back_on_a_refusal() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(12).expect("the tier");
        table.hold_the_store_for_one_region(8, 2).expect("set");
        // none tiered: region 0 past the card takes the tier, region 1 is refused
        let before = table.clone();
        assert!(table.reserve_together(&[(0, 192), (1, 256)]).is_err());
        assert_eq!(table, before, "nothing changed");
        // region 2 tiered with a bound of writes: its new promise resets the bound, region 1 is refused
        table.reserve(2, 192).expect("tiered");
        assert_eq!(table.tiered_region(), Some(2));
        table.bound_the_tiered_writes(160);
        let before = table.clone();
        assert!(table.reserve_together(&[(2, 208), (1, 256)]).is_err());
        assert_eq!(
            table, before,
            "the promise, the tier and its bound as they stood"
        );
        table
            .reserve_together(&[(2, 208), (3, 16)])
            .expect("promised");
        assert_eq!((table.promised(2), table.promised(3)), (Ok(13), Ok(1)));
    }

    /// **A seat of rings on a table whose store is the tier is tiered by its whole need** (ADR-0069 amendment of
    /// 2026-12-08, decision 2, on the Apple GPU's one-depth tier): an 8-block card beside a 12-slot tier, a seat of one
    /// full lane (region 0) and one ring (region 1). A seat of 4 and 3 blocks fits the card and is tiered nowhere. A seat
    /// of 6 and 3 blocks passes the card though its full lane alone does not: its full lane takes the tier and the seat
    /// is promised, the ring from the card. A lowered ring word keeps the choice; a release ends it. Two seats' regions
    /// promised together with no ring are read region by region, as before: refused where neither alone passes the card.
    ///
    /// **Mutation caught:** the tier read by one region's need alone (the 6-and-3 seat refused for good, though the tier
    /// would hold its full lane), or the choice read again at a later promise.
    #[test]
    fn a_ring_seat_past_the_card_takes_the_tier_by_its_whole_need() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(12).expect("the tier");
        table.hold_the_store_for_one_region(8, 2).expect("set");
        table.hold_ring_on_card(1).expect("a ring");
        table.hold_ring_on_card(3).expect("a ring");
        // within the card: tiered nowhere
        table
            .reserve_together(&[(0, 64), (1, 48)])
            .expect("seven blocks within the card");
        assert_eq!(table.tiered_region(), None);
        table.reserve_together(&[(0, 0), (1, 0)]).expect("released");
        // past the card by its rings and its full lane together: the full lane takes the tier
        table
            .reserve_together(&[(0, 96), (1, 48)])
            .expect("nine blocks past the card");
        assert_eq!(table.tiered_region(), Some(0));
        assert_eq!((table.promised(0), table.promised(1)), (Ok(6), Ok(3)));
        // the ring and the full lane map the card whole (the room road spills the full lane's oldest blocks for the rest)
        table.map_through(1, 48).expect("the ring on the card");
        table
            .map_through(0, 80)
            .expect("five blocks of the full lane");
        assert_eq!(table.free_blocks(), 0);
        // a lowered ring word keeps the choice
        table
            .reserve_together(&[(0, 96), (1, 32)])
            .expect("a lowered ring word");
        assert_eq!(table.tiered_region(), Some(0), "read again at a promise");
        table.release(0).expect("released");
        table.release(1).expect("released");
        table
            .reserve_together(&[(0, 0), (1, 0)])
            .expect("its promise given back");
        assert_eq!(table.tiered_region(), None, "a release ends it");
        // no ring among the regions: each read by its own need, as before (neither passes the card, and the two
        // together find no room on it)
        let before = table.clone();
        assert!(table.reserve_together(&[(0, 96), (2, 48)]).is_err());
        assert_eq!(table, before, "nothing changed");
    }

    /// An identity table holds every block and drops none.
    #[test]
    fn an_identity_table_drops_no_head() {
        let geometry = CacheGeometry::new(64, 2, 8, 16).expect("a geometry");
        let mut table = BlockTable::identity(geometry).expect("an identity");
        assert!(matches!(
            table.drop_head(0, 1),
            Err(CapacityRefusal::SharingUnsupported)
        ));
    }
}

#[cfg(test)]
mod spill_tests {
    use super::*;

    fn entries(row: &MappedRow) -> Vec<u32> {
        row.to_send()
            .expect("a row to send")
            .chunks(4)
            .map(|word| u32::from_le_bytes(word.try_into().expect("a word")))
            .collect()
    }

    /// **A region spills its oldest own blocks into the lowest free store slots, and the card's free
    /// blocks are what a block is mapped from**: a pool of six card blocks and a store of four; a
    /// promise counts the store's slots; a claim past the card's free blocks is the dry pool naming
    /// the card's figure; a spill below the written block moves the region's unshared, unfrozen
    /// blocks oldest first (never a block a prefix handle holds, never the blocks the step writes),
    /// frees them, names store ids in the row and keeps the tail on a card block; the claim then
    /// maps; a copy of a streamed block is refused by name; a release gives the store slots back.
    /// **Mutation.** Spill a shared or frozen block, map from the store, leave the tail on a store
    /// id or let a release push a store id onto the card's free list: this fails.
    #[test]
    fn a_region_spills_its_oldest_own_blocks_into_the_store() {
        let geometry = CacheGeometry::new(256, 2, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 6).expect("a pool");
        table.add_store(4).expect("a store");
        assert_eq!(table.store_base(), 6);
        assert_eq!(
            table.add_store(4),
            Err(CapacityRefusal::OffsetOverflow { at: 4 })
        );
        // region 1 holds two blocks and shares its first (a prefix handle)
        table.map_through(1, 32).expect("two blocks"); // 0, 1
        let handle = table.share(1, 1).expect("a handle");
        assert_eq!(handle, vec![0]);
        // region 0: a promise of eight blocks fits four card blocks and four store slots
        table.reserve(0, 8 * 16).expect("a promise past the card");
        table.map_through(0, 64).expect("four blocks"); // 2, 3, 4, 5
        assert_eq!(table.free_blocks(), 0);
        assert_eq!(
            table.map_through(0, 80),
            Err(CapacityRefusal::PoolExhausted { wanted: 1, free: 0 }),
            "a block is mapped from the card only"
        );
        // the step writes block 4 (positions 64..80): blocks 0..4 may spill, oldest first
        let (row, moves) = table.spill(0, 2, 4).expect("a spill");
        assert_eq!(
            moves,
            vec![
                SpilledBlock {
                    block: 0,
                    card: 2,
                    store: 6
                },
                SpilledBlock {
                    block: 1,
                    card: 3,
                    store: 7
                },
            ]
        );
        let sent = entries(&row);
        assert_eq!(&sent[..4], &[6, 7, 4, 5]);
        assert_eq!(sent[4], 5, "the slack entry repeats a card block: {sent:?}");
        assert!(sent[5..].iter().all(|entry| *entry == UNMAPPED), "{sent:?}");
        assert_eq!(table.free_blocks(), 2);
        assert_eq!(table.store_free(), 2);
        assert_eq!(
            table.held(0),
            Ok(4),
            "a spill moves blocks, it does not give them back"
        );
        table
            .map_through(0, 80)
            .expect("the claim maps after the spill");
        assert_eq!(
            table.mapped(0, 4),
            Ok(Some(2)),
            "the lowest freed card block"
        );
        assert_eq!(
            table.claim_runs(0, 0..2, false).map(|(_, runs)| runs),
            Err(CapacityRefusal::StreamedBlock {
                region: 0,
                block: 0
            })
        );
        // region 1's shared block never spills, and nothing below the written block is left
        let (_, none) = table.spill(1, 4, 2).expect("asked");
        assert_eq!(
            none,
            vec![SpilledBlock {
                block: 1,
                card: 1,
                store: 8
            }],
            "the shared block 0 stays on the card"
        );
        // a store full spills what it holds
        let (_, last) = table.spill(0, 4, 5).expect("asked");
        assert_eq!(last.len(), 1, "one slot left");
        assert_eq!(table.store_free(), 0);
        assert_eq!(table.store_extent(), 4, "slots 6, 7, 8 and 9 are held");
        // a release gives every store slot back to the store and every card block to the card
        table.release(0).expect("released");
        assert_eq!(table.store_extent(), 3, "region 1 holds slot 8");
        assert_eq!(table.store_free(), 3, "region 0's three slots");
        assert_eq!(table.held(0), Ok(0));
        table.release(1).expect("released");
        assert_eq!(table.store_free(), 4, "region 1's slot too");
        assert_eq!(table.unshare(&handle), Ok(1));
        assert_eq!(table.free_blocks(), 6);
        // the slots come back lowest first
        table.map_through(0, 48).expect("three blocks");
        let (_, again) = table.spill(0, 1, 2).expect("a spill");
        assert_eq!(again[0].store, 6);
    }

    /// **A fresh region's room comes from the other regions' oldest blocks, least recently used
    /// first, each below its own keep tail** (`spill_in_order`, the plain LRU rule): a pool of eight
    /// card blocks held by three regions and a store of six; a fresh region that holds nothing needs
    /// three blocks. The regions are visited in the order given (region 2, then 0, then 1), each
    /// spills only below its own `before`, a shared block stays on the card, the visit stops once
    /// `count` moved (a later region is not touched), each moved region answers its own row naming
    /// the store, and the fresh region then maps three card blocks. A full store spills what it
    /// holds; a region the table does not hold is refused before anything moves; a table without a
    /// store is refused by name.
    /// **Mutation.** Visit the regions in another order, spill past a region's `before`, move a
    /// shared block, go on past `count`, answer a region that moved nothing, or move a block before
    /// a later region's refusal: this fails.
    #[test]
    fn other_regions_spill_least_recently_used_first_below_their_own_keep_tails() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(6).expect("a store");
        table.map_through(0, 48).expect("three blocks"); // 0, 1, 2
        table.map_through(1, 48).expect("three blocks"); // 3, 4, 5
        let handle = table.share(1, 1).expect("a handle"); // block 3
        table.map_through(2, 32).expect("two blocks"); // 6, 7
        assert_eq!(table.free_blocks(), 0);
        table.reserve(3, 48).expect("a promise against the store");
        assert_eq!(
            table.map_through(3, 48),
            Err(CapacityRefusal::PoolExhausted { wanted: 3, free: 0 }),
            "a fresh region has nothing of its own to spill"
        );
        // region 2 is the least recently used, then 0, then 1; each keeps its own tail
        let spilled = table
            .spill_in_order(&[(2, 1), (0, 1), (1, 2)], 3)
            .expect("a spill");
        let regions: Vec<usize> = spilled.iter().map(|(row, _)| row.region()).collect();
        assert_eq!(regions, vec![2, 0, 1], "visited in the order given");
        let moves: Vec<Vec<SpilledBlock>> =
            spilled.iter().map(|(_, moves)| moves.clone()).collect();
        assert_eq!(
            moves,
            vec![
                vec![SpilledBlock {
                    block: 0,
                    card: 6,
                    store: 8
                }],
                vec![SpilledBlock {
                    block: 0,
                    card: 0,
                    store: 9
                }],
                // block 0 is shared and stays; block 1 is below region 1's tail
                vec![SpilledBlock {
                    block: 1,
                    card: 4,
                    store: 10
                }],
            ]
        );
        assert_eq!(&entries(&spilled[0].0)[..2], &[8, 7]);
        assert_eq!(&entries(&spilled[1].0)[..3], &[9, 1, 2]);
        assert_eq!(&entries(&spilled[2].0)[..3], &[3, 10, 5]);
        assert_eq!(table.free_blocks(), 3);
        table
            .map_through(3, 48)
            .expect("the fresh region maps after the others spilled");
        for block in 0..3 {
            let entry = table.mapped(3, block).expect("mapped").expect("a block");
            assert!(
                !table.is_store(entry),
                "a fresh region maps card blocks only"
            );
        }
        // the visit stops at `count`: region 1 is not touched, and nothing past a tail moves
        let one = table.spill_in_order(&[(0, 3), (1, 3)], 1).expect("a spill");
        assert_eq!(one.len(), 1);
        assert_eq!(
            one[0].1,
            vec![SpilledBlock {
                block: 1,
                card: 1,
                store: 11
            }]
        );
        assert_eq!(table.mapped(1, 2), Ok(Some(5)), "region 1 untouched");
        let none = table.spill_in_order(&[(2, 1)], 4).expect("asked");
        assert!(
            none.is_empty(),
            "a region with nothing below its tail answers nothing"
        );
        // a region the table does not hold is refused before anything moves
        let free = table.store_free();
        assert!(table.spill_in_order(&[(0, 3), (9, 1)], 4).is_err());
        assert_eq!(table.store_free(), free, "nothing moved on a refusal");
        assert_eq!(table.mapped(0, 2), Ok(Some(2)));
        // a full store spills what it holds
        let last = table.spill_in_order(&[(3, 3), (0, 3)], 5).expect("a spill");
        assert_eq!(last.len(), 1);
        assert_eq!(last[0].1.len(), 2, "two slots were left");
        assert_eq!(table.store_free(), 0);
        assert_eq!(
            table.unshare(&handle),
            Ok(0),
            "region 1 still holds block 3"
        );
        // a table without a store is refused by name
        let mut plain = BlockTable::pooled(geometry, 4).expect("a pool");
        plain.map_through(0, 32).expect("two blocks");
        assert_eq!(
            plain.spill_in_order(&[(0, 1)], 1),
            Err(CapacityRefusal::SharingUnsupported)
        );
    }

    /// **A published prefix holds the blocks its seat spilled, and a store slot goes back with its
    /// last holder**: a pool of four card blocks and a store of four; region 0 maps four blocks and
    /// spills its two oldest, then shares all four (two store slots, two card blocks). Region 1
    /// attaches them: the row names the same store ids, and every block has three holders. A
    /// release of region 0 and of region 1 frees nothing; the handle's drop gives both card blocks
    /// to the card and both slots to the store. A slot is never given back twice: a drop of a
    /// reference never taken is refused with nothing moved.
    ///
    /// **Mutation.** Refuse a store entry in `share` or `adopt` (the old rule), give a store slot
    /// back at a truncation that is not its last holder, or forget the spilled slot's holder: this
    /// fails.
    #[test]
    fn a_published_prefix_holds_the_blocks_its_seat_spilled() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 4).expect("a pool");
        table.add_store(4).expect("a store");
        table.reserve(0, 64).expect("a promise");
        table.map_through(0, 64).expect("four blocks"); // 0, 1, 2, 3
        let (_, moves) = table.spill(0, 2, 2).expect("a spill");
        assert_eq!(moves.len(), 2);
        assert_eq!(table.holders(4), 1, "the spilled slot's holder is the row");
        assert_eq!(
            table.region_last_held(0),
            Ok(2),
            "two card blocks; the two store slots free no card room"
        );
        let handle = table.share(0, 4).expect("a prefix over store blocks");
        assert_eq!(handle, vec![4, 5, 2, 3]);
        assert_eq!(table.frozen_positions(0), Ok(64));
        assert!(handle.iter().all(|block| table.holders(*block) == 2));
        let row = table
            .adopt(1, &handle)
            .expect("an attach over store blocks");
        assert_eq!(&entries(&row)[..4], &[4, 5, 2, 3], "the same ids, in place");
        assert!(handle.iter().all(|block| table.holders(*block) == 3));
        assert_eq!(table.last_held_of(&handle), 0);
        let (_, none) = table.spill(0, 4, 4).expect("asked");
        assert!(none.is_empty(), "frozen blocks never spill");
        assert_eq!(table.store_free(), 2);
        table.release(0).expect("released");
        table.release(1).expect("released");
        assert_eq!(table.store_free(), 2, "the handle still holds both slots");
        assert_eq!(table.free_blocks(), 2, "and both card blocks");
        assert_eq!(
            table.last_held_of(&handle),
            2,
            "the handle frees its two card blocks; its two store slots are no card room"
        );
        assert_eq!(table.unshare(&handle), Ok(4));
        assert_eq!(table.store_free(), 4, "both slots are the store's again");
        assert_eq!(table.free_blocks(), 4);
        assert!(
            table.unshare(&handle[..1]).is_err(),
            "a slot is not given back twice"
        );
        assert_eq!(table.store_free(), 4);
        // the slots come back lowest first, each with one holder again
        table.map_through(0, 48).expect("three blocks");
        let (_, again) = table.spill(0, 1, 2).expect("a spill");
        assert_eq!(again[0].store, 4);
        assert_eq!(table.holders(4), 1);
    }

    /// **A frozen block one row alone maps spills with its every holder, where the table is told to**: region 0
    /// publishes its first three blocks and region 1 attaches the first one. Without [`BlockTable::spill_frozen_blocks`]
    /// nothing frozen moves. With it, region 0's spill below block 3 moves blocks 1 and 2 (the handle and the row hold
    /// them; no other row maps them) and not block 0 (region 1 maps it too); each slot takes both holders, the moves
    /// are answered once by `take_renamed`, and the handle's renamed list gives every slot back at the drop once the
    /// row is cut.
    ///
    /// **Mutation.** Move a block another row maps, give the slot one holder, or forget a rename: this fails.
    #[test]
    fn a_frozen_block_one_row_maps_spills_with_its_handles() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 6).expect("a pool");
        table.add_store(4).expect("a store");
        table.map_through(0, 64).expect("four blocks"); // 0, 1, 2, 3
        let mut handle = table.share(0, 3).expect("a handle");
        table.adopt(1, &handle[..1]).expect("an attach of block 0");
        assert_eq!(
            table.spillable(&[(0, 3)]),
            Ok(0),
            "nothing frozen moves by default"
        );
        assert!(table.spill(0, 4, 3).expect("asked").1.is_empty());
        table.spill_frozen_blocks();
        assert_eq!(table.spillable(&[(0, 3)]), Ok(2));
        let (row, moves) = table.spill(0, 4, 3).expect("a spill");
        let moved: Vec<(usize, u32, u32)> =
            moves.iter().map(|m| (m.block, m.card, m.store)).collect();
        assert_eq!(moved, vec![(1, 1, 6), (2, 2, 7)]);
        assert_eq!(&entries(&row)[..4], &[0, 6, 7, 3]);
        assert_eq!((table.holders(6), table.holders(7)), (2, 2));
        assert_eq!((table.holders(1), table.holders(2)), (0, 0));
        let renamed = table.take_renamed();
        assert_eq!(renamed, vec![(1, 6), (2, 7)]);
        assert!(table.take_renamed().is_empty(), "taken once");
        for block in &mut handle {
            if let Some((_, store)) = renamed.iter().find(|(card, _)| card == block) {
                *block = *store;
            }
        }
        assert_eq!(handle, vec![0, 6, 7]);
        // the renamed list attaches: another row maps the slots in place, each slot one holder more
        let attached = table
            .adopt(2, &handle)
            .expect("an attach of the renamed list");
        assert_eq!(&entries(&attached)[..3], &[0, 6, 7]);
        assert_eq!((table.holders(6), table.holders(7)), (3, 3));
        assert_eq!(
            table.spillable(&[(2, 3)]),
            Ok(0),
            "a block two rows map stays"
        );
        table.release(2).expect("released");
        table.release(0).expect("released");
        table.release(1).expect("released");
        assert_eq!(table.store_free(), 2, "the handle holds both slots");
        assert_eq!(table.unshare(&handle), Ok(3));
        assert_eq!(table.store_free(), 4);
        assert_eq!(table.free_blocks(), 6);
    }

    /// **A planned spill moves nothing until its commit, and its cancel puts everything back**: a
    /// plan reserves the store slots and holds the card blocks (the row unchanged, the free blocks
    /// unchanged, `held_by_spills` the plan's blocks), no other spill, plan or relocation takes a
    /// planned block, a commit renames the row and frees the card blocks exactly as `spill` does, a
    /// cancel leaves the table equal to the one before the plan, and an unmap between plan and commit
    /// voids that move (its slot back, the block re-mapped at the same index never named by the store).
    /// **Mutation.** Free the card blocks at the plan, let a second plan take a planned block, or
    /// commit a move whose block was released and mapped again: this fails.
    #[test]
    fn a_planned_spill_moves_at_its_commit_and_its_cancel_puts_everything_back() {
        let geometry = CacheGeometry::new(256, 2, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(6).expect("a store");
        table.map_through(0, 96).expect("six blocks"); // 0..6
        let before = table.clone();
        // a plan of three below block 5: nothing moves, the slots are reserved
        let plan = table.plan_spill(0, 3, 5).expect("a plan");
        let moved: Vec<(usize, u32, u32)> = plan
            .moves()
            .iter()
            .map(|m| (m.block, m.card, m.store))
            .collect();
        assert_eq!(moved, vec![(0, 0, 8), (1, 1, 9), (2, 2, 10)]);
        assert_eq!(
            table.free_blocks(),
            2,
            "the card blocks are still the row's"
        );
        assert_eq!(table.store_free(), 3, "the slots are reserved");
        assert_eq!(table.held_by_spills(), 3);
        assert_eq!(table.mapped(0, 0), Ok(Some(0)), "the row reads the card");
        // no other spill, plan or relocation takes a planned block
        assert_eq!(table.spillable(&[(0, 5)]), Ok(2), "blocks 3 and 4 alone");
        let second = table.plan_spill(0, 8, 5).expect("a second plan");
        let second_cards: Vec<u32> = second.moves().iter().map(|m| m.card).collect();
        assert_eq!(second_cards, vec![3, 4]);
        assert_eq!(table.relocate(2).expect("asked"), None);
        assert_eq!(table.renumber_below(1).expect("asked"), None);
        table.cancel_spill(second);
        // the cancel puts the table back exactly
        table.cancel_spill(plan);
        let expected = before_with_plans_ended(&before, &table);
        let mut normalized = table.clone();
        normalized.store_free.sort_unstable();
        normalized.store_unordered = false;
        normalized.spills = None;
        assert_eq!(
            normalized, expected,
            "the cancel puts every other field back"
        );
        assert_eq!(table.store_free(), 6);
        assert_eq!(table.held_by_spills(), 0);
        // a commit renames the row and frees the card blocks as a spill does
        let plan = table.plan_spill(0, 3, 5).expect("a plan");
        let (row, committed) = table.commit_spill(plan).expect("a commit");
        let mut synchronous = before.clone();
        let (spilled_row, spilled) = synchronous.spill(0, 3, 5).expect("a spill");
        assert_eq!(committed, spilled);
        assert_eq!(entries(&row), entries(&spilled_row));
        assert_eq!(table.free_blocks(), synchronous.free_blocks());
        assert_eq!(table.store_free(), synchronous.store_free());
        assert_eq!(table.held_by_spills(), 0);
        assert_eq!(table.planned_spills(), 0);
        // an unmap between plan and commit voids that move, even where the block maps again at its index
        table.release(0).expect("released");
        table.map_through(0, 96).expect("six blocks again");
        let plan = table.plan_spill(0, 2, 5).expect("a plan");
        let cards: Vec<u32> = plan.moves().iter().map(|m| m.card).collect();
        assert_eq!(cards, vec![0, 1]);
        table.truncate(0, 16).expect("cut to one block"); // block 1 unmapped: its move is void
        assert_eq!(table.held_by_spills(), 1);
        table.map_through(0, 32).expect("block 1 mapped again"); // the lowest free: card 1 again
        assert_eq!(table.mapped(0, 1), Ok(Some(1)));
        let (row, committed) = table.commit_spill(plan).expect("a commit");
        let committed: Vec<(usize, u32)> = committed.iter().map(|m| (m.block, m.card)).collect();
        assert_eq!(
            committed,
            vec![(0, 0)],
            "block 1's new bytes are never the store's"
        );
        assert_eq!(&entries(&row)[..2], &[8, 1]);
        assert_eq!(table.store_free(), 5, "the void move's slot went back");
        table.release(0).expect("released");
        assert_eq!((table.free_blocks(), table.store_free()), (8, 6));
        // an abandoned plan keeps its slots reserved for good and gives the row its blocks back
        table.map_through(0, 96).expect("six blocks again");
        let plan = table.plan_spill(0, 2, 5).expect("a plan");
        table.abandon_spill(plan);
        assert_eq!(table.held_by_spills(), 0);
        assert_eq!(
            table.store_free(),
            4,
            "two slots a lost copy may still write"
        );
        assert_eq!(table.spillable(&[(0, 5)]), Ok(5), "the blocks spill again");
    }

    /// **The table `before` was, compared field by field with the table after a plan and its
    /// cancel**: equal once each is normalized (its store's free slots as a set, their order flag, and
    /// its plans' record, which only a plan creates), every reserved slot free again, no plan left and
    /// no block still marked. Answers the normalized `after`.
    fn before_with_plans_ended(before: &BlockTable, after: &BlockTable) -> BlockTable {
        let normalize = |table: &BlockTable| {
            let mut table = table.clone();
            table.store_free.sort_unstable();
            table.store_unordered = false;
            table.spills = None;
            table
        };
        let spills = after.spills.as_ref().expect("planned");
        assert!(spills.plans.is_empty(), "no plan stays");
        assert!(
            spills.planned.iter().all(|mark| *mark == 0),
            "no block stays planned"
        );
        let (expected, got) = (normalize(before), normalize(after));
        assert_eq!(
            expected.store_free, got.store_free,
            "every reserved slot is free again"
        );
        expected
    }

    /// **A cut that ends inside a planned block voids that block's move**: the kept block is
    /// written again past the cut, so the commit leaves it on the card.
    #[test]
    fn a_cut_inside_a_planned_block_voids_its_move() {
        let geometry = CacheGeometry::new(256, 2, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(6).expect("a store");
        table.map_through(0, 96).expect("six blocks"); // 0..6
        let plan = table.plan_spill(0, 3, 5).expect("a plan"); // blocks 0, 1, 2
        table.truncate(0, 40).expect("cut inside block 2");
        assert_eq!(table.held_by_spills(), 2, "block 2's move is void");
        let (_, committed) = table.commit_spill(plan).expect("a commit");
        let cards: Vec<u32> = committed.iter().map(|moved| moved.card).collect();
        assert_eq!(cards, vec![0, 1]);
        assert_eq!(
            table.mapped(0, 2),
            Ok(Some(2)),
            "the rewritten block stays on the card"
        );
    }

    /// **A step that begins below what its region holds names what it would write below the card,
    /// and the block it begins inside fills back ahead of the promises' floor** (ADR-0069 amendment
    /// of 2026-11-25, decisions 1 to 3): the blocks wholly past the step are counted for the cut,
    /// the block it begins inside is the one that fills; the fill takes the lowest free card block
    /// where the fill ahead of need plans nothing for the promises, is planned once, and its commit
    /// leaves the block on the card and its slot free. A step at or past what the region holds, and
    /// one whose blocks are the card's, name nothing.
    ///
    /// **Mutation.** Count the block the step begins inside among the blocks past it, leave a card
    /// block a planned spill holds unnamed, keep the promises' floor in the write's fill, or plan a
    /// block a fill already holds: this fails.
    #[test]
    fn a_step_below_a_spilled_block_names_it_and_its_block_fills_back() {
        let geometry = CacheGeometry::new(256, 2, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(6).expect("a store");
        table.map_through(0, 96).expect("six blocks"); // 0..6
        let plan = table.plan_spill(0, 4, 5).expect("a plan"); // blocks 0..4
        let (_, spilled) = table.commit_spill(plan).expect("a commit");
        assert_eq!(spilled.len(), 4);
        let none = WritesBelow::default();
        // a spill planned and not yet committed: its card blocks from the step's own are leaving
        let planned = table.plan_spill(0, 1, 5).expect("a plan"); // block 4
        for base in [70, 64] {
            assert_eq!(
                table.writes_below_the_card(0, base),
                Ok(WritesBelow { leaving: 1, ..none })
            );
        }
        assert_eq!(table.writes_below_the_card(0, 80), Ok(none));
        table.cancel_spill(planned);
        // growth, and a rewind into the card's own blocks: nothing below the card
        assert_eq!(table.writes_below_the_card(0, 96), Ok(none));
        assert_eq!(table.writes_below_the_card(0, 200), Ok(none));
        assert_eq!(table.writes_below_the_card(0, 70), Ok(none));
        // inside block 2: it fills, block 3 past it is cut; on a boundary every block past is cut
        assert_eq!(
            table.writes_below_the_card(0, 40),
            Ok(WritesBelow {
                inside: Some(2),
                past: 1,
                ..none
            })
        );
        assert_eq!(
            table.writes_below_the_card(0, 32),
            Ok(WritesBelow {
                inside: None,
                past: 2,
                ..none
            })
        );
        assert_eq!(
            table.writes_below_the_card(0, 0),
            Ok(WritesBelow {
                inside: None,
                past: 4,
                ..none
            })
        );
        table.truncate(0, 40).expect("cut inside block 2");
        assert_eq!(
            table.writes_below_the_card(0, 40),
            Ok(WritesBelow {
                inside: Some(2),
                past: 0,
                ..none
            })
        );
        assert_eq!(
            table.store_free(),
            3,
            "block 3's slot went back with the cut"
        );
        // the other region is promised every free card block: the fill ahead of need plans nothing
        table.reserve(1, 128).expect("a promise");
        let ahead = table.plan_fill(0, 1).expect("a plan");
        assert!(
            ahead.is_empty(),
            "a fill ahead of need took a promised block"
        );
        table.cancel_fill(ahead);
        let free = table.free_blocks();
        let fill = table.plan_fill_for_write(0, 2).expect("a plan");
        assert_eq!(fill.moves().len(), 1);
        assert_eq!(fill.moves()[0].block, 2);
        assert_eq!(table.free_blocks(), free - 1);
        assert_eq!(table.fill_planned_of(0, 2), Ok(true));
        // planned once; a block on the card and one the region does not hold plan nothing
        for block in [2, 5, 7] {
            let again = table.plan_fill_for_write(0, block).expect("a plan");
            assert!(again.is_empty(), "block {block} was planned");
            table.cancel_fill(again);
        }
        let card = fill.moves()[0].card;
        let (_, committed) = table.commit_fill(fill).expect("a commit");
        assert_eq!(committed.len(), 1);
        assert_eq!(table.mapped(0, 2), Ok(Some(card)));
        assert_eq!(table.writes_below_the_card(0, 40), Ok(none));
        assert_eq!(table.store_free(), 4);
        // no free card block: the plan is empty (the caller's room road spills one first)
        table.map_through(1, 112).expect("the free blocks mapped");
        assert_eq!(table.free_blocks(), 0);
        let short = table.plan_fill_for_write(0, 1).expect("a plan");
        assert!(short.is_empty());
        table.cancel_fill(short);
    }

    /// **A table with a run grain keeps each row's growth in runs of the grain; one without takes
    /// the lowest free block** ([`BlockTable::with_run_grain`]): three rows growing a block in
    /// turn, a grain of four over sixteen blocks, hold `0..4`, `4..8`, `8..12`, and a row past its
    /// grain starts the lowest grain wholly free; the same turns without a grain interleave
    /// (`0,3,6,9`). With no grain wholly free the growth takes the lowest free block, a block at
    /// or past the limit is never taken, and every count is the grainless table's.
    ///
    /// **Mutation.** Take the lowest free block whatever the grain, lengthen a run across a grain's
    /// end, start a run in a grain another row holds a block of, or take a block past the limit:
    /// this fails.
    #[test]
    fn a_run_grain_keeps_a_rows_growth_in_runs() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let blocks_of = |table: &BlockTable, row: usize, held: usize| -> Vec<u32> {
            (0..held)
                .map(|block| table.mapped(row, block).expect("a row").expect("mapped"))
                .collect()
        };
        let mut grained = BlockTable::pooled(geometry, 16)
            .expect("a pool")
            .with_run_grain(4);
        let mut plain = BlockTable::pooled(geometry, 16).expect("a pool");
        for held in 1..=4 {
            for row in 0..3 {
                grained.map_through(row, held * 16).expect("a block");
                plain.map_through(row, held * 16).expect("a block");
            }
        }
        assert_eq!(blocks_of(&grained, 0, 4), [0, 1, 2, 3]);
        assert_eq!(blocks_of(&grained, 1, 4), [4, 5, 6, 7]);
        assert_eq!(blocks_of(&grained, 2, 4), [8, 9, 10, 11]);
        assert_eq!(blocks_of(&plain, 0, 4), [0, 3, 6, 9]);
        assert_eq!(grained.free_blocks(), plain.free_blocks());
        assert_eq!(grained.held_extent(), plain.held_extent());
        // past its grain a row starts the lowest grain wholly free, never the next row's
        grained.map_through(0, 5 * 16).expect("a fifth block");
        assert_eq!(blocks_of(&grained, 0, 5), [0, 1, 2, 3, 12]);
        // no grain wholly free now: the lowest free block, and then its run goes on
        grained.map_through(1, 6 * 16).expect("two more blocks");
        assert_eq!(blocks_of(&grained, 1, 6), [4, 5, 6, 7, 13, 14]);
        // a released grain is taken whole again by the next row that starts a run
        grained.release(2).expect("a release");
        grained.map_through(3, 2 * 16).expect("two blocks");
        assert_eq!(blocks_of(&grained, 3, 2), [8, 9]);
        // a block at or past the limit is never taken: a grain the limit cuts is not wholly free
        let mut limited = BlockTable::pooled(geometry, 16)
            .expect("a pool")
            .with_run_grain(4);
        limited.limit_blocks(6).expect("a limit");
        limited.map_through(0, 4 * 16).expect("four blocks");
        limited.map_through(1, 2 * 16).expect("two blocks");
        assert_eq!(blocks_of(&limited, 0, 4), [0, 1, 2, 3]);
        assert_eq!(blocks_of(&limited, 1, 2), [4, 5]);
        assert_eq!(limited.free_blocks(), 0);
        assert!(limited.map_through(1, 3 * 16).is_err());
        // with room below the limit again, the run does not go on into the block at the limit
        limited.release(0).expect("a release");
        limited.map_through(1, 3 * 16).expect("a third block");
        assert_eq!(blocks_of(&limited, 1, 3), [4, 5, 0]);
        // and a new row takes the lowest free block, never the wholly free grain past the limit
        limited.map_through(2, 16).expect("a block");
        assert_eq!(blocks_of(&limited, 2, 1), [1]);
        // a run never crosses its grain's end: a row whose last block ends a grain starts the
        // lowest grain wholly free (here the one a release freed), not the block after it
        let mut crossing = BlockTable::pooled(geometry, 16)
            .expect("a pool")
            .with_run_grain(4);
        crossing.map_through(0, 4 * 16).expect("grain 0");
        crossing.map_through(1, 4 * 16).expect("grain 1");
        crossing.release(0).expect("a release");
        crossing.map_through(1, 5 * 16).expect("a fifth block");
        assert_eq!(blocks_of(&crossing, 1, 5), [4, 5, 6, 7, 0]);
        // a run never starts in a grain another row holds a block of while a grain is wholly free:
        // row 2 took block 3 while the limit left no grain free; with the limit raised and row 0
        // released, grain 0 has its first block free and block 3 held, and a new row takes grain 2
        let mut partial = BlockTable::pooled(geometry, 12)
            .expect("a pool")
            .with_run_grain(4);
        partial.limit_blocks(8).expect("a limit");
        partial.map_through(0, 3 * 16).expect("blocks 0 to 2");
        partial.map_through(1, 3 * 16).expect("blocks 4 to 6");
        partial.map_through(2, 16).expect("block 3");
        assert_eq!(blocks_of(&partial, 2, 1), [3]);
        partial.limit_blocks(12).expect("the limit raised");
        partial.release(0).expect("a release");
        partial.map_through(3, 16).expect("a block");
        assert_eq!(blocks_of(&partial, 3, 1), [8]);
    }

    /// **A fill moves a region's store slots back onto the card, newest first, and its commit renames
    /// the row and every holder**: region 0 spills its first four blocks (slots 8-11) and publishes its
    /// first two; a fill plan of three chooses the newest store blocks (blocks 3, 2, 1) and hands them
    /// the lowest free card blocks in block order (a run of slots onto a run of card blocks), the row
    /// unchanged until the commit; the commit renames the row, moves
    /// each slot's holders (row and handle) to its card block, names the handle's rename and gives every
    /// slot back; a second plan finds only block 0 left; a cancel gives its card block back exactly.
    ///
    /// **Mutation.** Fill oldest first, leave the row naming the slot, keep the slot's holder, forget
    /// the handle's rename or hand out a planned card block: this fails.
    #[test]
    fn a_fill_moves_store_slots_back_onto_the_card_newest_first() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(4).expect("a store");
        table.spill_frozen_blocks();
        table.map_through(0, 96).expect("six blocks"); // 0..6
        let (_, spilled) = table.spill(0, 4, 4).expect("a spill");
        assert_eq!(spilled.len(), 4);
        let handle = table.share(0, 2).expect("a handle over two store slots");
        assert_eq!(handle, vec![8, 9]);
        let free = table.free_blocks();
        let plan = table.plan_fill(0, 3).expect("a plan");
        let moves: Vec<(usize, u32, u32)> = plan
            .moves()
            .iter()
            .map(|moved| (moved.block, moved.card, moved.store))
            .collect();
        assert_eq!(
            moves,
            vec![(1, 0, 9), (2, 1, 10), (3, 2, 11)],
            "the newest three, a run of slots onto a run of card blocks"
        );
        assert_eq!(table.free_blocks(), free - 3, "the card blocks are taken");
        assert_eq!(
            table.mapped(0, 3),
            Ok(Some(11)),
            "the row reads the slot until the commit"
        );
        assert_eq!(table.reserved_by_fills(), 3);
        assert_eq!(
            table.held_extent(),
            6,
            "the planned card blocks count as held"
        );
        // a block the plan holds is no other map's
        table.map_through(1, 16).expect("a block");
        assert!(
            table
                .mapped(1, 0)
                .expect("asked")
                .is_some_and(|card| card > 2)
        );
        let (row, committed) = table.commit_fill(plan).expect("a commit");
        assert_eq!(committed.len(), 3);
        assert!(row.to_send().is_some(), "the row is sent");
        assert_eq!(
            (0..6)
                .map(|block| table.mapped(0, block).expect("asked").expect("mapped"))
                .collect::<Vec<_>>(),
            vec![8, 0, 1, 2, 4, 5]
        );
        assert_eq!(table.holders(9), 0, "the slot has no holder left");
        assert_eq!(
            table.holders(0),
            2,
            "the row and the handle hold the card block"
        );
        assert_eq!(table.holders(2), 1);
        assert_eq!(table.store_free(), 3, "three slots back");
        assert_eq!(
            table.take_renamed(),
            vec![(9, 0)],
            "the handle's slot is renamed"
        );
        let again = table.plan_fill(0, 8).expect("a plan");
        assert_eq!(again.moves().len(), 1, "only block 0 is left in the store");
        let before = table.free_blocks();
        table.cancel_fill(again);
        assert_eq!(
            table.free_blocks(),
            before + 1,
            "a cancel gives its card block back"
        );
        assert_eq!(table.mapped(0, 0), Ok(Some(8)));
        assert_eq!(table.planned_fills(), 0);
    }

    /// **A store has deep slots behind its own, and a spill never takes one** (ADR-0069 amendment of
    /// 2026-11-23): deep ids start at the store's end; a spill stops when the store's own slots are
    /// taken with deep slots free; a sink moves a region's oldest store slots deep and the store has
    /// room again; a rise brings them back; the counts of a table without deep slots do not move.
    ///
    /// **Mutation.** Let a spill pop a deep slot, count deep slots in `store_free`, leave the row
    /// naming the slot it left, give a sunk slot back to the deep list, or let a handle or a
    /// second row take a deep slot: this fails.
    #[test]
    fn a_store_has_deep_slots_a_spill_never_takes_and_a_sink_and_a_rise_move_between() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        assert_eq!(
            table.add_deep_store(4),
            Err(CapacityRefusal::SharingUnsupported),
            "no store to lie behind"
        );
        table.add_store(3).expect("a store"); // 8, 9, 10
        assert!(table.plan_sink(0, 1, 8).is_err(), "no deep slots yet");
        assert!(table.add_deep_store(0).is_err());
        table.add_deep_store(4).expect("deep slots"); // 11..15
        assert!(table.add_deep_store(4).is_err(), "set once");
        assert_eq!(
            (table.deep_base(), table.deep_slots(), table.deep_free()),
            (11, 4, 4)
        );
        assert_eq!((table.store_slots(), table.store_free()), (3, 3));
        assert!(table.is_store(10) && !table.is_deep(10));
        assert!(table.is_store(14) && table.is_deep(14) && !table.is_store(15));
        assert!(
            table.cut_store(2).is_err(),
            "a store with deep slots is not cut"
        );
        // region 0 holds six blocks and spills five: three store slots, and no deep one
        table.map_through(0, 96).expect("six blocks");
        let (_, spilled) = table.spill(0, 5, 5).expect("a spill");
        let slots: Vec<u32> = spilled.iter().map(|moved| moved.store).collect();
        assert_eq!(slots, [8, 9, 10], "the store's own slots and no more");
        assert_eq!((table.store_free(), table.deep_free()), (0, 4));
        assert_eq!(table.deep_held(0), Ok(0));
        // a sink of the two oldest: the row unchanged until the commit
        let plan = table.plan_sink(0, 2, 6).expect("a plan");
        assert_eq!(
            plan.moves(),
            [
                ShiftedBlock {
                    block: 0,
                    from: 8,
                    to: 11
                },
                ShiftedBlock {
                    block: 1,
                    from: 9,
                    to: 12
                }
            ]
        );
        assert_eq!(table.mapped(0, 0), Ok(Some(8)));
        assert_eq!((table.deep_free(), table.planned_shifts()), (2, 1));
        // a slot under a plan is neither sunk again nor filled back to the card
        assert!(table.plan_sink(0, 1, 1).expect("a plan").is_empty());
        let fill = table.plan_fill(0, 8).expect("a plan");
        assert_eq!(fill.moves().len(), 1, "slot 10 alone");
        table.cancel_fill(fill);
        let (row, committed) = table.commit_shift(plan).expect("a commit");
        assert_eq!(committed.len(), 2);
        assert!(row.to_send().is_some());
        assert_eq!(table.mapped(0, 0), Ok(Some(11)));
        assert_eq!(table.mapped(0, 1), Ok(Some(12)));
        assert_eq!(table.mapped(0, 2), Ok(Some(10)));
        assert_eq!((table.store_free(), table.deep_free()), (2, 2));
        assert_eq!((table.deep_held(0), table.planned_shifts()), (Ok(2), 0));
        assert_eq!((table.holders(11), table.holders(8)), (1, 0));
        // no handle is taken over a deep slot and no row attaches one: it keeps its one holder
        assert_eq!(
            table.share(0, 2),
            Err(CapacityRefusal::FrozenBlock {
                region: 0,
                block: 0
            })
        );
        assert_eq!(
            table.adopt(1, &[11]).map(|_| ()),
            Err(CapacityRefusal::FrozenBlock {
                region: 1,
                block: 0
            })
        );
        assert_eq!((table.holders(11), table.held(1)), (1, Ok(0)));
        // the store has room again: the next spill takes the slots the sink left
        let (_, more) = table.spill(0, 2, 5).expect("a spill");
        let slots: Vec<u32> = more.iter().map(|moved| moved.store).collect();
        assert_eq!(slots, [8, 9]);
        // a deep slot is not filled to the card; it rises, where the store has a slot
        let fill = table.plan_fill(0, 8).expect("a plan");
        assert!(fill.moves().iter().all(|moved| !table.is_deep(moved.store)));
        table.cancel_fill(fill);
        assert!(
            table.plan_rise(0, 2).expect("a plan").is_empty(),
            "no store slot free"
        );
        let fill = table.plan_fill(0, 1).expect("a plan");
        let (_, filled) = table.commit_fill(fill).expect("a commit");
        assert_eq!(filled.len(), 1);
        let plan = table.plan_rise(0, 2).expect("a plan");
        assert_eq!(plan.moves().len(), 1, "one store slot came free");
        let (from, to) = (plan.moves()[0].from, plan.moves()[0].to);
        assert!(table.is_deep(from) && !table.is_deep(to));
        let (_, risen) = table.commit_shift(plan).expect("a commit");
        assert_eq!(risen.len(), 1);
        assert_eq!((table.deep_held(0), table.deep_free()), (Ok(1), 3));
        // everything goes back where it came from
        table.release(0).expect("released");
        assert_eq!((table.store_free(), table.deep_free()), (3, 4));
        assert_eq!(table.free_blocks(), 8);
    }

    /// **A limit holds the promises to what they were granted from** ([`BlockTable::limit_blocks`]
    /// with deep slots, ADR-0069 amendment of 2026-11-23, decisions 6 and 8): a promise granted
    /// against an unpromised region's blocks that can sink is not refused by the limit a backend
    /// sets as it backs its extents; a lower limit counts those blocks within the deep slots, a
    /// promised region's deep blocks as the store slots their rise takes, and the staged
    /// region's own oldest blocks as far as its window reaches. A limit not below the one in
    /// force is never refused for the promises. Without deep slots a lower limit counts the free
    /// blocks alone, as before.
    ///
    /// **Mutation.** Count the free blocks alone, count what can sink past the deep slots, leave
    /// the rises uncharged, cap the staged region's own blocks at its unmapped promise, or hold
    /// the limit in force to the rule: each fails (run 2026-11-24).
    #[test]
    fn a_limit_holds_the_promises_to_what_they_were_granted_from() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(3).expect("a store"); // 8, 9, 10
        table.add_deep_store(4).expect("deep slots"); // 11..15
        table.reserve(0, 96).expect("six blocks");
        table.map_through(0, 96).expect("mapped");
        table.reserve(0, 0).expect("released");
        // region 1 is promised eight blocks: five free, and four of region 0's six can sink
        table.reserve(1, 128).expect("eight blocks");
        table
            .limit_blocks(8)
            .expect("the whole pool: 5 free + 4 that can sink");
        table.limit_blocks(7).expect("one block withheld: 4 + 4");
        assert_eq!(
            table.limit_blocks(6),
            Err(CapacityRefusal::PoolExhausted { wanted: 8, free: 7 }),
            "two withheld: three free and no more than the four deep slots"
        );
        assert_eq!(table.block_limit(), 7, "a refused limit changes nothing");
        table.limit_blocks(8).expect("raised again");
        // region 0's last three blocks spill and sink; region 1's request ends; region 0 is
        // promised again, its three deep blocks rising: eight blocks against eight free
        let (_, spilled) = table.spill(0, 3, 6).expect("a spill");
        assert_eq!(spilled.len(), 3);
        let plan = table.plan_sink(0, 3, 6).expect("a plan");
        table.commit_shift(plan).expect("a commit");
        table.reserve(1, 0).expect("released");
        table.reserve(0, 176).expect("its six and five more");
        table
            .limit_blocks(8)
            .expect("5 unmapped + 3 rising against 5 + 3 free");
        assert_eq!(
            table.limit_blocks(7),
            Err(CapacityRefusal::PoolExhausted { wanted: 8, free: 7 }),
            "a rise takes a store slot: the limit counts it"
        );
        // **the staged region's own blocks** (decision 8): eleven card blocks, one store slot,
        // twenty deep ones, a window of twelve. Region 0 holds ten blocks idle; region 1 is
        // promised five against them; region 0 is promised thirteen and staged, three new blocks
        // against what its own oldest free below the store. One card block withheld leaves one
        // free block for eight unmapped: held by the twelve region 0 may still sink.
        let mut table = BlockTable::pooled(geometry, 11).expect("a pool");
        table.add_store(1).expect("a store");
        table.add_deep_store(20).expect("deep slots");
        table.set_stage_window(12).expect("a window");
        table.reserve(0, 160).expect("ten blocks");
        table.map_through(0, 160).expect("mapped");
        table.reserve(0, 0).expect("released");
        table
            .reserve(1, 80)
            .expect("five blocks against region 0's that can sink");
        table.reserve(0, 208).expect("thirteen blocks");
        assert_eq!(
            table.staged_regions().first().copied(),
            Some(0),
            "past the card and the store"
        );
        table
            .limit_blocks(10)
            .expect("1 free + 12 of its own against 5 + 3 unmapped");
        assert_eq!(table.block_limit(), 10);
        // **the limit in force is never refused for the promises**: a handle published over
        // five of an idle region's six blocks leaves one that can sink, so region 1's eight
        // rest on six; the limit in force withholds nothing, one block less is refused
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(3).expect("a store");
        table.add_deep_store(4).expect("deep slots");
        table.reserve(0, 96).expect("six blocks");
        table.map_through(0, 96).expect("mapped");
        table.reserve(0, 0).expect("released");
        table.reserve(1, 128).expect("eight blocks");
        let _handle = table.share(0, 5).expect("a handle");
        table.limit_blocks(8).expect("the limit in force");
        assert_eq!(
            table.limit_blocks(7),
            Err(CapacityRefusal::PoolExhausted { wanted: 8, free: 5 })
        );
        // a table without deep slots answers as before: the free blocks alone
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(3).expect("a store");
        table.reserve(0, 96).expect("six blocks");
        table.map_through(0, 96).expect("mapped");
        table.reserve(0, 0).expect("released");
        table.reserve(1, 80).expect("five blocks");
        table.limit_blocks(8).expect("five free");
        assert_eq!(
            table.limit_blocks(7),
            Err(CapacityRefusal::PoolExhausted { wanted: 5, free: 4 })
        );
    }

    /// **A promise counts the deep slots behind the regions nobody promised, and the promised
    /// regions stay within the card and the store** (ADR-0069 amendment of 2026-11-23, decisions 5
    /// and 6). Eight card blocks, three store slots, four deep ones:
    ///
    /// - while region 0 holds its promise, its six blocks are no room for region 1;
    /// - once region 0's request ends (its promise released, its blocks kept), its blocks are room
    ///   as far as deep slots are free: four of the six, so region 1 is promised eight blocks and
    ///   not ten, and a third region one block and not two;
    /// - a block a prefix handle holds beside its row never sinks and is no room;
    /// - the room does not move as the blocks spill and sink (what a sink frees in the store is
    ///   what it took of the deep slots);
    /// - region 0, three of its blocks in deep slots, is promised again only where they can rise:
    ///   refused while region 1's promise holds the card and the store, granted once it ends;
    /// - a claim of no new block asks no room, and a table without deep slots answers as before.
    ///
    /// **Mutation.** Count a promised region's blocks as sinkable, count past the free deep
    /// slots, count a block a handle holds, drop the region's own deep blocks from its promise
    /// (the re-promise is then granted with no slot to rise into), or leave another promised
    /// region's deep blocks uncharged: each fails (run 2026-11-23).
    #[test]
    fn a_promise_counts_deep_slots_behind_unpromised_regions_and_promised_ones_stay_shallow() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(3).expect("a store"); // 8, 9, 10
        // without deep slots an idle region's blocks are no room
        table.reserve(0, 96).expect("six blocks");
        table.map_through(0, 96).expect("mapped");
        table.reserve(0, 0).expect("released");
        assert_eq!(table.room_for(1), Ok(5), "two card blocks and the store");
        table.add_deep_store(4).expect("deep slots"); // 11..15
        // promised again (nothing of it is deep): its blocks are no room for region 1
        table.reserve(0, 96).expect("six blocks");
        assert_eq!(table.room_for(1), Ok(5));
        assert_eq!(
            table.reserve(1, 128),
            Err(CapacityRefusal::PoolExhausted { wanted: 8, free: 5 })
        );
        // its request ends: four of its six blocks can sink
        table.reserve(0, 0).expect("released");
        assert_eq!(table.room_for(1), Ok(9));
        assert_eq!(
            table.reserve(1, 160),
            Err(CapacityRefusal::PoolExhausted {
                wanted: 10,
                free: 9
            })
        );
        table.reserve(1, 128).expect("eight blocks");
        assert_eq!(table.room_for(2), Ok(1), "nine less region 1's eight");
        assert_eq!(
            table.reserve(2, 32),
            Err(CapacityRefusal::PoolExhausted { wanted: 2, free: 1 })
        );
        // a block a handle holds beside its row is no room: three of the five left can sink
        let handle = table.share(0, 1).expect("a handle over the first block");
        assert_eq!(
            table.room_for(2),
            Ok(1),
            "five sole-held blocks still pass the four deep slots"
        );
        let second = table.share(0, 3).expect("a handle over three");
        assert_eq!(
            table.room_for(2),
            Ok(0),
            "three sole-held blocks: 5 + 3 - 8"
        );
        table.unshare(&second).expect("given back");
        table.unshare(&handle).expect("given back");
        assert_eq!(table.room_for(2), Ok(1));
        // the room does not move as region 0's blocks spill and sink
        let (_, spilled) = table.spill(0, 3, 6).expect("a spill");
        assert_eq!(spilled.len(), 3);
        assert_eq!(
            table.room_for(2),
            Ok(1),
            "spilled: 5 + 0 free, four can sink"
        );
        let plan = table.plan_sink(0, 3, 6).expect("a plan");
        assert_eq!(plan.moves().len(), 3);
        table.commit_shift(plan).expect("a commit");
        assert_eq!((table.deep_held(0), table.deep_free()), (Ok(3), 1));
        assert_eq!(
            table.room_for(2),
            Ok(1),
            "sunk: 5 + 3 free, one more can sink"
        );
        // region 0 asks again with three blocks in deep slots: they cannot rise while region 1's
        // promise holds the card and the store (8 + 6 blocks over 11)
        assert_eq!(table.room_for(0), Ok(0));
        assert_eq!(
            table.reserve(0, 96),
            Err(CapacityRefusal::PoolExhausted { wanted: 3, free: 0 })
        );
        // a claim of no new block asks no room
        assert_eq!(table.map_through(0, 96), Ok(false));
        // region 1's request ends having mapped nothing: region 0's blocks can rise
        table.reserve(1, 0).expect("released");
        assert_eq!(table.room_for(0), Ok(5), "eight free less its own three");
        table.reserve(0, 176).expect("its six and five more");
        assert_eq!(
            table.reserve(0, 192),
            Err(CapacityRefusal::PoolExhausted { wanted: 9, free: 8 })
        );
        // and a promised region's deep blocks hold a store slot each against the others
        assert_eq!(table.room_for(1), Ok(0), "8 free - 5 unmapped - 3 rising");
        // **the store slots a sink can free for a spill**: an unpromised region's own, within
        // the free deep slots; none of a promised region's, of the asker's, or without deep slots
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(3).expect("a store");
        table.map_through(0, 96).expect("six blocks");
        let (_, spilled) = table.spill(0, 3, 6).expect("a spill");
        assert_eq!(spilled.len(), 3);
        assert_eq!(table.sinkable_store_slots(Some(1)), 0, "no deep slots");
        table.add_deep_store(2).expect("deep slots");
        assert_eq!(
            table.sinkable_store_slots(Some(1)),
            2,
            "three slots, two deep ones free"
        );
        assert_eq!(table.sinkable_store_slots(None), 2);
        assert_eq!(
            table.sinkable_store_slots(Some(0)),
            0,
            "the asker's own never sink for it"
        );
        table.reserve(0, 96).expect("promised");
        assert_eq!(
            table.sinkable_store_slots(Some(1)),
            0,
            "a promised region's stay"
        );
    }

    /// **A need within the card's whole range and the store is never staged, whatever the limit
    /// withholds now** (decision 8; the 3090's card run of step 6d, 2026-11-24): on a pool backed on demand
    /// the limit stands at the extents backed so far, zero at the load. A region whose need the
    /// card and the store hold is refused by the ordinary shortfall while the limit is short of
    /// it and promised unstaged once the limit is raised; one past the whole range is asked as a
    /// staged region at any limit.
    ///
    /// **Mutation.** Read the staging range below the limit: the first reserve is granted from
    /// the stage window and the region is staged (run 2026-11-24).
    #[test]
    fn a_region_the_card_and_the_store_hold_is_not_staged_below_the_limit() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(3).expect("a store");
        table.add_deep_store(6).expect("deep slots");
        table.set_stage_window(4).expect("a window");
        // a pool backed on demand hands out no block until one is backed
        table.limit_blocks(0).expect("nothing backed");
        assert_eq!(table.region_reach(), 15, "the whole range, not the limit's");
        // five blocks: within eight on the card and three in the store
        assert_eq!(
            table.reserve(0, 80),
            Err(CapacityRefusal::PoolExhausted { wanted: 5, free: 3 }),
            "the ordinary shortfall: the store's slots alone are free"
        );
        assert_eq!(table.staged_regions().first().copied(), None);
        table.limit_blocks(2).expect("one extent backed");
        table
            .reserve(0, 80)
            .expect("two on the card, three in the store");
        assert_eq!(table.staged_regions().first().copied(), None);
        table.reserve(0, 0).expect("released");
        // twelve blocks pass the card and the store at any limit: asked as a staged region (its
        // room counts the stage window's four slots), and staged once the card is backed
        assert_eq!(
            table.reserve(0, 192),
            Err(CapacityRefusal::PoolExhausted {
                wanted: 12,
                free: 9
            })
        );
        table.limit_blocks(8).expect("the card backed");
        table.reserve(0, 192).expect("staged");
        assert_eq!(table.staged_regions().first().copied(), Some(0));
    }

    /// **A store that is the device's lowest tier is promised to one region at a time** (the
    /// owner's decision of 2026-11-23 on a one-memory device, decision 9): a pool of 8 card
    /// blocks and a tier of 12 slots, regions of 16 blocks.
    /// - set once, on a store with no deep slots; a table so set takes none;
    /// - two requests that each fit the card and together pass it: the second waits for the
    ///   card (it was promised onto the store before), whatever the tier has free;
    /// - an idle row's card blocks count as far as the tier can take them, and its promise for a
    ///   new turn takes a card block for each of its tier blocks (they fill back);
    /// - one request past the card is promised the tier, one at a time, and a refused promise
    ///   leaves the tier whose it was; its release frees it for the next;
    /// - a request the card holds runs beside the tiered one, which gives way down to its floor
    ///   (two blocks here).
    ///
    /// **Mutation.** Promise every region from the card and the store (the rule before), count
    /// an idle row's blocks past the tier's free slots, leave a row's own tier blocks out of what
    /// its promise takes, promise the tier to a second region, or keep it after a refusal: each
    /// fails.
    #[test]
    fn a_store_that_is_the_tier_is_promised_to_one_region() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        assert_eq!(
            table.hold_the_store_for_one_region(8, 2),
            Err(CapacityRefusal::SharingUnsupported),
            "no store"
        );
        table.add_store(12).expect("the tier");
        for card in [0, 9] {
            assert_eq!(
                table.hold_the_store_for_one_region(card, 1),
                Err(CapacityRefusal::OffsetOverflow { at: card }),
                "a card of no block, or past the table's range"
            );
        }
        for floor in [0, 9] {
            assert_eq!(
                table.hold_the_store_for_one_region(8, floor),
                Err(CapacityRefusal::OffsetOverflow { at: floor }),
                "a floor of no block, or past the card"
            );
        }
        assert!(!table.store_is_the_tier(), "a refusal changes nothing");
        table.hold_the_store_for_one_region(8, 2).expect("set");
        assert!(table.store_is_the_tier());
        assert_eq!(
            table.hold_the_store_for_one_region(8, 2),
            Err(CapacityRefusal::SharingUnsupported),
            "set once"
        );
        assert_eq!(
            table.add_deep_store(4),
            Err(CapacityRefusal::SharingUnsupported),
            "the tier has none below it"
        );
        // two requests of five blocks: the first is promised, the second waits for the card
        table.reserve(0, 80).expect("five of eight");
        assert_eq!(
            table.reserve(1, 80),
            Err(CapacityRefusal::PoolExhausted { wanted: 5, free: 3 }),
            "the tier's twelve free slots are not a second live request's"
        );
        assert_eq!((table.tiered_region(), table.room_for(1)), (None, Ok(3)));
        table.map_through(0, 80).expect("written");
        table
            .reserve(0, 0)
            .expect("the first ended; its row keeps its five blocks");
        // the idle row's five card blocks spill for the next request: 3 free and 5 that can go
        assert_eq!(table.room_for(1), Ok(8));
        table.reserve(1, 128).expect("eight blocks, the whole card");
        let spilled = table.spill(0, 5, 16).expect("the idle row spills");
        assert_eq!(spilled.1.len(), 5);
        table.map_through(1, 128).expect("written");
        table.reserve(1, 0).expect("ended");
        // the first conversation's next turn: six blocks, five of them in the tier. Its promise
        // takes a card block for each (they fill back): of the eight card blocks the idle row
        // holds, seven can spill (the tier has seven free slots), less its own five
        assert_eq!(table.room_for(0), Ok(2));
        table
            .reserve(0, 96)
            .expect("one new block and the five to fill back, of seven");
        assert_eq!(table.tiered_region(), None);
        // a second live request beside it: region 0's unmapped block and its five filling blocks
        // are the card's, so one of the seven is left
        assert_eq!(table.room_for(2), Ok(1));
        table.reserve(0, 0).expect("ended");
        table.release(0).expect("its blocks back");
        table.release(1).expect("and the other row's");
        assert_eq!((table.free_blocks(), table.store_free()), (8, 12));
        // a request past the card that the card and the tier cannot hold beside a live one is
        // refused, and the tier stays nobody's
        table.reserve(1, 80).expect("five live blocks");
        assert_eq!(
            table.reserve(2, 256),
            Err(CapacityRefusal::PoolExhausted {
                wanted: 16,
                free: 15
            })
        );
        assert_eq!(table.tiered_region(), None, "a refusal changes nothing");
        table.reserve(1, 0).expect("ended");
        // one request past the card (twelve blocks) is promised the tier
        table
            .reserve(2, 192)
            .expect("eight on the card, four in the tier");
        assert_eq!(table.tiered_region(), Some(2));
        // a second one past the card waits: of the tiered region's twelve unmapped blocks its
        // floor's two are the card's and ten the tier's, so the card has six for another region
        assert_eq!(
            table.reserve(3, 192),
            Err(CapacityRefusal::PoolExhausted {
                wanted: 12,
                free: 6
            })
        );
        assert_eq!(table.tiered_region(), Some(2), "a refusal changes nothing");
        // **a request the card holds runs beside the tiered one**, which gives way down to its
        // floor: six blocks, and then not one more
        table.reserve(3, 96).expect("six of the card's eight");
        assert_eq!(
            table.reserve(1, 16),
            Err(CapacityRefusal::PoolExhausted { wanted: 1, free: 0 }),
            "the tiered region's floor is nobody else's"
        );
        table.reserve(3, 0).expect("ended");
        // the tiered region wrote eight blocks on the card: the six above its floor spill for
        // another region's room (the tier keeps four slots for the rest of its promise)
        table.map_through(2, 128).expect("written");
        assert_eq!(table.free_blocks(), 0);
        assert_eq!(table.room_for(3), Ok(6));
        table
            .reserve(3, 96)
            .expect("six blocks the tiered region gives");
        assert_eq!(table.room_for(1), Ok(0));
        table.reserve(3, 0).expect("ended");
        // its end frees the tier for the next request past the card
        table.reserve(2, 0).expect("ended");
        table.release(2).expect("its blocks back");
        assert_eq!(table.tiered_region(), None);
        table.reserve(3, 256).expect("sixteen blocks of the twenty");
        assert_eq!(table.tiered_region(), Some(3));
    }

    /// **The tiered region's promise is the store's first, and the card's where the store or its
    /// floor says so** (decision 9; the Mac's served cell of 2026-11-24): a card of 8 blocks, a
    /// floor of 2.
    /// - a tier of 3 slots under a request of 10 blocks: its floor's two and the five the tier
    ///   cannot take are the card's, so one block is left for another region;
    /// - a card whose other regions' promises leave less than the floor promises nobody the
    ///   tier, and does once they leave it.
    ///
    /// **Mutation.** Count the tiered region's whole unmapped promise against the card (no
    /// region beside it is promised a block), none of it (the store's shortfall is promised
    /// twice), or promise the tier without the floor: each fails.
    #[test]
    fn the_tiered_region_takes_the_store_first_and_its_floor_of_the_card() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut small = BlockTable::pooled(geometry, 8).expect("a pool");
        small.add_store(3).expect("a small tier");
        small.hold_the_store_for_one_region(8, 2).expect("set");
        small.reserve(0, 160).expect("ten of the eleven blocks");
        assert_eq!(small.tiered_region(), Some(0));
        assert_eq!(
            small.room_for(1),
            Ok(1),
            "8 less the floor's 2 and the 5 past the tier"
        );
        small.reserve(1, 16).expect("the one block");
        assert_eq!(
            small.reserve(2, 16),
            Err(CapacityRefusal::PoolExhausted { wanted: 1, free: 0 })
        );

        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(12).expect("the tier");
        table.hold_the_store_for_one_region(8, 2).expect("set");
        table.reserve(0, 112).expect("seven of the card's eight");
        assert_eq!(
            table.reserve(1, 192),
            Err(CapacityRefusal::PoolExhausted { wanted: 2, free: 1 }),
            "thirteen blocks are free in all, and the card has one for a floor of two"
        );
        assert_eq!(table.tiered_region(), None, "a refusal changes nothing");
        table.reserve(0, 96).expect("six");
        table
            .reserve(1, 192)
            .expect("its floor on the card, ten in the tier");
        assert_eq!(table.tiered_region(), Some(1));
        // and the first request still grows by nothing past the floor
        assert_eq!(
            table.reserve(0, 112),
            Err(CapacityRefusal::PoolExhausted { wanted: 7, free: 6 })
        );
    }

    /// **A fill leaves the card's side of the promises, and the tiered region's own fill leaves all
    /// it still writes**: a card of 8 blocks, a tier of 12 slots, a floor of 2; a request of 16
    /// blocks with 6 written and spilled whole. Ten blocks are still promised, of which the store's
    /// 6 free slots take 6 and the card 4 (the floor's 2 and the 2 past the store): that is what a
    /// fill of another region leaves. The tiered region writes each of the ten on the card, so its
    /// own fill leaves all ten, and against 8 free blocks nothing fills (the GB10's cell of
    /// 2026-11-24: 574 blocks filled back after every pass of a prompt and spilled for the next).
    /// With four left to write (a decode's quantum) it fills the free blocks past them, newest
    /// first, and past another region's promise beside it. A table that tiers no region keeps
    /// every unmapped promise.
    ///
    /// **Mutation.** Keep the tiered region's whole unmapped promise from another region's fill
    /// (nothing fills back while a request past the card is promised), or nothing of its own from
    /// its own fill (it fills during its prompt what its next pass spills).
    #[test]
    fn a_fill_leaves_the_cards_side_of_a_tiered_promise() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(12).expect("the tier");
        table.hold_the_store_for_one_region(8, 2).expect("set");
        table.reserve(0, 256).expect("sixteen blocks: tiered");
        table.map_through(0, 96).expect("six written");
        assert_eq!(table.spill(0, 6, 16).expect("spilled").1.len(), 6);
        assert_eq!((table.free_blocks(), table.store_free()), (8, 6));
        assert_eq!(
            (table.promised_unmapped(), table.promised_card_unmapped()),
            (10, 4)
        );
        // (a fill of another region leaves the card's side; the tiered region's own fill leaves
        // the ten blocks it still writes, more than the card has free)
        assert_eq!((table.fill_keeps(1), table.fill_keeps(0)), (4, 10));
        let fill = table.plan_fill(0, 8).expect("a plan");
        assert!(fill.is_empty(), "a block its next pass would spill again");
        table.cancel_fill(fill);
        // four blocks left to write: the free blocks past them fill, the newest first
        table.reserve(0, 160).expect("ten blocks");
        assert_eq!(table.tiered_region(), Some(0));
        assert_eq!(table.fill_keeps(0), 4);
        let fill = table.plan_fill(0, 8).expect("a plan");
        assert_eq!(
            fill.moves().len(),
            4,
            "the free blocks past what it still writes"
        );
        table.cancel_fill(fill);
        table.reserve(1, 48).expect("three blocks beside it");
        assert_eq!(
            (table.promised_card_unmapped(), table.fill_keeps(0)),
            (5, 7),
            "the other's three and the tiered region's card part; the other's three and its own four"
        );
        let fill = table.plan_fill(0, 8).expect("a plan");
        assert_eq!(fill.moves().len(), 1, "the free block past both promises");
        table.cancel_fill(fill);
        // **a device that promised the whole window says how far the request writes**: the
        // region's own fill keeps the blocks up to there, never fewer than none, and no other
        // figure moves; its next promise is its own bound again
        table.reserve(1, 0).expect("the other's promise over");
        table.reserve(0, 256).expect("the whole window again");
        let before = (
            table.promised_unmapped(),
            table.promised_card_unmapped(),
            table.fill_keeps(1),
            table.room_for(1),
        );
        assert_eq!(table.fill_keeps(0), 10);
        table.bound_the_tiered_writes(7 * 16);
        assert_eq!(
            table.fill_keeps(0),
            1,
            "seven blocks written at the most, six held"
        );
        table.bound_the_tiered_writes(3 * 16);
        assert_eq!(
            table.fill_keeps(0),
            0,
            "a bound below what it holds keeps nothing"
        );
        table.bound_the_tiered_writes(usize::MAX);
        assert_eq!(
            table.fill_keeps(0),
            10,
            "a bound past the promise is the promise"
        );
        table.bound_the_tiered_writes(7 * 16);
        assert_eq!(
            before,
            (
                table.promised_unmapped(),
                table.promised_card_unmapped(),
                table.fill_keeps(1),
                table.room_for(1),
            ),
            "the bound is the region's own fill's alone"
        );
        let fill = table.plan_fill(0, 8).expect("a plan");
        assert_eq!(
            fill.moves().len(),
            6,
            "every store block: seven free past the one it writes"
        );
        table.cancel_fill(fill);
        table.reserve(0, 256).expect("a new promise");
        assert_eq!(
            table.fill_keeps(0),
            10,
            "the bound went with the promise it was said of"
        );

        let mut plain = BlockTable::pooled(geometry, 8).expect("a pool");
        plain.add_store(12).expect("a store");
        plain.reserve(0, 128).expect("eight blocks");
        plain.map_through(0, 96).expect("six written");
        assert_eq!(
            (plain.promised_unmapped(), plain.promised_card_unmapped()),
            (2, 2)
        );
    }

    /// **A tiered region with nothing left to write still has its floor of the card**: its own
    /// store blocks fill back for it. A card of 8 blocks, a tier of 12 slots, a floor of 2; a
    /// request of 10 blocks written and spilled whole.
    ///
    /// **Mutation.** Charge the floor only as far as the tiered region's unmapped promise: the
    /// region beside it is promised the whole card.
    #[test]
    fn the_tiered_regions_floor_is_charged_where_it_has_nothing_left_to_write() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(12).expect("the tier");
        table.hold_the_store_for_one_region(8, 2).expect("set");
        table.reserve(0, 160).expect("ten blocks: tiered");
        table.map_through(0, 128).expect("eight written");
        assert_eq!(table.spill(0, 8, 16).expect("spilled").1.len(), 8);
        table.map_through(0, 160).expect("the last two written");
        assert_eq!(table.spill(0, 2, 16).expect("spilled").1.len(), 2);
        assert_eq!((table.free_blocks(), table.store_free()), (8, 2));
        assert_eq!(table.room_for(1), Ok(6), "the card less the floor's two");
    }

    /// **An idle row's new turn within the blocks it holds waits where another request was
    /// promised those blocks** (they could spill while it was idle): a card of 8 blocks, a tier
    /// of 12 slots. Row 0 ends holding 5 card blocks; request 1 is promised 6 (3 free and 3 of
    /// row 0's to spill). Row 0's next turn of 4 blocks asks no new block and is refused by the
    /// 3 the card would be short; once request 1 holds its blocks (row 0 spilled for them) the
    /// turn is promised, its 3 tier blocks filling back.
    ///
    /// **Mutation.** Promise a turn that asks no new block without reading the card's account:
    /// the two promises pass the card by three blocks.
    #[test]
    fn an_idle_rows_turn_waits_for_the_blocks_another_request_was_promised() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(12).expect("the tier");
        table.hold_the_store_for_one_region(8, 2).expect("set");
        table.reserve(0, 80).expect("five blocks");
        table.map_through(0, 80).expect("written");
        table
            .reserve(0, 0)
            .expect("ended; the row keeps its blocks");
        table
            .reserve(1, 96)
            .expect("six: three free, three the idle row gives");
        assert_eq!(
            table.reserve(0, 64),
            Err(CapacityRefusal::PoolExhausted { wanted: 3, free: 0 }),
            "four blocks it holds, and the card three short with them kept"
        );
        assert_eq!(table.room_for(2), Ok(2), "a refusal changes nothing");
        // a turn the account closes with is promised: nothing was promised of the row's blocks
        table.reserve(1, 48).expect("three, the free ones");
        table.reserve(0, 64).expect("its own blocks");
        table.reserve(0, 0).expect("ended");
        table.reserve(1, 96).expect("six again");
        assert_eq!(
            table.spill(0, 3, 16).expect("the idle row spills").1.len(),
            3
        );
        table.map_through(1, 96).expect("written");
        // row 0 holds two card blocks and three tier blocks: a turn of four blocks is refused
        // for the three that fill back (the card is full), by the ordinary room
        assert_eq!(
            table.reserve(0, 64),
            Err(CapacityRefusal::PoolExhausted { wanted: 3, free: 0 })
        );
    }

    /// **The card of the tier's rule is what the budget can back, never the table's range nor
    /// its limit of the moment** (the Mac's case of 2026-11-24: a table of 64 addressable blocks
    /// whose budget backs 8, a tier of 12 slots). A need of 12 blocks passes the card and is
    /// promised the tier at once; a need of 6 that the limit keeps short (4 backed so far) is not
    /// tiered: it waits for the room road's extents and is promised from the card once they are
    /// backed.
    ///
    /// **Mutation.** Read the table's range (64) for the card: the first reserve is refused and
    /// nothing is tiered. Read the limit: the second is tiered at four backed blocks.
    #[test]
    fn the_tiers_card_is_what_the_budget_backs() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 64).expect("an addressable range");
        table.limit_blocks(8).expect("what the budget backs");
        table.add_store(12).expect("the tier");
        table.hold_the_store_for_one_region(8, 2).expect("set");
        table
            .reserve(0, 192)
            .expect("eight on the card, four in the tier");
        assert_eq!(table.tiered_region(), Some(0));
        table.reserve(0, 0).expect("ended");
        // backed on demand: four blocks so far
        table.limit_blocks(4).expect("four backed");
        assert_eq!(
            table.reserve(1, 96),
            Err(CapacityRefusal::PoolExhausted { wanted: 6, free: 4 }),
            "within the card: the ordinary shortfall, the tier's slots are not its"
        );
        assert_eq!(table.tiered_region(), None);
        table.limit_blocks(8).expect("the extents backed");
        table.reserve(1, 96).expect("six of eight on the card");
        assert_eq!(table.tiered_region(), None);
    }

    /// **The card of the tier's rule can be lowered, and only lowered, while nothing is promised**
    /// (a drafter attached after the pool was cut): a card of 8 blocks narrowed to 6 promises a
    /// request of 7 blocks the tier, where it was a request the card held.
    ///
    /// **Mutation.** Let the figure rise, pass the floor or change under a promise, or leave the
    /// figure as it was: each fails.
    #[test]
    fn the_tiers_card_is_narrowed_only_downwards_and_only_at_rest() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut plain = BlockTable::pooled(geometry, 8).expect("a pool");
        plain.add_store(12).expect("a store that is no tier");
        assert_eq!(
            plain.narrow_tier_card(6),
            Err(CapacityRefusal::SharingUnsupported)
        );
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(12).expect("the tier");
        table.hold_the_store_for_one_region(8, 2).expect("set");
        for card in [0, 1, 9] {
            assert_eq!(
                table.narrow_tier_card(card),
                Err(CapacityRefusal::OffsetOverflow { at: card }),
                "no block, below the floor of two, above the card set"
            );
        }
        table.reserve(0, 112).expect("seven blocks the card holds");
        assert_eq!(table.tiered_region(), None);
        assert_eq!(
            table.narrow_tier_card(6),
            Err(CapacityRefusal::SharingUnsupported),
            "a promise was read against the card of eight"
        );
        table.reserve(0, 0).expect("ended");
        table.narrow_tier_card(6).expect("narrowed");
        table
            .reserve(0, 112)
            .expect("seven blocks: past the card of six");
        assert_eq!(table.tiered_region(), Some(0));
        table.reserve(0, 0).expect("ended");
        assert_eq!(
            table.narrow_tier_card(7),
            Err(CapacityRefusal::OffsetOverflow { at: 7 }),
            "never raised"
        );
        table.narrow_tier_card(6).expect("the same figure");
    }

    /// **A table whose store is no tier promises as it always did**: the same two requests are
    /// both promised, the second onto the store (a discrete card's host store). A store with deep
    /// slots below it is never the tier itself.
    #[test]
    fn a_host_store_is_promised_to_every_region() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut deep = BlockTable::pooled(geometry, 8).expect("a pool");
        deep.add_store(3).expect("a host store");
        deep.add_deep_store(6).expect("a tier below it");
        assert_eq!(
            deep.hold_the_store_for_one_region(8, 2),
            Err(CapacityRefusal::SharingUnsupported)
        );
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(12).expect("a host store");
        table.reserve(0, 80).expect("five of eight");
        table
            .reserve(1, 80)
            .expect("three on the card, two in the store");
        assert_eq!(
            (table.store_is_the_tier(), table.tiered_region()),
            (false, None)
        );
    }

    /// **One region whose own need passes the card and the store is staged, within the stage
    /// window** (ADR-0069 amendment of 2026-11-23, decision 8):
    /// - without a stage window such a need is refused as before; the window is set once, on a
    ///   table with deep slots, within them;
    /// - a need within the card and the store stages nothing; one past them stages the region,
    ///   promised as far as the window reaches; one region at a time, and while its promise holds
    ///   the card and the store nothing else is promised;
    /// - it grows by its own spill and its own sink, and its sinks, planned ones counted, stay
    ///   within the window;
    /// - its deep blocks take no store slot of another region's room; a block a handle holds
    ///   beside its row is no block for a deep slot;
    /// - the end of its promise ends the staging, and a region whose blocks below the store,
    ///   sinks planned before its promise among them, already pass the window is not staged.
    ///
    /// **Mutation.** Stage a second region beside the first, let a sink pass the window, leave
    /// the planned sinks out of it, count the staged region's deep blocks as rising, keep the
    /// staging past its promise, promise past the window, count a handle's block for a deep
    /// slot, stage a region whose deep blocks pass the window, count only the committed ones
    /// there, or leave the staged region's own slots out of what a sink frees (or count them
    /// past the window): each fails (run 2026-11-23).
    /// **A seat's lanes are staged together, its rings never** (road (3c) of ADR-0069's amendment of 2026-12-05): one
    /// seat of four lanes, two full and two rings, on 8 card blocks, 3 store slots and a stage window of 4. A need that
    /// the card and the store hold stages nothing; one past them stages both full lanes and neither ring, the rings
    /// promised from the card first and the full lanes sharing the window and the room; one past the window as well is
    /// refused by a lane's own figure with every promise and the stage put back; a release unstages the seat.
    ///
    /// **Mutation caught:** a ring staged, the lanes staged by one lane's need alone, the window counted for each lane
    /// apart (the refusal passes), or the stage kept after a refusal or a release.
    #[test]
    fn a_seats_full_lanes_are_staged_together_and_its_rings_never() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(3).expect("a store");
        table.add_deep_store(6).expect("deep slots");
        table.set_stage_window(4).expect("a window");
        table.hold_ring_on_card(2).expect("a ring");
        table.hold_ring_on_card(3).expect("a ring");
        let seat = |full: usize, ring: usize| [(0, full), (1, full), (2, ring), (3, ring)];
        // ten blocks: the card and the store hold them
        table.reserve_together(&seat(48, 32)).expect("ten blocks");
        assert!(table.staged_regions().is_empty());
        // twelve: both full lanes staged, the rings on the card
        table
            .reserve_together(&seat(64, 32))
            .expect("twelve blocks");
        assert_eq!(table.staged_regions(), [0, 1]);
        assert!(!table.is_staged(2) && !table.is_staged(3));
        assert_eq!(
            (0..4)
                .map(|region| table.promised(region))
                .collect::<Vec<_>>(),
            [Ok(4), Ok(4), Ok(2), Ok(2)]
        );
        // sixteen pass the card, the store and the window together: the second full lane is refused by its own figure,
        // and everything is as it stood
        assert_eq!(
            table.reserve_together(&seat(96, 32)),
            Err(CapacityRefusal::PoolExhausted { wanted: 6, free: 5 })
        );
        assert_eq!(table.staged_regions(), [0, 1]);
        assert_eq!(
            (0..4)
                .map(|region| table.promised(region))
                .collect::<Vec<_>>(),
            [Ok(4), Ok(4), Ok(2), Ok(2)]
        );
        // released: nothing staged
        table.reserve_together(&seat(0, 0)).expect("released");
        assert!(table.staged_regions().is_empty());
        // and a refusal from nothing staged leaves nothing staged
        assert!(table.reserve_together(&seat(96, 32)).is_err());
        assert!(table.staged_regions().is_empty());
    }

    /// **A staged seat past the card stays staged when a lowered ring word brings its need under the card** (the review
    /// of 2026-12-08): one seat of two full lanes and two rings on 8 card blocks, 1 store slot and a stage window of 4,
    /// on a table that promises from the card. Ten blocks pass the card and the store: the full lanes are promised past
    /// the card and staged. The same seat's rings lowered to a block each ask eight, which the card holds, and the seat is
    /// still past the card and still staged; a release ends both.
    ///
    /// **Mutation caught:** the past-card choice read again at the lowered promise (the full lanes go back under the
    /// card's rule and are unstaged with their blocks below the store).
    #[test]
    fn a_staged_seat_past_the_card_stays_staged_at_a_lowered_ring_word() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(1).expect("a store");
        table.add_deep_store(6).expect("deep slots");
        table.set_stage_window(4).expect("a window");
        table.hold_ring_on_card(2).expect("a ring");
        table.hold_ring_on_card(3).expect("a ring");
        table.promise_the_store_past_the_card();
        let seat = |full: usize, ring: usize| [(0, full), (1, full), (2, ring), (3, ring)];
        table
            .reserve_together(&seat(48, 32))
            .expect("ten blocks past the card");
        assert_eq!(table.staged_regions(), [0, 1]);
        assert!(table.promised_past_the_card(0) && table.promised_past_the_card(1));
        // the rings lowered: eight blocks, which the card alone holds
        table
            .reserve_together(&seat(48, 16))
            .expect("a lowered ring word");
        assert_eq!(
            table.staged_regions(),
            [0, 1],
            "unstaged at a lowered ring word"
        );
        assert!(table.promised_past_the_card(0) && table.promised_past_the_card(1));
        assert!(!table.promised_past_the_card(2), "a ring is the card's");
        table.reserve_together(&seat(0, 0)).expect("released");
        assert!(table.staged_regions().is_empty());
        assert!(!table.promised_past_the_card(0) && !table.promised_past_the_card(1));
    }

    /// **The past-card choice is made once a seat** (the review of 2026-12-08): a seat near the boundary, on 8 card
    /// blocks and 16 store slots, is promised past the card at nine blocks; a promise of eight, then nine, then eight again
    /// keeps it past the card each time, its full lanes' store room with it, so another seat within the card is promised
    /// the card the past seat's store promise leaves it. Released, the seat is read anew: within the card it is the
    /// card's alone.
    ///
    /// **Mutation caught:** the choice read again at each promise (the seat within the card at eight blocks, its full
    /// lanes' unmapped promise then taken whole off the card and the second seat refused).
    #[test]
    fn the_past_card_choice_is_made_once_a_seat() {
        let geometry = CacheGeometry::new(256, 6, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(16).expect("a store");
        table.hold_ring_on_card(2).expect("a ring");
        table.hold_ring_on_card(5).expect("a ring");
        table.promise_the_store_past_the_card();
        let first = |full: usize| [(0, full), (1, full), (2, 16)];
        table.reserve_together(&first(64)).expect("nine blocks");
        assert!(table.promised_past_the_card(0) && table.promised_past_the_card(1));
        for full in [48, 64, 48] {
            table.reserve_together(&first(full)).expect("re-promised");
            assert!(
                table.promised_past_the_card(0) && table.promised_past_the_card(1),
                "read again at a promise of {full}"
            );
        }
        // a seat within the card: its four blocks and the past seat's ring fit the card beside the past seat's full
        // lanes, which the store holds
        table
            .reserve_together(&[(3, 32), (4, 16), (5, 16)])
            .expect("a seat within the card beside the past seat's store promise");
        table
            .reserve_together(&[(3, 0), (4, 0), (5, 0)])
            .expect("released");
        table.reserve_together(&first(0)).expect("released");
        assert!(!table.promised_past_the_card(0));
        table.reserve_together(&first(48)).expect("seven blocks");
        assert!(!table.promised_past_the_card(0), "within the card");
    }

    /// **A seat going past the card takes the cached prefixes' card blocks first** (the coordinator's ruling of
    /// 2026-12-08): an 8-block card beside 16 store slots, seat 0 (regions 0 to 2, region 2 a ring) maps four blocks of a
    /// full lane, publishes them and releases, so a prefix handle alone holds four card blocks. Seat 1 asks nine blocks,
    /// past the card: refused short by the four, nothing promised; the handle dropped (the host's road), it is promised
    /// past the card. A seat within the card is promised beside the handle as before.
    ///
    /// **Mutation caught:** the seat promised past the card beside the cached blocks (its full lanes then spill while the
    /// cache keeps card blocks).
    #[test]
    fn a_seat_past_the_card_takes_the_cached_blocks_first() {
        let geometry = CacheGeometry::new(256, 6, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(16).expect("a store");
        table.hold_ring_on_card(2).expect("a ring");
        table.hold_ring_on_card(5).expect("a ring");
        table.promise_the_store_past_the_card();
        table
            .reserve_together(&[(0, 64), (1, 0), (2, 16)])
            .expect("five blocks within the card");
        table.map_through(0, 64).expect("four blocks");
        let handle = table.share(0, 4).expect("published");
        table.release(0).expect("released");
        table
            .reserve_together(&[(0, 0), (1, 0), (2, 0)])
            .expect("its promise given back");
        assert_eq!(table.cached_only_card_blocks(), 4);
        // within the card: a seat of two blocks beside the handle
        table
            .reserve_together(&[(3, 16), (4, 0), (5, 16)])
            .expect("within the card");
        table
            .reserve_together(&[(3, 0), (4, 0), (5, 0)])
            .expect("given back");
        let past = [(3, 64), (4, 64), (5, 16)];
        assert_eq!(
            table.reserve_together(&past),
            Err(CapacityRefusal::PoolExhausted {
                wanted: table.free_blocks() + 4,
                free: table.free_blocks()
            }),
            "short by the cached blocks"
        );
        assert!(!table.promised_past_the_card(3));
        assert_eq!(table.promised(3), Ok(0), "nothing promised");
        table.unshare(&handle).expect("the host's road");
        table.reserve_together(&past).expect("past the card");
        assert!(table.promised_past_the_card(3) && table.promised_past_the_card(4));
    }

    /// **The cache rule never holds a seat for blocks the host cannot free** (the review of 2026-12-09): two handles over
    /// the same four card blocks free none of them alone, so a seat past the card is promised the store at once; one
    /// handle the host does not drop (pinned) refuses the seat once, and asked again with nothing given the seat is
    /// promised the store.
    ///
    /// **Mutation caught:** a block of two holders counted (the seat refused for blocks no single drop frees), or a
    /// refusal repeated with nothing given (the seat waits for good).
    #[test]
    fn the_cache_rule_counts_only_blocks_one_drop_frees_and_never_repeats_itself() {
        let geometry = CacheGeometry::new(256, 6, 8, 16).expect("a geometry");
        let past = [(3, 64), (4, 64), (5, 16)];
        for shared_twice in [true, false] {
            let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
            table.add_store(16).expect("a store");
            table.hold_ring_on_card(2).expect("a ring");
            table.hold_ring_on_card(5).expect("a ring");
            table.promise_the_store_past_the_card();
            table
                .reserve_together(&[(0, 64), (1, 0), (2, 16)])
                .expect("within the card");
            table.map_through(0, 64).expect("four blocks");
            let _first = table.share(0, 4).expect("published");
            let _second = shared_twice.then(|| table.share(0, 4).expect("published again"));
            table.release(0).expect("released");
            table
                .reserve_together(&[(0, 0), (1, 0), (2, 0)])
                .expect("given back");
            if shared_twice {
                assert_eq!(table.cached_only_card_blocks(), 0, "two holders a block");
                table
                    .reserve_together(&past)
                    .expect("past the card at once");
            } else {
                assert_eq!(table.cached_only_card_blocks(), 4);
                assert!(table.reserve_together(&past).is_err(), "refused once");
                table
                    .reserve_together(&past)
                    .expect("nothing given: past the card");
            }
            assert!(table.promised_past_the_card(3));
        }
    }

    /// **A lower limit holds the promises within the card to the card** (the review of 2026-12-08): on a table that
    /// promises from the card, a seat within it promised 6 of 8 card blocks beside 16 free store slots; a limit of 4 is
    /// refused by the card's figure, though the store's free slots would hold the promise, and one of 6 is taken. A seat
    /// past the card is held to the card only for what the store cannot take.
    ///
    /// **Mutation caught:** the store's free slots counted for a promise within the card (the limit of 4 taken), or the
    /// past seat's whole promise counted against the card (the last limit refused).
    #[test]
    fn a_lower_limit_holds_the_promises_within_the_card_to_the_card() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(16).expect("a store");
        table.hold_ring_on_card(1).expect("a ring");
        table.hold_ring_on_card(3).expect("a ring");
        table.promise_the_store_past_the_card();
        table
            .reserve_together(&[(0, 64), (1, 32)])
            .expect("six blocks within the card");
        assert!(!table.promised_past_the_card(0));
        assert_eq!(
            table.limit_blocks(4),
            Err(CapacityRefusal::PoolExhausted { wanted: 6, free: 4 })
        );
        table.limit_blocks(6).expect("the card holds the promise");
        table.limit_blocks(8).expect("raised");
        table.reserve_together(&[(0, 0), (1, 0)]).expect("released");
        // past the card: ten full-lane blocks and a ring of one, the store holding all but the ring
        table
            .reserve_together(&[(2, 160), (3, 16)])
            .expect("eleven blocks past the card");
        assert!(table.promised_past_the_card(2));
        table
            .limit_blocks(1)
            .expect("the store holds the full lane's promise");
    }

    /// **A live ring is promised from the card alone** (Gemma 4 31B's 32 clients on one R9700, 2026-12-07: thirteen seats
    /// of rings promised on a card that held ten, the store's free slots counted as their room): two seats of a ring and
    /// a full lane each on 8 card blocks and 16 store slots. The first seat's ring of 6 blocks is promised; the second's
    /// is refused by the card's figure though the card and the store hold both seats, and nothing changes. The first
    /// seat's promise kept as it was is no growth and is never refused; once its blocks are mapped and a full lane of an
    /// idle seat holds card blocks, those spill for the ring and are counted as its room. A ring block a prefix handle
    /// also holds is taken from the room: a drop of the ring's head frees no card block.
    ///
    /// **Mutation caught:** the store's slots counted for a ring (the second seat is promised), the check made on a ring
    /// whose promise does not grow (the kept promise is refused), the shared blocks left out (the last promise passes),
    /// or an idle row's blocks left out of the spillable room (the promise after the spill is refused).
    #[test]
    fn a_live_ring_is_promised_from_the_card_alone() {
        let geometry = CacheGeometry::new(256, 6, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(16).expect("a store");
        table.hold_ring_on_card(0).expect("a ring");
        table.hold_ring_on_card(2).expect("a ring");
        table.hold_ring_on_card(4).expect("a ring");
        table
            .reserve_together(&[(0, 96), (1, 32)])
            .expect("the first seat fits the card");
        assert_eq!(
            table.reserve_together(&[(2, 96), (3, 32)]),
            Err(CapacityRefusal::PoolExhausted { wanted: 6, free: 2 })
        );
        assert_eq!(table.promised(2), Ok(0));
        assert_eq!(table.promised(3), Ok(0));
        // the same promise again grows nothing
        table
            .reserve_together(&[(0, 96), (1, 32)])
            .expect("a kept promise");
        // the first seat maps its ring and full lane: 8 card blocks held, none free; its full lane's two blocks spill
        // for a ring, so a ring of 2 is promised beside it
        table.map_through(0, 96).expect("the ring");
        table.map_through(1, 32).expect("the full lane");
        assert_eq!(table.free_blocks(), 0);
        table
            .reserve_together(&[(2, 32), (3, 16)])
            .expect("a ring of the full lanes' spill");
        table.reserve_together(&[(2, 0), (3, 0)]).expect("released");
        // a handle holding the first ring's blocks: its head's drop frees nothing, so those blocks are its room taken
        let handle = table.share(0, 6).expect("a handle");
        assert_eq!(
            table.reserve_together(&[(4, 32), (5, 16)]),
            // (the shortfall is the ring's 2 and the 4 the shared blocks pass the card's room by: a backing of 6 serves it)
            Err(CapacityRefusal::PoolExhausted { wanted: 6, free: 0 })
        );
        table.unshare(&handle).expect("the handle given back");
        table
            .reserve_together(&[(4, 32), (5, 16)])
            .expect("the handle's blocks were the room");
    }

    /// **A ring's block held beside a prefix handle is taken from the room only as far as the ring still drops**
    /// ([`BlockTable::note_ring_advance`]; AMD's Gemma 4 31B with the prefix cache on, 2026-12-11: every live seat's
    /// published prefix held its rings' whole windows, all counted taken, and 32 clients seated 13 to 14 where they
    /// seated 16 to 17 with the cache off): the setting of the test above, the first seat's ring of 6 held whole beside a
    /// handle. Said to drop 2 more blocks under its promise, its shared blocks take 2 of the room, not 6, and the second
    /// seat's ring of 2 with its full lane of 1 is promised from the full lane's spill; said to drop all it holds, the
    /// same promise is refused as before.
    ///
    /// **Mutation caught:** the advance left out of the count (the first promise is refused).
    #[test]
    fn a_shared_ring_block_is_taken_only_where_the_ring_still_drops_it() {
        let table_of = |advance: usize| {
            let geometry = CacheGeometry::new(256, 6, 8, 16).expect("a geometry");
            let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
            table.add_store(16).expect("a store");
            table.hold_ring_on_card(0).expect("a ring");
            table.hold_ring_on_card(2).expect("a ring");
            table
                .reserve_together(&[(0, 96), (1, 32)])
                .expect("the first seat fits the card");
            table.map_through(0, 96).expect("the ring");
            table.map_through(1, 32).expect("the full lane");
            let _ = table.share(0, 6).expect("a handle over the ring");
            table
                .note_ring_advance(0, advance)
                .expect("the ring's advance");
            table
        };
        table_of(0)
            .reserve_together(&[(2, 16), (3, 16)])
            .expect("a ring that drops nothing more costs its shared blocks nothing");
        assert!(
            table_of(6).reserve_together(&[(2, 16), (3, 16)]).is_err(),
            "a ring that drops every shared block took none of the room"
        );
    }

    /// **A handle over a live ring answers the room its drop gives back** ([`BlockTable::prefix_room_given`], ABI 81):
    /// the setting of the test above, a handle over the first seat's ring of 6 it alone shares with the ring. It is the
    /// last holder of none, so before ABI 81 it weighed nothing and a short seating never dropped it; it now weighs the
    /// head the ring still drops (2 of 6, all 6 unset), and the second seat's promise refused beside it is granted once
    /// it is given back. A table without rings answers [`BlockTable::last_held_of`].
    ///
    /// **Mutation caught:** the ring's take left out (answers 0), or not capped by its advance (answers 6 where 2).
    #[test]
    fn a_handle_over_a_live_ring_weighs_the_head_the_ring_still_drops() {
        let table_of = |advance: Option<usize>| {
            let geometry = CacheGeometry::new(256, 6, 8, 16).expect("a geometry");
            let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
            table.add_store(16).expect("a store");
            table.hold_ring_on_card(0).expect("a ring");
            table.hold_ring_on_card(2).expect("a ring");
            table
                .reserve_together(&[(0, 96), (1, 32)])
                .expect("the first seat fits the card");
            table.map_through(0, 96).expect("the ring");
            table.map_through(1, 32).expect("the full lane");
            let handle = table.share(0, 6).expect("a handle over the ring");
            if let Some(advance) = advance {
                table
                    .note_ring_advance(0, advance)
                    .expect("the ring's advance");
            }
            (table, handle)
        };
        let (table, handle) = table_of(Some(2));
        assert_eq!(table.last_held_of(&handle), 0);
        assert_eq!(table.prefix_room_given(&handle), 2);
        let (mut table, handle) = table_of(None);
        assert_eq!(table.prefix_room_given(&handle), 6);
        assert!(table.reserve_together(&[(2, 32), (3, 16)]).is_err());
        table.unshare(&handle).expect("the handle given back");
        table
            .reserve_together(&[(2, 32), (3, 16)])
            .expect("the room its weight named");
        // without rings, the last-held count exactly
        let geometry = CacheGeometry::new(256, 6, 8, 16).expect("a geometry");
        let mut plain = BlockTable::pooled(geometry, 8).expect("a pool");
        plain.reserve_together(&[(0, 96)]).expect("a seat");
        plain.map_through(0, 96).expect("its row");
        let handle = plain.share(0, 6).expect("a handle");
        assert_eq!(
            plain.prefix_room_given(&handle),
            plain.last_held_of(&handle)
        );
    }

    /// **A ring's room counts the frozen blocks a row maps alone beside a prefix handle** (the 3090's long
    /// turns of 2026-12-09: a 64K second turn attached its first turn's prefix, 1,911 of whose full-lane card blocks its
    /// row mapped beside the handle, and its rings were refused against the card's 585 free blocks as a request that
    /// never fits, `400`): on 8 card blocks and 16 store slots, the first seat holds a ring of one block and a full lane
    /// of 5 that a handle shares. The second seat's ring of 6 is promised: the card's 2 free blocks and the 5 the first
    /// seat's full lane spills. Without frozen spills the same promise is refused.
    ///
    /// **Mutation caught:** a block held beside a handle left out of the spillable room (the first table refuses the
    /// promise), or counted where frozen blocks do not spill (the second table promises it).
    #[test]
    fn a_rings_room_counts_the_frozen_blocks_a_row_maps_alone() {
        let table_of = |frozen: bool| {
            let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
            let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
            table.add_store(16).expect("a store");
            if frozen {
                table.spill_frozen_blocks();
            }
            table.hold_ring_on_card(0).expect("a ring");
            table.hold_ring_on_card(2).expect("a ring");
            table
                .reserve_together(&[(0, 16), (1, 80)])
                .expect("the first seat");
            table.map_through(0, 16).expect("its ring");
            table.map_through(1, 80).expect("its full lane");
            let _ = table.share(1, 5).expect("a handle over the full lane");
            assert_eq!(table.free_blocks(), 2);
            table
        };
        table_of(true)
            .reserve_together(&[(2, 96), (3, 16)])
            .expect("the ring's room is the full lane's spill");
        assert_eq!(
            table_of(false).reserve_together(&[(2, 96), (3, 16)]),
            Err(CapacityRefusal::PoolExhausted { wanted: 6, free: 2 })
        );
    }

    /// **A seat's whole lack counts a later lane's standing promise as room already taken** (the review of cf5279324):
    /// two rings promised 40 blocks each, holding 10, on 100 card blocks (80 free), topped up to 70 each. The first ring
    /// is refused for 60 against the 50 the second's unmapped 30 leave, and the second's growth past its standing
    /// promise is 30, so the seat lacks 40: what a spill must free for the whole seat to be promised.
    ///
    /// **Mutation caught:** a later lane's growth counted past the blocks it holds alone (the lack is 70, so the host
    /// spills 30 blocks more than the seat needs).
    #[test]
    fn a_seats_lack_on_a_top_up_counts_the_standing_promises() {
        let geometry = CacheGeometry::new(2048, 2, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 100).expect("a pool");
        table.hold_ring_on_card(0).expect("a ring");
        table.hold_ring_on_card(1).expect("a ring");
        table
            .reserve_together(&[(0, 640), (1, 640)])
            .expect("forty blocks each");
        table.map_through(0, 160).expect("ten blocks");
        table.map_through(1, 160).expect("ten blocks");
        assert_eq!(table.free_blocks(), 80);
        let Err(CapacityRefusal::PoolExhausted { wanted, free }) =
            table.reserve_together(&[(0, 1120), (1, 1120)])
        else {
            panic!("a top-up past the card is refused");
        };
        assert_eq!(wanted.saturating_sub(free), 40);
        assert_eq!((table.promised(0), table.promised(1)), (Ok(40), Ok(40)));
    }

    /// **A staged request's rings map beside what its full lanes take below the store** (the switch's card set found
    /// it, 2026-12-05): the seat of the test above staged on 8 card blocks and 3 store slots, its two full lanes promised
    /// 4 blocks each and its rings 2. The rings were promised with the full lanes' deep part off their room, and every
    /// mapping of a promised region is counted the same way ([`BlockTable::room_for`]), so both rings map their whole
    /// promise and the full lanes then map from the card's rest. A release ends it.
    ///
    /// **Mutation caught:** the mapping's room counting the staged full lanes' whole unmapped promise against a
    /// promised region (a ring's room is 1, its first two blocks are refused, and the first prompt pass of a staged
    /// ring seat waits for ever), or the credit past the region's own unmapped promise (its room is 5: a region could
    /// map past its promise into the room the staged promise needs).
    #[test]
    fn a_staged_requests_rings_map_beside_its_full_lanes_deep_part() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(3).expect("a store");
        table.add_deep_store(6).expect("deep slots");
        table.set_stage_window(4).expect("a window");
        table.hold_ring_on_card(2).expect("a ring");
        table.hold_ring_on_card(3).expect("a ring");
        let seat = |full: usize, ring: usize| [(0, full), (1, full), (2, ring), (3, ring)];
        table
            .reserve_together(&seat(64, 32))
            .expect("twelve blocks");
        assert_eq!(table.staged_regions(), [0, 1]);
        assert_eq!(
            table.room_for(2),
            Ok(3),
            "the credit is the ring's own unmapped promise, no more"
        );
        table.map_through(2, 32).expect("a ring's whole promise");
        table.map_through(3, 32).expect("the other ring's");
        table
            .map_through(0, 32)
            .expect("a full lane's first blocks");
        table.map_through(1, 32).expect("the other full lane's");
        assert_eq!(table.free_blocks(), 0);
        // released: the rings' room is a promise's again
        table.reserve_together(&seat(0, 0)).expect("released");
        assert!(table.staged_regions().is_empty());
        assert_eq!(table.reserve_together(&seat(0, 48)), Ok(()));
        assert_eq!(table.room_for(2), table.room_for(3));
    }

    /// **A staged set's figures are the set's, not a lane's** (road (3c) of ADR-0069's amendment of 2026-12-05): two
    /// full lanes of one seat (regions 0 and 1) on 8 card blocks, 3 store slots, 6 deep slots and a stage window of 4.
    /// While the set is staged a second seat is refused; one lane's store slots sink for either lane and for no other
    /// region; a lane's sink stops at the window less what every lane of the set holds below the store; a lane's room
    /// counts its sibling's blocks below the store; and a limit on the card counts the window the set still has.
    ///
    /// **Mutation caught:** the sinkable slots, the sink cap, the room's gain or the limit's gain counted over the asking
    /// region alone, or a second seat promised beside the staged set.
    #[test]
    fn a_staged_sets_sinks_rooms_and_limits_are_the_sets() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let table_of = || {
            let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
            table.add_store(3).expect("a store");
            table.add_deep_store(6).expect("deep slots");
            table.set_stage_window(4).expect("a window");
            table
        };
        let mut table = table_of();
        table
            .reserve_together(&[(0, 96), (1, 96)])
            .expect("twelve blocks");
        assert_eq!(table.staged_regions(), [0, 1]);
        // a second seat waits while the set holds the card and the store
        assert_eq!(
            table.reserve(2, 16),
            Err(CapacityRefusal::PoolExhausted { wanted: 1, free: 0 })
        );
        // (the seat's whole lack: both of its lanes' blocks)
        assert_eq!(
            table.reserve_together(&[(2, 16), (3, 16)]),
            Err(CapacityRefusal::PoolExhausted { wanted: 2, free: 0 })
        );
        assert_eq!(table.staged_regions(), [0, 1]);
        // lane 0's three oldest blocks spilled: they sink for lane 0 and for lane 1, for nobody else
        table.map_through(0, 64).expect("four blocks");
        table.map_through(1, 64).expect("four blocks");
        let (_, spilled) = table.spill(0, 3, 4).expect("a spill");
        assert_eq!(spilled.len(), 3);
        table.map_through(0, 96).expect("six blocks");
        table.map_through(1, 80).expect("five blocks");
        assert_eq!(
            [Some(0), Some(1), Some(2)].map(|region| table.sinkable_store_slots(region)),
            [3, 3, 0]
        );
        let plan = table.plan_sink(0, 3, 6).expect("a plan");
        assert_eq!(plan.moves().len(), 3);
        table.commit_shift(plan).expect("a commit");
        // a lane's room counts its sibling's three below the store
        assert_eq!((table.room_for(0), table.room_for(1)), (Ok(3), Ok(4)));
        // lane 1's sink stops at the window less lane 0's three
        let (_, spilled) = table.spill(1, 3, 5).expect("a spill");
        assert_eq!(spilled.len(), 3);
        assert_eq!(
            (
                table.sinkable_store_slots(Some(0)),
                table.sinkable_store_slots(Some(1))
            ),
            (1, 1)
        );
        let plan = table.plan_sink(1, 3, 5).expect("a plan");
        assert_eq!(plan.moves().len(), 1, "one slot of the window is left");
        table.cancel_shift(plan);
        // **a limit counts the window the set still has**: three and one below the store leave it nothing, so the
        // card's eight unmapped blocks need five of its blocks beside the store's three
        let mut table = table_of();
        for (region, blocks) in [(0, 3), (1, 1)] {
            table.map_through(region, blocks * 16).expect("mapped");
            let (_, spilled) = table.spill(region, blocks, blocks).expect("a spill");
            assert_eq!(spilled.len(), blocks);
            let plan = table.plan_sink(region, blocks, blocks).expect("a plan");
            table.commit_shift(plan).expect("a commit");
        }
        table
            .reserve_together(&[(0, 96), (1, 96)])
            .expect("staged with four below the store");
        assert_eq!(table.staged_regions(), [0, 1]);
        assert_eq!(
            table.clone().limit_blocks(4),
            Err(CapacityRefusal::PoolExhausted { wanted: 8, free: 7 })
        );
        table
            .limit_blocks(5)
            .expect("five card blocks and the store");
    }

    /// (Staging on a table without a window changes no answer: its window gives no slot.)
    #[test]
    fn one_region_past_the_card_and_the_store_is_staged_within_the_stage_window() {
        fn exhausted<T>(wanted: usize, free: usize) -> CapacityResult<T> {
            Err(CapacityRefusal::PoolExhausted { wanted, free })
        }
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(3).expect("a store"); // 8, 9, 10
        assert_eq!(
            table.set_stage_window(2),
            Err(CapacityRefusal::SharingUnsupported),
            "no deep slots"
        );
        table.add_deep_store(6).expect("deep slots"); // 11..17
        assert_eq!(table.reserve(0, 192), exhausted(12, 11), "no stage window");
        assert_eq!(
            (
                table.staged_regions().first().copied(),
                table.region_reach()
            ),
            (None, 11)
        );
        for slots in [0, 7] {
            assert_eq!(
                table.set_stage_window(slots),
                Err(CapacityRefusal::OffsetOverflow { at: slots })
            );
        }
        table.set_stage_window(4).expect("a window");
        assert_eq!(
            table.set_stage_window(4),
            Err(CapacityRefusal::OffsetOverflow { at: 4 }),
            "set once"
        );
        assert_eq!((table.stage_window(), table.region_reach()), (4, 15));
        // a need within the card and the store stages nothing
        table.reserve(0, 176).expect("eleven blocks");
        assert_eq!(table.staged_regions().first().copied(), None);
        // past them the region is staged, as far as the window reaches
        table.reserve(0, 192).expect("twelve blocks");
        assert_eq!(table.staged_regions().first().copied(), Some(0));
        table.reserve(0, 240).expect("fifteen blocks");
        assert_eq!(table.reserve(0, 256), exhausted(16, 15), "past the window");
        assert_eq!(
            (table.staged_regions().first().copied(), table.room_for(0)),
            (Some(0), Ok(15))
        );
        // one at a time, and nothing else is promised while it holds the card and the store
        assert_eq!(table.reserve(1, 192), exhausted(12, 0));
        assert_eq!(table.reserve(1, 16), exhausted(1, 0));
        assert_eq!(table.staged_regions().first().copied(), Some(0));
        // it grows: the card, its own spill, its own sink
        table.map_through(0, 128).expect("eight blocks");
        assert_eq!(
            table.map_through(0, 144),
            exhausted(1, 0),
            "the card is full"
        );
        let (_, spilled) = table.spill(0, 3, 6).expect("a spill");
        assert_eq!(spilled.len(), 3);
        table.map_through(0, 176).expect("eleven blocks");
        assert_eq!(
            (
                table.sinkable_store_slots(Some(0)),
                table.sinkable_store_slots(Some(1))
            ),
            (3, 0),
            "its own slots sink for it, and for nobody else"
        );
        let plan = table.plan_sink(0, 3, 6).expect("a plan");
        assert_eq!(plan.moves().len(), 3);
        table.commit_shift(plan).expect("a commit");
        assert_eq!((table.deep_held(0), table.deep_free()), (Ok(3), 3));
        assert_eq!(table.room_for(0), Ok(4), "three slots and one more sink");
        let (_, spilled) = table.spill(0, 3, 8).expect("a spill");
        assert_eq!(spilled.len(), 3);
        assert_eq!(
            table.sinkable_store_slots(Some(0)),
            1,
            "three slots, one more within the window"
        );
        table.map_through(0, 224).expect("fourteen blocks");
        // the window holds four: one more sinks, and a sink planned counts
        let plan = table.plan_sink(0, 3, 8).expect("a plan");
        assert_eq!(plan.moves().len(), 1, "three deep, a window of four");
        let second = table.plan_sink(0, 3, 8).expect("a plan");
        assert!(second.is_empty(), "the planned sink fills the window");
        table.cancel_shift(second);
        table.commit_shift(plan).expect("a commit");
        let (_, spilled) = table.spill(0, 1, 8).expect("a spill");
        assert_eq!(spilled.len(), 1);
        table.map_through(0, 240).expect("fifteen blocks");
        assert_eq!((table.deep_held(0), table.room_for(0)), (Ok(4), Ok(0)));
        let none = table.plan_sink(0, 3, 15).expect("a plan");
        assert!(none.is_empty(), "the window is full");
        table.cancel_shift(none);
        // its deep blocks rise for nobody: another region's room is the free blocks
        table.truncate(0, 192).expect("twelve blocks kept");
        table.reserve(0, 192).expect("its promise follows");
        assert_eq!(
            table.staged_regions().first().copied(),
            Some(0),
            "staged for its promise's life"
        );
        assert_eq!(
            table.room_for(1),
            Ok(3),
            "three card blocks, no slot owed to a rise"
        );
        table
            .reserve(1, 48)
            .expect("three blocks beside the staged region");
        assert_eq!(table.reserve(0, 208), exhausted(1, 0));
        table.reserve(1, 0).expect("released");
        // the end of its promise ends the staging; its blocks are then in another's way
        table.reserve(0, 0).expect("released");
        assert_eq!(table.staged_regions().first().copied(), None);
        assert_eq!(
            table.reserve(1, 192),
            exhausted(12, 5),
            "three free and two of region 0's eight can sink"
        );
        assert_eq!(table.staged_regions().first().copied(), None);
        table.release(0).expect("its blocks go back");
        table.reserve(1, 192).expect("twelve blocks");
        assert_eq!(table.staged_regions().first().copied(), Some(1));
        // a block a handle holds beside the row is no block for a deep slot
        table.map_through(1, 128).expect("eight blocks");
        table.reserve(1, 176).expect("eleven blocks, staged still");
        assert_eq!(table.room_for(1), Ok(7), "three slots and the window");
        let handle = table.share(1, 8).expect("a handle over its eight");
        assert_eq!(
            table.room_for(1),
            Ok(6),
            "three of the eleven are its row's alone"
        );
        table.unshare(&handle).expect("given back");
        assert_eq!(table.room_for(1), Ok(7));
        // a region whose deep blocks already pass the window is promised as any other
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(3).expect("a store");
        table.add_deep_store(6).expect("deep slots");
        table.set_stage_window(4).expect("a window");
        table.map_through(0, 96).expect("six blocks");
        for _ in 0..2 {
            let (_, spilled) = table.spill(0, 3, 6).expect("a spill");
            assert_eq!(spilled.len(), 3);
            let plan = table.plan_sink(0, 3, 6).expect("a plan");
            assert_eq!(
                plan.moves().len(),
                3,
                "an unstaged region's sinks know no window"
            );
            table.commit_shift(plan).expect("a commit");
        }
        assert_eq!(table.deep_held(0), Ok(6));
        assert_eq!(
            table.reserve(0, 192),
            exhausted(12, 11),
            "six to rise and six more"
        );
        assert_eq!(table.staged_regions().first().copied(), None);
        // and so is one whose sinks planned before its promise pass the window (the settle that
        // follows commits them whatever it was promised since)
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(3).expect("a store");
        table.add_deep_store(6).expect("deep slots");
        table.set_stage_window(2).expect("a window");
        table.map_through(0, 96).expect("six blocks");
        let (_, spilled) = table.spill(0, 3, 6).expect("a spill");
        assert_eq!(spilled.len(), 3);
        let plan = table.plan_sink(0, 1, 6).expect("a plan");
        table.commit_shift(plan).expect("a commit");
        let (_, spilled) = table.spill(0, 1, 6).expect("a spill");
        assert_eq!(spilled.len(), 1);
        let plan = table.plan_sink(0, 2, 6).expect("a plan");
        assert_eq!(plan.moves().len(), 2, "planned while nobody is staged");
        assert_eq!(
            table.reserve(0, 192),
            exhausted(7, 6),
            "one deep and two sinks planned pass a window of two: its deep block rises first"
        );
        assert_eq!(table.staged_regions().first().copied(), None);
        table.commit_shift(plan).expect("a commit");
        assert_eq!(table.deep_held(0), Ok(3));
        // within the window the planned sinks are its window's blocks already
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(3).expect("a store");
        table.add_deep_store(6).expect("deep slots");
        table.set_stage_window(4).expect("a window");
        table.map_through(0, 96).expect("six blocks");
        let (_, spilled) = table.spill(0, 3, 6).expect("a spill");
        assert_eq!(spilled.len(), 3);
        let plan = table.plan_sink(0, 3, 6).expect("a plan");
        assert_eq!(
            table.reserve(0, 208),
            exhausted(7, 6),
            "five free and one more sink"
        );
        table.reserve(0, 192).expect("twelve blocks");
        assert_eq!(table.staged_regions().first().copied(), Some(0));
        table.commit_shift(plan).expect("a commit");
        let more = table.plan_sink(0, 3, 6).expect("a plan");
        assert!(more.is_empty(), "no store slot of its own is left to sink");
        table.cancel_shift(more);
        assert_eq!((table.deep_held(0), table.room_for(0)), (Ok(3), Ok(9)));
    }

    /// **A sink is cancelled, voided by a release and refused a slot a handle holds**: a cancel puts
    /// the deep slots back and leaves the row; a release between the plan and the commit voids
    /// every move (the commit renames nothing and the deep slots are free again); a store slot a
    /// prefix handle holds beside its row never sinks, and one a handle took after the plan is not
    /// renamed by the commit.
    ///
    /// **Mutation.** Rename a voided move, keep a cancelled plan's deep slots, or sink a slot a
    /// handle holds: this fails.
    #[test]
    fn a_sink_is_cancelled_voided_by_a_release_and_never_takes_a_slot_a_handle_holds() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(4).expect("a store"); // 8..12
        table.add_deep_store(4).expect("deep slots"); // 12..16
        table.spill_frozen_blocks();
        table.map_through(0, 64).expect("four blocks");
        let (_, spilled) = table.spill(0, 3, 3).expect("a spill");
        assert_eq!(spilled.len(), 3);
        // cancelled
        let plan = table.plan_sink(0, 3, 4).expect("a plan");
        assert_eq!(plan.moves().len(), 3);
        table.cancel_shift(plan);
        assert_eq!((table.deep_free(), table.planned_shifts()), (4, 0));
        assert_eq!(table.mapped(0, 0), Ok(Some(8)));
        // voided by a release: the region maps and spills again into the same slots
        let plan = table.plan_sink(0, 3, 4).expect("a plan");
        assert!(table.release(0).expect("released"));
        table.map_through(0, 64).expect("four blocks again");
        let (_, again) = table.spill(0, 3, 3).expect("a spill");
        assert_eq!(again.len(), 3);
        let (row, committed) = table.commit_shift(plan).expect("a commit");
        assert!(
            committed.is_empty() && row.to_send().is_none(),
            "every move was void"
        );
        assert_eq!(table.deep_free(), 4);
        assert_eq!(
            table.mapped(0, 0),
            Ok(Some(8)),
            "the row still reads its slot"
        );
        // a handle over the two oldest slots: they never sink, the third does
        let handle = table.share(0, 2).expect("a handle");
        assert_eq!(handle, vec![8, 9]);
        let plan = table.plan_sink(0, 3, 4).expect("a plan");
        assert_eq!(plan.moves().len(), 1);
        assert_eq!((plan.moves()[0].block, plan.moves()[0].from), (2, 10));
        // a handle taken after the plan: the commit leaves the slot where the handle reads it
        let later = table
            .share(0, 3)
            .expect("a handle over the planned slot too");
        assert_eq!(later[2], 10);
        let (_, committed) = table.commit_shift(plan).expect("a commit");
        assert!(committed.is_empty(), "the slot has a second holder now");
        assert_eq!(table.mapped(0, 2), Ok(Some(10)));
        assert_eq!(table.deep_free(), 4);
    }

    /// **A planned fill whose row lets the slot go is void, and a fill never takes the promises'
    /// room**: a release voids every move (the commit renames nothing and gives each card block back);
    /// with a promise of five more blocks against six free, a fill takes one block and stops; a slot
    /// another row maps too is no move; a spill and a fill of the same block between two takes are
    /// renamed once.
    ///
    /// **Mutation.** Commit a voided move, take a promised block, move a slot two rows map, or name a
    /// chained rename twice: this fails.
    #[test]
    fn a_fill_is_voided_by_a_release_and_never_takes_the_promises_room() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(4).expect("a store");
        table.map_through(0, 64).expect("four blocks"); // 0..4
        let (_, spilled) = table.spill(0, 3, 3).expect("a spill");
        assert_eq!(spilled.len(), 3);
        let plan = table.plan_fill(0, 3).expect("a plan");
        assert_eq!(plan.moves().len(), 3);
        let stores: Vec<u32> = plan.moves().iter().map(|moved| moved.store).collect();
        assert!(table.release(0).expect("released"));
        // the row maps and spills again: the same slots at the same indices, other bytes in them
        table.map_through(0, 64).expect("four blocks again");
        let (_, again) = table.spill(0, 3, 3).expect("a spill");
        let again: Vec<u32> = again.iter().map(|moved| moved.store).collect();
        assert_eq!(again, stores, "the same slots");
        let free = table.free_blocks();
        let (row, committed) = table.commit_fill(plan).expect("a commit");
        assert!(
            committed.is_empty() && row.to_send().is_none(),
            "every move was void"
        );
        assert_eq!(
            table.free_blocks(),
            free + 3,
            "the fill's three card blocks come back"
        );
        assert_eq!(
            table.mapped(0, 0),
            Ok(Some(8)),
            "the row still reads its slot"
        );
        table.release(0).expect("released");
        assert_eq!(table.store_free(), 4);
        // the promises' room: region 1 holds two store blocks; region 2 is promised four more blocks
        table.map_through(1, 48).expect("three blocks");
        let (_, spilled) = table.spill(1, 2, 2).expect("a spill");
        assert_eq!(spilled.len(), 2);
        table.map_through(2, 16).expect("one block");
        table.reserve(2, 96).expect("a promise of six blocks");
        assert_eq!(table.promised_unmapped(), 5);
        assert_eq!(table.free_blocks(), 6);
        let plan = table.plan_fill(1, 8).expect("a plan");
        assert_eq!(plan.moves().len(), 1, "one block past the promise's five");
        table.cancel_fill(plan);
        table.reserve(2, 0).expect("the promise given back");
        // a slot two rows map is no move
        let shared = table.share(1, 1).expect("a handle");
        table.spill_frozen_blocks();
        table.adopt(3, &shared).expect("an attach of the slot");
        let plan = table.plan_fill(1, 8).expect("a plan");
        assert_eq!(plan.moves().len(), 1, "the slot region 3 maps too stays");
        assert_eq!(plan.moves()[0].block, 1);
        let (_, committed) = table.commit_fill(plan).expect("a commit");
        assert_eq!(committed.len(), 1);
        // spilled and filled back between two takes: renamed once, from where the handles read it
        let _ = table.take_renamed();
        table.release(3).expect("released");
        let card = table.mapped(1, 1).expect("asked").expect("mapped");
        let more = table.share(1, 2).expect("a handle over the filled block");
        assert_eq!(more[1], card);
        let (_, moved) = table.spill(1, 2, 2).expect("a spill of the frozen block");
        let store = moved.iter().find(|m| m.card == card).expect("moved").store;
        let plan = table.plan_fill(1, 8).expect("a plan");
        let back = plan
            .moves()
            .iter()
            .find(|m| m.store == store)
            .expect("filled")
            .card;
        table.commit_fill(plan).expect("a commit");
        let renamed = table.take_renamed();
        assert!(
            renamed.contains(&(card, back)),
            "the handle naming the card block names where it lies now: {renamed:?}"
        );
    }

    /// **A block id freed and handed out again between two takes is renamed once, from where the
    /// handles last read it** (the review's sequence of 2026-11-18): the handles' lists are folded the
    /// way a backend folds them, the pairs into one map whose last pair for a key wins.
    /// A fill moves handle 1's slot S to the card; S goes back to the store and a spill moves handle 2's
    /// frozen card block into S; a fill moves S to the card again. Handle 1 must name its own card
    /// block, handle 2 the second fill's.
    ///
    /// **Mutation.** Name the later pair of a pending key (the guard of `note_renamed`): this fails.
    #[test]
    fn a_block_id_handed_out_again_between_two_takes_is_renamed_once() {
        fn fold(pairs: &[(u32, u32)], handle: &[u32]) -> Vec<u32> {
            let map: std::collections::BTreeMap<u32, u32> = pairs.iter().copied().collect();
            handle
                .iter()
                .map(|block| map.get(block).copied().unwrap_or(*block))
                .collect()
        }
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        // a slot handed out again
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(1).expect("one slot, S");
        table.spill_frozen_blocks();
        table.map_through(0, 32).expect("two blocks"); // 0, 1
        let mut first = table.share(0, 1).expect("handle 1");
        let (_, moved) = table.spill(0, 1, 1).expect("a spill into S");
        assert_eq!(moved[0].store, 8);
        first = fold(&table.take_renamed(), &first);
        assert_eq!(first, vec![8], "taken: handle 1 names S");
        let fill = table.plan_fill(0, 1).expect("a plan");
        table.commit_fill(fill).expect("S onto the card");
        let card = table.mapped(0, 0).expect("asked").expect("mapped");
        table.map_through(1, 32).expect("two blocks");
        let second = table.share(1, 1).expect("handle 2");
        let (_, moved) = table.spill(1, 1, 1).expect("handle 2's block into S");
        assert_eq!(moved[0].store, 8, "S handed out again");
        let fill = table.plan_fill(1, 1).expect("a plan");
        table.commit_fill(fill).expect("S onto the card again");
        let pairs = table.take_renamed();
        assert_eq!(
            fold(&pairs, &first),
            vec![card],
            "handle 1 names its own card block: {pairs:?}"
        );
        assert_eq!(
            fold(&pairs, &second),
            vec![table.mapped(1, 0).expect("asked").expect("mapped")],
            "handle 2 names the second fill's: {pairs:?}"
        );
    }

    /// **A card block handed out again between two takes is renamed once** (the mirror of
    /// [`a_block_id_handed_out_again_between_two_takes_is_renamed_once`]): a spill moves handle 1's card
    /// block C to a slot; C is handed to a fill of handle 2's slot, which a spill then moves to a slot
    /// again. Handle 1 must name its slot.
    ///
    /// **Mutation.** Name the later pair of a pending key: this fails.
    #[test]
    fn a_card_block_handed_out_again_between_two_takes_is_renamed_once() {
        fn fold(pairs: &[(u32, u32)], handle: &[u32]) -> Vec<u32> {
            let map: std::collections::BTreeMap<u32, u32> = pairs.iter().copied().collect();
            handle
                .iter()
                .map(|block| map.get(block).copied().unwrap_or(*block))
                .collect()
        }
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(3).expect("three slots");
        table.spill_frozen_blocks();
        table.map_through(0, 16).expect("block 0");
        table.map_through(1, 16).expect("block 1");
        let first = table.share(0, 1).expect("handle 1");
        let second = table.share(1, 1).expect("handle 2");
        table
            .spill(1, 1, 1)
            .expect("handle 2's block 1 into a slot");
        table
            .spill(0, 1, 1)
            .expect("handle 1's block 0 into a slot");
        let slot = table.mapped(0, 0).expect("asked").expect("mapped");
        let fill = table.plan_fill(1, 1).expect("a plan");
        assert_eq!(fill.moves()[0].card, 0, "card block 0 handed out again");
        table
            .commit_fill(fill)
            .expect("handle 2's slot onto block 0");
        table.spill(1, 1, 1).expect("and into a slot again");
        let pairs = table.take_renamed();
        assert_eq!(
            fold(&pairs, &first),
            vec![slot],
            "handle 1 names its slot: {pairs:?}"
        );
        assert_eq!(
            fold(&pairs, &second),
            vec![table.mapped(1, 0).expect("asked").expect("mapped")],
            "handle 2 names where its block lies: {pairs:?}"
        );
    }

    /// **A seat released while its spill is planned voids every move, and the blocks no longer count as landing**
    /// (the RAM cell's import of 2026-11-18, which asked for room while an idle seat's spill was in flight and the
    /// seat was then released): `held_by_spills` drops to zero at the release, the commit moves nothing and refuses
    /// nothing, every store slot comes back, and a seat that maps the freed blocks again keeps them on the card.
    ///
    /// **Mutation.** Leave a released block's move standing, or count void moves as landing: this fails.
    #[test]
    fn a_seat_released_under_its_planned_spill_voids_it_and_nothing_stays_landing() {
        let geometry = CacheGeometry::new(256, 2, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(6).expect("a store");
        table.map_through(1, 96).expect("six blocks"); // 0..6
        let plan = table.plan_spill(1, 4, 5).expect("a plan");
        assert_eq!(table.held_by_spills(), 4);
        assert!(table.release(1).expect("released"));
        assert_eq!(
            table.held_by_spills(),
            0,
            "nothing of the released seat is landing"
        );
        table.map_through(1, 48).expect("three blocks again");
        let (row, committed) = table.commit_spill(plan).expect("a commit");
        assert!(committed.is_empty(), "every move was void");
        assert!(row.to_send().is_none(), "no row to send");
        assert_eq!(table.store_free(), 6, "every slot is the store's again");
        assert_eq!(table.planned_spills(), 0);
        for block in 0..3 {
            assert!(
                table
                    .mapped(1, block)
                    .expect("asked")
                    .is_some_and(|card| !table.is_store(card)),
                "the seat's new blocks stay on the card"
            );
        }
    }

    /// **A cached prefix whose seat is gone spills its blocks with its handles**: the blocks only
    /// handles hold are planned, rows untouched; a commit moves every holder to the slots and renames
    /// them; a block a row attached meanwhile, or that every handle dropped, is no move.
    ///
    /// **Mutation.** Plan a block a row maps, or commit one dropped meanwhile: this fails.
    #[test]
    fn a_prefix_no_seat_holds_spills_with_its_handles() {
        let geometry = CacheGeometry::new(256, 2, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(4).expect("a store");
        table.map_through(0, 64).expect("four blocks"); // 0..4
        let handle = table.share(0, 4).expect("a handle");
        assert_eq!(
            table.plan_handle_spill(&handle, 4),
            Err(CapacityRefusal::SharingUnsupported),
            "no handle's list is renamed"
        );
        table.spill_frozen_blocks();
        assert!(
            table
                .plan_handle_spill(&handle, 4)
                .expect("asked")
                .is_empty(),
            "a row still maps them"
        );
        table.release(0).expect("the seat is gone");
        assert_eq!(table.free_blocks(), 4, "the handle holds four");
        let plan = table.plan_handle_spill(&handle, 3).expect("a plan");
        let cards: Vec<u32> = plan.moves().iter().map(|moved| moved.card).collect();
        assert_eq!(cards, vec![0, 1, 2]);
        assert_eq!(table.held_by_spills(), 3);
        // blocks 0 and 1 attached by a row after the plan and mapped through the commit: they stay
        table
            .adopt(1, &handle[..2])
            .expect("an attach of blocks 0, 1");
        let (row, committed) = table.commit_spill(plan).expect("a commit");
        assert!(row.to_send().is_none());
        let moved: Vec<u32> = committed.iter().map(|moved| moved.card).collect();
        assert_eq!(moved, vec![2], "blocks a row maps stay");
        assert_eq!(table.take_renamed(), vec![(2, 10)], "block 2's own slot");
        assert_eq!(table.holders(10), 1);
        assert_eq!(table.free_blocks(), 5);
        // the handle renamed, dropped: every slot comes back
        let renamed: Vec<u32> = handle
            .iter()
            .map(|b| if *b == 2 { 10 } else { *b })
            .collect();
        table.release(1).expect("released");
        let plan = table.plan_handle_spill(&renamed, 4).expect("a plan"); // blocks 0, 1, 3
        assert_eq!(plan.moves().len(), 3);
        table.unshare(&renamed).expect("dropped");
        assert_eq!(table.held_by_spills(), 0, "every move void");
        let (_, committed) = table.commit_spill(plan).expect("a commit");
        assert!(committed.is_empty());
        assert_eq!((table.free_blocks(), table.store_free()), (8, 4));
    }

    /// **A slot only a cached prefix holds streams nothing; a row that maps one does** (Gemma 4 31B on a 3090,
    /// 2026-12-09: a prefix spilled whole into the store read as a seat streaming from it, every later request was
    /// seated at the floor word, its 2K prompt 1.74 s against 1.40): `rows_in_the_store` is false while the handle alone
    /// holds the slots, true once a row attaches them, false again once that row goes.
    ///
    /// **Mutation.** Read any slot held (`store_extent`): the first assertion fails. Count the store's shallow slots
    /// alone: the deep row's assertion fails.
    #[test]
    fn a_slot_only_a_handle_holds_is_no_rows() {
        let geometry = CacheGeometry::new(256, 2, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(4).expect("a store");
        table.spill_frozen_blocks();
        assert!(!table.rows_in_the_store());
        table.map_through(0, 64).expect("four blocks");
        let handle = table.share(0, 4).expect("a handle");
        table.release(0).expect("the seat is gone");
        let plan = table.plan_handle_spill(&handle, 4).expect("a plan");
        let (_, committed) = table.commit_spill(plan).expect("a commit");
        assert_eq!(committed.len(), 4);
        let renamed: Vec<u32> = handle
            .iter()
            .map(|block| {
                committed
                    .iter()
                    .find(|moved| moved.card == *block)
                    .map_or(*block, |moved| moved.store)
            })
            .collect();
        assert!(table.store_extent() > 0, "the handle holds the slots");
        assert!(!table.rows_in_the_store(), "no row maps them");
        table.adopt(1, &renamed).expect("an attach");
        assert!(table.rows_in_the_store(), "a row maps them");
        table.release(1).expect("released");
        assert!(!table.rows_in_the_store());
        // a row whose blocks sank into deep slots streams from below the card as well
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(4).expect("a store");
        table.add_deep_store(4).expect("deep slots");
        table.map_through(0, 64).expect("four blocks");
        let (_, spilled) = table.spill(0, 2, 4).expect("a spill");
        assert_eq!(spilled.len(), 2);
        let plan = table.plan_sink(0, 2, 4).expect("a sink");
        assert_eq!(plan.moves().len(), 2);
        table.commit_shift(plan).expect("a commit");
        assert!(table.rows_in_the_store(), "a row maps deep slots");
    }

    /// **A planned frozen block moves with its handles at the commit, and plans over several regions
    /// visit them in order**: under `spill_frozen_blocks` a published prefix one row maps is planned,
    /// committed with every holder and renamed; `plan_spill_in_order` plans each region below its own
    /// keep tail up to the count, the regions after it untouched.
    #[test]
    fn planned_spills_follow_the_spill_rules_over_frozen_blocks_and_several_regions() {
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 12).expect("a pool");
        table.add_store(6).expect("a store");
        table.map_through(0, 64).expect("four blocks"); // 0..4
        let handle = table.share(0, 2).expect("a handle"); // blocks 0, 1 frozen
        assert_eq!(handle, vec![0, 1]);
        assert!(
            table.plan_spill(0, 4, 2).expect("asked").is_empty(),
            "frozen stays by default"
        );
        table.spill_frozen_blocks();
        let plan = table.plan_spill(0, 4, 2).expect("a plan");
        assert_eq!(plan.moves().len(), 2);
        let (_, committed) = table.commit_spill(plan).expect("a commit");
        assert_eq!(committed.len(), 2);
        assert_eq!(table.take_renamed(), vec![(0, 12), (1, 13)]);
        assert_eq!((table.holders(12), table.holders(13)), (2, 2));
        table.map_through(1, 64).expect("four blocks");
        table.map_through(2, 64).expect("four blocks");
        let plans = table
            .plan_spill_in_order(&[(2, 2), (1, 3), (3, 4)], 3)
            .expect("plans");
        let visited: Vec<(usize, usize)> = plans
            .iter()
            .map(|p| (p.region(), p.moves().len()))
            .collect();
        assert_eq!(visited, vec![(2, 2), (1, 1)]);
        assert_eq!(table.held_by_spills(), 3);
        for plan in plans {
            table.cancel_spill(plan);
        }
        assert_eq!(table.held_by_spills(), 0);
        assert_eq!(table.store_free(), 4);
    }

    /// **A store holding nothing is cut to its first slots, and one holding a block is not**: the
    /// cut store hands out only the slots it kept; to zero the table has no store.
    #[test]
    fn an_empty_store_is_cut_to_its_first_slots() {
        let geometry = CacheGeometry::new(256, 2, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(6).expect("a store");
        table.cut_store(4).expect("cut");
        assert_eq!((table.store_slots(), table.store_free()), (4, 4));
        assert_eq!(
            table.cut_store(5),
            Err(CapacityRefusal::OffsetOverflow { at: 5 })
        );
        table.map_through(0, 96).expect("six blocks");
        let (_, moves) = table.spill(0, 8, 5).expect("a spill");
        let stores: Vec<u32> = moves.iter().map(|moved| moved.store).collect();
        assert_eq!(stores, vec![8, 9, 10, 11], "only the kept slots");
        assert_eq!(
            table.cut_store(2),
            Err(CapacityRefusal::OffsetOverflow { at: 2 })
        );
        table.release(0).expect("released");
        table.cut_store(0).expect("to nothing");
        assert_eq!(table.store_slots(), 0);
        assert_eq!(table.store_base(), 0);
    }

    /// **A table without a store never spills and counts what it counted**: `spill` is refused by
    /// name, the room is the card's, and a store refuses an identity table.
    #[test]
    fn a_table_without_a_store_never_spills() {
        let geometry = CacheGeometry::new(64, 2, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 4).expect("a pool");
        table.map_through(0, 32).expect("two blocks");
        assert_eq!(
            table.spill(0, 1, 1).map(|(_, moves)| moves),
            Err(CapacityRefusal::SharingUnsupported)
        );
        assert_eq!(table.room_for(1), Ok(2));
        assert!(!table.is_store(4));
        let mut identity = BlockTable::identity(geometry).expect("an identity");
        assert_eq!(
            identity.add_store(4),
            Err(CapacityRefusal::SharingUnsupported)
        );
    }
}
