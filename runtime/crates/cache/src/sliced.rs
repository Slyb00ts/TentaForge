// =============================================================================
// File: sliced.rs
// Description: The block table of one card of a tensor-parallel grid (ADR-0049 slice S24-8): a seat's
//              blocks of positions interleaved over the slices of a key-head group, block b held by
//              slice b mod s, each slice's blocks compacted in its own pool, and the two rows a card's
//              programs read — the attention's compacted row and the append's row by true block.
// Example: let mut table = SlicedTable::pooled(geometry, 200, 5, 2)?;
// =============================================================================

//! **Why every card keeps every slice's table.** A grid card stores only its own slice's blocks,
//! but the host asks the group one question — may this seat grow to `p` positions, how many blocks
//! does it hold — and every card must answer it alike (the AMD backend fences a group whose cards
//! answer a seat word differently). The answer depends on every slice's free list: a seat of
//! `p` positions takes `ceil(p / 16)` blocks spread over the slices, and the pool runs out when any
//! slice's does. So every card runs all `s` tables through the same calls in the same order, and
//! the tables are equal on every card; a card uses its own slice's rows and the others' counts.
//!
//! **Block `b` is slice `b mod s`'s, at that slice's compacted block `b / s`.** Interleaving keeps
//! the slices within one block of each other at every length, and a block's slice depends on its
//! position alone — never on which seat holds it — so a prefix two seats share would lie on the
//! same slice in both, a verify row lands where the single step at its position lands, and a
//! truncation keeps the prefix of every slice the kept positions need. A slice's positions are a
//! prefix of its compacted cache in position order, so a query at position `q` reads exactly the
//! first [`SlicedTable::slice_positions`]`(q + 1, c)` positions of slice `c`.
//!
//! **The two rows.** The attention walks a slice's own compacted blocks: its row is the slice
//! table's row, entry by entry (`attend`). The append writes the pass's rows at their true
//! positions, so its row is indexed by true block: the slice's own blocks name their compacted
//! physical block, every other block names [`SlicedTable::trash_block`] — the block past the
//! slice's pool, which is the cache's slack (one block of rows the cut adds to every arena) — so a
//! card writes the positions it does not hold where nothing reads them, and every append is one
//! dispatch however the pass's rows fall across the slices.

use crate::capacity::{BlockTable, CacheGeometry, CapacityRefusal, CapacityResult, MappedRow};

/// **One card's block table of a grid's sequence slices** (see the module).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlicedTable {
    geometry: CacheGeometry,
    slice: usize,
    slices: usize,
    /// One a slice, over the slice's geometry: each region's compacted blocks.
    tables: Vec<BlockTable>,
}

/// **The two rows of a region a card sends after a mapping or a truncation**: the attention's
/// compacted row of the card's own slice, and the append's row by true block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlicedRows {
    pub attend: MappedRow,
    pub append: MappedRow,
}

impl SlicedTable {
    /// **The tables of `slices` slices of `per_slice` blocks each over `geometry`, for the card of
    /// slice `slice`**, over a geometry of `ceil(blocks / slices)` blocks a region. What the group
    /// reports of them is [`Self::usable_pool_blocks`], not `per_slice` times the slices.
    ///
    /// # Errors
    ///
    /// Fewer than two slices, a slice outside them, an empty slice pool, or what
    /// [`BlockTable::pooled`] refuses of a slice's geometry and pool.
    pub fn pooled(
        geometry: CacheGeometry,
        per_slice: usize,
        slices: usize,
        slice: usize,
    ) -> CapacityResult<Self> {
        if slices < 2 || slice >= slices {
            return Err(CapacityRefusal::RegionOutsideCache {
                region: slice,
                regions: slices,
            });
        }
        if per_slice == 0 {
            return Err(CapacityRefusal::PoolExhausted {
                wanted: slices,
                free: 0,
            });
        }
        let slice_geometry = Self::slice_geometry(geometry, slices)?;
        let tables = (0..slices)
            .map(|_| BlockTable::pooled(slice_geometry, per_slice))
            .collect::<CapacityResult<Vec<_>>>()?;
        Ok(Self {
            geometry,
            slice,
            slices,
            tables,
        })
    }

    /// **The geometry of one slice's table**: the seat's blocks a slice holds at most,
    /// `ceil(blocks / slices)`, the same regions, row and block.
    ///
    /// # Errors
    ///
    /// What [`CacheGeometry::new`] refuses.
    pub fn slice_geometry(geometry: CacheGeometry, slices: usize) -> CapacityResult<CacheGeometry> {
        let blocks = geometry.blocks().div_ceil(slices.max(1));
        let positions = geometry.block_run_positions(blocks)?;
        CacheGeometry::new(
            positions,
            geometry.regions(),
            geometry.row_elements(),
            geometry.block_positions(),
        )
    }

    /// **The blocks each slice cuts for a group pool of `blocks` blocks over `seats` seats**
    /// (review M1 of slice S24-8): a seat of `b` blocks puts `ceil(b / slices)` of them on its
    /// first slice, so the pool `floor` cut — `blocks / slices` a slice — could not hold every seat
    /// at the share the host divides the pool into (two seats of three blocks over two slices need
    /// four blocks of slice 0, which a pool of six cut three). Each slice cuts every seat's share,
    /// `ceil(blocks / seats)`, at its own ceiling: `seats · ceil(ceil(blocks / seats) / slices)`.
    /// A pool of a multiple of `seats · slices` blocks is cut exactly `blocks / slices` a slice,
    /// which is what a host that fits the pool to a card rounds it to
    /// (`tenta_serving::stages::tensor_grid_pool`).
    #[must_use]
    pub const fn slice_pool_blocks(blocks: usize, seats: usize, slices: usize) -> usize {
        let seats = if seats == 0 { 1 } else { seats };
        let slices = if slices == 0 { 1 } else { slices };
        seats * blocks.div_ceil(seats).div_ceil(slices)
    }

    /// **The pool the group reports over slices of `per_slice` blocks and `seats` seats** (review
    /// M1 of slice S24-8): what every seat can hold at once at the host's share of it
    /// (`floor(pool / seats)` blocks a seat, `tenta_placement_host::served_window`). A seat of `w`
    /// blocks takes `ceil(w / slices)` of a slice, so every seat holds `slices · floor(per_slice /
    /// seats)` blocks at once and the pool is that times the seats — never more than the slices
    /// hold together. It answers [`Self::pool_blocks`].
    #[must_use]
    pub const fn usable_pool_blocks(per_slice: usize, seats: usize, slices: usize) -> usize {
        let seats = if seats == 0 { 1 } else { seats };
        seats * slices * (per_slice / seats)
    }

    /// **How many of a seat's first `positions` positions slice `slice` holds**: its whole blocks
    /// below the block `positions` stands in, and that block's first positions when the block is
    /// its own (`tenta_tensor_parallel::partition::slice_positions`, which the AMD backend's tests
    /// hold this to).
    #[must_use]
    pub const fn positions_of(
        positions: usize,
        block_positions: usize,
        slice: usize,
        slices: usize,
    ) -> usize {
        if slices <= 1 || block_positions == 0 {
            return positions;
        }
        let full = positions / block_positions;
        let part = positions % block_positions;
        let whole = if full > slice {
            (full - slice).div_ceil(slices) * block_positions
        } else {
            0
        };
        if part > 0 && full % slices == slice {
            whole + part
        } else {
            whole
        }
    }

    /// [`Self::positions_of`] at this table's block.
    #[must_use]
    pub const fn slice_positions(&self, positions: usize, slice: usize) -> usize {
        Self::positions_of(
            positions,
            self.geometry.block_positions(),
            slice,
            self.slices,
        )
    }

    /// The logical geometry: a seat's every position.
    #[must_use]
    pub const fn geometry(&self) -> CacheGeometry {
        self.geometry
    }

    /// This card's slice and the slices of its key-head group.
    #[must_use]
    pub const fn slice(&self) -> (usize, usize) {
        (self.slice, self.slices)
    }

    /// **This card's own slice's table**: what its cache is cut for (its pool and its slack) and
    /// what its attention's rows are.
    ///
    /// # Errors
    ///
    /// None: the slice was admitted against the slices when the tables were cut.
    pub fn own(&self) -> CapacityResult<&BlockTable> {
        self.tables
            .get(self.slice)
            .ok_or(CapacityRefusal::RegionOutsideCache {
                region: self.slice,
                regions: self.slices,
            })
    }

    /// Slice `slice`'s table, mutably.
    fn table_mut(&mut self, slice: usize) -> CapacityResult<&mut BlockTable> {
        let slices = self.slices;
        self.tables
            .get_mut(slice)
            .ok_or(CapacityRefusal::RegionOutsideCache {
                region: slice,
                regions: slices,
            })
    }

    /// **The block a position this card does not hold is appended into**: the block past the
    /// slice's pool, which is the slack the cache arenas are cut with past their last block.
    ///
    /// # Errors
    ///
    /// None ([`Self::own`]).
    pub fn trash_block(&self) -> CapacityResult<u32> {
        u32::try_from(self.own()?.pool_blocks())
            .map_err(|_| CapacityRefusal::OffsetOverflow { at: self.slice })
    }

    /// **The blocks of the group's one pool**: [`Self::usable_pool_blocks`] of a slice's pool, which
    /// every seat can hold at once at the host's share of it.
    #[must_use]
    pub fn pool_blocks(&self) -> usize {
        let per_slice = self.own().map_or(0, BlockTable::pool_blocks);
        Self::usable_pool_blocks(per_slice, self.geometry.regions(), self.slices)
    }

    /// **The blocks of the pool a seat can still be promised** (review M1 of slice S24-8): a seat's
    /// blocks fall on every slice in turn, so the group can grow by the slices times the least free
    /// of any slice, less what [`Self::pool_blocks`] does not report — never more than the pool, and
    /// never a block a slice has not got.
    #[must_use]
    pub fn free_blocks(&self) -> usize {
        let least = self
            .tables
            .iter()
            .map(BlockTable::free_blocks)
            .min()
            .unwrap_or(0);
        let per_slice = self.own().map_or(0, BlockTable::pool_blocks);
        let unreported = (per_slice * self.slices).saturating_sub(self.pool_blocks());
        (least * self.slices).saturating_sub(unreported)
    }

    /// How many blocks a region holds, over every slice.
    ///
    /// # Errors
    ///
    /// A region outside the geometry.
    pub fn held(&self, region: usize) -> CapacityResult<usize> {
        self.tables
            .iter()
            .try_fold(0, |sum, table| Ok(sum + table.held(region)?))
    }

    /// **Promise a region room for `positions`, in every slice or in none**: each slice is promised
    /// the positions it holds of them. A slice short of room refuses the whole promise with its own
    /// shortfall, counted in the group's blocks (times the slices), and no slice's promise moves.
    ///
    /// # Errors
    ///
    /// [`CapacityRefusal::PoolExhausted`] when a slice lacks the room, or a region outside the
    /// geometry.
    pub fn reserve(&mut self, region: usize, positions: usize) -> CapacityResult<()> {
        let block = self.geometry.block_positions();
        for (slice, table) in self.tables.iter().enumerate() {
            let own = Self::positions_of(positions, block, slice, self.slices);
            let needed = own.div_ceil(block).min(table.geometry().blocks());
            let wanted = needed.saturating_sub(table.held(region)?);
            let room = table.room_for(region)?;
            if wanted > room {
                return Err(CapacityRefusal::PoolExhausted {
                    wanted: wanted * self.slices,
                    free: room * self.slices,
                });
            }
        }
        for slice in 0..self.slices {
            let own = Self::positions_of(positions, block, slice, self.slices);
            self.table_mut(slice)?.reserve(region, own)?;
        }
        Ok(())
    }

    /// **Map a region through `positions` in every slice, and answer this card's two rows.**
    ///
    /// # Errors
    ///
    /// A slice short of room (nothing is mapped in any slice), or a position past the geometry.
    pub fn map_and_rows(&mut self, region: usize, positions: usize) -> CapacityResult<SlicedRows> {
        if positions > self.geometry.positions() {
            return Err(CapacityRefusal::PositionOutsideCache {
                position: positions,
                positions: self.geometry.positions(),
            });
        }
        let block = self.geometry.block_positions();
        // counted in every slice before any spends, so a refusal maps nothing anywhere
        for (slice, table) in self.tables.iter().enumerate() {
            let own = Self::positions_of(positions, block, slice, self.slices);
            let wanted = own.div_ceil(block).saturating_sub(table.held(region)?);
            let room = table.room_for(region)?;
            if wanted > room {
                return Err(CapacityRefusal::PoolExhausted {
                    wanted: wanted * self.slices,
                    free: room * self.slices,
                });
            }
        }
        let mut attend = None;
        for slice in 0..self.slices {
            let own = Self::positions_of(positions, block, slice, self.slices);
            let mapped = self.table_mut(slice)?.map_and_row(region, own)?;
            if slice == self.slice {
                attend = Some(mapped);
            }
        }
        let attend = attend.ok_or(CapacityRefusal::RegionOutsideCache {
            region: self.slice,
            regions: self.slices,
        })?;
        let append = self.append_row(region, attend.to_send().is_some())?;
        Ok(SlicedRows { attend, append })
    }

    /// **Give back what a region holds above `positions`, in every slice**, answering this card's
    /// two rows and the blocks returned over every slice.
    ///
    /// # Errors
    ///
    /// A region outside the geometry.
    pub fn truncate_and_rows(
        &mut self,
        region: usize,
        positions: usize,
    ) -> CapacityResult<(SlicedRows, usize)> {
        let block = self.geometry.block_positions();
        let mut returned = 0;
        let mut attend = None;
        for slice in 0..self.slices {
            let own = Self::positions_of(positions, block, slice, self.slices);
            let (mapped, given) = self.table_mut(slice)?.truncate_and_row(region, own)?;
            returned += given;
            if slice == self.slice {
                attend = Some(mapped);
            }
        }
        let attend = attend.ok_or(CapacityRefusal::RegionOutsideCache {
            region: self.slice,
            regions: self.slices,
        })?;
        let append = self.append_row(region, attend.to_send().is_some())?;
        Ok((SlicedRows { attend, append }, returned))
    }

    /// **Entries of one append row**: every true block of a region and the slack entry.
    #[must_use]
    pub const fn append_row_entries(&self) -> usize {
        self.geometry.blocks() + BlockTable::SLACK_ENTRIES
    }

    /// **The whole append table**, every region's row in region order, little-endian: what a card
    /// uploads before any region maps.
    ///
    /// # Errors
    ///
    /// A region outside the geometry (none is).
    pub fn append_le_bytes(&self) -> CapacityResult<Vec<u8>> {
        let mut raw = Vec::new();
        for region in 0..self.geometry.regions() {
            raw.extend(self.append_entries(region)?);
        }
        Ok(raw)
    }

    /// **The append row of `region`**: block `b` of the card's slice names its compacted physical
    /// block where the region holds it, and every other entry the trash block.
    fn append_entries(&self, region: usize) -> CapacityResult<Vec<u8>> {
        let own = self.own()?;
        let held = own.held(region)?;
        let trash = self.trash_block()?;
        let mut raw = Vec::with_capacity(self.append_row_entries() * 4);
        for block in 0..self.append_row_entries() {
            let entry = if block % self.slices == self.slice && block / self.slices < held {
                own.card_entry(region, block / self.slices)?
            } else {
                trash
            };
            raw.extend_from_slice(&entry.to_le_bytes());
        }
        Ok(raw)
    }

    /// The append row of `region` as a row to send when `moved`, and where it is.
    fn append_row(&self, region: usize, moved: bool) -> CapacityResult<MappedRow> {
        let at = self
            .geometry
            .region(region)?
            .index()
            .checked_mul(self.append_row_entries() * 4)
            .ok_or(CapacityRefusal::OffsetOverflow { at: region })?;
        let row = if moved {
            Some(self.append_entries(region)?)
        } else {
            None
        };
        Ok(MappedRow::sent(at, row, region))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry(positions: usize, regions: usize) -> CacheGeometry {
        CacheGeometry::new(positions, regions, 256, 16).unwrap()
    }

    fn entries(raw: &[u8]) -> Vec<u32> {
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect()
    }

    /// **A slice holds the positions of its blocks, in order**: walking positions one by one and
    /// counting those whose block is the slice's own is `positions_of`, for every slice count to
    /// eight, and the slices together hold every position once.
    ///
    /// **Mutation caught:** the partial block counted on every slice, or the whole blocks counted
    /// from the slice's next block.
    #[test]
    fn a_slice_holds_the_positions_of_its_blocks() {
        for slices in 1..=8 {
            let mut counts = vec![0_usize; slices];
            for positions in 0..700 {
                let total: usize = (0..slices)
                    .map(|slice| SlicedTable::positions_of(positions, 16, slice, slices))
                    .sum();
                assert_eq!(total, positions);
                for (slice, count) in counts.iter().enumerate() {
                    assert_eq!(
                        SlicedTable::positions_of(positions, 16, slice, slices),
                        *count
                    );
                }
                counts[(positions / 16) % slices] += 1;
            }
        }
    }

    /// **Every card of the group keeps the same tables and answers alike, and each card's rows are
    /// its own slice's**: five slices' tables driven through the same maps, promises and
    /// truncations answer the same holdings and free blocks on every card; a card's attention row
    /// names its slice's compacted blocks in order, and its append row names them at their true
    /// blocks and the trash block everywhere else.
    ///
    /// **Mutation caught:** a block assigned by its seat rather than its position, an append row
    /// naming another slice's block, a mapping that spends in one slice when another refuses, or a
    /// truncation that keeps a slice's block the kept positions do not need.
    #[test]
    fn every_card_answers_alike_and_holds_its_own_slice() {
        let slices = 5;
        let cards: Vec<SlicedTable> = (0..slices)
            .map(|slice| SlicedTable::pooled(geometry(16 * 64, 3), 20, slices, slice).unwrap())
            .collect();
        let mut cards = cards;
        for card in &mut cards {
            // three seats hold six blocks of a slice each at once: 90 of the 100 the slices hold
            assert_eq!(card.pool_blocks(), 90);
            assert_eq!(card.free_blocks(), 90);
            card.reserve(1, 300).unwrap();
            let rows = card.map_and_rows(1, 150).unwrap();
            assert!(rows.attend.to_send().is_some());
            card.map_and_rows(0, 37).unwrap();
        }
        // 150 positions: blocks 0..10 (the tenth partial), slices hold 2, 2, 2, 2, 2
        for card in &cards {
            assert_eq!(card.held(1).unwrap(), 10);
            assert_eq!(card.held(0).unwrap(), 3);
            // slices 0..3 hold three blocks, 3 and 4 two: the least free is 17 of 20
            assert_eq!(card.free_blocks(), 17 * 5 - 10);
        }
        for (slice, card) in cards.iter().enumerate() {
            let own = card.own().unwrap();
            let held = own.held(1).unwrap();
            assert_eq!(held, 2);
            let append = entries(&card.append_entries(1).unwrap());
            for (block, entry) in append.iter().enumerate() {
                if block % slices == slice && block / slices < held {
                    assert_eq!(*entry, own.card_entry(1, block / slices).unwrap());
                } else {
                    assert_eq!(
                        *entry,
                        card.trash_block().unwrap(),
                        "block {block} of slice {slice}"
                    );
                }
            }
            assert_eq!(card.trash_block().unwrap(), 20);
        }
        // the slices' pools are equal and a slice that runs dry refuses the whole mapping
        let mut card = SlicedTable::pooled(geometry(16 * 64, 2), 2, 5, 0).unwrap();
        card.map_and_rows(0, 16 * 9).unwrap();
        let before = (card.held(1).unwrap(), card.free_blocks());
        assert!(matches!(
            card.map_and_rows(1, 16 * 6),
            Err(CapacityRefusal::PoolExhausted { .. })
        ));
        assert_eq!((card.held(1).unwrap(), card.free_blocks()), before);
        assert!(card.reserve(1, 16 * 6).is_err());
        // truncation keeps every slice's blocks the kept positions need
        let mut card = SlicedTable::pooled(geometry(16 * 64, 1), 25, 2, 1).unwrap();
        card.map_and_rows(0, 16 * 9).unwrap();
        let (rows, returned) = card.truncate_and_rows(0, 16 * 3 + 1).unwrap();
        assert_eq!(returned, 5);
        assert_eq!(card.held(0).unwrap(), 4);
        assert_eq!(card.own().unwrap().held(0).unwrap(), 2);
        assert!(rows.append.to_send().is_some());
        assert!(SlicedTable::pooled(geometry(16 * 64, 1), 0, 4, 0).is_err());
        assert!(SlicedTable::pooled(geometry(16 * 64, 1), 30, 1, 0).is_err());
    }

    /// **The pool a grid reports, every seat holds at once** (review M1 of slice S24-8, the
    /// critic's first probe): two slices, two seats, a pool asked of six blocks. The floor cut
    /// gave each slice three blocks and reported six, and the second seat of three blocks was
    /// refused `PoolExhausted { wanted: 4, free: 2 }` at the share the host advertised. The slices
    /// now cut every seat's ceiling — four blocks each — and both seats of three blocks map; a
    /// pool cut three a slice reports four, the share each seat really holds, and its free count
    /// says the second seat of three does not fit before the refusal does.
    ///
    /// **Mutation caught:** the floor cut (`blocks / slices` a slice), a pool reported as the
    /// slices' sum, or a free count summed over the slices.
    #[test]
    fn a_grid_pool_holds_every_seat_at_the_share_it_reports() {
        let two_seats = geometry(16 * 8, 2);
        let per_slice = SlicedTable::slice_pool_blocks(6, 2, 2);
        assert_eq!(per_slice, 4);
        let mut card = SlicedTable::pooled(two_seats, per_slice, 2, 0).unwrap();
        assert!(card.pool_blocks() >= 6);
        card.reserve(0, 16 * 3).unwrap();
        card.map_and_rows(0, 16 * 3).unwrap();
        card.reserve(1, 16 * 3).unwrap();
        card.map_and_rows(1, 16 * 3).unwrap();
        // the floor cut's pool, three blocks a slice: reported as the share it holds
        let mut card = SlicedTable::pooled(two_seats, 3, 2, 1).unwrap();
        assert_eq!((card.pool_blocks(), card.free_blocks()), (4, 4));
        card.map_and_rows(0, 16 * 3).unwrap();
        assert!(
            card.free_blocks() < 3,
            "a second seat of three blocks is not free"
        );
        assert_eq!(
            card.reserve(1, 16 * 3),
            Err(CapacityRefusal::PoolExhausted { wanted: 4, free: 2 })
        );
    }

    /// **A declared context is held by the slices it is cut over** (review M1 of slice S24-8, the
    /// critic's second probe): one seat of 4,096 positions — 256 blocks — over five slices. The
    /// floor cut gave each slice 51 blocks (255 together) and the seat's first slice needs 52:
    /// `PoolExhausted { wanted: 260, free: 255 }`. The ceiling cut gives 52 and the seat maps.
    ///
    /// **Mutation caught:** the floor cut, or a pool reported larger than the slices hold.
    #[test]
    fn a_declared_seat_is_held_by_the_slices_it_is_cut_over() {
        let one_seat = geometry(4096, 1);
        let mut floor = SlicedTable::pooled(one_seat, 256 / 5, 5, 0).unwrap();
        assert_eq!(floor.pool_blocks(), 255);
        assert_eq!(
            floor.reserve(0, 4096),
            Err(CapacityRefusal::PoolExhausted {
                wanted: 260,
                free: 255
            })
        );
        let per_slice = SlicedTable::slice_pool_blocks(256, 1, 5);
        assert_eq!(per_slice, 52);
        let mut card = SlicedTable::pooled(one_seat, per_slice, 5, 4).unwrap();
        assert_eq!(card.pool_blocks(), 260);
        card.reserve(0, 4096).unwrap();
        card.map_and_rows(0, 4096).unwrap();
        // a pool of a multiple of the seats times the slices is cut exactly
        for (blocks, seats, slices) in [(60, 3, 5), (16, 2, 8), (42, 7, 3)] {
            let per_slice = SlicedTable::slice_pool_blocks(blocks, seats, slices);
            assert_eq!(per_slice * slices, blocks);
            assert_eq!(
                SlicedTable::usable_pool_blocks(per_slice, seats, slices),
                blocks
            );
        }
    }
}
