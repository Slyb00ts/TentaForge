// =============================================================================
// File: import_room.rs
// Description: A pool's import room (ADR-0069 slice 2b-3b, commit 3b-3b): the card room an image of a prefix makes before any card maps (the budget first, then the idle seats' and the other unpinned and pinned seats' oldest blocks spilled for the keep tail, as jobs on a card whose spills are jobs), a storeless pool's backing of the whole image all or none, the card share a model decided over its cards, the image's lead placed straight in store slots, the host store's chunks and its cut to a group's least, and the pool's host tier figures.
// Example: match SeatPool::prepare_import_room(&mut host, seat, blocks, true)? { ImportRoom::Card(card) => {}, _ => {} }
// =============================================================================

//! **Byte for byte AMD's** (`backends/amd/src/kernels/schedule/kv_budget.rs` until commit 3b-3b):
//! every gate, amount, refusal sentence (`ImportShort`, `Landing`) and log line
//! (`import_room_slow`, `kv_host_store cut_to=`) as it was, over the device traits and the engine
//! as its [`RoomHost`]. The seats an import spills are the one spill order's with no asker
//! ([`crate::spill_order()`]): first the idle unpinned seats, then (for the keep tail) every unpinned
//! seat least recently mapped first, then the pinned ones, which is what AMD's road read before the
//! order existed, so nothing of it moves.

use crate::device::{ComputeOrder, PoolArena};
use crate::paired::Paired;
use crate::refusal::PoolRefusal;
use crate::room_road::{RoomHost, device_facts, table_error};
use crate::seat_pool::{SeatPool, back_kv_past_records, budget_free};
use crate::spill_jobs::SpillCause;
use crate::spill_order::spill_order;
use crate::spill_roads::SpillDevice;
use crate::views::RowTable;
use std::time::{Duration, Instant};
use tenta_cache::device_ledger::Account;

/// **What an import's room on one card answers**: the card blocks the image may take, the bytes the
/// card's account is short of its keep tail, or the blocks spills in flight are freeing for it with
/// the bytes the card's account lacks for the image past its free blocks until they land (an
/// asynchronous import waits for them, nothing mapped).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportRoom {
    Card(usize),
    Short(u64),
    Landing { blocks: usize, bytes_short: u64 },
}

impl ImportRoom {
    /// The bytes the card's account is short (zero for a share).
    #[must_use]
    pub const fn bytes_short(self) -> u64 {
        match self {
            Self::Short(bytes)
            | Self::Landing {
                bytes_short: bytes, ..
            } => bytes,
            Self::Card(_) => 0,
        }
    }

    /// **The model's answer over every card's**, for an image of `blocks`: a card short is the
    /// model's shortfall (the most bytes any card lacks); else spills landing on any card are the
    /// model's wait (the most blocks any card lands, the most bytes any lacks); else the card share
    /// is the least any card takes.
    #[must_use]
    pub fn of_the_cards(answers: &[Self], blocks: usize) -> Self {
        let mut card = blocks;
        let mut short = None::<u64>;
        let (mut landing, mut landing_short) = (0, 0_u64);
        for answer in answers {
            match *answer {
                Self::Card(here) => card = card.min(here),
                Self::Short(bytes) => short = Some(short.map_or(bytes, |most| most.max(bytes))),
                Self::Landing {
                    blocks: moving,
                    bytes_short,
                } => {
                    landing = landing.max(moving);
                    landing_short = landing_short.max(bytes_short);
                }
            }
        }
        if let Some(bytes) = short {
            Self::Short(bytes)
        } else if landing > 0 {
            Self::Landing {
                blocks: landing,
                bytes_short: landing_short,
            }
        } else {
            Self::Card(card)
        }
    }
}

impl SeatPool {
    /// **The host store's chunks registered at load** (an extent of every arena each), zero without
    /// one.
    #[must_use]
    pub fn host_store_chunks(&self) -> usize {
        if self.table.has_store() {
            self.extents.map_or(0, |extents| extents.host_extents)
        } else {
            0
        }
    }

    /// **The store slots an import's lead may take now** ([`Self::store_room`]), zero without a store.
    #[must_use]
    pub fn import_store_room(&self) -> usize {
        if self.table.has_store() {
            self.store_room()
        } else {
            0
        }
    }

    /// **The pool's host store now**, `registered` its bytes over every arena: `(blocks held there,
    /// blocks it holds, bytes registered, blocks spilled since the cut, chunks registered at
    /// load)`; `None` for a pool without one.
    #[must_use]
    pub fn host_tier(&self, registered: u64) -> Option<(usize, usize, u64, u64, u64)> {
        if !self.table.has_store() {
            return None;
        }
        Some((
            self.table.store_held(),
            self.table.store_slots(),
            registered,
            self.kv_use.spilled,
            self.extents
                .map_or(0, |extents| extents.host_extents as u64),
        ))
    }

    /// **The blocks the budget can still back past `records` bytes of the promised seats' records**
    /// in whole extents above the table's limit: what a backing past the records adds at most, read
    /// without mapping; zero for a pool cut at its size.
    #[must_use]
    pub fn backable_blocks_past(&self, account: Option<&Account>, records: u64) -> usize {
        let Some(extents) = self.extents else {
            return 0;
        };
        let spare = budget_free(account).saturating_sub(records);
        let more = self.extents_a_spare_backs(account, spare);
        extents
            .limit(extents.backed.saturating_add(more))
            .saturating_sub(self.table.block_limit())
    }

    /// The free card blocks a storeless import into `seat` may map: no other seat's promise.
    #[must_use]
    pub fn storeless_mapping_room(&self, seat: usize) -> usize {
        self.table
            .mapping_room(seat)
            .unwrap_or_else(|_| self.table.free_blocks())
    }

    /// **The bytes a pool with no host store lacks for an import of `blocks` into `seat`**, `None`
    /// where its mapping room and the `backable` blocks the budget can still back past the records
    /// ([`Self::backable_blocks_past`] with the drafter rings) hold them, or where the pool has a
    /// store or no extents: read without backing, so a model asks every card before any card backs.
    #[must_use]
    pub fn storeless_import_short(
        &self,
        seat: usize,
        blocks: usize,
        backable: usize,
        account: Option<&Account>,
    ) -> Option<u64> {
        if self.table.has_store() || self.extents.is_none() {
            return None;
        }
        let room = self.storeless_mapping_room(seat).saturating_add(backable);
        (room < blocks).then(|| self.bytes_for_blocks(blocks - room, account).unwrap_or(0))
    }

    /// **The extents a pool with no host store has backed now**, `None` for a pool with a store or
    /// none.
    #[must_use]
    pub fn storeless_backed_extents(&self) -> Option<usize> {
        if self.table.has_store() {
            return None;
        }
        self.extents.map(|extents| extents.backed)
    }

    /// **Gives back the top extents no block is held in or promised from, keeping at least `floor`**
    /// (over the host's device: the arenas and the compute order as one cut). Answers the extents
    /// given back.
    ///
    /// # Errors
    /// The device's refusal of a wait or an unmap.
    pub fn give_back_past<H: RoomHost>(host: &mut H, floor: usize) -> Result<usize, H::Error> {
        let whole = host.whole_on_one_card();
        let (pool, mut device) = host.spill_parts();
        let spill_reach = pool.spill_jobs.card_reach();
        let (arena, compute, _) = device.split_mut();
        pool.give_back_kv_past(&mut Paired::new(arena, compute), floor, spill_reach, whole)
    }

    /// **Makes this card's room for an import of `blocks` blocks into `seat`, before any card maps**
    /// (groups 30 and 44, under a host store): the seat stamped as used, every lane of it; the budget backing what the
    /// image wants of the card past the promised seats' states and shadows (the drafter rings left
    /// out); where the card's free blocks are then short of the keep tail, the other seats' oldest
    /// unshared blocks spilled for exactly the difference in the one order with no asker (idle
    /// unpinned first, then every unpinned seat, then the pinned ones, each keeping its own tail, no
    /// seat a transfer holds). Answers the card blocks the image may take, at most `blocks`
    /// ([`ImportRoom::Card`]), or [`ImportRoom::Short`] where even then the card cannot hold the keep
    /// tail. Nothing is mapped for the seat. A pool without a store backs the extents the whole image
    /// needs, or none ([`Self::back_storeless_import`]).
    ///
    /// **On one whole card the idle seats' blocks move as spill jobs**: with `wait` (group 30's
    /// synchronous import) the word lands them, at most the pool's import spill wait, and takes the
    /// room it has then; without it (group 44) the import answers [`ImportRoom::Landing`] until they
    /// landed. A call over 10 ms names its time (`import_room_slow`).
    ///
    /// # Errors
    /// A card that refuses a backing map, a registration, a copy or a wait.
    pub fn prepare_import_room<H: RoomHost>(
        host: &mut H,
        seat: usize,
        blocks: usize,
        wait: bool,
    ) -> Result<ImportRoom, H::Error> {
        host.pool_mut().import_card_cap = None;
        if !host.pool_mut().table.has_store() {
            return Self::back_storeless_import(host, seat, blocks);
        }
        let (started, backing, spilling) = {
            let pool = host.pool_mut();
            (Instant::now(), pool.kv_use.backing, pool.kv_use.spilling)
        };
        let answer = Self::prepare_import_room_timed(host, seat, blocks, wait);
        let took = started.elapsed();
        if took > Duration::from_millis(10) {
            let (prefix, _) = device_facts(host);
            let pool = host.pool_mut();
            eprintln!(
                "{prefix} import_room_slow seat={seat} blocks={blocks} ms={:.1} backing_ms={:.1} \
                 spilling_ms={:.1} landing={}",
                took.as_secs_f64() * 1e3,
                (pool.kv_use.backing.saturating_sub(backing)).as_secs_f64() * 1e3,
                (pool.kv_use.spilling.saturating_sub(spilling)).as_secs_f64() * 1e3,
                pool.landing_blocks(),
            );
        }
        answer
    }

    /// **Backs the card extents an import of `blocks` into `seat` needs on a pool with no host
    /// store, all or none** (2026-11-21): the seat's mapping room must reach `blocks`; where the
    /// budget can back the difference past the promised seats' records and drafter rings the
    /// extents are backed and the whole image is the card's; where it cannot, nothing is backed and
    /// the bytes short are answered ([`ImportRoom::Short`]). A map the device itself refuses after
    /// that check gives back what this call backed and answers the blocks still lacking. A pool cut
    /// at its size has no extents: the image is the card's.
    ///
    /// # Errors
    /// A card that refuses a backing map's wait or a give-back's unmap.
    pub fn back_storeless_import<H: RoomHost>(
        host: &mut H,
        seat: usize,
        blocks: usize,
    ) -> Result<ImportRoom, H::Error> {
        let Some(extents) = host.pool_mut().extents else {
            return Ok(ImportRoom::Card(blocks));
        };
        let room = host.pool_mut().storeless_mapping_room(seat);
        if room >= blocks {
            return Ok(ImportRoom::Card(blocks));
        }
        let records = host.records_still_wanted(None, true);
        let short = {
            let (pool, device) = host.spill_parts();
            let account = device.arena().account();
            let backable = pool.backable_blocks_past(account, records);
            pool.storeless_import_short(seat, blocks, backable, account)
        };
        if let Some(bytes_short) = short {
            return Ok(ImportRoom::Short(bytes_short));
        }
        let _ = back_kv_past_records(host, blocks - room, true)?;
        let room = host.pool_mut().storeless_mapping_room(seat);
        if room >= blocks {
            return Ok(ImportRoom::Card(blocks));
        }
        let short = {
            let (pool, device) = host.spill_parts();
            pool.bytes_for_blocks(blocks - room, device.arena().account())
                .unwrap_or(0)
        };
        Self::give_back_past(host, extents.backed)?;
        Ok(ImportRoom::Short(short))
    }

    /// [`Self::prepare_import_room`]'s work.
    fn prepare_import_room_timed<H: RoomHost>(
        host: &mut H,
        seat: usize,
        blocks: usize,
        wait: bool,
    ) -> Result<ImportRoom, H::Error> {
        let pool = host.pool_mut();
        for (region, _) in pool.lanes.lane_regions(seat) {
            pool.kv_use.stamp(region);
        }
        Self::advance_spill_jobs(host)?;
        // the budget backs what it can past the promised seats' records and drafter rings (a ring
        // a seat drafts with keeps its bytes: the import's surplus goes to the store, not a seat's
        // drafting)
        let free = host.pool_mut().table.free_blocks();
        if free < blocks {
            let _ = back_kv_past_records(host, blocks - free, true)?;
        }
        let (keep_each, jobs, import_wait) = {
            let (pool, device) = host.spill_parts();
            (
                device.constants().keep_tail_blocks(),
                pool.spills_as_jobs(&device),
                device
                    .constants()
                    .spill
                    .map_or(Duration::ZERO, |spill| spill.import_spill_wait),
            )
        };
        // **idle seats give the card first** (the RAM cell's restored seats of 2026-11-18): the
        // order's idle class (nobody promised, unpinned, not moving), least recently used first,
        // spill their oldest blocks below their own tails for what the image wants past the card's
        // free blocks (and the blocks spills in flight will free); **then the live tiered request's
        // blocks above its floor** (the order's `gives`, decision 9: it gives way to an image as to
        // a step, and the table counts those blocks in every other region's room)
        let free = {
            let pool = host.pool_mut();
            pool.table.free_blocks() + pool.landing_blocks()
        };
        if free < blocks {
            let order = Self::import_order(host, seat, keep_each)?;
            let first: Vec<_> = order.idle.iter().chain(&order.gives).copied().collect();
            if !first.is_empty() {
                Self::import_spill(host, &first, blocks - free, jobs)?;
            }
        }
        let keep = keep_each.min(blocks);
        let free = {
            let pool = host.pool_mut();
            pool.table.free_blocks() + pool.landing_blocks()
        };
        if free < keep {
            let order = Self::import_order(host, seat, keep_each)?;
            for step in [order.unpinned(), order.pinned] {
                let free = {
                    let pool = host.pool_mut();
                    pool.table.free_blocks() + pool.landing_blocks()
                };
                if free >= keep || step.is_empty() {
                    continue;
                }
                Self::import_spill(host, &step, keep - free, jobs)?;
            }
        }
        // **the card share waits for the spills that make it** (nothing mapped for the seat): a
        // synchronous import (group 30) lands them in its word, an asynchronous one (group 44) asks
        // again once they landed
        let (landing, free) = {
            let pool = host.pool_mut();
            (pool.landing_blocks(), pool.table.free_blocks())
        };
        if landing > 0 && free < blocks {
            if !wait {
                // the bytes the card's account lacks for the whole image past its free blocks now,
                // which the landing spills free (zero where the pool has no extents; the record
                // reads as a room miss)
                let (pool, device) = host.spill_parts();
                return Ok(ImportRoom::Landing {
                    blocks: landing,
                    bytes_short: pool
                        .bytes_for_blocks(blocks - free, device.arena().account())
                        .unwrap_or(0),
                });
            }
            let _ = Self::land_spill_jobs(host, Instant::now() + import_wait)?;
        }
        let (pool, device) = host.spill_parts();
        let card = pool.table.free_blocks().min(blocks);
        if card < keep {
            return Ok(ImportRoom::Short(
                pool.bytes_for_blocks(keep - card, device.arena().account())
                    .unwrap_or(0),
            ));
        }
        Ok(ImportRoom::Card(card))
    }

    /// **The one spill order with no asker** over every seat but the importing `seat` (it is the
    /// import's, every lane of it: [`crate::SeatLanes::seat_of`] of a hold's region), `keep` the keep tail.
    fn import_order<H: RoomHost>(
        host: &mut H,
        seat: usize,
        keep: usize,
    ) -> Result<crate::spill_order::SpillOrder, H::Error> {
        let holds: Vec<_> = Self::holds_of(host, keep, &[])?;
        let lanes = &host.pool_mut().lanes;
        let holds: Vec<_> = holds
            .into_iter()
            .filter(|hold| lanes.seat_of(hold.seat) != seat)
            .collect();
        Ok(spill_order(&[], &holds))
    }

    /// An import's spill of `count` blocks of `seats`: a job on a card whose spills are jobs, the
    /// synchronous spill on any other.
    fn import_spill<H: RoomHost>(
        host: &mut H,
        seats: &[(usize, usize)],
        count: usize,
        jobs: bool,
    ) -> Result<(), H::Error> {
        if jobs {
            let (pool, mut device) = host.spill_parts();
            pool.start_spill_job(&mut device, seats, count, SpillCause::Import)?;
        } else {
            Self::spill_seats(host, seats, count)?;
        }
        Ok(())
    }

    /// **Takes the card share the model decided for this import** (the least of every card's
    /// [`Self::prepare_import_room`], set before any card maps), or makes this card's own where no
    /// model decided one (a card mapped alone), refusing [`PoolRefusal::ImportShort`] where it
    /// cannot.
    ///
    /// # Errors
    /// The import's room short, or the room road's own errors.
    pub fn import_card_blocks<H: RoomHost>(
        host: &mut H,
        seat: usize,
        blocks: usize,
    ) -> Result<usize, H::Error> {
        if let Some(card) = host.pool_mut().import_card_cap.take() {
            return Ok(card.min(blocks));
        }
        match Self::prepare_import_room(host, seat, blocks, true)? {
            ImportRoom::Card(card) => {
                let lead = blocks - card;
                let (pool, device) = host.spill_parts();
                if lead > pool.import_store_room() {
                    let bytes_short = pool
                        .bytes_for_blocks(lead, device.arena().account())
                        .unwrap_or(0);
                    return Err(H::pool_refusal(PoolRefusal::ImportShort {
                        blocks,
                        bytes_short,
                    }));
                }
                Ok(card)
            }
            // a waiting import lands its spills in the word: no `Landing` is answered here
            short => Err(H::pool_refusal(PoolRefusal::ImportShort {
                blocks,
                bytes_short: short.bytes_short(),
            })),
        }
    }

    /// **Places an import's leading `lead` blocks of `seat` straight in store slots** (no copy: the
    /// image's copies write them in place): the store's free slots holding the lead, then part by
    /// part the next blocks mapped on the card's free blocks and moved into store slots at once
    /// (they hold nothing yet), each part's row sent; the card blocks go back free for the next part
    /// and the tail.
    ///
    /// # Errors
    /// A store that cannot take the lead, or a block table that refuses a part.
    pub fn place_import_lead<H: RoomHost>(
        host: &mut H,
        seat: usize,
        lead: usize,
    ) -> Result<(), H::Error> {
        if lead == 0 {
            return Ok(());
        }
        let first = {
            let (pool, mut device) = host.spill_parts();
            let block = device.constants().extents.block_positions.max(1);
            // the store's first block since it was last empty: the pool starts streaming (named
            // below)
            let first = pool.table.store_held() == 0;
            if pool.store_room() < lead {
                return Err(H::store_refused(format!(
                    "the host store cannot take an import's {lead} leading blocks"
                )));
            }
            let mut placed = 0;
            while placed < lead {
                let step = pool.table.free_blocks().min(lead - placed);
                if step == 0 {
                    return Err(H::store_refused(
                        "no card block is free to place an import's leading blocks through"
                            .to_owned(),
                    ));
                }
                let through = placed + step;
                let mapped = pool
                    .table
                    .map_and_row(seat, through * block)
                    .map_err(table_error::<H>)?;
                if let Some(row) = mapped.to_send() {
                    device
                        .compute_mut()
                        .send_row(RowTable::Pool, mapped.at(), row)?;
                }
                let stored = pool
                    .table
                    .spill_in_order(&[(seat, through)], step)
                    .map_err(table_error::<H>)?;
                let moved: usize = stored.iter().map(|(_, moves)| moves.len()).sum();
                for (row, _) in &stored {
                    if let Some(bytes) = row.to_send() {
                        device
                            .compute_mut()
                            .send_row(RowTable::Pool, row.at(), bytes)?;
                    }
                }
                if moved != step {
                    return Err(H::store_refused(format!(
                        "the store took {moved} of an import's {step} leading blocks"
                    )));
                }
                placed = through;
            }
            first
        };
        if first {
            host.first_blocks_stored(seat);
        }
        Ok(())
    }

    /// **Cuts the host store to its first `chunks` chunks** while it holds nothing (the ranks of an
    /// in-process group start with one store size, the least any rank reserved): the chunks past them
    /// given back on every arena and the table's store cut to the slots the kept chunks hold, named
    /// (`kv_host_store cut_to=`). Nothing where the store holds `chunks` or fewer.
    ///
    /// # Errors
    /// A store that holds a block already, or a piece the card refuses to give back.
    pub fn cut_host_store_to<H: RoomHost>(host: &mut H, chunks: usize) -> Result<(), H::Error> {
        let (prefix, _) = device_facts(host);
        let (pool, mut device) = host.spill_parts();
        let Some(mut extents) = pool.extents else {
            return Ok(());
        };
        if chunks >= pool.host_store_chunks() {
            return Ok(());
        }
        let slots = (chunks * extents.extent_blocks)
            .saturating_sub(extents.slack_blocks)
            .min(pool.table.store_slots());
        pool.table
            .cut_store(if chunks == 0 { 0 } else { slots })
            .map_err(table_error::<H>)?;
        let (arena, _, _) = device.split_mut();
        for slot in extents.extents + chunks..extents.extents + extents.host_extents {
            arena.unmap_extent(u32::try_from(slot).unwrap_or(u32::MAX))?;
        }
        eprintln!(
            "{prefix} kv_host_store cut_to={chunks} from={} (the group's least)",
            extents.host_extents
        );
        extents.host_extents = chunks;
        pool.extents = Some(extents);
        Ok(())
    }
}
