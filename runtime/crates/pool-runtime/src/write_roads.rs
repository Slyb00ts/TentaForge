// =============================================================================
// File: write_roads.rs
// Description: The keep tail's rule for a seat that rewinds (ADR-0069 amendment of 2026-11-25): before a step that begins below what its seat holds, the blocks past its base that are below the card are cut and the block the base lies inside fills back, a job of the pool's spill job list.
// Example: match SeatPool::write_ready_before_step(&mut host, seat, base)? { StepWrite::Ready => {} StepWrite::Cut { to, .. } => { /* the device truncates to `to` and asks again */ } StepWrite::InFlight => { /* its ordinary BUSY */ } }
// =============================================================================

//! **A step that begins below what its seat holds** (ADR-0069 amendment of 2026-11-25): the keep
//! tail's rule, *no pass writes a block below the card*, for a seat that rewinds.
//!
//! A seat that cannot rewind steps where it stands, so the blocks its step writes are its newest and
//! the keep tail holds them on the card. A seat that rewinds may step anywhere below what it holds
//! (a request reusing the beginning of the last one on its seat; a step word naming an earlier
//! base), and the block that base lies in may have left for the store while the seat ran or sat
//! idle. [`SeatPool::write_ready_before_step`] is what a device asks before such a step, after
//! [`SeatPool::rise_before_step`] answered that no block of the seat is deep:
//!
//! - the blocks wholly at or past the base, and every card block from the base's own that a spill
//!   in flight holds, are dead or written once the step runs, so they are **cut**: the
//!   word answers [`StepWrite::Cut`] and the device runs its own truncation (the table's, which
//!   gives each slot back with its last holder and voids its planned moves; the row sent, the
//!   device's counters moved), then asks again;
//! - the block the base lies inside keeps the positions before it, so it **fills back**: one block
//!   as a job on the copy queue ([`SpillCause::Write`]), ahead of the promises' floor
//!   ([`tenta_cache::BlockTable::plan_fill_for_write`]). The word answers [`StepWrite::InFlight`]
//!   and the device its ordinary `BUSY` (`a-transfer-in-flight`) until the commit at rest renames
//!   the row.
//!
//! **A seat with no block below the card at or past its base is answered at once** from one read of
//! the table, with no drain and no job: every step of a seat that cannot rewind, and every step of
//! a seat that rewinds on a pool that spilled nothing it writes.
//!
//! **What the device does before it asks.** It admits the base as unfrozen (a base inside a block
//! another holder reads is refused as before the store, the device's own `FrozenBlock` answer: the
//! word plans no fill of a slot a second row or a handle holds and would answer the manager's
//! fault for it), and it asks [`SeatPool::rise_before_step`] until no block of the seat is deep (a
//! deep slot the base lies inside is named here and filled by nothing).
//!
//! **A pool whose spills are not jobs fills inside the word** (a tensor group's rank, a span's
//! stage: every spill of such a pool is made inside its word, and the cards of one model make it
//! alike in the same word): the block's bytes are copied on the compute order and waited, the row
//! renamed and sent, and the word answers [`StepWrite::Ready`]. Where the card has no free block
//! one of the seat's own below the base is spilled inside the word first. The word answers
//! [`StepWrite::InFlight`] there only beside a chained pass (its rounds still write the card)
//! and for a seat a transfer holds (its windows still read the seat's blocks): the step asks
//! again once either ended. **The cards are alike only while their tables are**: the word reads
//! one card's table, so a device that runs it on several cards holds them to the same moves
//! (AMD fences a model whose cards renamed different blocks).
//!
//! **Known limits.** A pool whose copy queue was lost with an uncertain outcome moves no block,
//! and a store reached only through its copy queue has no copy on the compute order: the word
//! answers the manager's fault for a step that begins inside a store block there. On a pool whose spills are jobs, where the card has no free block the word
//! spills one of the seat's own and plans the fill at the next ask: a mapping between the two may
//! take the block it freed, and the word spills again; each turn is a retryable wait and nothing
//! bounds their number under a card that stays full.

use crate::device::{ComputeOrder, CopyQueue, PoolArena, Resolve};
use crate::expand::expand_moves;
use crate::place::DeviceAddr;
use crate::refusal::PoolRefusal;
use crate::room_road::table_error;
use crate::seat_pool::SeatPool;
use crate::spill_jobs::SpillCause;
use crate::spill_roads::{SpillDevice, SpillHost, SpillQueue};
use crate::views::{BlockMoveOrder, RowTable};

/// **What a seat's step finds of the blocks it is about to write**
/// ([`SeatPool::write_ready_before_step`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepWrite {
    /// Every block the step writes is the card's or not held yet: its step maps its row.
    Ready,
    /// **The device cuts the seat to `to` positions and asks again**: `past` of its blocks from
    /// the step's base are below the card, or leaving for it in a spill in flight, and die with
    /// the step's first write. **Cut once, on this answer only**: a cut asked again while the
    /// write's fill is in flight would void that fill (the table voids the moves of the block a
    /// cut ends inside), and the step would wait for a fill planned anew at every ask.
    Cut {
        /// The step's base: what the seat keeps.
        to: usize,
        /// The blocks the cut gives back or keeps on the card: those below it and those a spill
        /// in flight holds.
        past: usize,
    },
    /// **The seat's step waits**: the block its base lies inside is on its way back to the card (a
    /// fill in flight, or the room for it).
    InFlight,
}

impl SeatPool {
    /// **Makes the blocks `seat`'s step at `base` writes the card's** (the module's doc). Asked
    /// before the step of a seat that rewinds, once no block of the seat is deep.
    ///
    /// Where the card has no free block for the fill, one block of the seat's own below the base
    /// is spilled first (the step only reads it), and the word waits for it.
    ///
    /// # Errors
    /// A plan the table refuses, a drain or a queue refused; the pool's room refusal
    /// (`pool_room_short`, retryable) where the card has no free block, none of the seat's own
    /// below its base to give and nothing in flight; the manager's fault where the block cannot
    /// move at all (a slot another row maps, a copy queue lost uncertainly, a store only behind
    /// its queue); on a pool whose spills are not jobs, a copy or a row the device refuses
    /// (`Self::fill_for_write_in_the_word`).
    ///
    /// **Every lane of the seat** ([`crate::SeatLanes::lane_regions`], `base` in each region's own positions): where any
    /// lane holds blocks below the card past its base, the seat is cut whole ([`StepWrite::Cut`]) before any lane plans
    /// a fill (a cut voids the fill of the block it ends inside); otherwise each lane fills the block its base lies
    /// inside, all of them together, and the seat waits while any fill is in flight. One lane is the seat's own region,
    /// as it was.
    pub fn write_ready_before_step<H: SpillHost>(
        host: &mut H,
        seat: usize,
        base: usize,
    ) -> Result<StepWrite, H::Error> {
        let regions = host.pool_mut().lanes.lane_regions(seat);
        if let [(region, first)] = regions[..] {
            return Self::write_region_ready(host, region, base.saturating_sub(first));
        }
        if !host.pool_mut().table.has_store() {
            return Ok(StepWrite::Ready);
        }
        Self::advance_spill_jobs(host)?;
        let mut past = 0;
        for &(region, first) in &regions {
            let below = host
                .pool_mut()
                .table
                .writes_below_the_card(region, base.saturating_sub(first))
                .map_err(table_error::<H>)?;
            past += below.past + below.leaving;
        }
        if past > 0 {
            return Ok(StepWrite::Cut { to: base, past });
        }
        let mut answer = StepWrite::Ready;
        for (region, first) in regions {
            match Self::write_region_ready(host, region, base.saturating_sub(first))? {
                StepWrite::Ready => {}
                StepWrite::InFlight => answer = StepWrite::InFlight,
                // (no lane holds a block below the card past its base: read above, and nothing ran between)
                StepWrite::Cut { past, .. } => return Ok(StepWrite::Cut { to: base, past }),
            }
        }
        Ok(answer)
    }

    /// [`Self::write_ready_before_step`] for one region at `base`, its own position.
    fn write_region_ready<H: SpillHost>(
        host: &mut H,
        seat: usize,
        base: usize,
    ) -> Result<StepWrite, H::Error> {
        // one read of the table: nothing below the card is nothing to do
        {
            let pool = host.pool_mut();
            if !pool.table.has_store()
                || pool
                    .table
                    .writes_below_the_card(seat, base)
                    .map_err(table_error::<H>)?
                    == tenta_cache::WritesBelow::default()
            {
                return Ok(StepWrite::Ready);
            }
        }
        // the jobs that landed are committed: a fill of the block may be one of them
        Self::advance_spill_jobs(host)?;
        let below = host
            .pool_mut()
            .table
            .writes_below_the_card(seat, base)
            .map_err(table_error::<H>)?;
        // (a card block a spill in flight holds is cut like one below the card: the cut voids its
        // move, the block the base lies inside among them, so the pass writes a block no commit
        // renames to bytes copied before the write)
        if below.past > 0 || below.leaving > 0 {
            return Ok(StepWrite::Cut {
                to: base,
                past: below.past + below.leaving,
            });
        }
        let Some(block) = below.inside else {
            return Ok(StepWrite::Ready);
        };
        let jobs = {
            let (pool, device) = host.spill_parts();
            if pool
                .table
                .fill_planned_of(seat, block)
                .map_err(table_error::<H>)?
            {
                return Ok(StepWrite::InFlight);
            }
            pool.spills_as_jobs(&device)
        };
        if !jobs {
            return Self::fill_for_write_in_the_word(host, seat, base, block);
        }
        let (pool, mut device) = host.spill_parts();
        // **beside a chained pass nothing is started** (as the fill ahead of need): the chain's
        // rounds still write the card, and a job's commit waits for rest anyway. The step waits
        // for the chain, which ends
        if device.compute().in_flight().chained > 0 {
            return Ok(StepWrite::InFlight);
        }
        let in_flight = pool.spill_jobs.moving();
        if pool.table.free_blocks() == 0 {
            // a job in flight may free a card block at its commit; otherwise one block of the
            // seat's own below the base leaves for the store: by a job the step waits for, or by
            // a landed write-through copy committed now, whose card block the fill below takes
            if in_flight {
                return Ok(StepWrite::InFlight);
            }
            pool.start_spill_job(&mut device, &[(seat, block)], 1, SpillCause::Write)?;
            if pool.spill_jobs.moving() {
                return Ok(StepWrite::InFlight);
            }
        }
        if pool.table.free_blocks() == 0 {
            let short = pool
                .bytes_for_blocks(1, device.arena().account())
                .unwrap_or(0);
            return Err(H::pool_refusal(PoolRefusal::room_short(
                format_args!(
                    "pool_room_short: seat {seat}'s step at {base} needs the block it begins \
                     inside back on the card and the card has no free block now landing=0"
                ),
                short,
                None,
            )));
        }
        // every pass that may still write the card block has finished before the copy writes it
        device.compute_mut().quiesce()?;
        let fill = pool
            .table
            .plan_fill_for_write(seat, block)
            .map_err(table_error::<H>)?;
        if fill.is_empty() {
            pool.table.cancel_fill(fill);
            // a sink or a rise of the slot in flight ends at its commit; with nothing in flight
            // the slot is one this row cannot move
            if in_flight {
                return Ok(StepWrite::InFlight);
            }
            return Err(H::pool_refusal(PoolRefusal::Fault {
                detail: format!(
                    "seat {seat}'s step at {base} begins inside block {block}, below the card, \
                     and no fill takes it with nothing in flight"
                ),
            }));
        }
        pool.enqueue_moves(&mut device, Vec::new(), vec![fill], SpillCause::Write)?;
        Ok(StepWrite::InFlight)
    }

    /// **The write's fill inside the word, on a pool whose spills are not jobs**
    /// ([`Self::write_ready_before_step`]): `block`, the one `seat`'s base lies inside, is
    /// copied from its store slot to a free card block on the compute order and waited, then the
    /// row is renamed and sent, so the step that asked maps a row of card blocks from its base.
    ///
    /// Where the card has no free block, one of the seat's own below the base is spilled inside
    /// the word first ([`Self::spill_seats`]: the step only reads it). Every pass that may still
    /// read the row has finished before a copy runs and a host transfer still reading the store
    /// slot lands before the slot goes back. A card whose copy queue was lost uncertainly moves
    /// no block, and a store reached only through its copy queue is not copied on the compute
    /// order: both answer the manager's fault before anything moves. Beside a chained pass and
    /// for a seat a transfer holds nothing moves either and the step waits
    /// ([`StepWrite::InFlight`]), as the job road's fill does. **The table moves only after the
    /// copy landed**: a copy the device refuses cancels the plan and leaves the row as it was.
    /// The fill is counted with the pool's fills, its time with the pool's spilling, and named
    /// on stderr as a job's is (`spill_job id=0 cause=write`, the id of no job).
    ///
    /// # Errors
    /// The pool's room refusal (`pool_room_short`) where no card block can be made; the
    /// manager's fault where no fill takes the block or no road reaches the store; a drain, an
    /// order or a copy the device refuses; torn where the row is refused after the table moved.
    fn fill_for_write_in_the_word<H: SpillHost>(
        host: &mut H,
        seat: usize,
        base: usize,
        block: usize,
    ) -> Result<StepWrite, H::Error> {
        {
            let (_, device) = host.spill_parts();
            let lost = device.queue().lost_uncertainly();
            if lost || device.queue().store_only_behind_the_queue() {
                return Err(H::pool_refusal(PoolRefusal::Fault {
                    detail: format!(
                        "seat {seat}'s step at {base} begins inside a block below the card and \
                         {}: no road fills it back",
                        if lost {
                            "this pool's copy queue was lost"
                        } else {
                            "its store is reached only through a copy queue that runs no job"
                        }
                    ),
                }));
            }
        }
        // (a seat a transfer holds keeps its blocks where the transfer's windows read them)
        if crate::spill_roads::holds_region(host, seat) {
            return Ok(StepWrite::InFlight);
        }
        {
            let (_, device) = host.spill_parts();
            if device.compute().in_flight().chained > 0 {
                return Ok(StepWrite::InFlight);
            }
        }
        let started = std::time::Instant::now();
        if host.pool_mut().table.free_blocks() == 0 {
            Self::spill_seats(host, &[(seat, block)], 1)?;
        }
        let (pool, mut device) = host.spill_parts();
        if pool.table.free_blocks() == 0 {
            let short = pool
                .bytes_for_blocks(1, device.arena().account())
                .unwrap_or(0);
            return Err(H::pool_refusal(PoolRefusal::room_short(
                format_args!(
                    "pool_room_short: seat {seat}'s step at {base} needs the block it begins \
                     inside back on the card and the card has no free block now landing=0"
                ),
                short,
                None,
            )));
        }
        device.compute_mut().quiesce()?;
        device.queue_mut().order_before_block_moves(&[])?;
        let fill = pool
            .table
            .plan_fill_for_write(seat, block)
            .map_err(table_error::<H>)?;
        if fill.is_empty() {
            pool.table.cancel_fill(fill);
            return Err(H::pool_refusal(PoolRefusal::Fault {
                detail: format!(
                    "seat {seat}'s step at {base} begins inside block {block}, below the card, \
                     and no fill takes it"
                ),
            }));
        }
        let moves: Vec<(u32, u32)> = fill
            .moves()
            .iter()
            .map(|moved| (moved.store, moved.card))
            .collect();
        let arenas: Vec<crate::ArenaId> = (0..device.arena().geometry().len())
            .filter_map(|index| u32::try_from(index).ok().map(crate::ArenaId))
            .collect();
        // (the store slots the commit gives back: a host transfer still reading one lands first)
        let touched: Vec<(DeviceAddr, DeviceAddr)> = {
            let compute = device.compute();
            moves
                .iter()
                .flat_map(|&(store, _)| {
                    arenas.iter().flat_map(move |&arena| {
                        compute
                            .pieces(arena, store, 1)
                            .into_iter()
                            .map(|(start, bytes)| (start, DeviceAddr(start.0 + bytes)))
                    })
                })
                .collect()
        };
        let copied = device
            .queue_mut()
            .order_before_block_moves(&touched)
            .and_then(|()| {
                let expansion =
                    expand_moves(&moves, &arenas, device.compute(), u64::MAX).map_err(|run| {
                        H::pool_refusal(PoolRefusal::Fault {
                            detail: run.to_string(),
                        })
                    })?;
                // the copy runs and is waited before the row names the card block
                device.compute_mut().copy_now(&expansion.copies)
            });
        if let Err(error) = copied {
            pool.table.cancel_fill(fill);
            return Err(error);
        }
        let (row, moved) = pool.table.commit_fill(fill).map_err(table_error::<H>)?;
        if let Some(bytes) = row.to_send() {
            device
                .compute_mut()
                .send_row(RowTable::Pool, row.at(), bytes)
                .map_err(|error| {
                    eprintln!("{} kv_store fill=torn", device.constants().log_prefix);
                    H::torn(error)
                })?;
        }
        pool.spill_jobs
            .note_committed(moves.len(), moved.len(), moved.len());
        pool.kv_use.spilling += started.elapsed();
        eprintln!(
            "{} spill_job id=0 cause={} blocks={} committed={} ms={:.1} rest_ms=0.0 card_free={} \
             store_held={}",
            device.constants().log_prefix,
            SpillCause::Write.name(),
            moves.len(),
            moved.len(),
            started.elapsed().as_secs_f64() * 1000.0,
            pool.table.free_blocks(),
            pool.table.store_held(),
        );
        Ok(StepWrite::Ready)
    }
}
