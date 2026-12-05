// =============================================================================
// File: deep_roads.rs
// Description: The roads between a host store and the deep slots behind it (ADR-0069 amendment of 2026-11-23, step 2): a stepping seat's deep blocks raised before its step, other seats' store slots sunk where a spill or a rise finds no slot, and the sink ahead of need.
// Example: if let StepRise::InFlight { .. } = SeatPool::rise_before_step(&mut host, seat, &step)? { /* the device answers its ordinary BUSY */ }
// =============================================================================

//! **One store, two depths** (`decisions/ADR-0069-amendment-2026-11-23-disk-below-the-host-store.md`).
//! A spill takes a store slot only; a store slot reaches a deep slot by a *sink* and leaves it by a
//! *rise*, each a job of the pool's one spill job list ([`SeatPool::start_sink_job`],
//! [`SeatPool::start_rise_job`]). The roads here decide when:
//!
//! - **No pass maps a row that names a deep slot** (decision 3). A device calls
//!   [`SeatPool::rise_before_step`] for a seat before its step's room; while it answers
//!   [`StepRise::InFlight`] the device refuses the step with its ordinary `BUSY`, group 39's
//!   `a step is in flight: a-transfer-in-flight`, before any dispatch, and the seat waits seated.
//!   [`SeatPool::card_room_for`] answers the manager's fault for a seat still holding a deep block,
//!   so a device that skips the rise is named and maps nothing.
//! - **Who sinks** (decision 4): never a seat of the step (its pass reads its blocks). On need, the
//!   one spill order over the seats outside the step: idle unpinned seats, then live seats, then
//!   pinned ones ([`SeatPool::sink_for_room`]). Ahead of need, the idle unpinned seats alone, least
//!   recently used first ([`SeatPool::sink_ahead`], run by [`SeatPool::settle`]), never a seat whose
//!   rise is still owed its step: the settle that commits a rise would otherwise sink the slots it
//!   raised, and the seat would rise and sink for ever. A rise is owed until a pass of the seat
//!   ran ([`SeatPool::note_stepped`], said by the device after its dispatch), never only until an
//!   ask finds it whole: a pass is refused whole while any member still rises.
//! - **A sink never renames a row under a step.** A sink changes no row until its commit at rest,
//!   and that commit is [`SeatPool::settle`]'s alone, at a word's start: the roads inside a word
//!   ([`SeatPool::advance_spill_jobs`], [`SeatPool::land_spill_jobs`]) leave a landed sink for the
//!   next settle, so a seat found whole for a step stays whole until its pass. A device with deep
//!   slots settles each word through [`SeatPool::settle`] before it asks any seat's rise. And no
//!   road plans a sink of a seat of the step it makes room for (`step`, the asker and every member
//!   of its batch), nor of any seat a rise was asked for since the word's settle: the pool keeps
//!   those seats until the next settle, so a device that asks its members' rises one by one, or
//!   whose room road is told fewer members than its pass has, still sinks none of them. The
//!   device's own refusal of a row naming a deep slot, before any dispatch, stays the last line
//!   (decision 3).
//!
//! - **A seat larger than the store rises by an exchange** ([`SeatPool::rise_before_step`]'s second
//!   road). A rise lands in a store slot only, so a seat whose deep blocks pass what the store has
//!   free and what other seats' slots can sink would fill the store with its own blocks and stop,
//!   though the card and the store together hold it (AMD's card test of 2026-11-23: `seat 1's step
//!   needs 464 of its blocks raised ... the store has no slot`). Where the sink ran out of other
//!   seats' slots with deep slots still free, the slots still owed come by way of the card: the
//!   seat's own store blocks are filled onto the card's free blocks past the low free-room mark and
//!   the promises (each fill frees a store slot at its commit), and for what the card lacks, the
//!   card blocks of the seats **nobody promised** are spilled into the store in the one spill
//!   order, **before the rise takes a free slot** (a rise that took the last slot would leave no
//!   way out of the card), within the deep slots free, to be sunk by the next ask. Both are jobs
//!   of cause `exchange`. **A promised seat's card block is never spilled for it**: the fill-back
//!   ([`SeatPool::fill_ahead`]) fills a promised seat's store blocks onto the card's free blocks at
//!   every settle, so such a spill would be undone word after word and the asker never rise (the
//!   review of c79bf8b1d); the promises fit the card and the store together by the table's rule
//!   (`BlockTable::reserve`), so the blocks in the way are the unpromised seats'. Where nothing
//!   else moves and nothing else can start, the fill takes the low mark's blocks too, down to the
//!   promises' own, before the road refuses.
//!
//! - **One seat is staged** (decision 8): the one promised seat whose own need passes the card and
//!   the store (`BlockTable::reserve` on a table with a stage window). It never rises
//!   ([`StepRise::Staged`]: its device reads its deep blocks through a window), takes no exchange,
//!   and is the one seat whose own store slots sink for its own room, below its keep tail and the
//!   block its step writes ([`SeatPool::card_room_for`]), committed at a word's start as every
//!   sink is.
//!
//! **A table without deep slots takes none of these roads**: each answers at its first read, so a
//! device whose store is its only level below the card runs as before, word for word.
//!
//! **Known limit.** A rise takes a store slot and a sink a deep slot before either gives its own
//! back, so a pool whose store and deep slots are all held, with no card block free past the mark
//! for a block of the seat's own, swaps nothing: the stepping seat's rise then answers the pool's
//! room refusal (`pool_room_short`), which the host's room road lifts by what its seats give.

use crate::device::{ComputeOrder, PoolArena};
use crate::refusal::PoolRefusal;
use crate::room_road::{RoomHost, table_error};
use crate::seat_pool::{SeatPool, back_kv_past_records};
use crate::spill_jobs::SpillCause;
use crate::spill_order::spill_order;
use crate::spill_roads::{SpillDevice, SpillHost};

/// **What a stepping seat finds of its blocks below the host store**
/// ([`SeatPool::rise_before_step`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepRise {
    /// No block of the seat is in a deep slot: its step maps its row.
    Whole,
    /// **The seat's step waits**: `rising` of its blocks are on their way into the store, and
    /// `waiting` more have no store slot yet (other seats' slots are sinking for them).
    InFlight {
        /// The seat's blocks in rise jobs in flight.
        rising: usize,
        /// Its deep blocks no rise is planned for yet.
        waiting: usize,
    },
    /// **The seat is the staged one** (decision 8, `BlockTable::staged_region`): `deep` of its
    /// blocks stay below the store while it steps, and its device reads them through its stage
    /// window. Answered only on a table with a stage window.
    Staged {
        /// The seat's blocks in deep slots now.
        deep: usize,
    },
}

impl SeatPool {
    /// **A pass of `seats` was dispatched** (every member of it): the device says so once the pass
    /// is on the card, never at a rise's or a room's answer, since a pass whose other member still
    /// rises is refused whole after its found-whole members were asked. The next
    /// [`Self::settle`] takes them off the seats a rise is owed (the sink ahead may take their
    /// slots from then). A device that never says it leaves such a seat out of the sink ahead
    /// until it holds no block: the sink for room still takes it, so nothing waits on it.
    ///
    /// Every lane of each seat ([`crate::SeatLanes::lane_regions`]) is the pass's.
    pub fn note_stepped(&mut self, seats: &[usize]) {
        if self.rising_seats.is_empty() {
            return;
        }
        for &seat in seats {
            for (region, _) in self.lanes.lane_regions(seat) {
                if self.rising_seats.contains(&region) && !self.stepped_seats.contains(&region) {
                    self.stepped_seats.push(region);
                }
            }
        }
    }

    /// **The seat staged now** (decision 8 of the 2026-11-23 amendment): the device's seat of the table's staged
    /// regions ([`tenta_cache::kv_table::KvTable::staged_regions`], one request's: a region, or a seat's lanes that are
    /// not rings), read through [`crate::SeatLanes::seat_of`]; one lane: the staged region itself.
    #[must_use]
    pub fn staged_seat(&self) -> Option<usize> {
        self.table
            .staged_regions()
            .first()
            .map(|&region| self.lanes.seat_of(region))
    }

    /// **Whether a rise of `seat` is still owed its step** (the sink ahead keeps its slots).
    #[must_use]
    pub fn rise_owed(&self, seat: usize) -> bool {
        self.rising_seats.contains(&seat)
    }

    /// `seat` is owed no rise's step any more.
    fn forget_rise(&mut self, seat: usize) {
        self.rising_seats.retain(|&rising| rising != seat);
        self.stepped_seats.retain(|&stepped| stepped != seat);
    }

    /// **The store slots the sinks in flight will free at their commits** (their moves as
    /// planned).
    #[must_use]
    pub fn sinking_slots(&self) -> usize {
        self.spill_jobs
            .iter()
            .filter(|job| job.cause() == SpillCause::Sink)
            .map(|job| job.blocks())
            .sum()
    }

    /// **The blocks of `seat` in rise jobs in flight** (their moves as planned).
    #[must_use]
    pub fn rising_slots(&self, seat: usize) -> usize {
        self.spill_jobs
            .iter()
            .filter(|job| job.cause() == SpillCause::Rise)
            .flat_map(|job| job.shifts().iter())
            .filter(|shift| shift.region() == seat)
            .map(|shift| shift.moves().len())
            .sum()
    }

    /// **The store slots the fills in flight of `seat`'s blocks will free at their commits** (their
    /// moves as planned).
    #[must_use]
    pub fn filling_slots(&self, seat: usize) -> usize {
        self.spill_jobs
            .iter()
            .flat_map(|job| job.fills().iter())
            .filter(|fill| fill.region() == seat)
            .map(|fill| fill.moves().len())
            .sum()
    }

    /// **The card blocks the exchange's spills in flight will free at their commits**
    /// (`Self::exchange_for_rise`; the moves no release or cut voided).
    #[must_use]
    pub fn exchanging_blocks(&self) -> usize {
        self.spill_jobs
            .iter()
            .filter(|job| job.cause() == SpillCause::Exchange)
            .flat_map(|job| job.plans().iter())
            .map(|plan| self.table.held_by_spill(plan))
            .sum()
    }

    /// **The seats outside `step` and outside the word's step seats, in the one spill order**: idle
    /// unpinned seats, then live ones, then pinned ones, no seat a move holds, each with the block
    /// its keep tail starts at.
    fn seats_outside_the_step<H: RoomHost>(
        host: &mut H,
        step: &[usize],
    ) -> Result<Vec<(usize, usize)>, H::Error> {
        let keep = {
            let (_, device) = host.spill_parts();
            device.constants().keep_tail_blocks()
        };
        let holds = Self::holds_of(host, keep, &[])?;
        let order = spill_order(&[], &holds);
        let [idle, gives, _, live, pinned] = order.classes();
        let stepping = &host.pool_mut().step_seats;
        Ok(idle
            .iter()
            .chain(gives)
            .chain(live)
            .chain(pinned)
            .filter(|(seat, _)| !step.contains(seat) && !stepping.contains(seat))
            .copied()
            .collect())
    }

    /// **Sinks up to `slots` store slots of the seats outside `step`** (the asker and every member
    /// of its batch: their pass reads their blocks) and outside the seats a rise was asked for
    /// since the word's settle, as one job, in the one spill order: idle
    /// unpinned seats, then live ones, then pinned ones, each seat's oldest blocks first, no seat a
    /// move holds. Answers the slots planned: none where no deep slot is free or no seat outside the
    /// step holds a store slot its row alone names.
    ///
    /// # Errors
    /// As [`Self::start_sink_job`], or the table's refusal of a seat's blocks.
    pub fn sink_for_room<H: RoomHost>(
        host: &mut H,
        step: &[usize],
        slots: usize,
    ) -> Result<usize, H::Error> {
        if slots == 0 || host.pool_mut().table.deep_free() == 0 {
            return Ok(0);
        }
        let seats = Self::seats_outside_the_step(host, step)?;
        let (pool, mut device) = host.spill_parts();
        pool.start_sink_job(&mut device, &seats, slots)
    }

    /// **The exchange of a rise the store alone cannot take** (the module's doc): `short` store
    /// slots `seat`'s deep blocks still need past the store's free slots, the slots coming free and
    /// what other seats' slots could sink. Answers `(filled, spilled)`, the blocks of the two jobs
    /// it started:
    ///
    /// 1. **The seat's own store blocks onto the card**, newest first
    ///    ([`tenta_cache::BlockTable::plan_fill`]), as far as the card has free blocks past the low
    ///    free-room mark ([`Self::free_marks`]) and the promises' unmapped blocks, the budget's
    ///    free bytes backing extents for them first where the pool is alone on its card
    ///    ([`back_kv_past_records`]; beside another workspace the budget's free bytes are the
    ///    card's to give, as the fill-back's rule): each frees a store slot at its commit. The low
    ///    mark stays free, so the watermark's spill does not start behind it; with `last` (nothing
    ///    else moves or can start) the mark's blocks are taken too, and no spill is asked.
    /// 2. **For what the card lacks, the unpromised seats' card blocks into the store**, in the one
    ///    spill order outside the step, below their keep tails: at most the store's free slots and
    ///    the deep slots free past the blocks already on this way (each needs a deep slot for its
    ///    sink). A block on this way gives its store slot back at its sink and a card block to a
    ///    fill past what the mark is owed, so the blocks in flight are counted for both before
    ///    more are asked. Never a promised seat's (the module's doc).
    ///
    /// # Errors
    /// A drain refused, a queue refused, a plan the table refuses, or the backing's refusal.
    fn exchange_for_rise<H: RoomHost>(
        host: &mut H,
        seat: usize,
        step: &[usize],
        short: usize,
        last: bool,
    ) -> Result<(usize, usize), H::Error> {
        let shadow = host.seat_record_charges().shadow;
        let (floor, alone) = {
            let (pool, device) = host.spill_parts();
            if !pool.spills_as_jobs(&device) {
                return Ok((0, 0));
            }
            let account = device.arena().account();
            let (low, _) = pool.free_marks(account, device.constants(), shadow);
            let mark = if last { 0 } else { low };
            (
                mark.saturating_add(pool.table.promised_unmapped()),
                !pool.shares_its_card(account),
            )
        };
        let lacking = floor
            .saturating_add(short)
            .saturating_sub(host.pool_mut().table.free_blocks());
        if lacking > 0 && alone {
            let _ = back_kv_past_records(host, lacking, true)?;
        }
        let (filled, room) = {
            let (pool, mut device) = host.spill_parts();
            let room = pool.table.free_blocks().saturating_sub(floor).min(short);
            let mut filled = 0;
            if room > 0 {
                let fill = pool.table.plan_fill(seat, room).map_err(table_error::<H>)?;
                if fill.is_empty() {
                    pool.table.cancel_fill(fill);
                } else {
                    // every pass that may still write the card blocks has finished before the
                    // copies write them (as the fill-back's)
                    if let Err(error) = device.compute_mut().quiesce() {
                        pool.table.cancel_fill(fill);
                        return Err(error);
                    }
                    filled = pool.enqueue_moves(
                        &mut device,
                        Vec::new(),
                        vec![fill],
                        SpillCause::Exchange,
                    )?;
                }
            }
            (filled, room)
        };
        // the card's free blocks past the floor are the seat's whether a fill could take them now or
        // only once a rise has put its blocks in the store
        let rest = short - room;
        if rest == 0 || last {
            return Ok((filled, 0));
        }
        let (count, slots) = {
            let pool = host.pool_mut();
            let leaving = pool.exchanging_blocks();
            let owed = floor.saturating_sub(pool.table.free_blocks());
            // a block on its way gives back the slot it took and, past what the mark is owed, a card
            // block for a fill
            let coming = leaving + leaving.saturating_sub(owed);
            let count = match rest.saturating_sub(coming) {
                0 => 0,
                more => more + owed.saturating_sub(leaving),
            };
            let slots = pool
                .store_room()
                .min(pool.table.deep_free().saturating_sub(leaving));
            (count, slots)
        };
        let count = count.min(slots);
        if count == 0 {
            return Ok((filled, 0));
        }
        let mut seats = Self::seats_outside_the_step(host, step)?;
        let (pool, mut device) = host.spill_parts();
        // never a promised seat's: the fill-back would undo it at the next settle
        seats.retain(|(other, _)| pool.granted.get(*other).is_none_or(|granted| *granted == 0));
        let spilled = pool.start_spill_job(&mut device, &seats, count, SpillCause::Exchange)?;
        Ok((filled, spilled))
    }

    /// **Raises `seat`'s deep blocks into the store before its step** (decision 3), `step` the seats
    /// of that step (every member of its batch; `seat` is one of them whether listed or not): the
    /// seat is stamped as in use (the sink ahead of need takes its slots last) and the jobs that
    /// landed are committed. Then, for the seat's deep blocks no rise is planned for: what the
    /// store's free slots and the slots coming free (sinks and the seat's own fills in flight) do
    /// not cover is asked of the store slots of the seats outside the step
    /// ([`Self::sink_for_room`]); what those cannot give either is asked of the card
    /// (`Self::exchange_for_rise`, the module's doc); and a rise is planned into the free slots
    /// that leaves. [`StepRise::Whole`] once no block of the seat is deep, and at once on a table
    /// without deep slots.
    ///
    /// **Every lane of the seat rises** ([`crate::SeatLanes::lane_regions`], and every member of `step` the same way):
    /// each region is asked in lane order, and the seat answers the waits of all of them together (in flight where any
    /// rises; staged where any is the staged region and none rises; whole where every one is). One lane is the seat's
    /// own region, as it was.
    ///
    /// # Errors
    /// The roads' refusals; and the pool's room refusal (`pool_room_short`, retryable) where
    /// nothing moves for the seat and nothing can be started (the module's known limit).
    pub fn rise_before_step<H: RoomHost>(
        host: &mut H,
        seat: usize,
        step: &[usize],
    ) -> Result<StepRise, H::Error> {
        if host.pool_mut().table.deep_slots() == 0 {
            return Ok(StepRise::Whole);
        }
        let (regions, step) = {
            let lanes = &host.pool_mut().lanes;
            let regions: Vec<usize> = lanes
                .lane_regions(seat)
                .into_iter()
                .map(|(region, _)| region)
                .collect();
            let step: Vec<usize> = step
                .iter()
                .flat_map(|&member| {
                    lanes
                        .lane_regions(member)
                        .into_iter()
                        .map(|(region, _)| region)
                })
                .collect();
            (regions, step)
        };
        let mut answer = StepRise::Whole;
        for region in regions {
            answer = match (answer, Self::rise_region_before_step(host, region, &step)?) {
                (
                    StepRise::InFlight { rising, waiting },
                    StepRise::InFlight {
                        rising: more,
                        waiting: still,
                    },
                ) => StepRise::InFlight {
                    rising: rising + more,
                    waiting: waiting + still,
                },
                (StepRise::InFlight { .. }, _) => answer,
                (_, rises @ StepRise::InFlight { .. }) => rises,
                (StepRise::Staged { deep }, StepRise::Staged { deep: more }) => {
                    StepRise::Staged { deep: deep + more }
                }
                (StepRise::Staged { .. }, StepRise::Whole) => answer,
                (StepRise::Whole, other) => other,
            };
        }
        Ok(answer)
    }

    /// [`Self::rise_before_step`] for one region, `step` the regions of the step's seats.
    fn rise_region_before_step<H: RoomHost>(
        host: &mut H,
        seat: usize,
        step: &[usize],
    ) -> Result<StepRise, H::Error> {
        // the seat is in use from now: the least recently used seats give first; it and its batch
        // are this word's step until the next settle, and no road sinks them
        {
            let pool = host.pool_mut();
            pool.kv_use.stamp(seat);
            for member in std::iter::once(seat).chain(step.iter().copied()) {
                if !pool.step_seats.contains(&member) {
                    pool.step_seats.push(member);
                }
            }
        }
        Self::advance_spill_jobs(host)?;
        let deep = host
            .pool_mut()
            .table
            .deep_held(seat)
            .map_err(table_error::<H>)?;
        // (a seat found whole stays listed: another member of its pass may still rise, and the
        // pass is refused whole until none does; only a pass that ran takes it off, at a settle)
        if deep == 0 {
            return Ok(StepRise::Whole);
        }
        // **the staged seat never rises** (decision 8): its deep blocks are read where they are,
        // so no rise of it is owed a step
        if host.pool_mut().table.is_staged(seat) {
            host.pool_mut().forget_rise(seat);
            return Ok(StepRise::Staged { deep });
        }
        // the slots its rise takes are kept from the sink ahead until its pass ran
        {
            let pool = host.pool_mut();
            if !pool.rising_seats.contains(&seat) {
                pool.rising_seats.push(seat);
            }
        }
        let planned = host.pool_mut().rising_slots(seat);
        let unplanned = deep.saturating_sub(planned);
        let mut seats = step.to_vec();
        seats.push(seat);
        // the store slots free now and coming free: what they do not cover other seats' slots sink
        let (free, sinking, filling, leaving) = {
            let pool = host.pool_mut();
            (
                pool.store_room(),
                pool.sinking_slots(),
                pool.filling_slots(seat),
                pool.exchanging_blocks(),
            )
        };
        let need = unplanned.saturating_sub(free + sinking + filling);
        let sunk = if need > 0 {
            Self::sink_for_room(host, &seats, need)?
        } else {
            0
        };
        // **the exchange**: the sink ran out of other seats' slots (deep slots are still free), or
        // nothing at all moves for the seat; a sink the deep slots alone held back is not one (the
        // seat's own rises free them)
        let short = need - sunk;
        let still =
            planned == 0 && free == 0 && sinking + sunk == 0 && filling == 0 && leaving == 0;
        let (filled, spilled) = if short > 0 && (host.pool_mut().table.deep_free() > 0 || still) {
            Self::exchange_for_rise(host, seat, &seats, short, false)?
        } else {
            (0, 0)
        };
        // the rise takes the slots the exchange's spill left
        let started = {
            let (pool, mut device) = host.spill_parts();
            pool.start_rise_job(&mut device, seat, unplanned)?
        };
        let rising = planned + started;
        let waiting = deep.saturating_sub(rising);
        let moving = rising + sinking + sunk + filling + filled + leaving + spilled;
        // **nothing moves and nothing started**: the seat's own store blocks take the low mark's
        // card blocks too, down to the promises' own, before the road refuses
        if moving == 0 && Self::exchange_for_rise(host, seat, &seats, waiting, true)?.0 == 0 {
            // (the seat stays owed its rise: it still waits to step, and a sink ahead of the slots
            // its rises took would raise them again word after word; a request given up is
            // released, and the settle forgets an empty seat)
            let (pool, device) = host.spill_parts();
            let short = pool
                .bytes_for_blocks(waiting, device.arena().account())
                .unwrap_or(0);
            return Err(H::pool_refusal(PoolRefusal::room_short(
                format_args!(
                    "pool_room_short: seat {seat}'s step needs {waiting} of its blocks raised \
                     from below the host store and the store has no slot for them now landing=0"
                ),
                short,
                None,
            )));
        }
        Ok(StepRise::InFlight { rising, waiting })
    }

    /// **Sinks idle seats' store slots ahead of need** (the store's free-room watermark, the twin of
    /// [`Self::spill_ahead`] one level down): where the store's free slots fall below the low mark
    /// ([`Self::free_marks`], what one widest pass's spill takes) with no job in flight and no
    /// chained pass, the seats nobody promised, least recently used first, unpinned, no move's and
    /// none whose rise is still owed its step ([`Self::rise_before_step`]),
    /// sink their store slots as a job, up to the high mark, at most the deep slots free. So a
    /// spill finds a store slot and a step's room does not wait for the disk.
    ///
    /// # Errors
    /// As [`Self::start_sink_job`].
    pub fn sink_ahead<H: SpillHost>(host: &mut H) -> Result<(), H::Error> {
        // read without the device first: a table with no deep slot free or a job in flight asks
        // nothing more
        {
            let pool = host.pool_mut();
            if pool.table.deep_free() == 0 || !pool.spill_jobs.is_empty() {
                return Ok(());
            }
        }
        let shadow = host.seat_record_charges().shadow;
        let (low, high, room, candidates) = {
            let (pool, device) = host.spill_parts();
            if !pool.spills_as_jobs(&device) || device.compute().in_flight().chained > 0 {
                return Ok(());
            }
            let (low, high) = pool.free_marks(device.arena().account(), device.constants(), shadow);
            let candidates: Vec<usize> = pool
                .kv_use
                .least_recent_first(usize::MAX)
                .into_iter()
                .filter(|&seat| {
                    let promised = pool.granted.get(seat).is_some_and(|granted| *granted > 0);
                    !promised && !pool.kv_use.is_pinned(seat) && !pool.rise_owed(seat)
                })
                .collect();
            (low, high, pool.store_room(), candidates)
        };
        if room >= low {
            return Ok(());
        }
        let candidates: Vec<usize> = candidates
            .into_iter()
            .filter(|&region| !crate::spill_roads::holds_region(host, region))
            .collect();
        let (pool, mut device) = host.spill_parts();
        let mut idle = Vec::new();
        for seat in candidates {
            let held = pool.table.held(seat).map_err(table_error::<H>)?;
            if held > 0 {
                idle.push((seat, held));
            }
        }
        pool.start_sink_job(&mut device, &idle, high - room)?;
        Ok(())
    }
}
