// =============================================================================
// File: push_out.rs
// Description: Idle seats pushed out for a promised seat's room (a fill-back short of card blocks, a device's record such
//              as NVIDIA's staging windows): every idle seat's blocks but the one its next step writes inside spilled by
//              one asynchronous job, least recently mapped first, and the ledger that keeps a pushed seat's fill back
//              while the seat it gave way to still stands.
// Example: let planned = SeatPool::push_out_idle_seats(&mut host, &[asker], short, true)?;
// =============================================================================

//! **One rule on every backend** (the 3090's 120K after a burst of 32 clients, 2026-12-10: eleven idle seats of eleven
//! lanes held 1,331 card blocks, every lane below its keep tail, so the spill order had no idle class and the staging
//! windows found no room; the prompt ran in place, 2,763.9 s against 161.5 s). The keep tail is a live step's: the
//! blocks its widest pass writes. An idle seat has no step, so it gives every block but the one its next step writes
//! inside, as vLLM 0.34's free queue hands a finished request's cached blocks to a live request before that request is
//! degraded (`BlockPool::get_new_blocks` pops the least recently freed first; `KVCacheManager::allocate_slots` counts
//! them free).
//!
//! **The idle ladder's rung on the device's side**: the context is kept (spilled, never dropped), its blocks moved by an
//! asynchronous job on the copy queue. A seat moved whole as an image is the host's rung (group 43) and is asked by the
//! host alone; a drop is the host's too, so no seat is dropped here and the anchor is never at risk.
//!
//! **No bounce.** A seat pushed out for a promised seat is not filled back while that promised seat still holds a
//! promise (the fill-back's [`SeatPool::pushed_for_a_standing_seat`]), so a request that comes back to a pushed seat
//! reads its blocks below the card until the seat it gave way to ends, and the two never take the same blocks from
//! each other in turn: a push-out takes idle seats alone, and the fill that would take the room back waits. As vLLM 0.34
//! schedules no waiting request in a step that preempted one (`Scheduler.schedule`: `if not preempted_reqs`).

use crate::device::{ComputeOrder, CopyQueue};
use crate::room_road::table_error;
use crate::seat_pool::SeatPool;
use crate::spill_jobs::SpillCause;
use crate::spill_roads::{SpillDevice, SpillHost, SpillQueue};
use std::time::Instant;

/// The idle seats a push-out takes and their lanes, `(region, before)` ([`SeatPool::idle_lanes`]).
type IdleLanes = (Vec<usize>, Vec<(usize, usize)>);

impl SeatPool {
    /// **Whether `seat` holds a promise** on any of its lanes.
    fn seat_promised(&self, seat: usize) -> bool {
        self.lanes
            .lane_regions(seat)
            .iter()
            .any(|&(region, _)| self.granted.get(region).is_some_and(|granted| *granted > 0))
    }

    /// **Whether region `region` was pushed out for another seat that still holds a promise**: its fill-back waits.
    #[must_use]
    pub fn pushed_for_a_standing_seat(&self, region: usize) -> bool {
        let seat = self.lanes.seat_of(region);
        self.pushed_out
            .get(region)
            .copied()
            .flatten()
            .is_some_and(|asker| asker != seat && self.seat_promised(asker))
    }

    /// **`seat` is promised `positions` on every lane** (zero: no promise), the granted figure the spill order and the
    /// push-out read; a promise that begins or ends is a request's, so the ledger forgets what it asked
    /// ([`Self::forget_push_outs_of`]), and one that begins forgets its own lanes' entries too: a request seated again
    /// is filled back even where a seat still promised pushed it out.
    pub fn grant(&mut self, seat: usize, positions: usize) {
        let was = self.seat_promised(seat);
        if was != (positions > 0) {
            self.forget_push_outs_of(seat, positions > 0);
        }
        for (region, _) in self.lanes.lane_regions(seat) {
            if let Some(granted) = self.granted.get_mut(region) {
                *granted = positions;
            }
        }
    }

    /// **The ledger forgets `seat`'s push-outs**: every entry it asked (its request ended, or a new request took its seat
    /// and asks afresh), and with `own` its own lanes' entries too: where it was released (its blocks went back with it,
    /// so the request seated there next gave way to no one) and where its promise begins (a request seated there again
    /// is filled back as every promised seat is, whatever asker pushed it out). [`Self::grant`] calls it where a seat's
    /// promise begins (`own`) or ends, a device where a seat is released (`own`).
    pub fn forget_push_outs_of(&mut self, seat: usize, own: bool) {
        let own: Vec<usize> = if own {
            self.lanes
                .lane_regions(seat)
                .iter()
                .map(|&(region, _)| region)
                .collect()
        } else {
            Vec::new()
        };
        for (region, asker) in self.pushed_out.iter_mut().enumerate() {
            if *asker == Some(seat) || own.contains(&region) {
                *asker = None;
            }
        }
    }

    /// **The ledger forgets every push-out whose asker holds no promise any more** (its request ended or was taken
    /// back): the seats it pushed fill back as any promised seat does.
    pub fn forget_settled_push_outs(&mut self) {
        let standing: Vec<bool> = (0..self.lanes.seats())
            .map(|seat| self.seat_promised(seat))
            .collect();
        for asker in &mut self.pushed_out {
            if asker.is_some_and(|seat| !standing.get(seat).copied().unwrap_or(false)) {
                *asker = None;
            }
        }
    }

    /// **Pushes idle seats out for `askers`' room** (`askers` the promised seats whose fill or record lacks `wanted`
    /// card blocks): the blocks the spills in flight free counted first, then of every seat that holds no promise, is
    /// unpinned, is no asker and no move holds, every block of each lane but its last (the block a step that comes back
    /// to it writes inside) planned as one asynchronous spill job, least recently mapped seat first, at most what is
    /// still short and what the store takes. Each seat the job reaches is noted pushed out for the first asker, so its
    /// fill-back waits while that asker is promised. With `land`, the job is waited inside the word until it lands (at
    /// most the queue's stall bound) and committed, where no host transfer is ahead of it and no chained pass is in
    /// flight: a record that must be mapped before a pass runs waits for its room. Answers the blocks planned.
    ///
    /// # Errors
    /// As [`SeatPool::start_spill_job`] and [`SeatPool::land_spill_jobs`]; a table refusal of a seat's blocks.
    pub fn push_out_idle_seats<H: SpillHost>(
        host: &mut H,
        askers: &[usize],
        wanted: usize,
        land: bool,
    ) -> Result<usize, H::Error> {
        let short = wanted.saturating_sub(host.pool_mut().landing_blocks());
        if short == 0 {
            return Ok(0);
        }
        let (idle, regions) = Self::idle_lanes(host, askers)?;
        if regions.is_empty() {
            return Ok(0);
        }
        let (planned, deadline) = {
            let (pool, mut device) = host.spill_parts();
            // what each idle seat could give before the job: a seat gave blocks where it can give fewer after (a block
            // planned, or committed at once from a landed copy, is no spill's any more)
            let before = idle
                .iter()
                .map(|&seat| pool.seat_spillable(seat))
                .collect::<Result<Vec<_>, _>>()
                .map_err(table_error::<H>)?;
            let planned =
                pool.start_spill_job(&mut device, &regions, short, SpillCause::PushOut)?;
            if planned > 0
                && let Some(&asker) = askers.first()
            {
                for (&seat, &could) in idle.iter().zip(&before) {
                    if pool.seat_spillable(seat).map_err(table_error::<H>)? < could {
                        for (region, _) in pool.lanes.lane_regions(seat) {
                            if let Some(entry) = pool.pushed_out.get_mut(region) {
                                *entry = Some(asker);
                            }
                        }
                    }
                }
            }
            let deadline = (land
                && pool.landing_blocks() > 0
                && !device.queue().host_jobs_pending()
                && device.compute().in_flight().chained == 0)
                .then(|| Instant::now() + device.queue().stall_is_loss());
            (planned, deadline)
        };
        if let Some(deadline) = deadline {
            let _ = Self::land_spill_jobs(host, deadline)?;
        }
        Ok(planned)
    }

    /// **The blocks a push-out for `askers` could free now**: every idle seat's lanes below their last blocks
    /// ([`Self::push_out_idle_seats`]'s choice), as a spill would pick them, the store's room aside.
    ///
    /// # Errors
    /// A table refusal of a seat's blocks.
    pub fn pushable_blocks<H: SpillHost>(
        host: &mut H,
        askers: &[usize],
    ) -> Result<usize, H::Error> {
        let (_, regions) = Self::idle_lanes(host, askers)?;
        host.pool_mut()
            .table
            .spillable(&regions)
            .map_err(table_error::<H>)
    }

    /// The blocks a spill would pick of `seat`'s lanes, each below its last block.
    fn seat_spillable(&self, seat: usize) -> tenta_cache::CapacityResult<usize> {
        let mut count = 0;
        for (region, _) in self.lanes.lane_regions(seat) {
            let held = self.table.held(region)?;
            if held > 1 {
                count += self.table.spillable(&[(region, held - 1)])?;
            }
        }
        Ok(count)
    }

    /// **The idle seats a push-out for `askers` takes, and their lanes** (`(region, before)`, each below its last block):
    /// every seat that holds no promise, is unpinned, is no asker and no move holds, least recently mapped first.
    fn idle_lanes<H: SpillHost>(host: &mut H, askers: &[usize]) -> Result<IdleLanes, H::Error> {
        let idle: Vec<usize> = {
            let pool = host.pool_mut();
            let mut seen = vec![false; pool.lanes.seats()];
            let mut idle = Vec::new();
            // (unpinned regions first, each least recently mapped first: a seat in the turn of its first lane)
            for region in pool.kv_use.least_recent_first(usize::MAX) {
                let seat = pool.lanes.seat_of(region);
                match seen.get_mut(seat) {
                    Some(first) if !*first => *first = true,
                    _ => continue,
                }
                let pinned = pool
                    .lanes
                    .lane_regions(seat)
                    .iter()
                    .any(|&(lane, _)| pool.kv_use.is_pinned(lane));
                if !askers.contains(&seat) && !pinned && !pool.seat_promised(seat) {
                    idle.push(seat);
                }
            }
            idle
        };
        let idle: Vec<usize> = idle
            .into_iter()
            .filter(|&seat| !host.holds_seat(seat))
            .collect();
        let pool = host.pool_mut();
        let mut regions = Vec::new();
        for &seat in &idle {
            for (region, _) in pool.lanes.lane_regions(seat) {
                let held = pool.table.held(region).map_err(table_error::<H>)?;
                if held > 1 {
                    regions.push((region, held - 1));
                }
            }
        }
        Ok((idle, regions))
    }
}
