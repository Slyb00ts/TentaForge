// =============================================================================
// File: room_road.rs
// Description: A pool's synchronous room road (ADR-0069 slice 2b-3b, commit 3b-3a): the pins, a step's card room (the budget first, then the one spill order: spill jobs for the idle seats on a card whose spills are jobs, the synchronous spill for the rest), the synchronous spill of seats' oldest blocks, the host's spill_seat word with the give-back after it and the room it answers, and the device's give rule (in place, or by a re-cut with a transient peak) the road honours.
// Example: SeatPool::card_room_for(&mut host, seat, position, reach, &[])?; let answered = SeatPool::spill_seat_on_word(&mut host, seat, blocks)?;
// =============================================================================

//! **Byte for byte AMD's** (`backends/amd/src/kernels/schedule/kv_budget.rs` until commit 3b-3a,
//! `evidence/TF-P02-104/adr0069-2b3b-design-20261121.md` §1): every gate in its order, every
//! amount (the asker at least [`crate::SpillConstants::spill_blocks`], the others exactly the
//! shortfall), every refusal sentence (`pool_room_short: ...`) and every log line (`card_room_slow`,
//! `spill_seat`, their prefix [`crate::PoolConstants::log_prefix`]). What changed is where the calls
//! go: the compute queue's drain is [`crate::ComputeOrder::quiesce`], the copies the crate's one
//! expansion of the moves ([`crate::expand_moves`]) made by [`crate::ComputeOrder::copy_now`], the
//! rows [`crate::ComputeOrder::send_row`], and what only the engine knows is the host's
//! ([`RoomHost`]). **One change is decided** (slice 2b-5): the classes a road spills in are the one
//! spill order ([`crate::spill_order()`]).
//!
//! **The give rule** (the design's section 8 point 2, binding here). A device states how it gives
//! memory back ([`crate::GiveRule`], read off its caps). Where it is a re-cut (the Apple GPU): a
//! spill made for room (`spill_seat` for another account) moves at least one extent's blocks, what
//! one re-cut can give back ([`SeatPool::room_spill_blocks`]); no give is asked whose transient peak
//! the room cannot hold ([`SeatPool::give_peak_fits`], the ledger's `request_transient`); and room
//! counts as given only when the cut lands (the answer reads the extents the cut gave, and
//! `leaving` holds a committed job's blocks until a cut gives them, [`SeatPool::leaving_blocks`]).
//! AMD and NVIDIA give in place: nothing of this moves a figure there.

use crate::caps::GiveRule;
use crate::device::{ComputeOrder, CopyQueue, PoolArena, Resolve};
use crate::expand::expand_moves;
use crate::paired::Paired;
use crate::place::{ArenaId, DeviceAddr};
use crate::refusal::PoolRefusal;
use crate::relocate::spill_compaction_bound;
use crate::seat_pool::{SeatPool, back_kv_past_records};
use crate::spill_jobs::SpillCause;
use crate::spill_order::{SeatHold, SpillOrder, spill_order};
use crate::spill_roads::{SpillDevice, SpillHost, SpillQueue};
use crate::views::{BlockMoveOrder, RowTable};
use std::time::{Duration, Instant};
use tenta_cache::device_ledger::Account;
use tenta_cache::one_budget::Shortfall;

/// **The engine as the host of a pool's room roads**: beside a spill road's host, the engine's
/// hooks the room roads ask (a draft run ahead read, the hold of the promised records stated
/// again), whether the model is whole on this card, and the device's error for a store that cannot
/// take an import's lead.
pub trait RoomHost: SpillHost {
    /// **Reads a draft run ahead into its proposals** (AMD `settle_ahead`), so the blocks it holds
    /// may move.
    fn settle_ahead(&mut self);

    /// **Whether this card holds the model whole**: no stage of a span, no rank of a tensor group,
    /// not sharded.
    fn whole_on_one_card(&self) -> bool;

    /// **Holds ahead the records the promised seats will still map**, stated whole again (AMD
    /// `hold_promised_records`).
    ///
    /// # Errors
    /// The ledger's shortfall for a larger hold than the card's budget leaves.
    fn hold_promised_records(&self) -> Result<(), Shortfall>;

    /// **The registered bytes of the host store over every arena** (AMD `host_tier_bytes`).
    fn store_registered_bytes(&self) -> u64;

    /// **Whether the pool's seats rewind** (AMD `rewinds`, NVIDIA `NvidiaSeatPool::rewinds`): a step may begin below what
    /// its seat holds, and the block it begins inside is filled back before it writes
    /// ([`SeatPool::write_ready_before_step`]). A seat that cannot rewind steps on whole, with no such fill.
    fn seats_rewind(&self) -> bool;

    /// **The device's error for a store or a card that cannot take an import's lead** (AMD: an
    /// `OutOfMemory` error of the sentence, as before the move).
    fn store_refused(detail: String) -> Self::Error
    where
        Self: Sized;
}

/// The device's arenas in declaration order.
fn arena_ids<A: PoolArena>(arena: &A) -> Vec<ArenaId> {
    (0..arena.geometry().len())
        .filter_map(|index| u32::try_from(index).ok().map(ArenaId))
        .collect()
}

/// A block table refusal as the host's error.
pub(crate) fn table_error<H: SpillHost>(refusal: tenta_cache::CapacityRefusal) -> H::Error {
    H::pool_refusal(PoolRefusal::Table(refusal))
}

/// **The device's log prefix and give rule**, read off its views.
pub(crate) fn device_facts<H: SpillHost>(host: &mut H) -> (&'static str, GiveRule) {
    let (_, device) = host.spill_parts();
    (
        device.constants().log_prefix,
        device.arena().caps().give_rule(),
    )
}

/// **The bytes a spill on the host's word left for another account of the card**: the larger of
/// the extents it gave back (`extents_bytes`, credited to the card at once or once the card retires
/// them, a map another account finds short crediting them first) and the account's fall in mapped
/// bytes (`mapped_fall`, its spare records and rings), less what its hold ahead rose by
/// (`hold_rise`: the promised seats' records the given bytes backed, held again for them and no
/// other account's to take).
#[must_use]
pub const fn spill_room_bytes(extents_bytes: u64, mapped_fall: u64, hold_rise: u64) -> u64 {
    let given = if extents_bytes > mapped_fall {
        extents_bytes
    } else {
        mapped_fall
    };
    given.saturating_sub(hold_rise)
}

/// **What `spill_seat` answers beside another workspace of the card**: the blocks moved, at most
/// the blocks the room it left for another account is worth ([`spill_room_bytes`] over the block
/// charge) and never past the `asked` blocks (the host fences an answer past its ask, and a spill aimed at whole
/// extents may move more); zero where it left none.
#[must_use]
pub fn spill_answer(moved: usize, room_bytes: u64, block_charge: u64, asked: usize) -> usize {
    moved
        .min(usize::try_from(room_bytes / block_charge.max(1)).unwrap_or(usize::MAX))
        .min(asked)
}

/// **The keep tail the host's spill word leaves a seat on the card** ([`SeatPool::spill_seat_on_word`]): the device's
/// `keep` blocks, but none for an idle seat (`live` false) beside another account (`beside_another`) of a pool whose
/// seats rewind: such a seat's next step fills the block it begins inside back
/// ([`SeatPool::write_ready_before_step`]). A seat that cannot rewind keeps its tail, which a fill never brings back: its
/// state stands inside it, and its next whole-seat step writes there (the review of `3f8f6feb0`); an aim at whole extents
/// relocates that tail on the card instead.
#[must_use]
pub const fn spill_word_keep(
    keep: usize,
    beside_another: bool,
    live: bool,
    seats_rewind: bool,
) -> usize {
    if beside_another && !live && seats_rewind {
        0
    } else {
        keep
    }
}

/// **A spill on the host's word aimed at whole extents** ([`SeatPool::aim_at_whole_extents`]): the card block from
/// which the extents it empties start, the blocks the seat spills from there, the seat's oldest blocks it spills below
/// there to make room for the relocations, and the blocks the compaction after it relocates below there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtentAim {
    pub boundary: usize,
    pub spill: usize,
    pub spill_below: usize,
    pub relocate: usize,
}

/// **What a step asks of the card and how much of the store that ask already counted** ([`SeatPool::step_ask`]): the
/// one reading the room road's need and its sinks both come from, so the two never count the store's free slots apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StepAsk {
    /// The card blocks the step asks: its own short of its reach and what it must leave the other promises.
    blocks: usize,
    /// The store's free slots the ask counted against the other promises (`KvTable::promised_store_beside`): the
    /// others' unmapped blocks take them before the card, so they make no room for this step.
    store_counted: usize,
}

impl StepAsk {
    /// **The store slots a sink must free for the step** beside `free` card blocks, `landing` blocks of spills in
    /// flight, the store's `store_room` free slots and `sinking` slots of sinks in flight: the card's shortfall past
    /// what lands, past the store's free slots the ask did not count already and past the sinks in flight.
    const fn slots_to_sink(
        self,
        free: usize,
        landing: usize,
        store_room: usize,
        sinking: usize,
    ) -> usize {
        self.blocks
            .saturating_sub(free)
            .saturating_sub(landing)
            .saturating_sub(store_room.saturating_sub(self.store_counted) + sinking)
    }
}

impl SeatPool {
    /// **Pins `seat`, or lifts its pin** (ABI 53 `pin_seat`), every lane of it
    /// ([`crate::SeatLanes::lane_regions`]): its blocks spill to the host store only after every unpinned seat's (the
    /// spill order's fourth class), unless it asks itself.
    /// Advisory: no block moves and no bit changes.
    pub fn pin_seat(&mut self, seat: usize, pinned: bool) {
        for (region, _) in self.lanes.lane_regions(seat) {
            self.kv_use.pin(region, pinned);
        }
    }

    /// **Whether `seat` is promised from the card alone on a table whose store is the tier**
    /// (decision 9 of ADR-0069's amendment of 2026-11-23, `BlockTable::hold_the_store_for_one_region`):
    /// every seat of such a table but the tiered one. The table takes each block such a seat
    /// holds in the store off its room (it fills back, `BlockTable::room_for`), so a block of its
    /// own that it spills frees a card block its mapping is then refused: the GB10's stall of
    /// 2026-11-27, a prompt chunk refused for two minutes with 60 card blocks free, after the
    /// seat had spilled a spill's blocks of its own at every boundary a sealed tier's idle job
    /// had not landed in the step's wait.
    #[must_use]
    pub fn card_alone_under_the_tier(&self, seat: usize) -> bool {
        self.table.tier_floor_blocks() > 0 && self.table.tiered_region() != Some(seat)
    }

    /// **Whether `seat`'s step, short of `wanted` free card blocks, waits for the spills in flight
    /// and moves nothing more**: a seat promised from the card alone under the tier
    /// ([`Self::card_alone_under_the_tier`]) whose want the card's free blocks and the blocks
    /// landing hold together (free card blocks on their way, whichever seat's they are: the idle
    /// seats' job as a rule, or what an earlier word had to take of a live seat's). False where
    /// the card's free blocks hold it already. **Beside a host move's copies and beside a chained
    /// pass too**, where every other asker spills its own at once: here a block of its own in the
    /// tier costs the seat its room, so it waits for the job behind the move.
    ///
    /// `regions` are the asking seat's ([`crate::SeatLanes::lane_regions`]): it waits where every one of them is promised
    /// from the card alone.
    #[must_use]
    pub fn waits_its_landing(&self, regions: &[usize], wanted: usize) -> bool {
        let free = self.table.free_blocks();
        wanted > free
            && regions
                .iter()
                .all(|&region| self.card_alone_under_the_tier(region))
            && wanted <= free.saturating_add(self.landing_blocks())
    }

    /// **Every seat as the spill order reads it**, `keep` its keep tail: its blocks held less the
    /// tail (the tiered region's less its floor where that is more, `BlockTable::tier_floor_blocks`),
    /// its promise, its pin, whether it is the tiered region, whether `moving` holds it, when it
    /// was last mapped.
    ///
    /// # Errors
    /// The table's refusal of a seat's blocks.
    pub fn seat_holds(
        &self,
        keep: usize,
        moving: impl Fn(usize) -> bool,
    ) -> Result<Vec<SeatHold>, tenta_cache::CapacityRefusal> {
        let mut holds = Vec::with_capacity(self.kv_use.last_mapped.len());
        for seat in 0..self.kv_use.last_mapped.len() {
            // a seat a transfer in flight writes moves no block until it ends (A1 review M3)
            let moving = moving(seat);
            let held = if moving { 0 } else { self.table.held(seat)? };
            // (a staged region gives as the tiered one does, the review of 2026-12-05: its blocks go below the
            // store and its pass reads them there, so a member of its pass spills them before its own, which its
            // step reads back; spilled first, a member's own filled the store and left the pass no room to make)
            let tiered = self.table.tiered_region() == Some(seat) || self.table.is_staged(seat);
            let kept = if self.table.tiered_region() == Some(seat) {
                keep.max(self.table.tier_floor_blocks())
            } else {
                keep
            };
            holds.push(SeatHold {
                seat,
                before: held.saturating_sub(kept),
                promised: self.granted.get(seat).is_some_and(|granted| *granted > 0),
                pinned: self.kv_use.is_pinned(seat),
                tiered,
                moving,
                last_mapped: self.kv_use.last_mapped.get(seat).copied().unwrap_or(0),
            });
        }
        Ok(holds)
    }

    /// **Every region of `host`'s pool as the spill order reads it** ([`Self::seat_holds`]), the
    /// regions a move holds read off the host by their seat ([`crate::SeatLanes::seat_of`]: a move holds a seat, every
    /// lane of it), the asker's own regions (`asker`) never read: their holds are their own.
    ///
    /// # Errors
    /// The table's refusal of a seat's blocks.
    pub fn holds_of<H: RoomHost>(
        host: &mut H,
        keep: usize,
        asker: &[usize],
    ) -> Result<Vec<SeatHold>, H::Error> {
        let regions = host.pool_mut().kv_use.last_mapped.len();
        let moving: Vec<bool> = (0..regions)
            .map(|other| !asker.contains(&other) && crate::spill_roads::holds_region(host, other))
            .collect();
        host.pool_mut()
            .seat_holds(keep, |other| moving.get(other).copied().unwrap_or(false))
            .map_err(table_error::<H>)
    }

    /// **The blocks a spill made for room moves at least** (the give rule): what was asked where the
    /// device gives in place, at least one extent's blocks (what one re-cut can give back) where it
    /// gives by a re-cut.
    #[must_use]
    pub fn room_spill_blocks(&self, asked: usize, rule: GiveRule) -> usize {
        match (rule, self.extents) {
            (GiveRule::ReCut, Some(extents)) => asked.max(extents.extent_blocks),
            _ => asked,
        }
    }

    /// **The spill on the host's word aimed at whole extents** (a device that gives in place, beside another account):
    /// the top extents the ask of `blocks` rounds up to (at least one, at most every one held, those already empty
    /// counted), and of the held blocks in them the relocations onto free blocks below (a copy on the card) and the
    /// blocks of the seat's `regions` (each `(region, before)`) the spill moves, the seat's relocatable blocks spilled
    /// only where the free blocks below fall short, and past them the seat's oldest blocks below the boundary spilled to
    /// free the blocks the rest lands on (a seat that cannot rewind keeps its tail on the card so: the tail moves into a
    /// lower extent, the extent empties). Where even that leaves too few blocks below, or the spill would pass the
    /// store's free slots, fewer extents are aimed at, down to one. `None` where no aim stands: no extents, a block there neither road moves (another seat's frozen block, a
    /// block a handle alone holds), too few blocks below for one extent, or too few store slots for its spill.
    ///
    /// # Errors
    /// The table's refusal of a seat's blocks.
    pub fn aim_at_whole_extents(
        &self,
        regions: &[(usize, usize)],
        blocks: usize,
    ) -> Result<Option<ExtentAim>, tenta_cache::CapacityRefusal> {
        let Some(extents) = self.extents else {
            return Ok(None);
        };
        let held = extents.extents_for(self.table.held_extent());
        let empty = extents.backed.saturating_sub(held);
        let want = blocks
            .div_ceil(extents.extent_blocks.max(1))
            .max(1)
            .saturating_sub(empty)
            .min(held);
        if want == 0 {
            return Ok((empty > 0).then_some(ExtentAim {
                boundary: extents.limit(held),
                spill: 0,
                spill_below: 0,
                relocate: 0,
            }));
        }
        // (the top extent is in every aim: a block there neither road moves stands no aim at all; a spill past the
        // store's free slots stops where the store is full and empties nothing, so an aim spills no more than they hold)
        let store_room = self
            .table
            .store_slots()
            .saturating_sub(self.table.store_held());
        for want in (1..=want).rev() {
            let boundary = extents.limit(held - want);
            let past: tenta_cache::BlocksPast = self.table.blocks_past(boundary, regions)?;
            if past.stuck > 0 {
                return Ok(None);
            }
            let relocatable = past.relocatable + past.seat_relocatable;
            let short = relocatable.saturating_sub(past.free_below);
            if short <= past.seat_relocatable {
                if past.seat_spills + short > store_room {
                    continue;
                }
                return Ok(Some(ExtentAim {
                    boundary,
                    spill: past.seat_spills + short,
                    spill_below: 0,
                    relocate: relocatable - short,
                }));
            }
            // every block of the seat there spills, and its oldest below free the rest's landing
            let below = short - past.seat_relocatable;
            if below <= past.seat_below
                && past.seat_spills + past.seat_relocatable + below <= store_room
            {
                return Ok(Some(ExtentAim {
                    boundary,
                    spill: past.seat_spills + past.seat_relocatable,
                    spill_below: below,
                    relocate: past.relocatable,
                }));
            }
        }
        Ok(None)
    }

    /// **Whether a give's transient peak fits the room now** (the give rule): always where the
    /// device gives in place; where it gives by a re-cut, the new buffers of the extents the blocks
    /// in use need, beside the old ones, asked of the ledger (`request_transient` of nothing
    /// charged, cancelled at once).
    #[must_use]
    pub fn give_peak_fits(&self, account: Option<&Account>, rule: GiveRule) -> bool {
        let (GiveRule::ReCut, Some(extents), Some(account)) = (rule, self.extents, account) else {
            return true;
        };
        let keep = extents.extents_for(self.table.blocks_in_use()) as u64;
        let peak = keep.saturating_mul(self.extent_charge(Some(account)));
        match account.request_transient(0, 0, peak) {
            Ok((nothing, _)) => {
                account.cancelled(nothing);
                true
            }
            Err(_) => false,
        }
    }

    /// **Whether spilling `spill` more blocks of one seat could empty a top extent at best**: the
    /// blocks in use less them, with a whole compaction, would need fewer extents than are backed.
    /// A bound from above: shared blocks, promises and the scratch extent can keep an extent the
    /// count frees.
    #[must_use]
    pub fn spill_could_empty_an_extent(&self, spill: usize) -> bool {
        let Some(extents) = self.extents else {
            return false;
        };
        let in_use = self.table.blocks_in_use().saturating_sub(spill);
        extents.extents_for(in_use) < extents.backed
    }

    /// **Makes room on the card for the mapping of `seat` through `reach`, writing from
    /// `position`** (the one-budget pool's host store, the memory plan's section 3.6b and the
    /// streaming contract of 2026-11-15, under the owner's plain LRU rule): nothing for a pool
    /// without a store or a mapping the card's free blocks hold; otherwise first the budget backs
    /// more extents ([`crate::back_kv_past_records`]), and only where `P` cannot, blocks move to the
    /// store in the one spill order ([`crate::spill_order()`]): the idle seats' (spill jobs on a card
    /// whose spills are jobs), then that seat's own oldest unshared card blocks below the block its
    /// step writes (at least a spill's blocks), then the other live seats', then the pinned ones',
    /// each strictly below its own keep tail, exactly the shortfall; `writes` names the other members of the step's batch
    /// and the position each one's own step writes from, and no member gives a block at or past it (a chunk wider than a
    /// keep tail, or a run started again beside blocks it holds, never loses a block it is about to write). What the seats
    /// cannot spill is
    /// backed past the promised seats' records, and a mapping still short answers
    /// `pool_room_short` with `landing` named and `bytes_short` only what no spill covers. A pass
    /// over 20 ms names its time (`card_room_slow`).
    ///
    /// **A seat promised from the card alone under the tier** ([`Self::card_alone_under_the_tier`])
    /// **waits for the blocks landing and gives of its own exactly what they leave short**: where
    /// the card's free blocks and the spills in flight hold its step it is answered the room
    /// short with `landing` named and asks again (no block of its own moves, no record's bytes
    /// are taken), and where they do not, its own class gives the shortfall and never a spill's
    /// blocks, since the table takes each off its room.
    ///
    /// # Errors
    /// The room short, a backing, drain, copy or row the device refuses, or a table refusal.
    pub fn card_room_for<H: RoomHost>(
        host: &mut H,
        seat: usize,
        position: usize,
        reach: usize,
        writes: &[(usize, usize)],
    ) -> Result<(), H::Error> {
        if !host.pool_mut().table.has_store() {
            return Ok(());
        }
        // **the seat's regions, each from its own first position** (`SeatLanes::lane_regions`; one lane: the seat, as
        // it was), and every member of the batch's the same way
        let (asking, writes) = {
            let lanes = &host.pool_mut().lanes;
            let asking: Vec<(usize, usize, usize)> = lanes
                .lane_regions(seat)
                .into_iter()
                .map(|(region, first)| {
                    (
                        region,
                        position.saturating_sub(first),
                        reach.saturating_sub(first),
                    )
                })
                .collect();
            let writes: Vec<(usize, usize)> = writes
                .iter()
                .flat_map(|&(member, from)| {
                    lanes
                        .lane_regions(member)
                        .into_iter()
                        .map(move |(region, first)| (region, from.saturating_sub(first)))
                })
                .collect();
            (asking, writes)
        };
        Self::card_room_asked(host, seat, reach, &asking, &writes)
    }

    /// **Makes the card's room for an image of seat `seat`'s `[0, end)` restored into it** (a restore or an import of a
    /// seat of ring lanes, ADR-0069 amendment of 2026-12-05, road 4): [`Self::card_room_for`] over each lane's blocks
    /// from the head the image begins it at ([`SeatLanes::image_room`], one definition with the image's own runs), not
    /// over every lane from position zero, which an empty seat's origins would ask: the rings at their window, the room
    /// asked [`SeatLanes::image_blocks`]. One lane: the seat from zero, as [`Self::card_room_for`] asks it.
    ///
    /// # Errors
    /// As [`Self::card_room_for`].
    pub fn card_room_for_image<H: RoomHost>(
        host: &mut H,
        seat: usize,
        end: usize,
    ) -> Result<(), H::Error> {
        if !host.pool_mut().table.has_store() {
            return Ok(());
        }
        let asking: Vec<(usize, usize, usize)> = host
            .pool_mut()
            .lanes
            .image_room(seat, end)
            .into_iter()
            .map(|(region, positions)| (region, 0, positions))
            .collect();
        Self::card_room_asked(host, seat, end, &asking, &[])
    }

    /// [`Self::card_room_for`] over the regions it asks, timed: a room that took past 20 ms is said.
    fn card_room_asked<H: RoomHost>(
        host: &mut H,
        seat: usize,
        reach: usize,
        asking: &[(usize, usize, usize)],
        writes: &[(usize, usize)],
    ) -> Result<(), H::Error> {
        let (started, spilling) = (Instant::now(), host.pool_mut().kv_use.spilling);
        let answer = Self::card_room_for_timed(host, seat, asking, writes);
        let took = started.elapsed();
        if took > Duration::from_millis(20) {
            let (prefix, _) = device_facts(host);
            let pool = host.pool_mut();
            eprintln!(
                "{prefix} card_room_slow seat={seat} reach={reach} ms={:.1} spilling_ms={:.1} \
                 landing={}",
                took.as_secs_f64() * 1e3,
                (pool.kv_use.spilling.saturating_sub(spilling)).as_secs_f64() * 1e3,
                pool.landing_blocks(),
            );
        }
        answer
    }

    /// **What a step of `asking` asks** (each `(region, position, reach)`): the card blocks, every region's blocks short
    /// of its reach, the seat's lanes together, and beside them what the step's map must leave the other promises (the
    /// two rules below); and the store's free slots that second part already counted against those promises
    /// ([`StepAsk::store_counted`]), so the sinks the step starts count them once ([`StepAsk::slots_to_sink`]). A
    /// function of the table as it stands: the road reads it before its spills and again after them.
    ///
    /// # Errors
    /// A region the table does not know.
    fn step_ask(
        pool: &SeatPool,
        asking: &[(usize, usize, usize)],
        regions: &[usize],
        staged: bool,
        block_positions: usize,
    ) -> Result<StepAsk, tenta_cache::CapacityRefusal> {
        let mut store_counted = 0;
        let mut wanted = 0;
        for &(region, _, reach) in asking {
            let held = pool.table.held(region)?;
            wanted += reach.div_ceil(block_positions).saturating_sub(held);
        }
        // **a staged seat's room leaves the others' promises their blocks** (the switch's card set, 2026-12-05): its own
        // map takes any free block while its sinks make room, so its step asks beside its own blocks the ones the other
        // promises still map past the store's free slots. Taken, a member of its pass found its lanes' room promised
        // away and its mapping was refused after the pass began. Its spills into the store raise what it asks as much as
        // they free; its sinks make the room (its own store slots, below)
        // **so does every seat's on a table that promises from the card** (the four 121K Gemma 4 requests of 2026-12-08):
        // a seat promised past it maps any free card block while its spills make room, and asked beside its own blocks
        // alone, three past-card seats' full lanes took the blocks the seats' rings were promised, no block went to the
        // store, and a ring's map was refused with the store nearly empty (`kv_pool_exhausted`, 429)
        if wanted > 0 && (staged || pool.table.promises_from_the_card()) {
            wanted += pool.table.promised_card_beside(regions);
            store_counted = pool.table.promised_store_beside(regions);
        }
        // **a lane promised from the card alone maps beside its own seat's other lanes' promises too** (the 3090's 64K
        // second turn of 2026-12-09: its ten rings, whose blocks the first turn's prefix holds, each grow into new card
        // blocks; asked beside the other seats alone, the step's 77 blocks fit the card's 153 free, nothing spilled, and
        // each ring's map, which leaves its sibling rings their unmapped promises, was refused until the request's
        // patience ended, `429`): the step asks what its neediest such lane's map leaves free, so the seat's own frozen
        // full-lane blocks spill for it
        if wanted > 0 && pool.table.promises_from_the_card() {
            for &(region, _, reach) in asking {
                if !pool.table.promised_from_the_card_alone(region) {
                    continue;
                }
                let held = pool.table.held(region)?;
                let short = reach.div_ceil(block_positions).saturating_sub(held);
                let beside = short + pool.table.promised_card_beside(&[region]);
                if short > 0 && beside > wanted {
                    wanted = beside;
                    store_counted = pool.table.promised_store_beside(&[region]);
                }
            }
        }
        Ok(StepAsk {
            blocks: wanted,
            store_counted,
        })
    }

    /// [`Self::card_room_for`]'s work, over the asking seat's regions (`asking`: each `(region, position, reach)` in
    /// the region's own positions) and the batch's (`writes`, each `(region, from)`); `seat` names the seat in what it
    /// answers.
    fn card_room_for_timed<H: RoomHost>(
        host: &mut H,
        seat: usize,
        asking: &[(usize, usize, usize)],
        writes: &[(usize, usize)],
    ) -> Result<(), H::Error> {
        let regions: Vec<usize> = asking.iter().map(|&(region, _, _)| region).collect();
        for &region in &regions {
            host.pool_mut().kv_use.stamp(region);
        }
        Self::advance_spill_jobs(host)?;
        // **no pass maps a row that names a deep slot** (ADR-0069 amendment of 2026-11-23, decision
        // 3): the device raises a seat's blocks before its step ([`Self::rise_before_step`]); one
        // that did not is named here and maps nothing. The staged seat alone keeps its deep
        // blocks (decision 8)
        let staged: Vec<usize> = regions
            .iter()
            .copied()
            .filter(|&region| host.pool_mut().table.is_staged(region))
            .collect();
        for &region in &regions {
            if host.pool_mut().table.deep_slots() == 0 || staged.contains(&region) {
                continue;
            }
            let deep = host
                .pool_mut()
                .table
                .deep_held(region)
                .map_err(table_error::<H>)?;
            if deep > 0 {
                return Err(H::pool_refusal(PoolRefusal::Fault {
                    detail: format!(
                        "seat {seat}'s step asked its card room with {deep} of its blocks below the \
                         host store: the device raises them before the step"
                    ),
                }));
            }
        }
        let (block_positions, keep, spill_blocks, jobs) = {
            let (pool, device) = host.spill_parts();
            let constants = device.constants();
            // (a seat the tier's table promises from the card alone gives of its own exactly the
            // shortfall: the table takes each block it holds in the store off its room)
            let card_alone = regions
                .iter()
                .all(|&region| pool.card_alone_under_the_tier(region));
            (
                constants.extents.block_positions.max(1),
                constants.keep_tail_blocks(),
                if card_alone {
                    0
                } else {
                    constants.spill.map_or(0, |spill| spill.spill_blocks)
                },
                pool.spills_as_jobs(&device),
            )
        };
        // (every region's blocks short of its reach, the seat's lanes together, and what it maps beside: `blocks_asked`)
        let mut ask = Self::step_ask(
            host.pool_mut(),
            asking,
            &regions,
            !staged.is_empty(),
            block_positions,
        )
        .map_err(table_error::<H>)?;
        let mut wanted = ask.blocks;
        let pool = host.pool_mut();
        if wanted <= pool.table.free_blocks() {
            return Ok(());
        }
        // (only where the budget has an extent's bytes free past every record the promised seats
        // still want, so a state, a shadow or a ring is not left without its bytes while blocks can
        // go to the store; a map that cannot finish is undone)
        let free = pool.table.free_blocks();
        let _ = back_kv_past_records(host, wanted - free, true)?;
        if wanted <= host.pool_mut().table.free_blocks() {
            return Ok(());
        }
        // **the one spill order** (ADR-0069 section 3, slice 2b-5): idle unpinned, the asker's own
        // below the block its step writes, live unpinned, pinned, each keeping its own tail
        let mut holds = Self::holds_of(host, keep, &regions)?;
        // **no member of the step's batch gives a block its own step writes** (ADR-0069 section 3's keep tail, from the
        // asker's next block to every member's write range): a member's blocks spill only below the block it writes from
        // **a staged member gives down to the block it writes from**, as the asker does (the review of 2026-12-05): its
        // pass reads its store slots in place, so a keep tail on the card buys it nothing, and kept it left a packed
        // pass's room short while the store still had slots, so nothing sank and the pass waited for ever
        for hold in &mut holds {
            if let Some(&(_, from)) = writes
                .iter()
                .find(|&&(member, _)| member == hold.seat && !regions.contains(&member))
            {
                let written = from / block_positions;
                hold.before = if host.pool_mut().table.is_staged(hold.seat) {
                    host.pool_mut()
                        .table
                        .held(hold.seat)
                        .map_err(table_error::<H>)?
                        .min(written)
                } else {
                    hold.before.min(written)
                };
            }
        }
        let own: Vec<(usize, usize)> = asking
            .iter()
            .map(|&(region, position, _)| (region, position / block_positions))
            .collect();
        let order = spill_order(&own, &holds);
        if jobs {
            Self::room_by_spill_jobs(host, &regions, wanted, &order, spill_blocks)?;
        } else {
            for step in order.classes() {
                if !Self::spill_step(host, &regions, wanted, step, spill_blocks)? {
                    break;
                }
            }
        }
        // **the blocks a step writes come before a seat's optional drafter ring**: what the seats
        // cannot spill is backed past the promised seats' recurrent states, verify shadows and the
        // rings riding their promises (the ring rule of 2026-11-19); a seat whose ring rides no
        // promise and then finds none drafts nothing, `draft_skipped=no-room`. **Not where the
        // blocks landing hold the step of a seat that waits for them**
        // ([`Self::waits_its_landing`]): no record gives its bytes for a room already on its way
        let free = host.pool_mut().table.free_blocks();
        if wanted > free && !host.pool_mut().waits_its_landing(&regions, wanted) {
            let _ = back_kv_past_records(host, wanted - free, false)?;
        }
        // **an idle seat's keep tail goes last where the store is the tier** (decision 9's one depth): the table promises
        // the tiered request every block an unpromised row holds alone (`BlockTable::tier_reach`), its tail too, so what
        // the order's classes and the backing past the promised records (an unpromised drafter's ring, above) leave
        // short is taken from the idle seats' tails, least recently mapped first, never while blocks land for it. Kept,
        // an idle Gemma 4 E2B seat's rings (the keep tail's 33 blocks each) and its full lane's tail stayed on the card
        // while the tiered seat's own gave nothing more, and its step waited for ever three blocks short (the Apple
        // GPU, 2026-12-09)
        if host.pool_mut().table.store_is_the_tier() {
            let pool = host.pool_mut();
            let mut tails: Vec<(u64, usize, usize)> = Vec::new();
            for hold in &holds {
                if hold.promised
                    || hold.pinned
                    || hold.moving
                    || hold.tiered
                    || regions.contains(&hold.seat)
                    || writes.iter().any(|&(member, _)| member == hold.seat)
                {
                    continue;
                }
                let held = pool.table.held(hold.seat).map_err(table_error::<H>)?;
                if held > hold.before {
                    tails.push((hold.last_mapped, hold.seat, held));
                }
            }
            tails.sort_unstable();
            let tails: Vec<(usize, usize)> = tails
                .into_iter()
                .map(|(_, seat, held)| (seat, held))
                .collect();
            let short = wanted > pool.table.free_blocks() + pool.landing_blocks();
            if short && !tails.is_empty() && !pool.waits_its_landing(&regions, wanted) {
                Self::spill_step(host, &regions, wanted, &tails, spill_blocks)?;
            }
        }
        // **the ask is read again after the road's own spills** (the 3090's staged prompt, bisected to c96b64cc5): a
        // staged seat's spills fill the store, and the other promises' unmapped blocks past its free slots are then the
        // card's, so its ask rises by what they took. Read once, the admission passed on the room its spills left, and
        // the pass's own room road, asking again, found it short after the admission: the chunk failed with its seat's
        // positions forgotten. Read again, the admission answers its ordinary `BUSY` with the sinks started, and the
        // step asks again once they landed
        let again = Self::step_ask(
            host.pool_mut(),
            asking,
            &regions,
            !staged.is_empty(),
            block_positions,
        )
        .map_err(table_error::<H>)?;
        if again.blocks >= wanted {
            ask = again;
            wanted = again.blocks;
        }
        // **a spill that found no store slot sinks the slots of seats outside the step** (the
        // amendment's decision 4: never the asker's nor a member's of its batch, whose pass reads
        // them): what the spills in flight, the store's free slots and the sinks in flight do not
        // cover, at least a spill's blocks; the step asks again once they landed. **The store's free slots the ask
        // counted against the other promises cover nothing here** (the series review's High): counted twice, a staged
        // seat whose spills left the store a few free slots asked a sink of none and waited for ever
        let sinking = {
            let pool = host.pool_mut();
            let free = pool.table.free_blocks();
            if wanted > free && pool.table.deep_slots() > 0 {
                let slots = StepAsk {
                    blocks: wanted,
                    ..ask
                }
                .slots_to_sink(
                    free,
                    pool.landing_blocks(),
                    pool.store_room(),
                    pool.sinking_slots(),
                );
                if slots > 0 {
                    let step: Vec<usize> = regions
                        .iter()
                        .copied()
                        .chain(writes.iter().map(|&(member, _)| member))
                        .collect();
                    let asked = slots.max(spill_blocks);
                    let mut sunk = Self::sink_for_room(host, &step, asked)?;
                    // **the staged seat's own slots sink for its own room** (decision 8), oldest
                    // first, below its keep tail and the block its step writes, within its window:
                    // each staged region of it in lane order
                    for &(region, position, _) in asking {
                        if sunk >= asked || !staged.contains(&region) {
                            continue;
                        }
                        let before = (position / block_positions).saturating_sub(keep);
                        let (pool, mut device) = host.spill_parts();
                        sunk +=
                            pool.start_sink_job(&mut device, &[(region, before)], asked - sunk)?;
                    }
                    // **and for a member's room in its pass** (the review of 2026-12-05): a staged member reads
                    // its blocks below the store through the stage window, so its slots below its keep tail and
                    // the block it writes sink for another seat of the pass as for itself. Kept back, a member
                    // promised before the stage found the store full of the staged seat's spills and nothing
                    // else to sink, and the pass waited for ever
                    for &(member, from) in writes {
                        if sunk >= asked
                            || regions.contains(&member)
                            || !host.pool_mut().table.is_staged(member)
                        {
                            continue;
                        }
                        let before = (from / block_positions).saturating_sub(keep);
                        let (pool, mut device) = host.spill_parts();
                        sunk +=
                            pool.start_sink_job(&mut device, &[(member, before)], asked - sunk)?;
                    }
                }
            }
            host.pool_mut().sinking_slots()
        };
        // **a mapping the pool still cannot hold waits, retryable** (the RAM cell's prefill chunk of
        // 2026-11-18: "126 free blocks and this claim needs 128" crossed as a refusal of the
        // request): the step is refused `BUSY` with the shortfall named, nothing mapped, and asks
        // again once a spill or a release makes the room
        let (pool, device) = host.spill_parts();
        let free = pool.table.free_blocks();
        if wanted > free {
            // the blocks spills in flight will free are no shortfall for the host's room road to
            // cut: it asks again once they landed
            let landing = pool.landing_blocks();
            // (a store slot a sink in flight frees is a block a spill then takes: no shortfall
            // either, and named only where the table has deep slots)
            let short = pool
                .bytes_for_blocks(
                    (wanted - free).saturating_sub(landing + sinking),
                    device.arena().account(),
                )
                .unwrap_or(0);
            let sinks = if pool.table.deep_slots() > 0 {
                format!(" sinking={sinking}")
            } else {
                String::new()
            };
            return Err(H::pool_refusal(PoolRefusal::room_short(
                format_args!(
                    "pool_room_short: seat {seat}'s step needs {wanted} blocks and the card and \
                     its store give {free} now{sinks} landing={landing}"
                ),
                short,
                None,
            )));
        }
        Ok(())
    }

    /// **One class of the order spilled synchronously for a step's room**: nothing where the card's
    /// free blocks hold `wanted` (`Ok(false)`, the road's end) or the class is empty; the asking
    /// seat moves at least a spill's blocks, another seat's blocks only as far as this mapping
    /// needs. `Ok(true)` to go on to the next class.
    fn spill_step<H: RoomHost>(
        host: &mut H,
        regions: &[usize],
        wanted: usize,
        step: &[(usize, usize)],
        spill_blocks: usize,
    ) -> Result<bool, H::Error> {
        let free = host.pool_mut().table.free_blocks();
        if wanted <= free {
            return Ok(false);
        }
        let Some(&(first, _)) = step.first() else {
            return Ok(true);
        };
        let count = if regions.contains(&first) {
            (wanted - free).max(spill_blocks)
        } else {
            wanted - free
        };
        Self::spill_seats(host, step, count)?;
        Ok(true)
    }

    /// **Makes a step's room by spill jobs** ([`Self::start_spill_job`]): the spills in flight
    /// counted first, then for what they leave short the idle seats' oldest blocks (the order's
    /// first class) started on the transfer queue, and the step waits for them inside its word at
    /// most the pool's step spill wait where no host move's copies are ahead of them in the queue's
    /// ring. **What they leave short is spilled synchronously** in the order's other classes: the
    /// tiered request's blocks above its floor, the asking seat's own blocks below the one its step writes in (at least a spill's blocks), the
    /// live seats', the pinned ones', so a live seat's step never waits for words while idle seats
    /// cannot give. **But a seat promised from the card alone under the tier**
    /// ([`Self::waits_its_landing`]): where the blocks landing hold its step, nothing more moves
    /// and the step is answered the room short with `landing` named.
    fn room_by_spill_jobs<H: RoomHost>(
        host: &mut H,
        regions: &[usize],
        wanted: usize,
        order: &SpillOrder,
        spill_blocks: usize,
    ) -> Result<(), H::Error> {
        let [idle, gives, own, live, pinned] = order.classes();
        let (free, wait) = {
            let (pool, device) = host.spill_parts();
            (
                pool.table.free_blocks() + pool.landing_blocks(),
                device
                    .constants()
                    .spill
                    .map_or(Duration::ZERO, |spill| spill.step_spill_wait),
            )
        };
        if wanted > free && !idle.is_empty() {
            let (pool, mut device) = host.spill_parts();
            pool.start_spill_job(&mut device, idle, wanted - free, SpillCause::Step)?;
        }
        // (no wait beside a chained pass: a landed job commits only at rest)
        let waits = {
            let (pool, device) = host.spill_parts();
            pool.landing_blocks() > 0
                && pool.table.free_blocks() < wanted
                && !device.queue().host_jobs_pending()
                && device.compute().in_flight().chained == 0
        };
        if waits {
            let _ = Self::land_spill_jobs(host, Instant::now() + wait)?;
        }
        // **a seat promised from the card alone under the tier waits for the blocks landing**: no
        // block of its own or of another live seat goes to the tier for a room on its way
        if host.pool_mut().waits_its_landing(regions, wanted) {
            return Ok(());
        }
        for step in [gives, own, live, pinned] {
            if !Self::spill_step(host, regions, wanted, step, spill_blocks)? {
                break;
            }
        }
        Ok(())
    }

    /// **Spills up to `count` blocks of `seats` to the store, in the order given, each below its own
    /// block** (`(seat, before)`, `BlockTable::spill_in_order`) at a safe point: at most the store's
    /// free slots, every plan in flight finished (a row rewritten under a pass still to run would
    /// send it to bytes not yet copied), the blocks' bytes copied in every arena and waited, then
    /// every moved row sent. A full store spills what it holds and the mapping answers the dry pool.
    /// The time spent is counted in the pool's `spilling`. **Where the store is reached only through
    /// the copy queue** the spill is one job waited inside the word (`Self::spill_seats_by_a_job`).
    ///
    /// # Errors
    /// A drain, an order, a copy or a row the device refuses, or a table refusal; torn where the
    /// table had moved.
    pub fn spill_seats<H: SpillHost>(
        host: &mut H,
        seats: &[(usize, usize)],
        count: usize,
    ) -> Result<(), H::Error> {
        let started = Instant::now();
        let store_held = host.pool_mut().table.store_held();
        let by_a_job = {
            let (pool, device) = host.spill_parts();
            pool.spills_as_jobs(&device) && device.queue().store_only_behind_the_queue()
        };
        let spilled = if by_a_job {
            Self::spill_seats_by_a_job(host, seats, count)
        } else {
            Self::spill_seats_timed(host, seats, count)
        };
        host.pool_mut().kv_use.spilling += started.elapsed();
        // **a refusal after the table moved is torn, on every road that spills** (a step's room and
        // the host's word; the 3090's review of f40ce8d6b, its High, for every backend): the blocks
        // are renamed to their store slots before the copies and the rows, so a copy or a row
        // refused after that leaves a table naming slots the device may not hold; anything but the
        // ordinary `BUSY` is then the device's fencing error ([`crate::DeviceErrors::torn`]; AMD
        // answers its own unchanged)
        spilled.map_err(|error| {
            if host.pool_mut().table.store_held() != store_held && !H::is_ordinary_busy(&error) {
                eprintln!("{} kv_store spill=torn", device_facts(host).0);
                H::torn(error)
            } else {
                error
            }
        })
    }

    /// **[`Self::spill_seats`] on a device whose store is reached only through its copy queue**
    /// ([`CopyQueue::store_only_behind_the_queue`]: a disk tier behind a host copy thread): the
    /// same blocks, in the same order and under the same bounds, planned as one spill job
    /// ([`Self::start_spill_job`]) and waited inside the word until it lands
    /// ([`Self::land_spill_jobs`], at most the queue's [`CopyQueue::stall_is_loss`]), its commit the
    /// job's own. No [`ComputeOrder::copy_now`] is asked. **The blocks already landing count
    /// toward `count`** (a job that landed beside a chained pass and waits for rest, an idle
    /// seat's job the step did not wait out): nothing is planned twice for the same room. **No
    /// wait beside a chained pass** (a landed job commits only at rest) **or behind a host
    /// transfer's copies** (the queue runs them first), as [`Self::room_by_spill_jobs`] waits: the
    /// blocks stay landing and the step asks again at its round boundary.
    fn spill_seats_by_a_job<H: SpillHost>(
        host: &mut H,
        seats: &[(usize, usize)],
        count: usize,
    ) -> Result<(), H::Error> {
        let deadline = {
            let (pool, mut device) = host.spill_parts();
            let count = count.saturating_sub(pool.landing_blocks());
            if count > 0 {
                pool.start_spill_job(&mut device, seats, count, SpillCause::Step)?;
            }
            let waits = pool.landing_blocks() > 0
                && !device.queue().host_jobs_pending()
                && device.compute().in_flight().chained == 0;
            waits.then(|| Instant::now() + device.queue().stall_is_loss())
        };
        if let Some(deadline) = deadline {
            let _ = Self::land_spill_jobs(host, deadline)?;
        }
        Ok(())
    }

    /// [`Self::spill_seats`]'s copies and rows.
    fn spill_seats_timed<H: SpillHost>(
        host: &mut H,
        seats: &[(usize, usize)],
        count: usize,
    ) -> Result<(), H::Error> {
        let stored_first = 'stored: {
            let (pool, mut device) = host.spill_parts();
            let count = count.min(pool.store_room());
            if count == 0 {
                return Ok(());
            }
            // the store's first block since it was last empty: the pool starts streaming (named
            // below)
            let first = pool.table.store_held() == 0;
            device.compute_mut().quiesce()?;
            // a card whose transfer queue was lost uncertainly moves no block (A1 review M1)
            device.queue_mut().order_before_block_moves(&[])?;
            // the blocks a write-through copied go first, with no copy
            let (written, written_first) = pool.commit_landed_copies(&mut device, seats, count)?;
            let spilled = if written < count {
                pool.table
                    .spill_in_order(seats, count - written)
                    .map_err(table_error::<H>)?
            } else {
                Vec::new()
            };
            // every block from a landed copy: the store's first blocks are named all the same
            if spilled.is_empty() {
                break 'stored written_first.filter(|_| first);
            }
            let moves: Vec<(u32, u32)> = spilled
                .iter()
                .flat_map(|(_, moved)| moved.iter().map(|moved| (moved.card, moved.store)))
                .collect();
            let arenas = arena_ids(device.arena());
            // **the copies of a transfer that touch the moved card blocks land before they move**
            // (ABI 54 group 44: an export reading a frozen block a spill renames); every other move
            // keeps running beside the spill. Seats a move holds are no spill's choice.
            let touched: Vec<(DeviceAddr, DeviceAddr)> = {
                let compute = device.compute();
                moves
                    .iter()
                    .flat_map(|&(card, _)| {
                        arenas.iter().flat_map(move |&arena| {
                            compute
                                .pieces(arena, card, 1)
                                .into_iter()
                                .map(|(start, bytes)| (start, DeviceAddr(start.0 + bytes)))
                        })
                    })
                    .collect()
            };
            device.queue_mut().order_before_block_moves(&touched)?;
            let expansion =
                expand_moves(&moves, &arenas, device.compute(), u64::MAX).map_err(|run| {
                    H::pool_refusal(PoolRefusal::Fault {
                        detail: run.to_string(),
                    })
                })?;
            // the copies run and are waited before a row names the store and any step writes a
            // freed card block
            device.compute_mut().copy_now(&expansion.copies)?;
            for (row, _) in &spilled {
                if let Some(bytes) = row.to_send() {
                    device
                        .compute_mut()
                        .send_row(RowTable::Pool, row.at(), bytes)?;
                }
            }
            pool.kv_use.spilled += moves.len() as u64;
            first
                .then(|| written_first.or_else(|| spilled.first().map(|(row, _)| row.region())))
                .flatten()
        };
        if let Some(region) = stored_first {
            let seat = host.pool_mut().lanes.seat_of(region);
            host.first_blocks_stored(seat);
        }
        Ok(())
    }

    /// **Spills up to `blocks` of `seat`'s oldest unshared card blocks to the host store on the
    /// host's word** (ABI 56 `spill_seat`, for another account's shortfall on the card's one
    /// budget): each strictly below the seat's keep tail, every row the same logical sequence read
    /// in place. Answers the blocks moved: nothing for a pool without a store, a pinned seat (ABI
    /// 53), a seat a transfer holds (ABI 54/55), a seat holding no more than its tail or a chained
    /// pass in flight; fewer where the store is full. **On a table that promises from the card**
    /// (AMD's Gemma 4 ring pool) only the seat's full lanes are visited, its rings stay on the card,
    /// and a seat whose full lanes hold a promise of the card alone gives nothing; every other pool's
    /// word visits every lane, a live ring skipped (ADR-0069 amendment of 2026-12-08).
    ///
    /// **Beside another workspace of the card** the word's purpose is room on the card's ledger, so
    /// the pool then trims its shared tail ([`Self::give_back_after_a_spill`]) and the answer counts
    /// only the room that left the account ([`spill_room_bytes`], [`spill_answer`]). A seat holding a
    /// promise is not spilled at all where even the whole spill and a whole compaction could empty no
    /// extent ([`Self::spill_could_empty_an_extent`]).
    ///
    /// **The give rule**: on a device that gives by a re-cut the spill moves at least one extent's
    /// blocks ([`Self::room_spill_blocks`]), and the give is asked only where its peak fits the
    /// room ([`Self::give_peak_fits`]); where it does not, nothing is given and the answer is zero.
    ///
    /// # Errors
    /// A device that refuses a wait, a copy, a row or an unmap, or a table refusal.
    pub fn spill_seat_on_word<H: RoomHost>(
        host: &mut H,
        seat: usize,
        blocks: usize,
    ) -> Result<usize, H::Error> {
        // **every lane of the seat** (`SeatLanes::lane_regions`; one lane: the seat's region) is asked for a pin
        let lanes: Vec<usize> = host
            .pool_mut()
            .lanes
            .lane_regions(seat)
            .into_iter()
            .map(|(region, _)| region)
            .collect();
        {
            let pool = host.pool_mut();
            if pool.extents.is_none()
                || !pool.table.has_store()
                || blocks == 0
                || lanes.iter().any(|&region| pool.kv_use.is_pinned(region))
            {
                return Ok(0);
            }
        }
        if host.holds_seat(seat) {
            return Ok(0);
        }
        let (prefix, rule) = device_facts(host);
        // **on a table that promises from the card the word spills a seat's full lanes, its rings stay on the card**
        // (ADR-0069 amendment of 2026-12-08, the spill word on ring lanes; AMD's Gemma 4 pool): a ring is bounded (81
        // blocks a 31B ring at the prompt word) and its whole window is read at every step; its full lanes, the bulk of
        // a long context, give the room. A seat whose full lanes hold a promise of the card alone gives nothing: no
        // store slot was counted as its room (`BlockTable::promised_from_the_card_alone`); an idle seat and a seat
        // promised past the card give. **Every other pool's word visits every lane** (NVIDIA's ring pools), the table
        // skipping a live ring as before, so an idle seat's rings spill with it
        let regions: Vec<usize> = {
            let pool = host.pool_mut();
            let rings = pool.lanes.lanes() > 1 && pool.table.promises_from_the_card();
            (0..pool.lanes.lanes())
                .filter(|&lane| !rings || pool.lanes.window(lane).is_none())
                .map(|lane| pool.lanes.region(seat, lane))
                .collect()
        };
        if regions
            .iter()
            .any(|&region| host.pool_mut().table.promised_from_the_card_alone(region))
        {
            eprintln!("{prefix} spill_seat seat={seat} moved=0 reason=promised-from-the-card");
            return Ok(0);
        }
        // **beside a chained pass nothing moves** (as for every relocation): the chained step reads
        // rows and blocks the spill would rewrite, and its pick is the host's to collect. The host
        // asks again at its next round boundary; under `--speculation off` a seat chains every
        // step, so the word is answered at the boundary where the chain is collected (named here
        // when it is not)
        let (chained, keep) = {
            let (_, device) = host.spill_parts();
            (
                device.compute().in_flight().chained,
                device.constants().keep_tail_blocks(),
            )
        };
        if chained > 0 {
            eprintln!("{prefix} spill_seat seat={seat} moved=0 reason=chained-pass-in-flight");
            return Ok(0);
        }
        let whole = host.whole_on_one_card();
        let rewinds = host.seats_rewind();
        let (shares, live, spillable) = {
            let (pool, device) = host.spill_parts();
            let shares = pool.shares_one_card(device.arena().account(), whole);
            let live = regions
                .iter()
                .any(|&region| pool.granted.get(region).is_some_and(|granted| *granted > 0));
            // **each region below its own keep tail, an idle seat's whole for another account where seats rewind**
            // (ADR-0069 amendment of 2026-12-08, the spill word in extents, [`spill_word_keep`]): the anchor seat, never
            // cut, gives its last extent so; a seat that cannot rewind keeps its tail on the card, relocated there by an
            // aim at whole extents
            let keep = spill_word_keep(keep, shares, live, rewinds);
            let mut below = Vec::with_capacity(regions.len());
            for &region in &regions {
                let held = pool.table.held(region).map_err(table_error::<H>)?;
                if held > keep {
                    below.push((region, held - keep));
                }
            }
            if below.is_empty() {
                return Ok(0);
            }
            // the blocks a spill below the keep tail could move: the seat's own card blocks, never
            // its store blocks or a block another row maps
            let spillable = if shares && live {
                pool.table.spillable(&below).map_err(table_error::<H>)?
            } else {
                0
            };
            (shares, live, (below, spillable))
        };
        if shares
            && live
            && !host
                .pool_mut()
                .spill_could_empty_an_extent(spillable.1.min(blocks))
        {
            eprintln!("{prefix} spill_seat seat={seat} moved=0 reason=live-seat-frees-no-extent");
            return Ok(0);
        }
        host.settle_ahead();
        // **what another account can take is what this one neither maps nor holds ahead**: a record
        // given back that the promised seats' hold takes again at once is no room for anyone else
        let readings = |host: &mut H| {
            let (_, device) = host.spill_parts();
            device
                .arena()
                .account()
                .map_or((0, 0), |account| (account.own_mapped(), account.promised()))
        };
        let (mapped_before, promised_before) = readings(host);
        let before = host.pool_mut().kv_use.spilled;
        // **beside another account a device that gives in place is answered whole extents** (ADR-0069 amendment of
        // 2026-12-08, the spill word in extents): the word empties the top extents the ask rounds up to, relocating on
        // the card what one row alone maps unfrozen there where the free blocks below hold it (a copy on the card, the
        // cheaper road) and spilling the seat's other blocks there, frozen ones with their handles; the seat's oldest
        // blocks are asked only where no such aim stands (another holder's block in those extents)
        let aim = if shares && rule == GiveRule::InPlace {
            let aim = host
                .pool_mut()
                .aim_at_whole_extents(&spillable.0, blocks)
                .map_err(table_error::<H>)?;
            // **the plan stands before any block moves** (the coordinator's word of 2026-12-08: a spill that gives no
            // room costs the link and the store for nothing): an aim whose give-back cannot run (a pass in flight
            // keeps every block where it is, an import's chain holds a block past its boundary) is no aim, and with
            // no aim no extent empties, so nothing moves and the word answers 0 at once
            let planned = aim;
            let aim = aim.filter(|aim| Self::aim_can_give(host, aim));
            if aim.is_none() {
                let pool = host.pool_mut();
                // (what the top extent holds, for the reader: why not even one extent empties)
                let top = pool.extents.and_then(|extents| {
                    let held = extents.extents_for(pool.table.held_extent());
                    pool.table
                        .blocks_past(extents.limit(held.saturating_sub(1)), &spillable.0)
                        .ok()
                });
                let (held, backed, extent_blocks) = pool.extents.map_or((0, 0, 0), |extents| {
                    (
                        extents.extents_for(pool.table.held_extent()),
                        extents.backed,
                        extents.extent_blocks,
                    )
                });
                eprintln!(
                    "{prefix} spill_seat seat={seat} moved=0 reason=no-extent-empties asked={blocks} aim={} \
                     held_extents={held} backed={backed} extent_blocks={extent_blocks} in_use={} store_free={} top={top:?}",
                    if planned.is_some() {
                        "cannot-give"
                    } else {
                        "none"
                    },
                    pool.table.blocks_in_use(),
                    pool.table
                        .store_slots()
                        .saturating_sub(pool.table.store_held()),
                );
                return Ok(0);
            }
            aim
        } else {
            None
        };
        let relocate = aim.map_or(0, |aim| aim.relocate);
        match aim {
            Some(aim) => {
                host.pool_mut().table.spill_from(aim.boundary);
                // (a refusal after the table moved is torn by [`Self::spill_seats`] itself)
                let spilled = if aim.spill > 0 {
                    Self::spill_seats(host, &spillable.0, aim.spill)
                } else {
                    Ok(())
                };
                host.pool_mut().table.spill_from(0);
                spilled?;
                // the seat's oldest blocks below, whose card blocks the relocations past the boundary land on (every
                // block of the seat past it has spilled, so its oldest left lie below)
                if aim.spill_below > 0 {
                    Self::spill_seats(host, &spillable.0, aim.spill_below)?;
                }
            }
            None => {
                let count = host.pool_mut().room_spill_blocks(blocks, rule);
                Self::spill_seats(host, &spillable.0, count)?;
            }
        }
        let moved = usize::try_from(host.pool_mut().kv_use.spilled - before).unwrap_or(usize::MAX);
        if (moved == 0 && aim.is_none()) || !shares {
            return Ok(moved);
        }
        let fits = {
            let (pool, device) = host.spill_parts();
            pool.give_peak_fits(device.arena().account(), rule)
        };
        if !fits {
            // a re-cut whose new buffers the room cannot hold beside the old ones gives nothing
            eprintln!(
                "{prefix} spill_seat seat={seat} moved={moved} answered=0 \
                 reason=recut-peak-does-not-fit"
            );
            return Ok(0);
        }
        // (the spill has landed whole here: a give-back's refusal is answered as it is, and a cut
        // that fails after its own block moves is torn by the relocation itself)
        let (relocated, given) = Self::give_back_after_a_spill(host, moved, relocate)?;
        let (mapped_after, promised_after) = readings(host);
        let (given_bytes, charge) = {
            let (pool, device) = host.spill_parts();
            let account = device.arena().account();
            let extent_blocks = pool.extents.map_or(1, |extents| extents.extent_blocks);
            let charge = pool.block_charge(account);
            (
                spill_room_bytes(
                    (given as u64).saturating_mul((extent_blocks as u64).saturating_mul(charge)),
                    mapped_before.saturating_sub(mapped_after),
                    promised_after.saturating_sub(promised_before),
                ),
                charge,
            )
        };
        // (a relocation alone gives room too: its blocks count as the spill's; the word never answers past its ask, a bound
        // the host fences on, though an aim at whole extents may move more)
        let answered = spill_answer(moved + relocated, given_bytes, charge, blocks);
        eprintln!(
            "{prefix} spill_seat seat={seat} moved={moved} relocated={relocated} \
             extents_given={given} given_bytes={given_bytes} answered={answered}"
        );
        Ok(answered)
    }

    /// **Whether the give-back after an aimed spill can empty what `aim` plans** ([`Self::spill_seat_on_word`]): the
    /// compaction runs only at rest (no chained pass, draft run ahead or verify waiting for its commit), so an aim that
    /// moves a block needs it, and a block an import's chain has planned (`chain_blocks`) stays where it is, so none may
    /// lie past the aim's boundary.
    fn aim_can_give<H: RoomHost>(host: &mut H, aim: &ExtentAim) -> bool {
        let moves = aim.spill + aim.spill_below + aim.relocate > 0;
        let chain = host.chain_blocks();
        let (pool, device) = host.spill_parts();
        let held = pool.table.held_extent();
        let at_rest = device.compute().in_flight().at_rest();
        (!moves || at_rest)
            && !chain
                .iter()
                .any(|&block| (aim.boundary..held).contains(&(block as usize)))
    }

    /// **The pool's shared tail given back after a spill on the host's word** (ABI 56, for another
    /// account): the spare records and rings, then the top extents no block is held in or promised
    /// from, after one bounded compaction (at most [`spill_compaction_bound`] block moves), the
    /// hold stated again, the compaction's bound raised to `relocate` (the relocations a spill aimed at whole extents
    /// counted on, [`Self::aim_at_whole_extents`]). `(blocks relocated, extents given back)`.
    ///
    /// # Errors
    /// A device that refuses a wait, a copy or an unmap.
    pub fn give_back_after_a_spill<H: RoomHost>(
        host: &mut H,
        moved: usize,
        relocate: usize,
    ) -> Result<(usize, usize), H::Error> {
        host.give_back_spare_records()?;
        let chain = host.chain_blocks();
        let whole = host.whole_on_one_card();
        let answer = {
            let (pool, mut device) = host.spill_parts();
            let extent_blocks = pool.extents.map_or(1, |extents| extents.extent_blocks);
            let reach = (pool.spill_jobs.card_reach(), whole);
            let (arena, compute, queue) = device.split_mut();
            pool.give_back_unneeded_extents(
                &mut Paired::new(arena, compute),
                queue,
                Some(spill_compaction_bound(moved, extent_blocks).max(relocate)),
                &chain,
                reach,
            )?
        };
        // a smaller hold, or the same, always fits
        let _ = host.hold_promised_records();
        Ok(answer)
    }
}
