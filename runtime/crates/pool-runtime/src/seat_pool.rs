// =============================================================================
// File: seat_pool.rs
// Description: The shared seat and key/value pool (ADR-0069 step 2b-2): the block table, how the pool is backed in extents of the device's one budget, the seats' recency and promises, and the roads that back extents and give them back over the device's PoolArena and ComputeOrder; the pool's readings of the budget (an extent's and a block's charge, the free blocks a promise sees, the keep tails against the card, the hold of the promised records) and the claim refusals, each built as AMD builds it today.
// Example: let backed = seat_pool::back_kv(&mut engine, blocks)?;
// =============================================================================

//! **What moved here** (slice 2b-2 of `evidence/TF-P02-104/adr0069-step2b-plan-20261119.md`): the
//! pool's state (the block table, the extents backed, the seats' recency and pins, the positions
//! each seat's last promise was granted, the account's cap, the next import's card blocks) and the
//! two roads that move the pool's backing: [`back_kv`], which maps extents until the table may hand
//! out a count of blocks, and [`SeatPool::give_back_kv_past`], which unmaps the top extents no block
//! is held in. Both drive the device through [`PoolArena`] (and [`ComputeOrder::quiesce`] before an
//! unmap), and every figure they read of the budget is the account's ([`Account`]).
//!
//! **Byte for byte AMD's.** Each road is the statement sequence of AMD's `kv_budget.rs` before the
//! move: the same extents mapped in the same order, the records given back once an arena when the
//! budget is out, the same extent given back whole on a second refusal, the same limits written
//! into the table, the same refusal sentences. What changed is only where the calls go: a
//! device's arena call in place of AMD's `SlotArena` loop, so another backend's arenas run the same
//! road.
//!
//! **The device settles its own grants** (the plan §3.1 item 3): an extent's slots are mapped
//! against grants the device takes and settles itself, so the manager reserves nothing whole first
//! (the shape's risk 10 is not taken) and AMD's failure path, one grant a slot, stays as it is.
//!
//! **The scratch block** ([`crate::ArenaGeometry::scratch_block`], the 3090's A3): the device maps the
//! block itself at the cut (its whole granules, in every arena), not its extent. Every extent that holds a
//! byte of it (one, or two where the block crosses an extent's edge: `crate::device::scratch_extents_of`)
//! is backed in its turn like any other, draws its charge less the block's granules the first time
//! ([`SeatPool::extent_draw`]), and from then on is never given back by [`SeatPool::give_back_kv_past`] and
//! never unmapped by a short backing, so backing it again draws nothing. AMD's arenas have none.
//!
//! **A device whose arenas move** ([`crate::DeviceCaps::arenas_move`], slice 2b-A: the Apple GPU,
//! which re-cuts an arena's buffer at every map and unmap): the manager keeps no device address
//! across a map, an unmap or a cut (it reads only each arena's extent bytes and scratch block of
//! the geometry, never a base), and before every map and every unmap it settles the card's copy
//! jobs and quiesces the compute order ([`recut_wait`], [`PoolHost::recut_wait`]); a range is asked
//! once, and a refusal for the whole range keeps nothing. A device that maps ahead of the range
//! says how far ([`crate::ExtentsMapped::mapped_to`]), and the pool keeps that margin above what
//! it holds at an ordinary trim ([`SeatPool::ahead`]) and gives it back on every room road. On AMD,
//! NVIDIA and the CPU nothing of this runs: their arenas stay where they are and nothing is mapped
//! ahead, so `ahead` is always zero.
//!
//! **Still the engine's**, each with the slice that moves it: the spill and fill jobs' roads moved
//! in 2b-3b's 3b-2 ([`crate::spill_roads`]; the give-back still reads their card reach as an
//! argument), the synchronous room road and pins (3b-3), relocation,
//! the trims and the import room (2b-4), the record pools (step 4, through [`RecordDemand`]).
//! The fields AMD's roads still write until then are public.

use crate::device::{
    ComputeOrder, Cut, CutDone, CutError, ExtentRoom, ExtentStep, MapOutcome, PoolArena, PoolCut,
    Short,
};
use crate::place::ArenaGeometry;
use crate::refusal::PoolRefusal;
use crate::spill_jobs::SpillJobs;
use crate::views::{MoveHolds, RecordDemand};
use tenta_cache::CapacityRefusal;
use tenta_cache::device_ledger::Account;
use tenta_cache::kv_extents::{
    ExtentConstants, KvExtents, extents_for_bytes, held_short, promise_room, reach_shortfall,
};
use tenta_cache::kv_table::KvTable;
use tenta_cache::kv_use::KvUse;
use tenta_cache::one_budget::{ShortOf, Shortfall};

/// **One model's seat and key/value pool on one card**: the block table and how it is backed.
pub struct SeatPool {
    /// **The block table** the rows' addresses come from (a grid card's slices too).
    pub table: KvTable,
    /// **How the pool is backed under the one byte budget** (extents of every arena, mapped as
    /// promises want them), `None` where the pool is cut at its size.
    pub extents: Option<KvExtents>,
    /// **When each seat was last mapped, its pin, and the spill counters** (the host tier's plain
    /// LRU).
    pub kv_use: KvUse,
    /// **The positions each seat's last granted promise named**, zero for none.
    pub granted: Vec<usize>,
    /// **A seat's lanes over the table** (ADR-0069 amendment of 2026-12-05, [`crate::SeatLanes`]): one unwindowed lane
    /// a region from the cut, so a seat is its region; a backend that lays its pool out by a model's lanes sets its own
    /// ([`Self::lay_lanes`]), and every promise, mapping, cut and release of a seat's lanes then goes through them.
    pub lanes: crate::SeatLanes,
    /// **The cap on this pool's account of its card's ledger** (ABI 52), where the cut applied one.
    pub account_cap: Option<u64>,
    /// **The card blocks the next import may take at most** under a host store, set for every card
    /// of a group before the import maps.
    pub import_card_cap: Option<usize>,
    /// **The spill and fill jobs in flight on the card's copy queue, and their counters** since the
    /// cut (ADR-0069 slice 2b-3b: the roads that start, land and commit them are
    /// [`crate::spill_roads`]'s); empty on a pool whose spills are not jobs.
    pub spill_jobs: SpillJobs,
    /// **Each arena's bytes of one extent**, in the device's arena order (zero for an arena cut at
    /// its size): the 3090's per-arena extents, so no single extent size is assumed. Read once at
    /// the cut: a pool's arenas are fixed after [`SeatPool::cut`] (AMD cuts them in its engine's
    /// constructor and never replaces them).
    arena_extent_bytes: Vec<u64>,
    /// **The extents holding a byte of the scratch block** (`crate::device::scratch_extents_of`);
    /// `None` without one.
    scratch_extents: Option<std::ops::RangeInclusive<u32>>,
    /// **Each arena's scratch block, `(first byte, bytes)`**, in the order of [`Self::arena_extent_bytes`]: the
    /// bytes the device maps at the cut, which a backing of their extent does not draw again
    /// ([`Self::extent_draw`]).
    arena_scratch: Vec<Option<(u64, u64)>>,
    /// **The most extents this pool's own backing ever had backed** (zero at the cut): an extent below it
    /// that holds the scratch block was mapped whole then and is never given back, so backing it again
    /// draws nothing.
    backed_high: usize,
    /// **The extents the last growth mapped past the range it asked** (ADR-0069 2b-A, the Apple's
    /// ask 3: [`crate::ExtentsMapped::mapped_to`] less the range's end), at most the arenas' bound:
    /// the margin an ordinary trim keeps above what the seats hold ([`Self::give_back_kv_past`]'s
    /// floor is `extents_for(held) + ahead`, recomputed at every trim), zero again on every room
    /// road. Always zero on a device that maps in place (AMD, NVIDIA).
    ahead: usize,
    /// **The card blocks committed for the host's words that wait for a re-cut to give their memory
    /// back** (the design's section 8 point 2; [`crate::GiveRule::ReCut`] alone): added at a
    /// commit of a job whose cause leaves for the host, taken off by every cut that gives extents
    /// back. Always zero on a device that unmaps in place.
    recut_owed: usize,
    /// **The seats of the step this word makes** (ADR-0069 amendment of 2026-11-23, decision 4):
    /// every seat a device named to [`SeatPool::rise_before_step`] since the word's settle. No road
    /// plans a sink of one, whichever member's room asks; [`SeatPool::settle`] forgets them at the
    /// next word's start. Always empty on a table without deep slots.
    pub(crate) step_seats: Vec<usize>,
    /// **The seats whose rise is still owed its step** ([`SeatPool::rise_before_step`]): a seat
    /// asked a rise with a block deep, until a settle finds that a pass of it ran
    /// ([`SeatPool::note_stepped`]) or that it holds no block (released, cancelled, swapped or
    /// preempted out), or until it is the staged seat. A rise refused for room keeps it: the seat
    /// still waits to step (AMD's card run of 2026-12-03 rose and sank 34 blocks 34,000 times in
    /// 120 s where the refusal took it off).
    /// [`SeatPool::sink_ahead`] never takes one, so the settle that commits a rise does not sink
    /// the slots it raised, and a seat found whole while another member of its pass still rises
    /// keeps its slots through the refused passes (AMD's card run of 2026-12-03, a rise and a sink
    /// of the same 34 blocks word after word). Always empty on a table without deep slots.
    pub(crate) rising_seats: Vec<usize>,
    /// **The seats of the passes that ran since the word's settle** ([`SeatPool::note_stepped`]):
    /// the next settle takes them off [`Self::rising_seats`].
    pub(crate) stepped_seats: Vec<usize>,
    /// **Each region's push-out**: the seat whose promise an idle seat's blocks were pushed out for
    /// ([`SeatPool::push_out_idle_seats`]), `None` for none; the fill-back leaves the region's store blocks while that
    /// seat still holds a promise.
    pub(crate) pushed_out: Vec<Option<usize>>,
    /// **The group's rule of one map** (slice 2b-6, decided change b): the most extents each kind
    /// of backing may reach on this rank while its group runs one word ([`crate::GroupCaps`]),
    /// `None` for a pool that is no rank of a group, or between a group's words.
    pub group_caps: Option<crate::GroupCaps>,
    /// **The card bytes a stored block keeps** (ADR-0069 amendment of 2026-12-13, [`crate::StoredHold`]): none at the
    /// cut; a device whose stored blocks keep a part on the card states it once.
    pub(crate) stored_hold: crate::StoredHold,
}

/// **What a backing did** ([`back_kv`], [`back_kv_past_records`]; ADR-0069 2b-A, ask 7): the
/// refusal that ended it is kept, so a claim refused after it can carry it
/// ([`mapping_refusal_of`]'s `short`).
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Backing {
    /// The table may hand out the blocks asked (a pool cut at its size holds them already).
    Backed,
    /// **The backing ended short**: the refusal of the arena that ended it, or on a budget dry past
    /// the promised seats' records, the ledger's figure of one more extent
    /// ([`back_kv_past_records`]). Nothing past what was held stays mapped.
    Short(Short),
    /// **The pool's bound**: the blocks asked are past what the pool can ever hand out, whether at
    /// its block bound (`KvExtents::pool_blocks`, with extents past it left unbacked) or with every
    /// extent backed. No backing serves them, and nothing given back would.
    AtExtentBound,
}

/// **What a refused claim's seat and pool stand at** ([`mapping_refusal_of`]): the blocks the seat
/// holds, the most blocks the pool could ever hand out (`None` where no bound holds: a host store
/// takes what the card cannot), and the blocks spills in flight will free (`landing`, no shortfall
/// for the host's room road to cut).
#[derive(Clone, Copy, Debug)]
pub struct ClaimRoom {
    pub held: usize,
    pub most: Option<usize>,
    pub landing: usize,
}

/// **The answer to a claim the block table refused**, from the refusal, where the seat and the pool
/// stand, and the budget's bytes of a count of blocks:
///
/// * a claim of more blocks in all than the pool could ever hand out (`ClaimRoom::most`) is the
///   caller's ([`PoolRefusal::NeverHolds`]): an ordinary `BUSY` would have the host wait out the
///   drain bound for it;
/// * any other `CapacityRefusal::PoolExhausted` is [`PoolRefusal::RoomShort`], `bytes_short` the
///   budget's bytes of the blocks short past what spills in flight free (zero on a pool cut in
///   seats), saturating, carrying `short`: what ended the step's last backing
///   ([`Backing::Short`]), `None` where no backing was asked or the caller drops it (the sentence
///   is the same either way);
/// * every other refusal (a position past the window, a region outside the cache) the block
///   table's own, answered as `Err`.
///
/// # Errors
/// The block table's own refusal, when it is not the pool's room.
pub fn mapping_refusal_of(
    seat: usize,
    reach: usize,
    refusal: CapacityRefusal,
    room: ClaimRoom,
    bytes_of: impl Fn(usize) -> Option<u64>,
    short: Option<Short>,
) -> Result<PoolRefusal, CapacityRefusal> {
    let CapacityRefusal::PoolExhausted { wanted, free } = refusal else {
        return Err(refusal);
    };
    let ClaimRoom {
        held,
        most,
        landing,
    } = room;
    let total = held.saturating_add(wanted);
    if let Some(most) = most.filter(|most| total > *most) {
        return Ok(PoolRefusal::NeverHolds {
            detail: format!(
                "seat {seat}'s claim through {reach} needs {total} blocks in all and the pool can \
                 never hand out more than {most}"
            ),
        });
    }
    let bytes_short = bytes_of(wanted.saturating_sub(free).saturating_sub(landing)).unwrap_or(0);
    Ok(PoolRefusal::room_short(
        format_args!(
            "pool_room_short: seat {seat}'s step through {reach} needs {wanted} blocks and the \
             pool lets it map {free} now landing={landing}"
        ),
        bytes_short,
        short,
    ))
}

/// **The budget's free bytes for this pool now**: what a grant to it may take (the card's free
/// bytes less the other workspaces' holds ahead, within its cap), zero for a pool cut at its size.
#[must_use]
pub fn budget_free(account: Option<&Account>) -> u64 {
    account.map_or(0, |account| {
        account.reach().saturating_sub(account.own_mapped())
    })
}

impl SeatPool {
    /// **The pool as the cut leaves it**: its table, its extents (none mapped yet), `seats` ids of
    /// recency and promises, the account's cap, and the device's arenas, whose extents' bytes and
    /// scratch block the backing reads.
    #[must_use]
    pub fn cut(
        table: KvTable,
        extents: Option<KvExtents>,
        seats: usize,
        account_cap: Option<u64>,
        arenas: &[ArenaGeometry],
    ) -> Self {
        let lanes = crate::SeatLanes::one(seats, table_block_positions(&table));
        Self {
            table,
            extents,
            kv_use: KvUse::new(seats),
            granted: vec![0; seats],
            lanes,
            account_cap,
            import_card_cap: None,
            spill_jobs: SpillJobs::default(),
            arena_extent_bytes: arenas.iter().map(|arena| arena.extent_bytes).collect(),
            scratch_extents: crate::device::scratch_extents_of(arenas),
            arena_scratch: arenas
                .iter()
                .map(|arena| {
                    let start = u64::from(arena.scratch_block?).checked_mul(arena.block_bytes)?;
                    Some((start, arena.block_bytes))
                })
                .collect(),
            // nothing the cut hands over counts: only a backing of this pool's own is known to have
            // mapped the scratch block's extent whole (a count too low prices it at its draw again)
            backed_high: 0,
            ahead: 0,
            recut_owed: 0,
            step_seats: Vec::new(),
            rising_seats: Vec::new(),
            stepped_seats: Vec::new(),
            pushed_out: vec![None; seats],
            group_caps: None,
            stored_hold: crate::StoredHold::default(),
        }
    }

    /// **Lays the pool out by `lanes`** (a model's lanes, ADR-0069 amendment of 2026-12-05): refused, with nothing
    /// changed, where the lanes' regions are not the pool's seats as cut (a seat of `L` lanes is `L` regions of it).
    ///
    /// # Errors
    /// Lanes cut for another count of regions.
    pub fn lay_lanes(&mut self, lanes: crate::SeatLanes) -> Result<(), String> {
        if lanes.regions() != self.granted.len() {
            return Err(format!(
                "lanes of {} regions over a pool cut for {}",
                lanes.regions(),
                self.granted.len()
            ));
        }
        self.lanes = lanes;
        Ok(())
    }

    /// **The blocks committed for the host that a re-cut still owes** ([`Self::leaving_blocks`]).
    #[must_use]
    pub const fn recut_owed(&self) -> usize {
        self.recut_owed
    }

    /// **`blocks` committed for the host's words wait for a re-cut** to give their memory back.
    pub const fn owe_a_recut(&mut self, blocks: usize) {
        self.recut_owed = self.recut_owed.saturating_add(blocks);
    }

    /// **The extents the last growth mapped past the range it asked**, which an ordinary trim keeps
    /// above what the seats hold (zero on a device that maps in place).
    #[must_use]
    pub const fn ahead(&self) -> usize {
        self.ahead
    }

    /// **Gives the growth's margin up** (a room road: room for another seat, another workspace of
    /// the card, or this pool's own shortfall), so the next give-back keeps no extent for it. The
    /// next growth sets it again.
    pub const fn clear_ahead(&mut self) {
        self.ahead = 0;
    }

    /// **What backing one more extent of every arena takes from the budget**: each arena's extent in
    /// whole granules of the account (one byte where the pool has no account), as the budget grants
    /// a map.
    #[must_use]
    pub fn extent_charge(&self, account: Option<&Account>) -> u64 {
        let granule = account.map_or(1, |account| account.granule().max(1));
        self.arena_extent_bytes
            .iter()
            .map(|bytes| bytes.div_ceil(granule) * granule)
            .sum()
    }

    /// **What backing extent `index` draws from the budget now**: [`Self::extent_charge`], but for an extent
    /// that holds a byte of the scratch block (`crate::device::scratch_extents_of`)
    ///
    /// - nothing, where the pool has backed it before ([`Self::backed_high`]): it is never given back, so its
    ///   bytes are the account's since;
    /// - else the charge less the granules the cut mapped for the block itself, in every arena (the device
    ///   maps the scratch block alone at the cut, NVIDIA's `pool_buffer`; the rest of its extent is mapped by
    ///   the backing that first reaches it).
    #[must_use]
    pub fn extent_draw(&self, account: Option<&Account>, index: usize) -> u64 {
        let charge = self.extent_charge(account);
        if !crate::device::holds_scratch(self.scratch_extents.as_ref(), extent_index(index)) {
            return charge;
        }
        if index < self.backed_high {
            return 0;
        }
        let granule = account.map_or(1, |account| account.granule().max(1));
        let at = index as u64;
        let premapped: u64 = self
            .arena_extent_bytes
            .iter()
            .zip(&self.arena_scratch)
            .map(|(extent, scratch)| {
                let Some((start, bytes)) = *scratch else {
                    return 0;
                };
                // the block's whole granules, and what of them lies in this extent
                let first = start / granule * granule;
                let end = start.saturating_add(bytes).div_ceil(granule) * granule;
                let (low, high) = (at.saturating_mul(*extent), (at + 1).saturating_mul(*extent));
                end.min(high).saturating_sub(first.max(low))
            })
            .sum();
        charge.saturating_sub(premapped)
    }

    /// **The scratch block's extents among the pool's next `reach`**, first and last index, `None` where none
    /// lies there.
    fn scratch_ahead(&self, reach: usize) -> Option<(usize, usize)> {
        let (extents, scratch) = (self.extents?, self.scratch_extents.as_ref()?);
        let first = (*scratch.start() as usize).max(extents.backed);
        let last =
            (*scratch.end() as usize).min(extents.backed.saturating_add(reach).checked_sub(1)?);
        (first <= last).then_some((first, last))
    }

    /// **How many more extents `spare` bytes of the budget back**, in order from the first one not backed, at
    /// most the pool's range: each at what it draws ([`Self::extent_draw`]: a charge, less for the scratch
    /// block's), a backing mapping them in order. Zero for a pool cut at its size.
    ///
    /// The 3090's finding of 2026-11-26: with every extent priced at a charge, the last extent of a pool (the
    /// scratch block's, 8 of its 32 MiB mapped since the cut) was not backed by a budget with 30 MiB free, and
    /// a promise was refused 72 blocks the budget held.
    #[must_use]
    pub fn extents_a_spare_backs(&self, account: Option<&Account>, spare: u64) -> usize {
        let Some(extents) = self.extents else {
            return 0;
        };
        let room = extents.extents.saturating_sub(extents.backed);
        let charge = self.extent_charge(account).max(1);
        let mut left = spare;
        // `count` extents at a charge each, as many as `left` pays
        let mut at_a_charge = |count: usize| {
            let paid = count.min(usize::try_from(left / charge).unwrap_or(usize::MAX));
            left -= paid as u64 * charge;
            paid
        };
        let Some((first, last)) = self.scratch_ahead(room) else {
            return at_a_charge(room);
        };
        let below = first - extents.backed;
        let mut more = at_a_charge(below);
        if more < below {
            return more;
        }
        for index in first..=last {
            let draw = self.extent_draw(account, index);
            if left < draw {
                return more;
            }
            left -= draw;
            more += 1;
        }
        more + (room - more).min(usize::try_from(left / charge).unwrap_or(usize::MAX))
    }

    /// **What backing the next `count` extents draws from the budget**: each extent's own draw
    /// ([`Self::extent_draw`]).
    #[must_use]
    pub fn more_extents_charge(&self, account: Option<&Account>, count: usize) -> u64 {
        let charge = self.extent_charge(account);
        let Some((first, last)) = self.scratch_ahead(count) else {
            return (count as u64).saturating_mul(charge);
        };
        let scratch = last - first + 1;
        ((count - scratch) as u64)
            .saturating_mul(charge)
            .saturating_add(
                (first..=last)
                    .map(|index| self.extent_draw(account, index))
                    .sum(),
            )
    }

    /// **How many backed extents a cut down to `keep` gives back**: the backed extents from `keep` up, the ones
    /// that hold a byte of the scratch block left out (a cut keeps them mapped wherever they sit:
    /// [`Self::give_floor`], [`crate::cut_in_place`]). Zero for a pool cut at its size and for `keep` at or
    /// past the backed count. What a device names as givable where it prices a shortfall beside its backed
    /// extents (NVIDIA's record shortfall, 2026-11-26: it counted the scratch block's extent among them).
    #[must_use]
    pub fn extents_a_cut_unmaps(&self, keep: usize) -> usize {
        let Some(extents) = self.extents else {
            return 0;
        };
        (keep..extents.backed)
            .filter(|index| {
                !crate::device::holds_scratch(self.scratch_extents.as_ref(), extent_index(*index))
            })
            .count()
    }

    /// **Notes the extents backed now** in the most ever backed ([`Self::backed_high`]): asked wherever a
    /// backing writes the pool's extents back.
    pub(crate) fn note_backed(&mut self) {
        if let Some(extents) = self.extents {
            self.backed_high = self.backed_high.max(extents.backed);
        }
    }

    /// **The bytes one block takes of the budget over every arena**, at least one.
    #[must_use]
    pub fn block_charge(&self, account: Option<&Account>) -> u64 {
        let blocks = self
            .extents
            .map_or(1, |extents| extents.extent_blocks.max(1));
        (self.extent_charge(account) / blocks as u64).max(1)
    }

    /// **The bytes of the account `blocks` more blocks take**: the whole extents of every arena that
    /// back them, `None` for a pool cut at its size. What a refusal names a shortfall in.
    #[must_use]
    pub fn bytes_for_blocks(&self, blocks: usize, account: Option<&Account>) -> Option<u64> {
        let extents = self.extents?;
        Some(
            (blocks.div_ceil(extents.extent_blocks.max(1)) as u64)
                .saturating_mul(self.extent_charge(account)),
        )
    }

    /// **The most blocks this pool's account could ever hand out**: the whole extents its reach
    /// (`P_effective`, or the cap below it) pays for, at most the pool's range, less the slack a
    /// kernel reads past the last; `None` where the pool is cut at its size.
    #[must_use]
    pub fn reach_blocks(&self, account: Option<&Account>) -> Option<usize> {
        let extents = self.extents?;
        let account = account?;
        Some(crate::blocks_paid(
            &extents,
            self.capped(account.p_effective()),
            0,
            self.extent_charge(Some(account)),
        ))
    }

    /// `p`, or the account's cap below it (ABI 52).
    const fn capped(&self, p: u64) -> u64 {
        match self.account_cap {
            Some(cap) if cap < p => cap,
            _ => p,
        }
    }

    /// **This card's figures of [`crate::ImportFit`] for an image of `blocks` blocks**
    /// ([`crate::import_fit`]'s rule): the budget the account may ever hold (`P`, or the cap below
    /// it), `fixed` the bytes of it the model cannot give for the image (the backend's: what it maps
    /// from `P` that no release returns, and the importing seat's own record), the blocks the rest
    /// backs within the range ([`crate::blocks_paid`]); `keep` the card tail beside the host store
    /// where the road places the image's lead there (`None`: the card must hold every block, the
    /// store counted as nothing). A pool cut at its size answers its card blocks and no budget.
    #[must_use]
    pub fn import_fit(
        &self,
        blocks: usize,
        account: Option<&Account>,
        fixed: u64,
        keep: Option<usize>,
    ) -> crate::ImportFit {
        let lead = keep.filter(|_| self.table.has_store());
        let (store_blocks, keep_blocks) =
            lead.map_or((0, 0), |keep| (self.table.store_slots(), keep.min(blocks)));
        let block_bytes = self.block_charge(account);
        let (Some(extents), Some(account)) = (self.extents, account) else {
            return crate::ImportFit {
                image_blocks: blocks,
                card_blocks: self.table.pool_blocks(),
                store_blocks,
                keep_blocks,
                budget: None,
                fixed: 0,
                block_bytes,
            };
        };
        let budget = self.capped(account.p());
        crate::ImportFit {
            image_blocks: blocks,
            card_blocks: crate::blocks_paid(
                &extents,
                budget,
                fixed,
                self.extent_charge(Some(account)),
            ),
            store_blocks,
            keep_blocks,
            budget: Some(budget),
            fixed,
            block_bytes,
        }
    }

    /// **The most blocks this card's pool could ever hand out**: [`Self::reach_blocks`] or the whole
    /// pool cut; `None` where a host store takes what the card cannot, or the table is a grid
    /// card's.
    #[must_use]
    pub fn claim_bound(&self, account: Option<&Account>) -> Option<usize> {
        if self.table.has_store() || !self.table.shares() {
            return None;
        }
        Some(
            self.reach_blocks(account)
                .unwrap_or_else(|| self.table.pool_blocks()),
        )
    }

    /// **What a pass answers for its row's mapping the block table refused**
    /// ([`mapping_refusal_of`] over where `seat` and the pool stand, `landing` the blocks spills in
    /// flight free, `short` what ended the step's last backing).
    ///
    /// # Errors
    /// The block table's own refusal, when it is not the pool's room.
    pub fn mapping_refusal(
        &self,
        seat: usize,
        reach: usize,
        refusal: CapacityRefusal,
        landing: usize,
        account: Option<&Account>,
        short: Option<Short>,
    ) -> Result<PoolRefusal, CapacityRefusal> {
        let room = ClaimRoom {
            held: self.table.held(seat).unwrap_or(0),
            most: self.claim_bound(account),
            landing,
        };
        mapping_refusal_of(
            seat,
            reach,
            refusal,
            room,
            |blocks| self.bytes_for_blocks(blocks, account),
            short,
        )
    }

    /// **Whether a reach of `seat` is short of what its mapping may take now** (the table's free
    /// card blocks no other seat was promised): the table's refusal the first pass's own mapping
    /// would answer, `None` where it holds or the table is a grid card's.
    ///
    /// # Errors
    /// The table's refusal of `seat` itself.
    pub fn reach_short(
        &self,
        seat: usize,
        reach: usize,
        constants: &ExtentConstants,
    ) -> Result<Option<CapacityRefusal>, CapacityRefusal> {
        if !self.table.shares() {
            return Ok(None);
        }
        let held = self.table.held(seat)?;
        let room = self.table.mapping_room(seat)?;
        if reach_shortfall(constants, held, reach, room).is_none() {
            return Ok(None);
        }
        Ok(Some(CapacityRefusal::PoolExhausted {
            wanted: held_short(constants, held, reach),
            free: room,
        }))
    }

    /// **The room a promise refused now really has** under the one byte budget
    /// ([`promise_room`]): the table's room less the blocks of the backed extents the seat's own
    /// records (`wanted` bytes, the account's `spare` records counted as reachable) would take back;
    /// `table_room` itself for a pool cut at its size.
    #[must_use]
    pub fn one_budget_room(
        &self,
        table_room: usize,
        account: Option<&Account>,
        wanted: u64,
        spare: u64,
    ) -> usize {
        let (Some(extents), Some(account)) = (self.extents, account) else {
            return table_room;
        };
        promise_room(
            &extents,
            table_room,
            budget_free(Some(account)) + spare,
            wanted,
            self.extent_charge(Some(account)),
        )
    }

    /// **The card's free blocks for a promise** past the promised seats' records (their drafter
    /// rings too with `optional`): the backed free blocks and the blocks the budget can still back
    /// past those records, whole extents only; the backed free blocks for a pool cut at its size.
    #[must_use]
    pub fn card_free_blocks_past<R: RecordDemand + ?Sized>(
        &self,
        account: Option<&Account>,
        records: &R,
        optional: bool,
    ) -> usize {
        self.card_free_blocks_beside(account, records.records_still_wanted(None, optional))
    }

    /// **The blocks a spill can still put in the host store**: its free slots, zero without one.
    #[must_use]
    pub fn store_room(&self) -> usize {
        self.table
            .store_slots()
            .saturating_sub(self.table.store_held())
    }

    /// **The keep-tail blocks the promised seats do not hold on the card yet, and what the card
    /// gives them without backing more**: `seat` the seat whose promise is being asked (counted as
    /// promised too), `keep` a region's keep tail (no more than the blocks it is promised), `seats`
    /// the seat id bound. A seat is read as its lane regions ([`SeatLanes::lane_regions`]; one lane's
    /// region is its seat), every lane region of every seat `0..seats` counted. `(wanted, room)`, the
    /// room the free blocks and every region's spillable card blocks below its keep tail (no seat a
    /// transfer holds), the latter no more than the store can still take: its free slots, and with
    /// deep slots behind it the slots a sink frees (`BlockTable::sinkable_store_slots`: the
    /// unpromised regions' own, within the free deep slots).
    #[must_use]
    pub fn keep_tails_against_the_card<M: MoveHolds + ?Sized>(
        &self,
        seat: Option<usize>,
        keep: usize,
        seats: usize,
        holds: &M,
    ) -> (usize, usize) {
        let regions = |seat: usize| {
            self.lanes
                .lane_regions(seat)
                .into_iter()
                .map(|(region, _)| region)
        };
        let asking: Vec<usize> = seat.map(|seat| regions(seat).collect()).unwrap_or_default();
        // every region's blocks below its keep tail, counted in one pass over the table (a move holds a seat, every
        // lane of it)
        let below: Vec<(usize, usize)> = (0..seats)
            .filter(|&seat| !holds.holds_seat(seat))
            .flat_map(regions)
            .filter_map(|region| {
                let held = self.table.held(region).unwrap_or(0);
                (held > keep).then(|| (region, held - keep))
            })
            .collect();
        let spillable = self.table.spillable(&below).unwrap_or(0);
        let mut wanted = 0;
        for region in (0..seats).flat_map(regions) {
            if asking.contains(&region)
                || self.granted.get(region).is_some_and(|granted| *granted > 0)
            {
                // a region's keep tail is no longer than its promise: a short request holds no tail it will never map
                let tail = keep.min(self.table.promised(region).unwrap_or(keep));
                let on_card = self.table.card_blocks_in_tail(region, keep).unwrap_or(0);
                wanted += tail.saturating_sub(on_card);
            }
        }
        // a sink frees the slots of unpromised regions other than the asker's, and the asker's own where it is staged
        let sinkable = asking
            .iter()
            .map(|&region| self.table.sinkable_store_slots(Some(region)))
            .max()
            .unwrap_or_else(|| self.table.sinkable_store_slots(None));
        (
            wanted,
            self.table.free_blocks() + spillable.min(self.store_room() + sinkable),
        )
    }

    /// **The shortfall of the live seats' keep tails against what the card can give** under a host
    /// store, `seat` the seat whose promise is being granted (every lane region of it,
    /// [`Self::keep_tails_against_the_card`]): `(blocks wanted, room)` where the
    /// room (the free blocks, what the budget can still back past the records the promised seats
    /// still want, the seats' spillable blocks below their tails) is short, `None` where it holds
    /// them or the pool has no store.
    #[must_use]
    pub fn store_promise_shortfall<R: RecordDemand + ?Sized, M: MoveHolds + ?Sized>(
        &self,
        seat: usize,
        account: Option<&Account>,
        (keep, seats): (usize, usize),
        records: &R,
        holds: &M,
    ) -> Option<(usize, usize)> {
        self.store_promise_past(
            seat,
            account,
            (keep, seats),
            self.with_stored_hold(records.records_still_wanted(Some(seat), false)),
            holds,
        )
    }

    /// **Whether a new live seat is promised, and whether its request drafts** (the coordinator's
    /// rule of 2026-12-12): [`Self::store_promise_shortfall`] with the seat's verify records
    /// ([`RecordDemand::verify_records_of`]), `Ok(true)` where it holds them; else the same rule
    /// without them, `Ok(false)` where the seat is promised undrafted (its texts at `T = 0` are the
    /// drafted ones, only its speed moves; the drafter's own memory is never given back), and the
    /// shortfall with them where even that is short. The budget then holds every drafting seat's
    /// shadow beside the first chunks it promised, so no verify takes the extent a seated prompt
    /// was promised (the 3090's 429s of 2026-12-12). **The records are weighed apart from the keep
    /// tails** (the series review's H1): a seat whose keep tail fits an extent already backed still
    /// drafts only where the budget's free bytes hold its records with the verify records, granules
    /// rounded as the ledger's hold rounds them, so the hold after the promise never refuses a
    /// drafting seat its shadow alone. A seat with no verify record is answered as
    /// [`Self::store_promise_shortfall`] answers it.
    ///
    /// # Errors
    /// `(blocks wanted, room)` where the promise fails undrafted too.
    pub fn store_promise_drafts<R: RecordDemand + ?Sized, M: MoveHolds + ?Sized>(
        &self,
        seat: usize,
        account: Option<&Account>,
        (keep, seats): (usize, usize),
        records: &R,
        holds: &M,
    ) -> Result<bool, (usize, usize)> {
        let wanted = self.with_stored_hold(records.records_still_wanted(Some(seat), false));
        let drafted = self.store_promise_past(seat, account, (keep, seats), wanted, holds);
        // the budget's free bytes hold `bytes` of records as the ledger's hold rounds them
        let affords = |bytes: u64| {
            account.is_none_or(|account| {
                let granule = account.granule().max(1);
                bytes.div_ceil(granule).saturating_mul(granule) <= budget_free(Some(account))
            })
        };
        if drafted.is_none() && affords(wanted) {
            return Ok(true);
        }
        let verify = records.verify_records_of(seat);
        if verify == 0 {
            return drafted.map_or(Ok(true), Err);
        }
        match self.store_promise_past(
            seat,
            account,
            (keep, seats),
            wanted.saturating_sub(verify),
            holds,
        ) {
            None => Ok(false),
            Some(short) => Err(drafted.unwrap_or(short)),
        }
    }

    /// [`Self::store_promise_shortfall`] past `wanted` record bytes.
    fn store_promise_past<M: MoveHolds + ?Sized>(
        &self,
        seat: usize,
        account: Option<&Account>,
        (keep, seats): (usize, usize),
        wanted: u64,
        holds: &M,
    ) -> Option<(usize, usize)> {
        let extents = self.extents?;
        if !self.table.has_store() {
            return None;
        }
        // the budget's free bytes past the states and shadows the promised seats still want
        let spare = budget_free(account).saturating_sub(wanted);
        let backable = extents.backed + self.extents_a_spare_backs(account, spare);
        let more = extents
            .limit(backable)
            .saturating_sub(extents.limit(extents.backed));
        let (wanted, room) = self.keep_tails_against_the_card(Some(seat), keep, seats, holds);
        let room = room + more;
        (wanted > room).then_some((wanted, room))
    }

    /// **The budget's bytes the promised seats still need before any drafter ring** under a host
    /// store: their records not backed yet, and the extents the keep-tail blocks the card cannot
    /// give them would take; zero for a pool without a store.
    #[must_use]
    pub fn seats_still_need_bytes<R: RecordDemand + ?Sized, M: MoveHolds + ?Sized>(
        &self,
        account: Option<&Account>,
        (keep, seats): (usize, usize),
        records: &R,
        holds: &M,
    ) -> u64 {
        let Some(extents) = self.extents else {
            return 0;
        };
        if !self.table.has_store() {
            return 0;
        }
        let (wanted, room) = self.keep_tails_against_the_card(None, keep, seats, holds);
        let short = wanted.saturating_sub(room);
        let extents_short = if short == 0 {
            0
        } else {
            extents
                .extents_for(self.table.block_limit() + short)
                .saturating_sub(extents.backed)
        };
        self.with_stored_hold(records.records_still_wanted(None, false))
            + self.more_extents_charge(account, extents_short)
    }

    /// **Whether a word of `positions` gives `seat`'s promise back**, whole or in part, or leaves it as
    /// it stands: the seat's granted promise names as many or more. **Such a word is granted whatever
    /// the budget lacks.** It asks for nothing, and refused it would leave standing a promise nobody
    /// needs, which every later request is weighed against: on a 3090 of 2026-12-25 sixteen finished
    /// requests kept their promises that way, and an idle server answered every request 400 for good.
    /// Only a promise that grows is refused for the room of the others.
    #[must_use]
    pub fn gives_back(&self, seat: usize, positions: usize) -> bool {
        self.granted
            .get(self.lanes.region(seat, 0))
            .is_some_and(|granted| positions <= *granted)
    }

    /// **What a promise refused for its records answers** (the blocks it wants, the room it found):
    /// `gap` is the blocks that must go before those records fit, `asked` the blocks the promise
    /// grows by, `held` what its seat holds, `limit` the pool's. The difference of the two figures is
    /// the gap, which the host closes with cached prefixes or waits for. **The want is never more than
    /// the pool leaves the seat, unless the request itself asks more**: the host reads a want past the
    /// pool as a request that never fits. A want of the room and the gap together did that on a
    /// GB10 of 2026-12-25: 29 blocks asked, 518 answered against a pool of 512, and a request that had
    /// only to wait for the running ones got a 400.
    #[must_use]
    pub fn short_of_records(asked: usize, held: usize, gap: usize, limit: usize) -> (usize, usize) {
        let gap = gap.clamp(1, limit.saturating_sub(held).max(1));
        let wanted = asked.max(gap);
        (wanted, wanted - gap)
    }

    /// **Holds ahead the records the promised seats will still map** (`Account::hold_ahead`, the
    /// hold stated whole each time); nothing for a pool cut at its size.
    ///
    /// # Errors
    /// The ledger's shortfall for a larger hold than the card's budget leaves beside the others'.
    pub fn hold_promised_records<R: RecordDemand + ?Sized>(
        &self,
        account: Option<&Account>,
        records: &R,
    ) -> Result<(), Shortfall> {
        match (self.extents, account) {
            (Some(_), Some(account)) => {
                account.hold_ahead(self.with_stored_hold(records.records_still_wanted(None, false)))
            }
            _ => Ok(()),
        }
    }

    /// **Whether another workspace draws on this pool's card budget**: a pool alone on its card has
    /// nobody to give its backed tail to.
    #[must_use]
    pub fn shares_its_card(&self, account: Option<&Account>) -> bool {
        self.extents.is_some() && account.is_some_and(Account::shared)
    }

    /// **Whether this pool shares its card's budget and is a model whole on that card**
    /// (`whole_on_one_card`: no stage of a span, no rank of a group, not sharded): the trims and the
    /// empty pool's give-back move a pool's table and backing, which a group's cards must keep
    /// alike, so only such a pool does them.
    #[must_use]
    pub fn shares_one_card(&self, account: Option<&Account>, whole_on_one_card: bool) -> bool {
        self.shares_its_card(account) && whole_on_one_card
    }

    /// **The pool's blocks and its free blocks** for its placement report: under a host store the
    /// card's blocks and the store's (a spill moves a block between the two and changes no sum), the
    /// card's part the pool the limit may reach.
    #[must_use]
    pub fn report_blocks(&self) -> (usize, usize) {
        let store = self.table.store_slots();
        let store_free = store - self.table.store_held();
        let card = match self.extents {
            Some(extents) if store > 0 => extents.pool_blocks,
            _ => self.table.pool_blocks(),
        };
        (card + store, self.table.free_blocks() + store_free)
    }

    /// **Gives back only the top extents whose bytes cover `bytes` beside the budget's free bytes**
    /// (a record or a ring that finds the budget out): at least one, never one a block is held in
    /// or promised from ([`Self::give_back_kv_past`]). A room road: the growth's margin goes too
    /// ([`Self::clear_ahead`]).
    ///
    /// # Errors
    /// The device's refusal of a wait or an unmap, or the table's of its limit.
    pub fn give_back_kv_for<D: PoolCut>(
        &mut self,
        device: &mut D,
        bytes: u64,
        spill_reach: usize,
        whole_on_one_card: bool,
    ) -> Result<usize, D::Error> {
        let Some(floor) = self.floor_for_bytes(&*device, bytes) else {
            return Ok(0);
        };
        self.give_back_kv_past(device, floor, spill_reach, whole_on_one_card)
    }

    /// **The floor [`Self::give_back_kv_for`] gives back to**, the growth's margin cleared first (a
    /// room road): [`Self::give_floor`].
    pub(crate) fn floor_for_bytes<D: PoolArena>(
        &mut self,
        device: &D,
        bytes: u64,
    ) -> Option<usize> {
        self.clear_ahead();
        self.give_floor(device, bytes)
    }

    /// **The floor a give of `bytes` cuts to**: the extents backed less the top ones whose bytes
    /// cover `bytes` beside the budget's free bytes, **counted over the extents a cut can unmap**:
    /// each extent holding a byte of the scratch block stays mapped wherever it sits
    /// ([`crate::cut_in_place`]), so the floor falls until the extents above it that a cut can
    /// unmap cover the count (NVIDIA's scratch block lies at the pool's top, in one extent or
    /// across two: a floor that counted its extent gave one extent fewer than asked, and none
    /// where one was asked, the 3090's end run of 2026-11-23). **The free bytes are the lesser of the account's
    /// and the device's own** ([`PoolArena::room_now`]: a host whose memory other processes share
    /// can hold less than its account admits, and a floor from the account alone gave back too few
    /// extents). `None` for a pool cut at its size. A device that sizes a relocation before the
    /// give ([`crate::Give::For`]) reads its boundary from this floor.
    #[must_use]
    pub fn give_floor<D: PoolArena>(&self, device: &D, bytes: u64) -> Option<usize> {
        let extents = self.extents?;
        let account = device.account();
        let free = device
            .room_now()
            .map_or(budget_free(account), |room| room.min(budget_free(account)));
        let count = extents_for_bytes(bytes.saturating_sub(free), self.extent_charge(account));
        let scratch = crate::device::scratch_extents_of(&device.geometry());
        let mut floor = extents.backed;
        let mut goes = 0;
        while floor > 0 && goes < count {
            floor -= 1;
            goes += usize::from(!crate::device::holds_scratch(
                scratch.as_ref(),
                extent_index(floor),
            ));
        }
        Some(floor)
    }

    /// **Gives back the top extents no block is held in or promised from, keeping at least `floor`
    /// backed**: the table's limit falls to the least backed boundary it admits (never below the
    /// card reach of the spills in flight, `spill_reach`, nor below the extents the held blocks
    /// need and the last growth's margin past them; the scratch block's extents are no floor, the
    /// cut keeps them mapped wherever they sit and gives back the ones below them,
    /// [`Self::ahead`]; [`Self::plan_give_back`]), and the extents past it are given back by one cut
    /// with no move ([`PoolCut::cut_to`]: the compute queue quiesced, on a device whose arenas move
    /// the copy jobs settled too, [`recut_wait`], then the extents unmapped from the top down).
    /// Beside another model of the card (`whole_on_one_card`), a pool no block is held in keeps no
    /// extent and no margin; alone it keeps the one its slack reads. Answers the extents given back.
    ///
    /// # Errors
    /// The device's refusal of a wait or an unmap, or the table's of its limit.
    pub fn give_back_kv_past<D: PoolCut>(
        &mut self,
        device: &mut D,
        floor: usize,
        spill_reach: usize,
        whole_on_one_card: bool,
    ) -> Result<usize, D::Error> {
        let Some(extents) = self.extents else {
            return Ok(0);
        };
        let Some(keep) = self.plan_give_back(&*device, floor, spill_reach, whole_on_one_card)?
        else {
            return Ok(0);
        };
        let done = device
            .cut_to(Cut {
                backed: extent_index(extents.backed),
                keep: extent_index(keep),
                moves: &[],
            })
            .map_err(CutError::into_device::<D>)?;
        self.set_backed(done);
        Ok(done.given as usize)
    }

    /// **A refused group word's give-back, to exactly where the rank stood** (a tensor group's map
    /// is all or none, ADR-0069 section 3: a map one rank refused after another backed is given
    /// back on the rank that backed): the word's growth margin goes with the word, and a pool no
    /// block is held in goes back to `floor` itself, the extent its slack would read included
    /// (nothing reads slack past no block; [`Self::give_back_kv_past`] would keep that extent and
    /// the margin, and the ranks would stay apart, the AMD end run of 2026-11-23); a pool that
    /// holds blocks keeps what they and their slack need. Answers the extents given back.
    ///
    /// # Errors
    /// The device's refusal of a wait or an unmap, or the table's of its limit.
    pub fn give_back_to_floor<D: PoolCut>(
        &mut self,
        device: &mut D,
        floor: usize,
        spill_reach: usize,
    ) -> Result<usize, D::Error> {
        let Some(extents) = self.extents else {
            return Ok(0);
        };
        self.clear_ahead();
        let held = self.table.held_extent().max(spill_reach);
        let mut keep = if held == 0 {
            0
        } else {
            extents.extents_for(held).min(extents.extents)
        }
        .max(floor);
        while keep < extents.backed && self.table.limit_blocks(extents.limit(keep)).is_err() {
            keep += 1;
        }
        if keep >= extents.backed {
            return Ok(0);
        }
        self.table
            .limit_blocks(extents.limit(keep))
            .map_err(|refusal| D::pool_refusal(PoolRefusal::Table(refusal)))?;
        let done = device
            .cut_to(Cut {
                backed: extent_index(extents.backed),
                keep: extent_index(keep),
                moves: &[],
            })
            .map_err(CutError::into_device::<D>)?;
        self.set_backed(done);
        Ok(done.given as usize)
    }

    /// **The extents a give-back keeps**, keeping at least `floor` ([`Self::give_back_kv_past`]'s
    /// rule), with the table's limit written over them; `None` where nothing goes (the limit left as
    /// it was): the blocks held (a block a spill in flight still reads, `spill_reach`, counted
    /// held), the last growth's margin past them and the floor, the least boundary at or past them
    /// the table admits; beside another workspace of the card an idle pool keeps no extent and no
    /// margin. The scratch block's extents are not a floor: the cut keeps them mapped wherever
    /// they sit ([`crate::cut_in_place`]), so the extents below them are given back.
    ///
    /// # Errors
    /// The table's refusal of its limit.
    pub fn plan_give_back<D: PoolArena>(
        &mut self,
        device: &D,
        floor: usize,
        spill_reach: usize,
        whole_on_one_card: bool,
    ) -> Result<Option<usize>, D::Error> {
        let Some(extents) = self.extents else {
            return Ok(None);
        };
        // a block a spill in flight still reads counts as held (a release may have freed it under
        // the copy)
        let held = self.table.held_extent().max(spill_reach);
        let empty_beside_another =
            held == 0 && self.shares_one_card(device.account(), whole_on_one_card);
        if empty_beside_another {
            // the shared-card rule comes first: an idle pool beside another workspace keeps no
            // extent, the growth's margin included
            self.clear_ahead();
        }
        let mut keep = if empty_beside_another {
            0
        } else {
            // the margin a growth mapped ahead, above what is held now (zero in place)
            extents
                .extents_for(held)
                .saturating_add(self.ahead)
                .min(extents.extents)
        }
        .max(floor);
        while keep < extents.backed && self.table.limit_blocks(extents.limit(keep)).is_err() {
            keep += 1;
        }
        if keep >= extents.backed {
            return Ok(None);
        }
        self.table
            .limit_blocks(extents.limit(keep))
            .map_err(|refusal| D::pool_refusal(PoolRefusal::Table(refusal)))?;
        Ok(Some(keep))
    }

    /// The extents backed after a cut answered `done`: its `backed`, and its `given` paid what a
    /// re-cut owed for their blocks (the extents it unmapped, never the scratch block's it kept).
    pub(crate) fn set_backed(&mut self, done: CutDone) {
        if let Some(extents) = self.extents.as_mut() {
            self.recut_owed = self
                .recut_owed
                .saturating_sub((done.given as usize).saturating_mul(extents.extent_blocks));
            extents.backed = done.backed as usize;
        }
    }
}

/// An extent's index as a device word asks it.
pub(crate) fn extent_index(index: usize) -> u32 {
    u32::try_from(index).unwrap_or(u32::MAX)
}

/// **What the backing needs of the engine that holds the pool**: the pool and the device's arenas
/// borrowed together, and the records' give-back between two tries of an arena, which needs the
/// whole engine (the device view is built again after it runs).
pub trait PoolHost: RecordDemand {
    /// The device's arenas, borrowed from the engine's own fields.
    type Arena<'a>: PoolArena<Error = Self::Error>
    where
        Self: 'a;

    /// The pool alone.
    fn pool_mut(&mut self) -> &mut SeatPool;

    /// **The pool and the device's arenas**, from disjoint fields of the engine.
    fn pool_and_arena(&mut self) -> (&mut SeatPool, Self::Arena<'_>);

    /// **The one wait before a re-cut, reached through the host** (asked by [`back_kv`] only on a
    /// device whose arenas move, [`crate::DeviceCaps::arenas_move`], before every map and before an
    /// unmap of what a short map left). It must be [`recut_wait`] over the engine's compute order:
    /// that order's [`ComputeOrder::settle_copy_jobs`] (the card's job table settled), then its
    /// quiesce. The same wait a give-back runs over the compute order it is handed; the host reaches
    /// it here because a backing borrows the arenas alone. **A host whose arenas never move answers
    /// `Ok(())`** (AMD): it is never asked.
    ///
    /// # Errors
    /// As [`recut_wait`].
    fn recut_wait(&mut self) -> Result<(), Self::Error>;
}

/// **The one wait before a re-cut on a device whose arenas move** ([`crate::DeviceCaps::arenas_move`]):
/// the card's copy jobs settled ([`ComputeOrder::settle_copy_jobs`]: none may stay pending, since
/// their copies name addresses the re-cut replaces), then the compute order quiesced, since a re-cut
/// copies every live block. A give-back runs it over the compute order it is handed, a backing
/// through [`PoolHost::recut_wait`], which is this over the host's compute order. Never asked on a
/// device that maps in place.
///
/// # Errors
/// As [`ComputeOrder::settle_copy_jobs`] and [`ComputeOrder::quiesce`].
pub fn recut_wait<C: ComputeOrder>(compute: &mut C) -> Result<(), C::Error> {
    compute.settle_copy_jobs()?;
    compute.quiesce()
}

/// **Backs the pool until the table may hand out `blocks` blocks** (the one byte budget's pool; a
/// pool cut at its size holds them already): more extents in every arena at once, through
/// [`PoolArena::map_extents`]; where an arena needs room the spare records are given back once
/// ([`ExtentRoom`]), and an arena that needs room again gives the extent this call began back
/// whole, with no quiesce (no row names it). The extents this call mapped before stay backed, and
/// every extent the device says it holds past them ([`crate::ExtentsMapped::mapped_to`]) is counted
/// backed, the part past the range asked remembered as [`SeatPool::ahead`]. **On a device whose
/// arenas move** every map, and the unmap of what a short map left, is preceded by
/// [`PoolHost::recut_wait`]. The answer ([`Backing`]) keeps the refusal that ended a short backing;
/// a shortfall gives the growth's margin up. The time spent is counted in [`KvUse::backing`].
///
/// # Errors
/// The device's refusal of a map, an unmap, a wait or a give-back, or the table's of its limit.
pub fn back_kv<H: PoolHost>(host: &mut H, blocks: usize) -> Result<Backing, H::Error> {
    let started = std::time::Instant::now();
    // **a rank of a group backs no extent the group's least rank cannot** (slice 2b-6,
    // [`crate::GroupCaps`]): the blocks past the plain cap are the group's shortfall
    let capped = {
        let pool = host.pool_mut();
        match (pool.group_caps, pool.extents) {
            (Some(caps), Some(extents)) if extents.limit(caps.plain) < blocks => {
                Some(extents.limit(caps.plain.max(extents.backed)))
            }
            _ => None,
        }
    };
    let backed = back_kv_extents(host, capped.unwrap_or(blocks));
    host.pool_mut().kv_use.backing += started.elapsed();
    match (backed, capped) {
        (Ok(Backing::Backed), Some(_)) => Ok(group_short(host)),
        (backed, _) => backed,
    }
}

/// **What a backing the group's cap stopped answers**: the ledger's figure of one more extent on a
/// budget dry for the group (the least rank's), as a rank whose own budget binds answers it.
fn group_short<H: PoolHost>(host: &mut H) -> Backing {
    let (pool, arena) = host.pool_and_arena();
    let account = arena.account();
    if let Some(extents) = pool.extents
        && (extents.backed >= extents.extents
            || extents.limit(extents.backed) >= extents.pool_blocks)
    {
        return Backing::AtExtentBound;
    }
    Backing::Short(Short::Ledger(Shortfall {
        asked: pool.extent_charge(account),
        free: 0,
        why: ShortOf::Budget,
    }))
}

/// [`back_kv`]'s mapping. **The books are written back on every road**: an error of the device
/// mid-call (a wait, a map, an unmap, a give-back) propagates only after the extents counted backed
/// so far and the table's limit over them are the pool's, so a device that answered part of a call
/// before it failed leaves them right.
fn back_kv_extents<H: PoolHost>(host: &mut H, blocks: usize) -> Result<Backing, H::Error> {
    let Some(mut extents) = host.pool_mut().extents else {
        return Ok(Backing::Backed);
    };
    let ended = back_kv_loop(host, blocks, &mut extents);
    let pool = host.pool_mut();
    pool.extents = Some(extents);
    pool.note_backed();
    let limited = pool
        .table
        .limit_blocks(extents.limit(extents.backed))
        .map_err(|refusal| H::pool_refusal(PoolRefusal::Table(refusal)));
    // the loop's own error first: the limit is written either way
    let ended = ended?;
    limited?;
    Ok(match ended {
        Some(short) => Backing::Short(short),
        None if extents.limit(extents.backed) >= blocks => Backing::Backed,
        None => Backing::AtExtentBound,
    })
}

/// [`back_kv_extents`]' loop over `extents` (the pool's, written back by the caller): the refusal
/// that ended a short backing, `None` where it was not short.
fn back_kv_loop<H: PoolHost>(
    host: &mut H,
    blocks: usize,
    extents: &mut KvExtents,
) -> Result<Option<Short>, H::Error> {
    let wanted = extents.extents_for(blocks);
    // read only where something is to be mapped
    let arenas_move = extents.backed < wanted && {
        let (_, arena) = host.pool_and_arena();
        arena.caps().arenas_move
    };
    let bound = u32::try_from(extents.extents).unwrap_or(u32::MAX);
    let mut room = ExtentRoom::default();
    while extents.backed < wanted {
        if arenas_move {
            // nothing may read or copy an arena the map re-cuts
            host.recut_wait()?;
        }
        let (step, left, ended) = {
            let (pool, mut arena) = host.pool_and_arena();
            let first = u32::try_from(extents.backed).unwrap_or(u32::MAX);
            let count = u32::try_from(wanted - extents.backed).unwrap_or(u32::MAX);
            let mapped = arena.map_extents(first, count)?;
            if mapped.held > 0 {
                // the extent the rule ran for is held: the next one starts a fresh rule
                room = ExtentRoom::default();
            }
            // every extent below `mapped_to` is held in every arena (at least the held ones, at most
            // the arenas' bound); a device mapping in place answers `first + held`
            let held_to = first.saturating_add(mapped.held);
            let mapped_to = mapped.mapped_to.max(held_to).min(bound.max(held_to));
            extents.backed = mapped_to as usize;
            if mapped.outcome == MapOutcome::Mapped {
                pool.ahead = (mapped_to - held_to) as usize;
            }
            let short = match &mapped.outcome {
                MapOutcome::NeedsRoom { short, .. } => Some(short.clone()),
                MapOutcome::Mapped | MapOutcome::WasMapped => None,
            };
            match room.after(mapped.outcome) {
                ExtentStep::Short => {
                    // this pool's own shortfall: a room road, the growth's margin goes
                    pool.clear_ahead();
                    // what this call began past the held extents goes back whole, never the
                    // scratch block's extent (nothing on a device that keeps nothing of a refusal)
                    let scratch = pool.scratch_extents.clone();
                    let left: Vec<u32> = (mapped_to..mapped.reached)
                        .rev()
                        .filter(|index| !crate::device::holds_scratch(scratch.as_ref(), *index))
                        .collect();
                    if !arenas_move {
                        for &index in &left {
                            arena.unmap_extent(index)?;
                        }
                    }
                    let left = if arenas_move { left } else { Vec::new() };
                    (ExtentStep::Short, left, short)
                }
                step => (step, Vec::new(), None),
            }
        };
        if !left.is_empty() {
            // the no-quiesce exception is void where the unmap re-cuts the live blocks too
            host.recut_wait()?;
            let (_, mut arena) = host.pool_and_arena();
            for index in left {
                arena.unmap_extent(index)?;
            }
        }
        match step {
            ExtentStep::Done => {}
            ExtentStep::GiveBack => host.give_back_spare_records()?,
            ExtentStep::Short => return Ok(ended),
        }
    }
    Ok(None)
}

/// **Backs up to `blocks` more blocks of the pool from the budget's free bytes past what the
/// promised seats' records still want** (their drafter rings too with `optional`), whole extents
/// only; nothing where those bytes back no extent. **The answer** ([`Backing`]): [`back_kv`]'s; where
/// the budget past the records is dry, before any map or after the extents it paid for, the ledger's
/// figure of one more extent (`Short(Short::Ledger(..))`: `asked` an extent's charge, `free` the
/// spare past the records, `why` what the ledger answers a request of the records and one more
/// extent, `Account::bounds_short`: [`ShortOf::Cap`] where the pool's cap binds, [`ShortOf::Budget`]
/// where `P` does); [`Backing::AtExtentBound`] at the pool's bound.
///
/// # Errors
/// As [`back_kv`].
pub fn back_kv_past_records<H: PoolHost>(
    host: &mut H,
    blocks: usize,
    optional: bool,
) -> Result<Backing, H::Error> {
    let Some(extents) = host.pool_mut().extents else {
        return Ok(Backing::Backed);
    };
    let wanted = host.records_still_wanted(None, optional);
    let wanted = host.pool_mut().with_stored_hold(wanted);
    let (limit, target, dry) = {
        let (pool, arena) = host.pool_and_arena();
        let account = arena.account();
        let spare = budget_free(account).saturating_sub(wanted);
        // the scratch block's extent draws less than a charge (its block is mapped since the cut)
        let mut more = pool.extents_a_spare_backs(account, spare);
        // a rank of a group backs no further than its group's least rank past its own records
        // ([`crate::GroupCaps`])
        if let Some(caps) = pool.group_caps {
            more = more.min(caps.past_records(optional).saturating_sub(extents.backed));
        }
        let target = pool.table.block_limit() + blocks;
        (
            (more > 0).then(|| target.min(extents.limit(extents.backed + more))),
            target,
            pool.dry_past_records(account, spare, wanted),
        )
    };
    let Some(limit) = limit else {
        // nothing mapped: the dry budget is named
        return Ok(if target <= extents.limit(extents.backed) {
            Backing::Backed
        } else {
            dry
        });
    };
    let backing = back_kv(host, limit)?;
    if backing != Backing::Backed || limit >= target {
        return Ok(backing);
    }
    // the extents the spare paid for are backed and the blocks asked are still more: the budget past
    // the records is what ended it
    let (pool, arena) = host.pool_and_arena();
    let account = arena.account();
    let spare = budget_free(account).saturating_sub(wanted);
    Ok(pool.dry_past_records(account, spare, wanted))
}

impl SeatPool {
    /// **What a budget dry past the promised seats' records answers** ([`back_kv_past_records`]):
    /// the pool's bound, or the ledger's figure of one more extent beside `spare`, `wanted` the
    /// records' bytes the spare is past.
    fn dry_past_records(&self, account: Option<&Account>, spare: u64, wanted: u64) -> Backing {
        let Some(extents) = self.extents else {
            return Backing::Backed;
        };
        if extents.backed >= extents.extents || extents.limit(extents.backed) >= extents.pool_blocks
        {
            return Backing::AtExtentBound;
        }
        // the next extent's own draw (less than a charge for the scratch block's)
        let charge = self.extent_draw(account, extents.backed);
        // what the ledger answers a request of the records and one more extent: the cap where the
        // cap binds and the budget where `P` does, by `Account::request`'s own rule (pending grants
        // and the others' holds counted as it counts them); the budget where the ledger would grant
        // it (the records already hold what is free). Two differences from `request`, both by
        // design: the device's room is not read, so it never names `Room` under `BeforeMap` (a dry
        // budget past the records is a budget's shortfall, not the device's), and an account of
        // another class answers the budget (`bounds_short` reads no class bound)
        let why = account
            .and_then(|account| account.bounds_short(wanted.saturating_add(charge)))
            .map_or(ShortOf::Budget, |short| short.why);
        Backing::Short(Short::Ledger(Shortfall {
            asked: charge,
            free: spare,
            why,
        }))
    }
}

/// **The positions of a block of `table`**: its geometry's, a grid card's tables' alike.
fn table_block_positions(table: &KvTable) -> usize {
    match table {
        KvTable::Whole(table) => table.geometry().block_positions(),
        KvTable::Sliced { table, .. } => table.geometry().block_positions(),
    }
}
