// =============================================================================
// File: record_demand.rs
// Description: The record pools' demand on the one byte budget and their device (ADR-0069 steps 4a, 4a-2 and AMD's step 4): what the promised seats' records still want and what the spares cover (AMD's records_unbacked, ring_wanted_by_a_new_request and records_still_wanted_riding, with lanes riding a drafting promise and the verify replay rows beside the shadows), a ring take's keep, the give-back of spare records under the CPU's C2 rule in the order the device states and above its floor of spare states, the RecordDevice trait (map, resize, unmap, zero a record of parts), the walk of a record's map room in the order a device states (RoomOrder, RoomDevice, walk_room) and the RecordsOn adapter through which SeatPool's readers read the shared tables in place of a backend's RecordDemand.
// Example: let wanted = records.wanted(None, false, true); // the promised seats' mandatory records past the spares
// =============================================================================

//! **The arithmetic is AMD's, written once** (`backends/amd/src/kernels/schedule/kv_budget.rs`,
//! `records_unbacked`, `records_still_wanted_riding`, `riding_ring_bytes`, `ring_take_keep`,
//! `spare_record_bytes`), over the shared tables instead of the engine's fields; one addition, the
//! lanes (ruling 3). The device answers the charges ([`RecordRule`]); the tables answer who holds
//! what and which free slots still hold memory.
//!
//! **What 4b reads here.** A backend that switches over builds its [`crate::PoolRecords`] with its
//! own [`RecordRule`] and hands `SeatPool`'s readers ([`crate::SeatPool::hold_promised_records`],
//! `card_free_blocks_past`, `store_promise_shortfall`, `seats_still_need_bytes`) a [`RecordsOn`] in
//! place of its own [`crate::RecordDemand`] impl; the trait stays until every backend has moved.

use crate::device::{DeviceErrors, Short};
use crate::records::{
    PoolRecords, RecordKind, RecordPart, RecordPlace, RecordSlot, RecordTable, SlotBacking,
};
use crate::refusal::PoolRefusal;
use crate::views::{RecordCharges, RecordDemand};
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// **What one record of each kind charges the one budget**, in whole granules of the ledger it
/// draws on; `None` for a kind that is not a record of `P` (backed at the cut, or absent: no
/// recurrence, no verify shadows, no lanes, no drafter).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecordRule {
    /// The granule the records are charged in; `None` where every record is backed at the cut, and
    /// then nothing is wanted.
    pub granule: Option<u64>,
    /// A state record (AMD's `whole(record_layout.stride())`).
    pub state: Option<u64>,
    /// A verify shadow, where this engine's verifies take one (AMD's `verifies_take_shadows`).
    pub shadow: Option<u64>,
    /// A verify lane (NVIDIA), wanted beside a drafting seat's promise.
    pub lane: Option<u64>,
    /// A drafter ring (AMD's `ring_cache().record_charge()`), where rings are records of `P`.
    pub ring: Option<u64>,
    /// **The verify replay rows** (the Apple GPU's, step 4a-2): the charge of the widest record a
    /// verify call takes (32 rows), wanted beside the shadows where the model verifies.
    pub replay: Option<u64>,
}

impl RecordRule {
    /// `bytes` in whole granules of `granule` (zero taken as one).
    #[must_use]
    pub const fn whole(bytes: u64, granule: u64) -> u64 {
        let granule = if granule == 0 { 1 } else { granule };
        bytes.div_ceil(granule) * granule
    }
}

/// **What an ask of records is short of** (the CPU's `Ask`): records of `P`, which any spare's
/// give-back moves, or the device's room, which only a record with an unbacked part moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GiveAsk {
    Records,
    Room,
}

impl GiveAsk {
    const fn moved_by(self, backing: &SlotBacking) -> bool {
        match self {
            Self::Records => true,
            Self::Room => backing.reserve > backing.backed,
        }
    }
}

/// **What giving spares back frees** (the CPU's `Freed`): their whole charges, and the unbacked
/// parts among them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecordsFreed {
    pub records: u64,
    pub promised: u64,
}

impl RecordsFreed {
    const fn add(mut self, backing: &SlotBacking) -> Self {
        self.records = self.records.saturating_add(backing.reserve);
        self.promised = self
            .promised
            .saturating_add(backing.reserve.saturating_sub(backing.backed));
        self
    }
}

/// **The records a give-back unmapped**, whose owners' holds the caller states again once the
/// asking record is answered (the CPU's `Givers`).
#[must_use = "the givers' holds are stated again once the ask is answered"]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RecordGivers {
    pub slots: Vec<RecordSlot>,
    pub freed: RecordsFreed,
}

/// **What [`PoolRecords::give_back_spare`] did.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GiveBack {
    /// The ask fits with what was given (nothing, where it fit already).
    Enough(RecordGivers),
    /// **The ask does not fit.** Where every spare together would not have made it fit, nothing was
    /// given (the CPU's C2 rule: a give-back takes only what the asking record needs); where unmaps
    /// the device refused left it short, the records given stay given.
    Short(RecordGivers),
}

/// **A record to map** ([`RecordDevice::map_record`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordAsk<'a> {
    pub slot: RecordSlot,
    pub kind: RecordKind,
    /// The seat the record is taken for ([`Self::POOL_SCOPED`] for a replay record).
    pub owner: usize,
    /// Where it lives and how large each part is.
    pub parts: &'a [RecordPart],
    /// The bytes allocated now.
    pub backed: u64,
    /// The whole charge; `reserve - backed` stays pending for the record's life.
    pub reserve: u64,
}

impl RecordAsk<'_> {
    /// **The owner of a pool-scoped record** (the verify replay rows): no seat.
    pub const POOL_SCOPED: usize = usize::MAX;
}

/// **A record resized** ([`RecordDevice::resize_record`]): a grant or a give-back of the
/// difference, part by part (the Apple asks' answer, ask 5: rings that grow, a cache cut for the
/// rows it reaches).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordResize<'a> {
    pub slot: RecordSlot,
    pub from: &'a [RecordPart],
    pub to: &'a [RecordPart],
    pub backed: u64,
    pub reserve: u64,
}

impl RecordResize<'_> {
    /// **The difference by place**: the bytes each place grows by (positive) or gives back
    /// (negative), places that do not move left out, in place order.
    #[must_use]
    pub fn difference(&self) -> Vec<(RecordPlace, i128)> {
        let mut by_place: BTreeMap<RecordPlace, i128> = BTreeMap::new();
        for part in self.to {
            *by_place.entry(part.place).or_default() += i128::from(part.bytes);
        }
        for part in self.from {
            *by_place.entry(part.place).or_default() -= i128::from(part.bytes);
        }
        by_place
            .into_iter()
            .filter(|(_, bytes)| *bytes != 0)
            .collect()
    }
}

/// **What a map or a resize did.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecordMapped {
    /// The record is mapped (or resized) as asked.
    Mapped,
    /// **The budget or the driver could not give it now**: nothing mapped (a resize leaves the
    /// record as it was).
    NeedsRoom { short: Short },
}

/// **A device's records** (the trait shape's `PoolRecords::map_record`/`unmap_record`, the CPU's
/// objection 2 with the Apple GPU's two additions). The device settles its own grant on its account
/// (`request(reserve)`, `mapped` for `backed`, `keep_pending` for the rest), keeps the record's
/// addresses and layout, and zeroes it.
pub trait RecordDevice: DeviceErrors {
    /// **Maps a record**, zeroed: AMD a slot of its records arena, NVIDIA a record of its card
    /// account, the Apple GPU a set of buffers, the CPU a made seat.
    ///
    /// # Errors
    /// The device's refusal that is not a want of room (a lost device).
    fn map_record(&mut self, ask: RecordAsk<'_>) -> Result<RecordMapped, Self::Error>;

    /// **Resizes a mapped record** to `ask.to`, a grant or a give-back of the difference; the
    /// bytes that live stay.
    ///
    /// # Errors
    /// As [`Self::map_record`].
    fn resize_record(&mut self, ask: RecordResize<'_>) -> Result<RecordMapped, Self::Error>;

    /// **Zeroizes, unmaps and credits a record** (`UnmapCredit::AtUnmap`, its pending part given
    /// back with it); answers the bytes credited.
    ///
    /// # Errors
    /// The device's refusal; the ordinary `BUSY` leaves the record mapped.
    fn unmap_record(&mut self, slot: RecordSlot) -> Result<u64, Self::Error>;

    /// **Zeroes a mapped record** before a spare is handed to another seat.
    ///
    /// # Errors
    /// The device's refusal.
    fn zero_record(&mut self, slot: RecordSlot) -> Result<(), Self::Error>;
}

/// **The bytes `riding` rings riding promises still take**: one ring charge each past the `spare`
/// free rings still mapped (AMD's `riding_ring_bytes`).
#[must_use]
pub const fn riding_ring_bytes(riding: usize, spare: usize, charge: u64) -> u64 {
    riding.saturating_sub(spare) as u64 * charge
}

impl PoolRecords {
    /// The charges the records are cut under.
    #[must_use]
    pub const fn rule(&self) -> RecordRule {
        self.rule
    }

    /// **The bytes of the spare state records, lanes, replay rows and pass scratch still mapped**: free slots
    /// with memory behind them, which a map that finds the budget out gives back first (AMD's
    /// `spare_record_bytes`; the spare rings are counted apart, by the ring rule). Zero where the
    /// records are backed at the cut.
    #[must_use]
    pub fn spare_record_bytes(&self) -> u64 {
        if self.rule.granule.is_none() {
            return 0;
        }
        let spare = |table: RecordTable, counted: bool| -> u64 {
            if !counted {
                return 0;
            }
            let table = self.table(table);
            table
                .free_slots()
                .filter_map(|slot| table.backing_of(slot))
                .map(|backing| backing.reserve)
                .sum()
        };
        spare(RecordTable::States, self.rule.state.is_some())
            + spare(RecordTable::Lanes, self.rule.lane.is_some())
            + spare(RecordTable::Replay, self.rule.replay.is_some())
            + spare(RecordTable::PassScratch, true)
    }

    /// Whether `seat` counts as promised for the demand (`region` too).
    fn promised_for(&self, seat: usize, region: Option<usize>) -> bool {
        Some(seat) == region || self.promise_mark(seat).wants_records()
    }

    /// Whether `seat` holds a ring with memory behind it.
    fn ring_backed(&self, seat: usize) -> bool {
        self.backed(RecordKind::Ring, seat)
    }

    /// **The bytes of a ring a new request on `seat` takes** (AMD's `ring_wanted_by_a_new_request`
    /// over its drafter's `ring_bytes_wanted`, step 4a-2's review fix): asked of `seat` where its
    /// context is known, else of another seat whose context is known and that holds no ring; one
    /// whole ring where no such seat exists. The seat asked wants nothing where it holds a ring
    /// (with memory or not: a seat that holds an unbacked ring with a known context wants none),
    /// else one ring past the `spare` free rings still mapped.
    #[must_use]
    pub fn ring_wanted_by_a_new_request(&self, seat: usize, spare: usize, charge: u64) -> u64 {
        let asked = if self.context_known(seat) {
            Some(seat)
        } else {
            (0..self.seats()).find(|&other| {
                self.context_known(other) && self.slot(RecordKind::Ring, other).is_none()
            })
        };
        asked.map_or(charge, |asked| {
            if self.slot(RecordKind::Ring, asked).is_none() && self.context_known(asked) {
                1usize.saturating_sub(spare) as u64 * charge
            } else {
                0
            }
        })
    }

    /// **The bytes of the records `seat` will still map** (`(mandatory, optional)`, AMD's
    /// `records_unbacked`): its state where no backed record holds it; its verify shadow where the
    /// rule takes one and none is backed; as optional, its ring where the rings are records, it does
    /// not ride and holds no backed ring, by AMD's three branches: where the riding rings leave every
    /// spare (`spare_left == spare`) a new request's ring
    /// ([`Self::ring_wanted_by_a_new_request`]), where they leave some nothing, and where they leave
    /// none one ring.
    fn records_unbacked(&self, seat: usize, spare_left: usize) -> (u64, u64) {
        let (mut mandatory, mut optional) = (0, 0);
        if let Some(state) = self.rule.state {
            if !self.backed(RecordKind::State, seat) {
                mandatory += state;
            }
            if let Some(shadow) = self.rule.shadow
                && self.drafts(seat)
                && !self.backed(RecordKind::Shadow, seat)
            {
                mandatory += shadow;
            }
        }
        if let Some(ring) = self.rule.ring
            && self.drafts(seat)
            && !self.held_ahead(seat)
            && !self.ring_backed(seat)
        {
            let spare = self.spares(RecordTable::Rings);
            optional += if spare_left == spare {
                self.ring_wanted_by_a_new_request(seat, spare, ring)
            } else if spare_left > 0 {
                0
            } else {
                ring
            };
        }
        (mandatory, optional)
    }

    /// **The replay rows the promised seats want** (step 4a-2): one record of the rule's charge,
    /// mandatory beside the shadows (where the model verifies: [`RecordRule::shadow`]), wherever a
    /// seat is promised and no replay record held or spare holds that charge already.
    fn replay_wanted(&self, promised: impl Fn(usize) -> bool) -> u64 {
        match (self.rule.shadow, self.rule.replay) {
            (Some(_), Some(replay))
                if (0..self.seats()).any(promised) && !self.replay_covers(replay) =>
            {
                replay
            }
            _ => 0,
        }
    }

    /// **The lanes the promised seats want** (ruling 3): a lane is mandatory beside the promise of a
    /// seat that drafts (it holds a ring or its ring rides the promise) and optional beside one whose
    /// ring is optional; a seat holding a lane wants none, at most the lane cap together, less the
    /// spare lanes. `(mandatory, optional)` bytes.
    fn lanes_wanted(&self, promised: impl Fn(usize) -> bool) -> (u64, u64) {
        let Some(lane) = self.rule.lane else {
            return (0, 0);
        };
        let (mut drafting, mut maybe) = (0usize, 0usize);
        for seat in (0..self.seats()).filter(|&seat| promised(seat)) {
            if self.slot(RecordKind::Lane, seat).is_some() {
                continue;
            }
            if self.slot(RecordKind::Ring, seat).is_some() || self.held_ahead(seat) {
                drafting += 1;
            } else if self.rule.ring.is_some() {
                maybe += 1;
            }
        }
        let cap = self.caps().lane.unwrap_or(usize::MAX);
        let held = self.held(RecordKind::Lane);
        let room = cap.saturating_sub(held);
        let drafting = drafting.min(room);
        let maybe = maybe.min(room - drafting);
        let spare = self.spares(RecordTable::Lanes);
        let drafting_past = drafting.saturating_sub(spare);
        let maybe_past = maybe.saturating_sub(spare.saturating_sub(drafting));
        (drafting_past as u64 * lane, maybe_past as u64 * lane)
    }

    /// **The bytes the promised seats' records still want of the budget** (`region` counted as
    /// promised too; AMD's `records_still_wanted_riding`): their states and shadows, with `optional`
    /// their other rings, less the spare states still mapped; the rings riding their promises where
    /// `riding` (one ring each past the spare rings); the lanes (`Self::lanes_wanted`); and the
    /// replay rows beside the shadows (`Self::replay_wanted`). Zero where the records are backed
    /// at the cut.
    #[must_use]
    pub fn wanted(&self, region: Option<usize>, optional: bool, riding: bool) -> u64 {
        if self.rule.granule.is_none() {
            return 0;
        }
        let promised = |seat: usize| self.promised_for(seat, region);
        let spare = self.spares(RecordTable::Rings);
        let spare_left = if riding {
            spare.saturating_sub(self.rings_riding(promised))
        } else {
            spare
        };
        let records: u64 = (0..self.seats())
            .filter(|&seat| promised(seat))
            .map(|seat| {
                let (mandatory, drafting) = self.records_unbacked(seat, spare_left);
                mandatory + if optional { drafting } else { 0 }
            })
            .sum();
        let states_spare = self.spare_state_bytes();
        let rings = match (riding, self.rule.ring) {
            (true, Some(charge)) => riding_ring_bytes(self.rings_riding(promised), spare, charge),
            _ => 0,
        };
        let (lanes, lanes_optional) = self.lanes_wanted(promised);
        records.saturating_sub(states_spare)
            + rings
            + lanes
            + if optional { lanes_optional } else { 0 }
            + self.replay_wanted(promised)
    }

    /// The spare state records' bytes alone.
    fn spare_state_bytes(&self) -> u64 {
        if self.rule.state.is_none() {
            return 0;
        }
        let table = self.table(RecordTable::States);
        table
            .free_slots()
            .filter_map(|slot| table.backing_of(slot))
            .map(|backing| backing.reserve)
            .sum()
    }

    /// **[`crate::RecordDemand::records_still_wanted`]'s reading**: the riding rings counted where no
    /// `region` is named (a ring never refuses a promise).
    #[must_use]
    pub fn records_still_wanted(&self, region: Option<usize>, optional: bool) -> u64 {
        self.wanted(region, optional, region.is_none())
    }

    /// **The bytes `seat`'s verify records add to what the promised seats still want**
    /// ([`Self::records_still_wanted`] with `seat` named): what its request leaves of the budget by
    /// running undrafted ([`Self::draft`]); zero for a seat already undrafted.
    /// Computed in place, no copy (the series review's Medium): of the mandatory records only the
    /// seat's own shadow is a draft's, so the difference is that shadow's bytes past the spare
    /// states the sum is reduced by.
    #[must_use]
    pub fn verify_records_of(&self, seat: usize) -> u64 {
        if self.rule.granule.is_none() || !self.drafts(seat) {
            return 0;
        }
        let Some(shadow) = self
            .rule
            .shadow
            .filter(|_| self.rule.state.is_some() && !self.backed(RecordKind::Shadow, seat))
        else {
            return 0;
        };
        let records: u64 = (0..self.seats())
            .filter(|&other| self.promised_for(other, Some(seat)))
            .map(|other| self.records_unbacked(other, 0).0)
            .sum();
        let spare = self.spare_state_bytes();
        records
            .saturating_sub(spare)
            .saturating_sub(records.saturating_sub(shadow).saturating_sub(spare))
    }

    /// **The bytes a ring's take for `seats` must leave free** (AMD's `ring_take_keep`, the ring
    /// rule's review M3): `need` (what the seats still need, the host store's road; it counts every
    /// riding ring) less the rings riding every promise, plus the rings riding the promises of seats
    /// the take does not serve, charged past the spare rings the `takers` (seats of `seats` whose
    /// context is known and that hold no ring) reuse first. Answers `(keep, others)`.
    #[must_use]
    pub fn ring_take_keep(&self, need: u64, seats: &[usize], takers: usize) -> (u64, u64) {
        let Some(charge) = self.rule.ring else {
            return (need, 0);
        };
        let promised = |seat: usize| self.promise_mark(seat).wants_records();
        let spare = self.spares(RecordTable::Rings);
        let others = riding_ring_bytes(
            self.rings_riding(|seat| promised(seat) && !seats.contains(&seat)),
            spare.saturating_sub(takers),
            charge,
        );
        let riding_all = riding_ring_bytes(self.rings_riding(promised), spare, charge);
        (need.saturating_sub(riding_all) + others, others)
    }

    /// What one seat's records charge (AMD's `seat_record_charges`).
    #[must_use]
    pub fn seat_record_charges(&self) -> RecordCharges {
        RecordCharges {
            state: self.rule.state.unwrap_or(0),
            shadow: self.rule.shadow.unwrap_or(0),
            ring: self.rule.ring.unwrap_or(0),
        }
    }

    /// **Every spare a give-back may take, in the order it takes them**: the device's
    /// [`crate::GiveBackOrder`] group by group (step 4a's default: rings, then lanes, then states),
    /// then the spares of kinds no group names; in each table the slot a take would reach last
    /// first; the floor's spare states ([`PoolRecords::keep_spare_states`]) left out.
    fn spare_order(&self) -> Vec<RecordSlot> {
        let floor: BTreeSet<u32> = self.floor_states().into_iter().collect();
        let mut order: Vec<RecordSlot> = Vec::new();
        let mut placed: BTreeSet<RecordSlot> = BTreeSet::new();
        for group in self.give_back_order().0 {
            self.spares_of(group, &floor, &mut placed, &mut order);
        }
        self.spares_of(
            &[
                RecordKind::Ring,
                RecordKind::Lane,
                RecordKind::State,
                RecordKind::Shadow,
                RecordKind::Replay,
                RecordKind::PassScratch,
            ],
            &floor,
            &mut placed,
            &mut order,
        );
        order
    }

    /// **The spares a give-back for `ask` would take, in the order it takes them, with their memory**
    /// (`Self::spare_order` less the spares that do not move `ask`): for a device that walks the spares of
    /// several pools itself and predicts over all of them before it gives (the CPU's give-back across its
    /// workspaces, the memory contract's C2), unmapping each it takes and noting it with
    /// [`PoolRecords::set_backing`] `None`.
    #[must_use]
    pub fn give_back_candidates(&self, ask: GiveAsk) -> Vec<(RecordSlot, SlotBacking)> {
        self.spare_order()
            .into_iter()
            .filter_map(|slot| {
                self.backing(slot)
                    .filter(|backing| ask.moved_by(backing))
                    .map(|backing| (slot, backing.clone()))
            })
            .collect()
    }

    /// **The spares last held as one of `kinds`, appended to `order`**: table by table in the order
    /// `kinds` first names them, in each the slot a take would reach last first, the `floor`'s spare
    /// states and the slots already `placed` left out.
    fn spares_of(
        &self,
        kinds: &[RecordKind],
        floor: &BTreeSet<u32>,
        placed: &mut BTreeSet<RecordSlot>,
        order: &mut Vec<RecordSlot>,
    ) {
        let mut tables: Vec<RecordTable> = Vec::new();
        for kind in kinds {
            if !tables.contains(&kind.table()) {
                tables.push(kind.table());
            }
        }
        for table in tables {
            let slots = self.table(table);
            for slot in slots.free_slots().rev() {
                let at = RecordSlot { table, slot };
                if slots.backed(slot)
                    && kinds.contains(&slots.kind_of(slot, table))
                    && !(table == RecordTable::States && floor.contains(&slot))
                    && placed.insert(at)
                {
                    order.push(at);
                }
            }
        }
    }

    /// **The spares each step of `order` gives back** ([`walk_room`]), read before the walk so no
    /// table is held while the device runs its steps: for a record step the spares last held as its
    /// kinds, in give-back order (the slot a take would reach last first), the floor's spare states
    /// left out; nothing for a device step.
    #[must_use]
    pub fn room_spares(&self, order: RoomOrder) -> Vec<Vec<RecordSlot>> {
        let floor: BTreeSet<u32> = self.floor_states().into_iter().collect();
        order
            .0
            .iter()
            .map(|step| {
                let mut spares = Vec::new();
                if let RoomStep::EachSpare(kinds) | RoomStep::EverySpare(kinds) = *step {
                    self.spares_of(kinds, &floor, &mut BTreeSet::new(), &mut spares);
                }
                spares
            })
            .collect()
    }

    /// Unmaps `slot` and notes it holds no memory; answers what it freed. The ordinary `BUSY` leaves
    /// it a spare (`Ok(None)`).
    fn unmap_spare<D: RecordDevice>(
        &mut self,
        device: &mut D,
        slot: RecordSlot,
    ) -> Result<Option<SlotBacking>, D::Error> {
        let Some(backing) = self.backing(slot).cloned() else {
            return Ok(None);
        };
        match device.unmap_record(slot) {
            Ok(_) => {
                self.set_backing(slot, None);
                Ok(Some(backing))
            }
            Err(error) if D::is_ordinary_busy(&error) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// **Gives spare records back until the asking record fits, and none where it would not** (the
    /// CPU's `give_back_idle`, the memory contract's C2): `enough` is asked first with nothing given
    /// (it fits: nothing given), then with what every spare that moves `ask` would free (short:
    /// nothing given, [`GiveBack::Short`] with no givers); otherwise spares are unmapped one at a time
    /// in `Self::spare_order` until `enough` holds of what they freed. A spare whose unmap the
    /// device refuses with the ordinary `BUSY` stays a spare and is passed over.
    ///
    /// # Errors
    /// A device refusal that is not the ordinary `BUSY`; the records given before it stay given.
    pub fn give_back_spare<D: RecordDevice>(
        &mut self,
        device: &mut D,
        ask: GiveAsk,
        enough: impl Fn(RecordsFreed) -> bool,
    ) -> Result<GiveBack, D::Error> {
        if enough(RecordsFreed::default()) {
            return Ok(GiveBack::Enough(RecordGivers::default()));
        }
        let candidates: Vec<RecordSlot> = self
            .spare_order()
            .into_iter()
            .filter(|&slot| {
                self.backing(slot)
                    .is_some_and(|backing| ask.moved_by(backing))
            })
            .collect();
        let reclaimable = candidates
            .iter()
            .filter_map(|&slot| self.backing(slot))
            .fold(RecordsFreed::default(), RecordsFreed::add);
        if !enough(reclaimable) {
            return Ok(GiveBack::Short(RecordGivers::default()));
        }
        let mut givers = RecordGivers::default();
        for slot in candidates {
            if let Some(backing) = self.unmap_spare(device, slot)? {
                givers.freed = givers.freed.add(&backing);
                givers.slots.push(slot);
            }
            if enough(givers.freed) {
                return Ok(GiveBack::Enough(givers));
            }
        }
        Ok(GiveBack::Short(givers))
    }

    /// **Gives every spare back** (AMD's `give_back_spare_records`, the `make_room` of a map):
    /// answers the bytes freed.
    ///
    /// # Errors
    /// A device refusal that is not the ordinary `BUSY`.
    pub fn give_back_all_spares<D: RecordDevice>(
        &mut self,
        device: &mut D,
    ) -> Result<u64, D::Error> {
        let mut freed = 0;
        for slot in self.spare_order() {
            if let Some(backing) = self.unmap_spare(device, slot)? {
                freed += backing.reserve;
            }
        }
        Ok(freed)
    }

    /// **Resizes `seat`'s record of `kind` to `parts`** through the device; a record that holds no
    /// memory, or a seat that holds none, is refused by the device's [`PoolRefusal::Fault`]. A
    /// [`RecordMapped::NeedsRoom`] leaves the record as it was.
    ///
    /// # Errors
    /// The device's refusal, or the fault named.
    pub fn resize<D: RecordDevice>(
        &mut self,
        device: &mut D,
        kind: RecordKind,
        seat: usize,
        parts: &[RecordPart],
        (backed, reserve): (u64, u64),
    ) -> Result<RecordMapped, D::Error> {
        let fault = || {
            D::pool_refusal(PoolRefusal::Fault {
                detail: format!("a resize of seat {seat}'s {kind:?} record that holds no memory"),
            })
        };
        let slot = self.slot(kind, seat).ok_or_else(fault)?;
        let at = RecordSlot {
            table: kind.table(),
            slot,
        };
        let from = self.backing(at).ok_or_else(fault)?.parts.clone();
        let answer = device.resize_record(RecordResize {
            slot: at,
            from: &from,
            to: parts,
            backed,
            reserve,
        })?;
        if answer == RecordMapped::Mapped {
            self.set_backing(
                at,
                Some(SlotBacking {
                    parts: parts.to_vec(),
                    backed,
                    reserve,
                }),
            );
        }
        Ok(answer)
    }
}

/// **A step of the room a record's map is given** (ADR-0069 step 4: AMD's `back_record`, its order
/// stated once, [`RoomOrder`]). A record step gives spares back through the device's
/// [`RecordDevice::unmap_record`]; key/value extents are not records, so a device's own room is a
/// [`RoomStep::Device`] step it runs itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoomStep {
    /// The spares last held as one of these kinds, one at a time in give-back order (the slot a take
    /// would reach last first), the map asked again after each, with nothing settled first.
    EachSpare(&'static [RecordKind]),
    /// Every spare last held as one of these kinds, in the same order, after
    /// [`RoomDevice::before_every_spare`]; the map asked again once (settled first) where any was
    /// given.
    EverySpare(&'static [RecordKind]),
    /// The device's own step `step` ([`RoomDevice::room_step`]): the map asked again (settled first)
    /// after each run of it that gave anything, and run again while it gives where `repeat`.
    Device { step: u32, repeat: bool },
}

/// **The order a device gives a record's map room in** ([`walk_room`]), stated once by the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoomOrder(pub &'static [RoomStep]);

/// **A device as a record's map walks its room** ([`walk_room`]): the map of the one record the
/// walk backs, asked again; the wait before every spare of a step is given; the device's own steps.
pub trait RoomDevice: RecordDevice {
    /// **Asks the map of the record the walk backs** (`true` where it holds memory now, held already
    /// or mapped now); `settle` first credits what the device has retired since (AMD's trim). A want
    /// of room answers `false`.
    ///
    /// # Errors
    /// The device's refusal that is not a want of room.
    fn ask_map(&mut self, settle: bool) -> Result<bool, Self::Error>;

    /// **Before every spare of `kinds` is given** ([`RoomStep::EverySpare`]): AMD waits for its
    /// queue where those records are the budget's.
    ///
    /// # Errors
    /// The device's refusal of the wait.
    fn before_every_spare(&mut self, kinds: &[RecordKind]) -> Result<(), Self::Error>;

    /// **Runs the device's own step `step`** ([`RoomStep::Device`]); answers whether it gave anything.
    ///
    /// # Errors
    /// The device's refusal.
    fn room_step(&mut self, step: u32) -> Result<bool, Self::Error>;
}

/// **What [`walk_room`] did**: whether the record holds memory now, and the spares it gave back, in
/// the order it gave them (the caller notes them, [`PoolRecords::set_backing`] with `None`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RoomWalk {
    pub mapped: bool,
    pub given: Vec<RecordSlot>,
}

/// **Backs a record by `order`** (ADR-0069 step 4, AMD's `back_record` stated as an order): the map
/// asked (settled first); where it wants room, `order`'s steps in turn, each step's `spares` (what
/// [`PoolRecords::room_spares`] read for it) given as the step names, the map asked again as it names,
/// until the record holds memory or every step ran. An unmap that answers no bytes gave nothing; one
/// the device refuses with the ordinary `BUSY` leaves that record a spare and is passed over. No table
/// is held while it walks, so the device's own steps may read the demand.
///
/// # Errors
/// A device refusal that is not the ordinary `BUSY` or a want of room; the spares given before it
/// stay given.
pub fn walk_room<R: RoomDevice>(
    order: RoomOrder,
    spares: &[Vec<RecordSlot>],
    room: &mut R,
) -> Result<RoomWalk, R::Error> {
    let mut walk = RoomWalk::default();
    if room.ask_map(true)? {
        walk.mapped = true;
        return Ok(walk);
    }
    let none: Vec<RecordSlot> = Vec::new();
    for (at, step) in order.0.iter().enumerate() {
        let slots = spares.get(at).unwrap_or(&none);
        match *step {
            RoomStep::EachSpare(_) => {
                for &slot in slots {
                    if !give_spare(room, slot, &mut walk.given)? {
                        continue;
                    }
                    if room.ask_map(false)? {
                        walk.mapped = true;
                        return Ok(walk);
                    }
                }
            }
            RoomStep::EverySpare(kinds) => {
                room.before_every_spare(kinds)?;
                let mut gave = false;
                for &slot in slots {
                    gave |= give_spare(room, slot, &mut walk.given)?;
                }
                if gave && room.ask_map(true)? {
                    walk.mapped = true;
                    return Ok(walk);
                }
            }
            RoomStep::Device { step, repeat } => loop {
                if !room.room_step(step)? {
                    break;
                }
                if room.ask_map(true)? {
                    walk.mapped = true;
                    return Ok(walk);
                }
                if !repeat {
                    break;
                }
            },
        }
    }
    Ok(walk)
}

/// Unmaps one spare of a walk; answers whether it gave anything (noted in `given`).
fn give_spare<R: RoomDevice>(
    room: &mut R,
    slot: RecordSlot,
    given: &mut Vec<RecordSlot>,
) -> Result<bool, R::Error> {
    match room.unmap_record(slot) {
        Ok(0) => Ok(false),
        Ok(_) => {
            given.push(slot);
            Ok(true)
        }
        Err(error) if R::is_ordinary_busy(&error) => Ok(false),
        Err(error) => Err(error),
    }
}

/// **The shared tables beside their device, read as a [`RecordDemand`]**: what `SeatPool`'s readers
/// take in place of a backend's own impl, so 4b switches a backend over one at a time.
pub struct RecordsOn<'a, D> {
    pub records: &'a mut PoolRecords,
    pub device: &'a mut D,
}

impl<D: DeviceErrors> DeviceErrors for RecordsOn<'_, D> {
    type Error = D::Error;

    fn pool_refusal(refusal: PoolRefusal) -> Self::Error {
        D::pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &Self::Error) -> bool {
        D::is_ordinary_busy(error)
    }

    fn torn(error: Self::Error) -> Self::Error {
        D::torn(error)
    }
}

impl<D: RecordDevice> RecordDemand for RecordsOn<'_, D> {
    fn record_granule(&self) -> Option<u64> {
        self.records.rule().granule
    }

    /// The tables' charges are whole granules already; `granule` is not read.
    fn spare_record_bytes(&self, _granule: u64) -> u64 {
        self.records.spare_record_bytes()
    }

    fn records_still_wanted(&self, region: Option<usize>, optional: bool) -> u64 {
        self.records.records_still_wanted(region, optional)
    }

    fn seat_record_charges(&self) -> RecordCharges {
        self.records.seat_record_charges()
    }

    fn verify_records_of(&self, seat: usize) -> u64 {
        self.records.verify_records_of(seat)
    }

    fn give_back_spare_records(&mut self) -> Result<(), Self::Error> {
        self.records.give_back_all_spares(self.device).map(|_| ())
    }
}
