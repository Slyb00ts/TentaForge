// =============================================================================
// File: records.rs
// Description: The record pools of the one byte budget as shared bookkeeping (ADR-0069 steps 4a and 4a-2): state records, verify shadows and checkpoints, verify lanes, drafter rings and the pool-scoped verify replay rows as slot tables with per-seat ownership, a record as a list of parts (a card or host memory, a size), the drafter ring's pass clock, pins, promises, known contexts and ride-the-promise marks, the one ring reclaim policy, the give-back order a device states and the floor of spare states it keeps.
// Example: let victim = records.reclaim_ring(newcomer, &busy); // the caller forgets the victim's drafter context
// =============================================================================

//! **What this module is.** ADR-0069 §2 step 4 moves the record pools out of the backends: AMD's
//! `StatePages` (a seat's own recurrent state record and its verify shadow, one slot table) and
//! `RingPool` (the drafter rings, a pass clock and the reclaim rule), NVIDIA's verify lanes and its
//! idle-ring take, the Apple GPU's states, checkpoints and rings, and the CPU's give-back rule. This
//! module is the **bookkeeping only**: which slot each seat holds, which free slots still hold
//! memory, and whom a dry ring pool takes from. It makes no device call; the one road that does
//! ([`PoolRecords::take_mapped`], [`PoolRecords::give_back_spare`]) goes through
//! [`crate::RecordDevice`], and layout, addresses and zeroing stay the device's.
//!
//! **The kinds** ([`RecordKind`]):
//!
//! - [`RecordKind::State`]: a seat's own recurrent state (and window) record;
//! - [`RecordKind::Shadow`]: a verify run's copy of it (AMD's verify shadow, the Apple GPU's
//!   checkpoint), which a commit that keeps the run adopts as the seat's state ([`PoolRecords::adopt`]);
//! - [`RecordKind::Lane`]: NVIDIA's pool-scoped verify lane, held while a verify is pending;
//! - [`RecordKind::Ring`]: a drafter ring;
//! - [`RecordKind::Replay`]: the Apple GPU's verify replay rows (the convolution inputs and the two
//!   gates of up to 32 rows a recurrent layer), pool-scoped, one a verify call, of the call's width
//!   ([`PoolRecords::take_replay`], [`PoolRecords::give_replay`]: one spare kept, the widest);
//! - [`RecordKind::PassScratch`]: the rows of a prompt pass wider than the floor word (NVIDIA's growable step-buffer
//!   tails), pool-scoped, one region at most, held while a seat seated at a wider word writes its prompt
//!   ([`PoolRecords::take_pass_scratch`], [`PoolRecords::give_pass_scratch`]: kept as the one spare, or given back).
//!
//! State and Shadow share one slot table ([`RecordTable::States`]) as AMD's `StatePages` does, so a
//! shadow adopted at a commit swaps slots and copies nothing.
//!
//! **The decisions this module fixes, each in one named place** (the coordinator's rulings of
//! 2026-11-22, `evidence/TF-P02-104/adr0069-step4a-record-pools-20261122.md`):
//!
//! 1. the ring reclaim's two tiers, [`PoolRecords::ring_victim`] (the 64-pass second tier kept);
//! 2. one hysteresis rule, [`SPARE_RECORDS_KEPT`] and [`PoolRecords::give`]: a record given back by
//!    its seat stays backed as a spare;
//! 3. lanes inside `P` riding a drafting promise ([`crate::record_demand`]);
//! 4. under the one budget no slot cap: [`RecordCaps::ONE_BUDGET`]; a counted road keeps its caps
//!    ([`RecordCaps::counted`]).

use crate::device::Short;
use std::collections::VecDeque;
pub use tenta_execution_artifact::RING_RECLAIM_PASSES;

/// **What a record is for.**
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RecordKind {
    /// A seat's own recurrent state and window.
    State,
    /// A verify run's shadow of the state (AMD's verify shadow, the Apple GPU's checkpoint).
    Shadow,
    /// A pool-scoped verify lane (NVIDIA), held from a verify to its commit or cancel.
    Lane,
    /// A drafter ring.
    Ring,
    /// **The verify replay rows** (the Apple GPU's: the convolution inputs and the two gates for up
    /// to 32 rows a recurrent layer): pool-scoped (no seat owns one), one a verify call, sized by the
    /// call's width. Taken by [`PoolRecords::take_replay`] ("at least this size") and given by
    /// [`PoolRecords::give_replay`] (one spare kept, the widest); the per-seat words answer none.
    Replay,
    /// **The wide prompt word's pass scratch** (the coordinator's design of 2026-12-08, ADR-0067 note of 2026-12-08): the
    /// rows of a pass past the floor word, pool-scoped (no seat owns it: every seat seated wider shares the one region, its
    /// passes running one at a time), at most one region, sized for the widest word it was taken for. Taken by
    /// [`PoolRecords::take_pass_scratch`] ("at least this size", a narrower region resized), given by
    /// [`PoolRecords::give_pass_scratch`] (kept as the spare, or unmapped); the per-seat words answer none.
    PassScratch,
}

impl RecordKind {
    /// The slot table the kind's records live in: State and Shadow share one.
    #[must_use]
    pub const fn table(self) -> RecordTable {
        match self {
            Self::State | Self::Shadow => RecordTable::States,
            Self::Lane => RecordTable::Lanes,
            Self::Ring => RecordTable::Rings,
            Self::Replay => RecordTable::Replay,
            Self::PassScratch => RecordTable::PassScratch,
        }
    }

    /// Whether no seat owns a record of the kind (the replay rows and the pass scratch).
    #[must_use]
    pub const fn pool_scoped(self) -> bool {
        matches!(self, Self::Replay | Self::PassScratch)
    }
}

/// **A slot table of the records.**
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RecordTable {
    /// States and shadows (AMD's `StatePages`: one cut of `pages + shadows` slots).
    States,
    /// Verify lanes.
    Lanes,
    /// Drafter rings.
    Rings,
    /// Verify replay rows (pool-scoped).
    Replay,
    /// The wide word's pass scratch (pool-scoped, one region at most).
    PassScratch,
}

impl RecordTable {
    /// The kind a slot of the table counts as before any take named one (a slot backed with
    /// [`PoolRecords::set_backing`] and never taken).
    const fn first_kind(self) -> RecordKind {
        match self {
            Self::States => RecordKind::State,
            Self::Lanes => RecordKind::Lane,
            Self::Rings => RecordKind::Ring,
            Self::Replay => RecordKind::Replay,
            Self::PassScratch => RecordKind::PassScratch,
        }
    }
}

/// **Where a part of a record lives.**
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RecordPlace {
    /// A device of the pool, by its index in the pool's cards (a tensor group's rank).
    Card(u32),
    /// Host memory: charged under `--ram`, or under the one budget on a unified device (the Apple
    /// asks' answer, ask 5).
    Host,
}

/// **One part of a record**: a place and its bytes. A record of one card is one part; a tensor
/// group's state record and shadow are a part a card, DSpine's split rings a part a rank; an Apple
/// GPU state of several buffers is one part (its buffers are the device's layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordPart {
    pub place: RecordPlace,
    pub bytes: u64,
}

impl RecordPart {
    /// **The bytes of `parts` the device's one budget is charged**: every card part, and a host
    /// part only on a unified device (else `--ram` holds it).
    #[must_use]
    pub fn charged_to_the_budget(parts: &[Self], unified: bool) -> u64 {
        parts
            .iter()
            .filter(|part| unified || part.place != RecordPlace::Host)
            .map(|part| part.bytes)
            .sum()
    }
}

/// **A slot of a table**: what the manager names a record by. The device keeps its addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RecordSlot {
    pub table: RecordTable,
    pub slot: u32,
}

/// **The memory behind a slot**, as the device mapped it: its parts, the bytes allocated now and
/// the whole charge (`reserve - backed` pending for the record's life: the CPU's made seat, the
/// trait shape's objection 2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotBacking {
    pub parts: Vec<RecordPart>,
    pub backed: u64,
    pub reserve: u64,
}

/// **How a table hands out its free slots** (one named place; the free orders the sources had).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FreeOrder {
    /// The lowest free slot first (AMD's `StatePages`, NVIDIA's lanes).
    Lowest,
    /// The slot free longest first, a given-back slot to the end (AMD's `RingPool`: the longest-idle
    /// ring is reused last of the free ones).
    Oldest,
}

/// **The caps of the record pools** (ruling 4 and its refinement of 2026-11-22): `None` under the
/// one budget, where `P` alone (the account) bounds the records and a table grows a slot as one is
/// taken; `Some(n)` on a counted road (`PoolMode::Seats`, a fixed slot count), which keeps today's
/// caps and a table of that size. The replay rows carry no cap (step 4a-2: the Apple GPU, their one
/// reader, serves under the one budget alone; a verify call holds one at a time).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordCaps {
    pub state: Option<usize>,
    pub shadow: Option<usize>,
    pub lane: Option<usize>,
    pub ring: Option<usize>,
}

impl RecordCaps {
    /// **Under the one budget**: no slot cap.
    pub const ONE_BUDGET: Self = Self {
        state: None,
        shadow: None,
        lane: None,
        ring: None,
    };

    /// **A counted road's caps**: AMD's `StatePages::new(seats, pages, shadows)` and
    /// `RingPool::new(seats, rings)`, NVIDIA's `enable_verify(lanes)`.
    #[must_use]
    pub const fn counted(states: usize, shadows: usize, lanes: usize, rings: usize) -> Self {
        Self {
            state: Some(states),
            shadow: Some(shadows),
            lane: Some(lanes),
            ring: Some(rings),
        }
    }

    const fn of(self, kind: RecordKind) -> Option<usize> {
        match kind {
            RecordKind::State => self.state,
            RecordKind::Shadow => self.shadow,
            RecordKind::Lane => self.lane,
            RecordKind::Ring => self.ring,
            RecordKind::Replay | RecordKind::PassScratch => None,
        }
    }

    /// The size bound of a table: the sum of its kinds' caps, `None` where any is uncapped.
    const fn table(self, table: RecordTable) -> Option<usize> {
        match table {
            RecordTable::States => match (self.state, self.shadow) {
                (Some(states), Some(shadows)) => Some(states + shadows),
                _ => None,
            },
            RecordTable::Lanes => self.lane,
            RecordTable::Rings => self.ring,
            RecordTable::Replay | RecordTable::PassScratch => None,
        }
    }
}

/// **The order a give-back takes spares in** ([`PoolRecords::give_back_spare`], step 4a-2): groups
/// of kinds, each group's spares given before the next group's, within a group table by table (in
/// the order the group names them) and in each table the slot a take reaches last first. A spare
/// counts as the kind that last held it (`RecordTable::first_kind` for a slot never taken); the
/// spares of a kind no group names are given after every named group, table by table. Stated by the
/// device at construction ([`PoolRecords::give_back_in`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GiveBackOrder(pub &'static [&'static [RecordKind]]);

impl GiveBackOrder {
    /// **Step 4a's order, unchanged**: rings (optional records), then lanes, then the states table
    /// (states and shadows together, in slot order).
    pub const DEFAULT: Self = Self(&[
        &[RecordKind::Ring],
        &[RecordKind::Lane],
        &[RecordKind::State, RecordKind::Shadow],
    ]);
}

impl Default for GiveBackOrder {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// **The one hysteresis rule** (ruling 2): a record its seat gives back stays backed as a spare
/// ([`PoolRecords::give`]), so the next take maps nothing; a trim ([`PoolRecords::spares_past_kept`])
/// gives back every spare of a table past this many, the CPU's `trim` (an idle seat is unmade only
/// while another is made). A give-back under pressure ([`PoolRecords::give_back_spare`]) may take
/// the kept ones too.
pub const SPARE_RECORDS_KEPT: usize = 1;

/// **What a take answered.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TakeOutcome {
    /// The seat holds `slot` (taken now, or the one it held); `backed` whether memory is behind it.
    Taken { slot: u32, backed: bool },
    /// No slot to give by count: the cap of a counted road, a seat outside the id bound, or (for a
    /// bookkeeping take) nothing free. Nothing moved.
    NoSlot,
    /// **The slot needs memory the device could not give now** ([`PoolRecords::take_mapped`]):
    /// `short` what the map is short of. Nothing moved: the seat holds no slot and the slot stays free.
    Dry { short: Short },
}

/// **Whether a seat holds a promise** (the target's request granted), as the records read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PromiseMark {
    /// The target has said nothing yet: a ring is shielded from the reclaim's first tier (AMD's
    /// `promised` starts `true`, so a target that never says keeps the idle-pass rule alone), and no
    /// record is wanted for it.
    #[default]
    Unsaid,
    /// A promise is held: its records are wanted, its ring is shielded from the first tier.
    Held,
    /// The request is over (or never granted): nothing wanted, the ring first to go.
    Over,
}

impl PromiseMark {
    /// Whether the seat's ring is kept from the reclaim's first tier.
    #[must_use]
    pub const fn shields_ring(self) -> bool {
        !matches!(self, Self::Over)
    }

    /// Whether the seat's records count in what the promised seats still want.
    #[must_use]
    pub const fn wants_records(self) -> bool {
        matches!(self, Self::Held)
    }
}

/// **One slot table**: owners, backing and the free slots in take order.
#[derive(Clone, Debug)]
pub(crate) struct SlotTable {
    owner: Vec<Option<(RecordKind, usize)>>,
    /// The kind that last held each slot (kept when it is given back), `None` for one never taken.
    kind: Vec<Option<RecordKind>>,
    backing: Vec<Option<SlotBacking>>,
    /// Free slots, the next taken at the front.
    free: VecDeque<u32>,
    order: FreeOrder,
    /// The table's size bound, `None` to grow.
    cap: Option<usize>,
}

impl SlotTable {
    fn new(order: FreeOrder, cap: Option<usize>) -> Self {
        let size = cap.unwrap_or(0);
        Self {
            owner: vec![None; size],
            kind: vec![None; size],
            backing: vec![None; size],
            free: (0..size)
                .filter_map(|slot| u32::try_from(slot).ok())
                .collect(),
            order,
            cap,
        }
    }

    fn len(&self) -> usize {
        self.owner.len()
    }

    pub(crate) fn backed(&self, slot: u32) -> bool {
        self.backing_of(slot).is_some()
    }

    /// The kind a free (or held) slot counts as: the kind that last held it.
    pub(crate) fn kind_of(&self, slot: u32, table: RecordTable) -> RecordKind {
        usize::try_from(slot)
            .ok()
            .and_then(|slot| self.kind.get(slot).copied().flatten())
            .unwrap_or(table.first_kind())
    }

    /// Whether `slot` is held now.
    fn is_held(&self, slot: u32) -> bool {
        usize::try_from(slot)
            .ok()
            .and_then(|slot| self.owner.get(slot))
            .is_some_and(Option::is_some)
    }

    pub(crate) fn backing_of(&self, slot: u32) -> Option<&SlotBacking> {
        self.backing
            .get(usize::try_from(slot).ok()?)
            .and_then(Option::as_ref)
    }

    fn set_backing(&mut self, slot: u32, backing: Option<SlotBacking>) {
        if let Some(held) = usize::try_from(slot)
            .ok()
            .and_then(|slot| self.backing.get_mut(slot))
        {
            *held = backing;
        }
    }

    /// The slots a take can still reach by count: the free ones and the ones the cap leaves to grow.
    fn free_by_count(&self) -> usize {
        self.free.len().saturating_add(
            self.cap
                .map_or(usize::MAX, |cap| cap.saturating_sub(self.len())),
        )
    }

    /// The slot a take would give: the first free slot in take order that holds memory, else the
    /// first free slot, else a new slot where the cap leaves room.
    fn peek(&self, prefer: impl Fn(u32) -> bool) -> Option<u32> {
        self.free
            .iter()
            .copied()
            .find(|&slot| prefer(slot))
            .or_else(|| self.free.front().copied())
            .or_else(|| {
                (self.cap.is_none_or(|cap| self.len() < cap))
                    .then(|| u32::try_from(self.len()).ok())
                    .flatten()
            })
    }

    /// Takes `slot` (a [`Self::peek`] answer) for `owner`.
    fn claim(&mut self, slot: u32, owner: (RecordKind, usize)) {
        if let Some(at) = self.free.iter().position(|&free| free == slot) {
            self.free.remove(at);
        } else if usize::try_from(slot).is_ok_and(|slot| slot == self.len()) {
            self.owner.push(None);
            self.kind.push(None);
            self.backing.push(None);
        }
        let Ok(at) = usize::try_from(slot) else {
            return;
        };
        if let Some(held) = self.owner.get_mut(at) {
            *held = Some(owner);
        }
        if let Some(kind) = self.kind.get_mut(at) {
            *kind = Some(owner.0);
        }
    }

    /// Gives `slot` back to the free slots in the table's order; its backing stays.
    fn release(&mut self, slot: u32) {
        if let Some(held) = usize::try_from(slot)
            .ok()
            .and_then(|slot| self.owner.get_mut(slot))
        {
            *held = None;
        }
        match self.order {
            FreeOrder::Lowest => {
                let at = self.free.partition_point(|&free| free < slot);
                self.free.insert(at, slot);
            }
            FreeOrder::Oldest => self.free.push_back(slot),
        }
    }

    /// The free slots in take order.
    pub(crate) fn free_slots(&self) -> impl DoubleEndedIterator<Item = u32> + '_ {
        self.free.iter().copied()
    }

    /// The free slots that hold memory: the spares.
    fn spares(&self) -> usize {
        self.free.iter().filter(|&&slot| self.backed(slot)).count()
    }

    /// Every slot no owner holds again, in slot order (a reset).
    fn reset(&mut self) {
        self.owner.iter_mut().for_each(|owner| *owner = None);
        self.free = (0..self.len())
            .filter_map(|slot| u32::try_from(slot).ok())
            .collect();
    }
}

/// **The record pools of one model's workspace**: per-kind slot tables, which slot each seat holds,
/// and the drafter ring's pass clock, pins, promises and ride marks. Pure bookkeeping; every rank of
/// a tensor group keeps the same tables by the same calls, so a record names one slot on every card.
#[derive(Clone, Debug)]
pub struct PoolRecords {
    seats: usize,
    caps: RecordCaps,
    pub(crate) states: SlotTable,
    pub(crate) lanes: SlotTable,
    pub(crate) rings: SlotTable,
    pub(crate) replays: SlotTable,
    pub(crate) scratches: SlotTable,
    own: Vec<Option<u32>>,
    shadow: Vec<Option<u32>>,
    lane: Vec<Option<u32>>,
    ring: Vec<Option<u32>>,
    /// The target passes counted so far ([`Self::appended`]).
    clock: u64,
    /// The pass at which each seat last appended, or took its ring.
    used: Vec<u64>,
    /// Seats a transfer in flight writes or names: their ring is never reclaimed.
    pinned: Vec<bool>,
    promise: Vec<PromiseMark>,
    /// Seats whose ring rides their promise (the ring rule of 2026-11-19).
    ahead: Vec<bool>,
    /// Whether the drafter knows each seat's context (AMD's `held(seat).is_some()`): known from the
    /// start and after a reset, unknown once forgotten ([`Self::note_context`]).
    context: Vec<bool>,
    /// **Seats whose request runs undrafted** ([`Self::draft`]): no verify shadow and no ring is
    /// wanted for them.
    undrafted: Vec<bool>,
    dry: u64,
    pub(crate) rule: crate::record_demand::RecordRule,
    /// The order a give-back takes spares in ([`GiveBackOrder`]).
    pub(crate) give_back_order: GiveBackOrder,
    /// The spare states a give-back keeps mapped ([`Self::keep_spare_states`]).
    pub(crate) state_floor: usize,
}

impl PoolRecords {
    /// **Tables for `seats` ids** (the id bound, table bytes only) under `caps`, every record charged
    /// by `rule`. States and lanes hand out the lowest free slot first, rings the slot free longest.
    #[must_use]
    pub fn new(seats: usize, caps: RecordCaps, rule: crate::record_demand::RecordRule) -> Self {
        Self {
            seats,
            caps,
            states: SlotTable::new(FreeOrder::Lowest, caps.table(RecordTable::States)),
            lanes: SlotTable::new(FreeOrder::Lowest, caps.table(RecordTable::Lanes)),
            rings: SlotTable::new(FreeOrder::Oldest, caps.table(RecordTable::Rings)),
            replays: SlotTable::new(FreeOrder::Lowest, None),
            scratches: SlotTable::new(FreeOrder::Lowest, None),
            own: vec![None; seats],
            shadow: vec![None; seats],
            lane: vec![None; seats],
            ring: vec![None; seats],
            clock: 0,
            used: vec![0; seats],
            pinned: vec![false; seats],
            promise: vec![PromiseMark::Unsaid; seats],
            ahead: vec![false; seats],
            context: vec![true; seats],
            undrafted: vec![false; seats],
            dry: 0,
            rule,
            give_back_order: GiveBackOrder::DEFAULT,
            state_floor: 0,
        }
    }

    /// **The give-back order the device states** ([`GiveBackOrder`]; [`GiveBackOrder::DEFAULT`]
    /// otherwise). The Apple GPU's: replay rows, then checkpoints, then states.
    #[must_use]
    pub const fn give_back_in(mut self, order: GiveBackOrder) -> Self {
        self.give_back_order = order;
        self
    }

    /// **A give-back keeps at least `floor` spare states mapped** (the Apple GPU's: its import takes
    /// a spare state as its own): [`Self::give_back_spare`], [`Self::give_back_all_spares`] and a
    /// trim ([`Self::spares_past_kept`]) pass over the `floor` spares last held as a state that a
    /// take reaches first. Zero by default.
    pub const fn keep_spare_states(&mut self, floor: usize) {
        self.state_floor = floor;
    }

    /// The order a give-back takes spares in.
    #[must_use]
    pub const fn give_back_order(&self) -> GiveBackOrder {
        self.give_back_order
    }

    /// **The device states its charges again** ([`crate::RecordRule`]): a backend whose records come
    /// and go with an attach (AMD's drafter rings, its verify shadows) states them before every
    /// reading of its demand.
    pub const fn set_rule(&mut self, rule: crate::record_demand::RecordRule) {
        self.rule = rule;
    }

    /// **The slots `table` has now**, held or free (a growing table's slots taken so far).
    #[must_use]
    pub fn table_slots(&self, table: RecordTable) -> usize {
        self.table(table).len()
    }

    /// **Swaps the drafter rings' part of the tables with `other`'s** (AMD's one table, ADR-0069
    /// step 4): the ring table, its cap and charge, which ring each seat holds, the pass clock and
    /// each seat's last follow, the pins, the rides, the known contexts and the dry count. The
    /// states, shadows, lanes, replay rows and the promise marks stay. A drafter's own table lends
    /// its rings to its target's table at the attach and takes them back at the detach, so one
    /// table answers the demand of both. `false`, and nothing moves, where the id bounds differ.
    pub fn swap_rings(&mut self, other: &mut Self) -> bool {
        if self.seats != other.seats {
            return false;
        }
        std::mem::swap(&mut self.rings, &mut other.rings);
        std::mem::swap(&mut self.caps.ring, &mut other.caps.ring);
        std::mem::swap(&mut self.rule.ring, &mut other.rule.ring);
        std::mem::swap(&mut self.ring, &mut other.ring);
        std::mem::swap(&mut self.used, &mut other.used);
        std::mem::swap(&mut self.pinned, &mut other.pinned);
        std::mem::swap(&mut self.ahead, &mut other.ahead);
        std::mem::swap(&mut self.context, &mut other.context);
        std::mem::swap(&mut self.clock, &mut other.clock);
        std::mem::swap(&mut self.dry, &mut other.dry);
        true
    }

    /// The id bound.
    #[must_use]
    pub const fn seats(&self) -> usize {
        self.seats
    }

    /// The caps the tables were cut under.
    #[must_use]
    pub const fn caps(&self) -> RecordCaps {
        self.caps
    }

    pub(crate) const fn table(&self, table: RecordTable) -> &SlotTable {
        match table {
            RecordTable::States => &self.states,
            RecordTable::Lanes => &self.lanes,
            RecordTable::Rings => &self.rings,
            RecordTable::Replay => &self.replays,
            RecordTable::PassScratch => &self.scratches,
        }
    }

    const fn table_mut(&mut self, table: RecordTable) -> &mut SlotTable {
        match table {
            RecordTable::States => &mut self.states,
            RecordTable::Lanes => &mut self.lanes,
            RecordTable::Rings => &mut self.rings,
            RecordTable::Replay => &mut self.replays,
            RecordTable::PassScratch => &mut self.scratches,
        }
    }

    /// The per-seat slots of `kind`; `None` for the pool-scoped replay rows and pass scratch.
    const fn held_of(&self, kind: RecordKind) -> Option<&Vec<Option<u32>>> {
        match kind {
            RecordKind::State => Some(&self.own),
            RecordKind::Shadow => Some(&self.shadow),
            RecordKind::Lane => Some(&self.lane),
            RecordKind::Ring => Some(&self.ring),
            RecordKind::Replay | RecordKind::PassScratch => None,
        }
    }

    const fn held_of_mut(&mut self, kind: RecordKind) -> Option<&mut Vec<Option<u32>>> {
        match kind {
            RecordKind::State => Some(&mut self.own),
            RecordKind::Shadow => Some(&mut self.shadow),
            RecordKind::Lane => Some(&mut self.lane),
            RecordKind::Ring => Some(&mut self.ring),
            RecordKind::Replay | RecordKind::PassScratch => None,
        }
    }

    /// **The slot `seat` holds of `kind`**, `None` while it holds none (and always for the
    /// pool-scoped replay rows and pass scratch).
    #[must_use]
    pub fn slot(&self, kind: RecordKind, seat: usize) -> Option<u32> {
        self.held_of(kind)?.get(seat).copied().flatten()
    }

    /// Whether `seat`'s record of `kind` has memory behind it.
    #[must_use]
    pub fn backed(&self, kind: RecordKind, seat: usize) -> bool {
        self.slot(kind, seat)
            .is_some_and(|slot| self.table(kind.table()).backed(slot))
    }

    /// The memory behind `slot`, `None` for a slot with none.
    #[must_use]
    pub fn backing(&self, slot: RecordSlot) -> Option<&SlotBacking> {
        self.table(slot.table).backing_of(slot.slot)
    }

    /// **How many seats hold a record of `kind`** (for the replay rows, how many verify calls; for the pass scratch,
    /// whether a pass holds it).
    #[must_use]
    pub fn held(&self, kind: RecordKind) -> usize {
        self.held_of(kind).map_or_else(
            || {
                let table = self.table(kind.table());
                (0..table.len())
                    .filter_map(|slot| u32::try_from(slot).ok())
                    .filter(|&slot| table.is_held(slot))
                    .count()
            },
            |held| held.iter().flatten().count(),
        )
    }

    /// The free slots of `table`, in take order.
    #[must_use]
    pub fn free_slots(&self, table: RecordTable) -> Vec<u32> {
        self.table(table).free_slots().collect()
    }

    /// **The spares of `table`**: free slots still backed, which a take reuses mapping nothing.
    #[must_use]
    pub fn spares(&self, table: RecordTable) -> usize {
        self.table(table).spares()
    }

    /// **How many more records of `kind` a seat can take by count**: the kind's cap less those held,
    /// and the table's free slots (AMD's `own_spare`); unbounded under the one budget.
    #[must_use]
    pub fn takeable(&self, kind: RecordKind) -> usize {
        self.caps
            .of(kind)
            .map_or(usize::MAX, |cap| cap.saturating_sub(self.held(kind)))
            .min(self.table(kind.table()).free_by_count())
    }

    /// **The slot a take of `kind` for `seat` would answer**, nothing moved: the one it holds, or
    /// `None` where it would answer [`TakeOutcome::NoSlot`].
    fn next_slot(&self, kind: RecordKind, seat: usize) -> Option<u32> {
        let table = self.table(kind.table());
        self.next_slot_preferring(kind, seat, |slot| table.backed(slot))
    }

    /// [`Self::next_slot`] preferring the free slots `prefer` holds true of in place of the ones
    /// the table notes as backed.
    fn next_slot_preferring(
        &self,
        kind: RecordKind,
        seat: usize,
        prefer: impl Fn(u32) -> bool,
    ) -> Option<u32> {
        if let Some(held) = self.slot(kind, seat) {
            return Some(held);
        }
        if kind.pool_scoped() || seat >= self.seats || self.takeable(kind) == 0 {
            return None;
        }
        self.table(kind.table()).peek(prefer)
    }

    /// Takes `slot` for `seat` as `kind` (a [`Self::next_slot`] answer); a ring taken is used now
    /// and ends its ride.
    fn commit_take(&mut self, kind: RecordKind, seat: usize, slot: u32) {
        if self.slot(kind, seat) == Some(slot) {
            return;
        }
        self.table_mut(kind.table()).claim(slot, (kind, seat));
        if let Some(held) = self.held_of_mut(kind).and_then(|held| held.get_mut(seat)) {
            *held = Some(slot);
        }
        if kind == RecordKind::Ring {
            let clock = self.clock;
            if let Some(used) = self.used.get_mut(seat) {
                *used = clock;
            }
            // a ring taken ends its ride: a ring given back later never revives it
            if let Some(ahead) = self.ahead.get_mut(seat) {
                *ahead = false;
            }
        }
    }

    /// **Takes a record of `kind` for `seat`, bookkeeping alone**: the one it holds, else the first
    /// free slot that still holds memory, else the first free slot, else a new slot where no cap
    /// stops it. A caller that maps itself reads `backed` and maps where it is `false`; the road
    /// with the device is [`Self::take_mapped`]. The replay rows are pool-scoped and answer
    /// [`TakeOutcome::NoSlot`] here ([`Self::take_replay`]).
    pub fn take(&mut self, kind: RecordKind, seat: usize) -> TakeOutcome {
        let Some(slot) = self.next_slot(kind, seat) else {
            return TakeOutcome::NoSlot;
        };
        self.commit_take(kind, seat, slot);
        TakeOutcome::Taken {
            slot,
            backed: self.table(kind.table()).backed(slot),
        }
    }

    /// **[`Self::take`] for a backend whose housing keeps the memory behind its slots** (AMD's
    /// `StateRecords` and `RingCache`, ADR-0069 step 4's AMD adoption): the first free slot in take
    /// order that `prefer` holds true of (a record its housing still has mapped), else the first free
    /// slot, else a new slot where no cap stops it; the table's own backing notes are not read.
    /// `backed` answers the table's note, which such a backend never sets (it answers `false`); the
    /// caller asks its housing and maps where it must.
    pub fn take_preferring(
        &mut self,
        kind: RecordKind,
        seat: usize,
        prefer: impl Fn(u32) -> bool,
    ) -> TakeOutcome {
        let Some(slot) = self.next_slot_preferring(kind, seat, prefer) else {
            return TakeOutcome::NoSlot;
        };
        self.commit_take(kind, seat, slot);
        TakeOutcome::Taken {
            slot,
            backed: self.table(kind.table()).backed(slot),
        }
    }

    /// **[`Self::take`] with the device**: a slot that holds no memory is mapped with `parts`
    /// (`backed` of `reserve` allocated now) before it is taken, the slot the seat already holds
    /// too (one a bookkeeping [`Self::take`] or a [`Self::set_backing`] with `None` left without
    /// memory: step 4a's review, Medium 1), and a spare handed to a new seat is zeroed first. Where
    /// the device needs room the answer is [`TakeOutcome::Dry`] and **nothing is taken**: a new
    /// seat holds no slot, the slot stays free, the ring keeps its ride (a seat that held the slot
    /// already keeps holding it, still without memory).
    ///
    /// # Errors
    /// The device's refusal to map or zero.
    pub fn take_mapped<D: crate::RecordDevice>(
        &mut self,
        device: &mut D,
        kind: RecordKind,
        seat: usize,
        parts: &[RecordPart],
        (backed, reserve): (u64, u64),
    ) -> Result<TakeOutcome, D::Error> {
        let Some(slot) = self.next_slot(kind, seat) else {
            return Ok(TakeOutcome::NoSlot);
        };
        let at = RecordSlot {
            table: kind.table(),
            slot,
        };
        let mut mapped = None;
        let held = self.slot(kind, seat) == Some(slot);
        if self.table(kind.table()).backed(slot) {
            if !held {
                device.zero_record(at)?;
            }
        } else {
            match device.map_record(crate::RecordAsk {
                slot: at,
                kind,
                owner: seat,
                parts,
                backed,
                reserve,
            })? {
                crate::RecordMapped::Mapped => {
                    mapped = Some(SlotBacking {
                        parts: parts.to_vec(),
                        backed,
                        reserve,
                    });
                }
                crate::RecordMapped::NeedsRoom { short } => {
                    return Ok(TakeOutcome::Dry { short });
                }
            }
        }
        // taken after the map (a new slot of a growing table exists only from here)
        self.commit_take(kind, seat, slot);
        if mapped.is_some() {
            self.table_mut(kind.table()).set_backing(slot, mapped);
        }
        Ok(TakeOutcome::Taken { slot, backed: true })
    }

    /// **Takes a replay record for a verify call, "at least this size"** (step 4a-2, the Apple GPU's
    /// replay rows): a spare whose parts hold at least `parts` at every place is taken (zeroed
    /// first); otherwise a free slot with no memory (or a new one) is mapped at `parts`, `backed` of
    /// `reserve` allocated now, a narrower spare left as it is. Answers the slot the call names the
    /// record by; [`TakeOutcome::Dry`] where the device needs room, nothing taken.
    ///
    /// # Errors
    /// The device's refusal to map or zero.
    pub fn take_replay<D: crate::RecordDevice>(
        &mut self,
        device: &mut D,
        parts: &[RecordPart],
        (backed, reserve): (u64, u64),
    ) -> Result<TakeOutcome, D::Error> {
        let table = &self.replays;
        let spare = table
            .free_slots()
            .filter(|&slot| {
                table
                    .backing_of(slot)
                    .is_some_and(|backing| holds_at_least(&backing.parts, parts))
            })
            .min_by_key(|&slot| table.backing_of(slot).map_or(0, |backing| backing.reserve));
        let at = |slot| RecordSlot {
            table: RecordTable::Replay,
            slot,
        };
        let owner = (RecordKind::Replay, crate::RecordAsk::POOL_SCOPED);
        if let Some(slot) = spare {
            device.zero_record(at(slot))?;
            self.replays.claim(slot, owner);
            return Ok(TakeOutcome::Taken { slot, backed: true });
        }
        let table = &self.replays;
        let Some(slot) = table
            .free_slots()
            .find(|&slot| !table.backed(slot))
            .or_else(|| u32::try_from(table.len()).ok())
        else {
            return Ok(TakeOutcome::NoSlot);
        };
        match device.map_record(crate::RecordAsk {
            slot: at(slot),
            kind: RecordKind::Replay,
            owner: crate::RecordAsk::POOL_SCOPED,
            parts,
            backed,
            reserve,
        })? {
            crate::RecordMapped::Mapped => {
                self.replays.claim(slot, owner);
                self.replays.set_backing(
                    slot,
                    Some(SlotBacking {
                        parts: parts.to_vec(),
                        backed,
                        reserve,
                    }),
                );
                Ok(TakeOutcome::Taken { slot, backed: true })
            }
            crate::RecordMapped::NeedsRoom { short } => Ok(TakeOutcome::Dry { short }),
        }
    }

    /// **A verify call gives its replay record back; one spare is kept, the widest** (step 4a-2):
    /// of the free replay records with memory (the one given among them), the one with the largest
    /// charge stays (the one already spare on a tie) and every other is unmapped. Answers the slots
    /// given back to the device. An unmap refused with the ordinary `BUSY` leaves that record a
    /// spare too (a later give takes it).
    ///
    /// # Errors
    /// A device refusal that is not the ordinary `BUSY`, or [`crate::PoolRefusal::Fault`] for a slot
    /// no verify call holds.
    pub fn give_replay<D: crate::RecordDevice>(
        &mut self,
        device: &mut D,
        slot: u32,
    ) -> Result<Vec<u32>, D::Error> {
        if !self.replays.is_held(slot) {
            return Err(D::pool_refusal(crate::PoolRefusal::Fault {
                detail: format!("a give of replay record {slot} no verify call holds"),
            }));
        }
        self.replays.release(slot);
        let table = &self.replays;
        let charge = |slot: u32| table.backing_of(slot).map_or(0, |backing| backing.reserve);
        // the widest stays; on a tie the one already spare (any slot but the one given)
        let kept = table
            .free_slots()
            .filter(|&free| table.backed(free))
            .max_by_key(|&free| (charge(free), free != slot));
        let given: Vec<u32> = table
            .free_slots()
            .filter(|&free| table.backed(free) && Some(free) != kept)
            .collect();
        let mut unmapped = Vec::with_capacity(given.len());
        for free in given {
            let at = RecordSlot {
                table: RecordTable::Replay,
                slot: free,
            };
            match device.unmap_record(at) {
                Ok(_) => {
                    self.replays.set_backing(free, None);
                    unmapped.push(free);
                }
                Err(error) if D::is_ordinary_busy(&error) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(unmapped)
    }

    /// **The replay record a verify call holds or a spare keeps that holds at least `bytes`**:
    /// whether one exists (held or free, with memory).
    #[must_use]
    pub fn replay_covers(&self, bytes: u64) -> bool {
        let table = &self.replays;
        (0..table.len())
            .filter_map(|slot| u32::try_from(slot).ok())
            .filter_map(|slot| table.backing_of(slot))
            .any(|backing| backing.reserve >= bytes)
    }

    /// **Takes the pass scratch for a pass wider than the floor word, "at least this size"** (the coordinator's design of
    /// 2026-12-08): the one region, held or spare, whose parts hold at least `parts` at every place is taken as it stands (a
    /// spare zeroed first); a narrower region is resized to `parts` (the device maps the difference); with no region a new
    /// one is mapped at `parts`, `backed` of `reserve` allocated now. Answers its slot; [`TakeOutcome::Dry`] where the device
    /// needs room, nothing taken and a narrower region left as it stood, held or spare.
    ///
    /// # Errors
    /// The device's refusal to map, resize or zero.
    pub fn take_pass_scratch<D: crate::RecordDevice>(
        &mut self,
        device: &mut D,
        parts: &[RecordPart],
        (backed, reserve): (u64, u64),
    ) -> Result<TakeOutcome, D::Error> {
        let at = |slot| RecordSlot {
            table: RecordTable::PassScratch,
            slot,
        };
        let owner = (RecordKind::PassScratch, crate::RecordAsk::POOL_SCOPED);
        let asked = SlotBacking {
            parts: parts.to_vec(),
            backed,
            reserve,
        };
        if let Some((slot, standing, held)) = self.scratch_region() {
            if holds_at_least(&standing.parts, parts) {
                if !held {
                    device.zero_record(at(slot))?;
                }
            } else {
                match device.resize_record(crate::RecordResize {
                    slot: at(slot),
                    from: &standing.parts,
                    to: parts,
                    backed,
                    reserve,
                })? {
                    crate::RecordMapped::Mapped => self.scratches.set_backing(slot, Some(asked)),
                    crate::RecordMapped::NeedsRoom { short } => {
                        return Ok(TakeOutcome::Dry { short });
                    }
                }
            }
            if !held {
                self.scratches.claim(slot, owner);
            }
            return Ok(TakeOutcome::Taken { slot, backed: true });
        }
        let table = &self.scratches;
        let Some(slot) = table
            .free_slots()
            .next()
            .or_else(|| u32::try_from(table.len()).ok())
        else {
            return Ok(TakeOutcome::NoSlot);
        };
        match device.map_record(crate::RecordAsk {
            slot: at(slot),
            kind: RecordKind::PassScratch,
            owner: crate::RecordAsk::POOL_SCOPED,
            parts,
            backed,
            reserve,
        })? {
            crate::RecordMapped::Mapped => {
                self.scratches.claim(slot, owner);
                self.scratches.set_backing(slot, Some(asked));
                Ok(TakeOutcome::Taken { slot, backed: true })
            }
            crate::RecordMapped::NeedsRoom { short } => Ok(TakeOutcome::Dry { short }),
        }
    }

    /// **The pass scratch goes back** (no seat seated at a wider word writes its prompt, or a room road takes the region):
    /// released, and kept mapped as the one spare where `keep`, else unmapped (an unmap refused with the ordinary `BUSY`
    /// leaves it the spare). Answers the bytes unmapped; nothing where no region is mapped or held.
    ///
    /// # Errors
    /// A device refusal of the unmap that is not the ordinary `BUSY`.
    pub fn give_pass_scratch<D: crate::RecordDevice>(
        &mut self,
        device: &mut D,
        keep: bool,
    ) -> Result<u64, D::Error> {
        let table = &self.scratches;
        let Some(slot) = (0..table.len())
            .filter_map(|slot| u32::try_from(slot).ok())
            .find(|&slot| table.backed(slot) || table.is_held(slot))
        else {
            return Ok(0);
        };
        if self.scratches.is_held(slot) {
            self.scratches.release(slot);
        }
        if keep || !self.scratches.backed(slot) {
            return Ok(0);
        }
        match device.unmap_record(RecordSlot {
            table: RecordTable::PassScratch,
            slot,
        }) {
            Ok(bytes) => {
                self.scratches.set_backing(slot, None);
                Ok(bytes)
            }
            Err(error) if D::is_ordinary_busy(&error) => Ok(0),
            Err(error) => Err(error),
        }
    }

    /// **The pass scratch's region**: its slot, its memory and whether a pass holds it (`false`: the spare); `None` with no
    /// region mapped.
    #[must_use]
    pub fn pass_scratch(&self) -> Option<(u32, &SlotBacking, bool)> {
        let table = &self.scratches;
        (0..table.len())
            .filter_map(|slot| u32::try_from(slot).ok())
            .find_map(|slot| {
                table
                    .backing_of(slot)
                    .map(|backing| (slot, backing, table.is_held(slot)))
            })
    }

    /// [`Self::pass_scratch`] with its memory cloned, for a take that moves the table.
    fn scratch_region(&self) -> Option<(u32, SlotBacking, bool)> {
        self.pass_scratch()
            .map(|(slot, backing, held)| (slot, backing.clone(), held))
    }

    /// **Notes that `slot` holds memory** (a caller that mapped after a bookkeeping
    /// [`Self::take`]), or that it holds no memory now (`None`, after an unmap).
    pub fn set_backing(&mut self, slot: RecordSlot, backing: Option<SlotBacking>) {
        self.table_mut(slot.table).set_backing(slot.slot, backing);
    }

    /// **Gives `seat`'s record of `kind` back**; answers the slot it held. **The hysteresis rule**
    /// (ruling 2): the slot keeps its memory as a spare, so the next take maps nothing; what gives
    /// memory back is [`Self::spares_past_kept`] or [`Self::give_back_spare`].
    pub fn give(&mut self, kind: RecordKind, seat: usize) -> Option<u32> {
        let slot = self
            .held_of_mut(kind)?
            .get_mut(seat)
            .and_then(Option::take)?;
        self.table_mut(kind.table()).release(slot);
        Some(slot)
    }

    /// **The shadow becomes `seat`'s state at a commit and the slot the state held goes back** (AMD's
    /// `adopt_shadow`); a seat that holds no state adopts nothing and its shadow goes back. Answers
    /// the slot given back.
    pub fn adopt(&mut self, seat: usize) -> Option<u32> {
        let shadow = self.shadow.get_mut(seat).and_then(Option::take)?;
        let freed = match self.own.get_mut(seat) {
            Some(own) if own.is_some() => {
                let old = own.replace(shadow);
                if let Ok(at) = usize::try_from(shadow) {
                    if let Some(owner) = self.states.owner.get_mut(at) {
                        *owner = Some((RecordKind::State, seat));
                    }
                    if let Some(kind) = self.states.kind.get_mut(at) {
                        *kind = Some(RecordKind::State);
                    }
                }
                old
            }
            _ => Some(shadow),
        };
        if let Some(slot) = freed {
            self.states.release(slot);
        }
        freed
    }

    /// **Takes a lane for each of `seats` at once** (a verify pass): every seat that holds none
    /// takes one, or, where the lanes free by count are fewer, none does and the answer is
    /// [`TakeOutcome::NoSlot`] (NVIDIA's `no free verification lane`). Answers each seat's lane in
    /// order.
    pub fn take_lanes(&mut self, seats: &[usize]) -> Result<Vec<u32>, TakeOutcome> {
        let needed = seats
            .iter()
            .filter(|&&seat| self.slot(RecordKind::Lane, seat).is_none())
            .count();
        if needed > self.takeable(RecordKind::Lane) || seats.iter().any(|&seat| seat >= self.seats)
        {
            return Err(TakeOutcome::NoSlot);
        }
        let mut lanes = Vec::with_capacity(seats.len());
        for &seat in seats {
            match self.take(RecordKind::Lane, seat) {
                TakeOutcome::Taken { slot, .. } => lanes.push(slot),
                refused => return Err(refused),
            }
        }
        Ok(lanes)
    }

    /// **Notes whether `seat` holds a promise** ([`PromiseMark`]); a promise given back takes the
    /// ring's ride with it.
    pub fn promise(&mut self, seat: usize, promised: bool) {
        if let Some(mark) = self.promise.get_mut(seat) {
            *mark = if promised {
                PromiseMark::Held
            } else {
                PromiseMark::Over
            };
        }
        if !promised {
            self.hold_ahead(seat, false);
        }
    }

    /// **Notes whether `seat`'s request drafts** (`SeatPool::store_promise_drafts`): a seat that
    /// does not wants no verify shadow and no ring. Every seat drafts until told otherwise.
    pub fn draft(&mut self, seat: usize, drafts: bool) {
        if let Some(undrafted) = self.undrafted.get_mut(seat) {
            *undrafted = !drafts;
        }
    }

    /// Whether `seat`'s request drafts ([`Self::draft`]).
    #[must_use]
    pub fn drafts(&self, seat: usize) -> bool {
        !self.undrafted.get(seat).copied().unwrap_or(false)
    }

    /// `seat`'s promise mark.
    #[must_use]
    pub fn promise_mark(&self, seat: usize) -> PromiseMark {
        self.promise.get(seat).copied().unwrap_or_default()
    }

    /// **Pins or unpins `seat`'s ring**: a pinned ring is never reclaimed (an import writes it while
    /// its seat takes no word).
    pub fn pin(&mut self, seat: usize, pinned: bool) {
        if let Some(slot) = self.pinned.get_mut(seat) {
            *slot = pinned;
        }
    }

    /// **Marks whether `seat`'s ring rides its promise** (the ring rule of 2026-11-19): `true` where
    /// the target held a ring's bytes ahead beside the promise, `false` where it could not or the
    /// hold ended. Cleared by the ring's take, the promise given back and a reset.
    pub fn hold_ahead(&mut self, seat: usize, held: bool) {
        if let Some(slot) = self.ahead.get_mut(seat) {
            *slot = held;
        }
    }

    /// **Whether `seat`'s ring rides its promise and is still to be taken** (AMD's
    /// `ring_held_ahead`): held ahead, its context known and no ring held yet.
    #[must_use]
    pub fn held_ahead(&self, seat: usize) -> bool {
        self.ahead.get(seat).copied().unwrap_or(false)
            && self.context_known(seat)
            && self.slot(RecordKind::Ring, seat).is_none()
    }

    /// **Notes whether the drafter knows `seat`'s context** (AMD's `held(seat).is_some()`): known
    /// from the start; a seat forgotten (`forget_seat`) is unknown, and its ring's ride goes with it.
    pub fn note_context(&mut self, seat: usize, known: bool) {
        if let Some(slot) = self.context.get_mut(seat) {
            *slot = known;
        }
        if !known {
            self.hold_ahead(seat, false);
        }
    }

    /// Whether the drafter knows `seat`'s context.
    #[must_use]
    pub fn context_known(&self, seat: usize) -> bool {
        self.context.get(seat).copied().unwrap_or(false)
    }

    /// **How many rings ride the promises of the seats `counted` admits** (still to be taken).
    #[must_use]
    pub fn rings_riding(&self, counted: impl Fn(usize) -> bool) -> usize {
        (0..self.seats)
            .filter(|&seat| counted(seat) && self.held_ahead(seat))
            .count()
    }

    /// **Whether a ring is free by count for `seat`'s promise**: more rings free by count than ride
    /// the other seats' promises (AMD's `ring_free_by_count`); always under the one budget.
    #[must_use]
    pub fn ring_free_by_count(&self, seat: usize) -> bool {
        let riding = self.rings_riding(|other| other != seat);
        self.rings.free_by_count() > riding
    }

    /// **Holds `seat`'s ring ahead with its promise where it may ride it** (AMD's `hold_ring_ahead`):
    /// the rings are records of the budget ([`crate::RecordRule::ring`]), the drafter knows the
    /// seat's context (`context_known`), the seat holds no ring, and one is free by count. Answers
    /// whether it rides; a seat that rides keeps riding.
    pub fn ride(&mut self, seat: usize, context_known: bool) -> bool {
        if self.held_ahead(seat) {
            return true;
        }
        let rides = self.rule.ring.is_some()
            && context_known
            && self.slot(RecordKind::Ring, seat).is_none()
            && self.ring_free_by_count(seat);
        if rides {
            self.hold_ahead(seat, true);
        }
        rides
    }

    /// **Lets go of the rings riding the promises of the seats `seats` admits**; answers the seats
    /// whose ring went (AMD's `drop_rings_ahead`).
    pub fn drop_rings_ahead(&mut self, seats: impl Fn(usize) -> bool) -> Vec<usize> {
        let dropped: Vec<usize> = (0..self.seats)
            .filter(|&seat| seats(seat) && self.held_ahead(seat))
            .collect();
        for &seat in &dropped {
            self.hold_ahead(seat, false);
        }
        dropped
    }

    /// **A target pass ran and appended to `seats`**: the pass is counted, and each of them that
    /// holds a ring is followed at it.
    pub fn appended(&mut self, seats: impl IntoIterator<Item = usize>) {
        self.clock += 1;
        for seat in seats {
            if self.slot(RecordKind::Ring, seat).is_some()
                && let Some(used) = self.used.get_mut(seat)
            {
                *used = self.clock;
            }
        }
    }

    /// **The one ring reclaim policy** (ADR-0069 §3, ruling 1): of the seats that hold a ring, are
    /// not `busy` (this pass's seats), not pinned and not `newcomer`:
    ///
    /// 1. **first tier**: those that hold no promise ([`PromiseMark::shields_ring`] false), the least
    ///    recently followed first;
    /// 2. **second tier**: the promised ones that appended in none of the last
    ///    [`RING_RECLAIM_PASSES`] passes, the least recently followed first;
    ///
    /// the lower seat on a tie. Nothing moves. The caller forgets the victim's drafter context (its
    /// target context stays).
    #[must_use]
    pub fn ring_victim(&self, newcomer: usize, busy: &[usize]) -> Option<usize> {
        let clock = self.clock;
        (0..self.seats)
            .filter(|&other| {
                other != newcomer
                    && self.slot(RecordKind::Ring, other).is_some()
                    && !busy.contains(&other)
                    && !self.pinned.get(other).copied().unwrap_or(false)
                    && (!self.promise_mark(other).shields_ring()
                        || clock.saturating_sub(self.used_at(other)) >= RING_RECLAIM_PASSES)
            })
            .min_by_key(|&other| {
                (
                    self.promise_mark(other).shields_ring(),
                    self.used_at(other),
                    other,
                )
            })
    }

    fn used_at(&self, seat: usize) -> u64 {
        self.used.get(seat).copied().unwrap_or(0)
    }

    /// **Hands `newcomer` the ring of an idle seat when the ring pool is dry** (no ring free by
    /// count): [`Self::ring_victim`]'s seat gives its ring and `newcomer` takes that very ring.
    /// Answers the victim, whose drafter context the caller forgets; `None`, and nothing moves, where
    /// a ring is free, no seat qualifies, or `newcomer` holds a ring or is outside the pool.
    pub fn reclaim_ring(&mut self, newcomer: usize, busy: &[usize]) -> Option<usize> {
        if self.rings.free_by_count() > 0 {
            return None;
        }
        self.reclaim_ring_beside_unbacked(newcomer, busy)
    }

    /// **[`Self::reclaim_ring`] beside free rings the device cannot back** (the one budget's rings:
    /// a free ring has no memory and the budget holds none for it), so an idle seat's mapped ring is
    /// handed over under the same policy.
    pub fn reclaim_ring_beside_unbacked(
        &mut self,
        newcomer: usize,
        busy: &[usize],
    ) -> Option<usize> {
        if newcomer >= self.seats || self.slot(RecordKind::Ring, newcomer).is_some() {
            return None;
        }
        let victim = self.ring_victim(newcomer, busy)?;
        let ring = self.slot(RecordKind::Ring, victim)?;
        // the victim's ring goes straight to the newcomer: the free slots are as they were
        if let Some(held) = self.ring.get_mut(victim) {
            *held = None;
        }
        if let Some(owner) = usize::try_from(ring)
            .ok()
            .and_then(|slot| self.rings.owner.get_mut(slot))
        {
            *owner = Some((RecordKind::Ring, newcomer));
        }
        if let Some(held) = self.ring.get_mut(newcomer) {
            *held = Some(ring);
        }
        let clock = self.clock;
        if let Some(used) = self.used.get_mut(newcomer) {
            *used = clock;
        }
        self.hold_ahead(newcomer, false);
        Some(victim)
    }

    /// **Every ring back in the pool, no seat holding one, no ring riding, every context known**
    /// (AMD's `reset`); the rings keep their memory.
    pub fn reset_rings(&mut self) {
        self.ring.iter_mut().for_each(|ring| *ring = None);
        self.rings.reset();
        self.ahead.iter_mut().for_each(|held| *held = false);
        self.context.iter_mut().for_each(|known| *known = true);
    }

    /// **The spare states the floor keeps** ([`Self::keep_spare_states`]): the first `floor` spares
    /// of the states table last held as a state, in take order.
    pub(crate) fn floor_states(&self) -> Vec<u32> {
        let table = &self.states;
        table
            .free_slots()
            .filter(|&slot| {
                table.backed(slot) && table.kind_of(slot, RecordTable::States) == RecordKind::State
            })
            .take(self.state_floor)
            .collect()
    }

    /// **The spares of `table` past the kept ones** ([`SPARE_RECORDS_KEPT`], and on the states
    /// table at least the floor's, [`Self::keep_spare_states`]), the slot a take would reach last
    /// first: what a trim gives back, the caller unmapping each and noting it ([`Self::set_backing`]
    /// with `None`).
    #[must_use]
    pub fn spares_past_kept(&self, table: RecordTable) -> Vec<u32> {
        let floor = if table == RecordTable::States {
            self.floor_states()
        } else {
            Vec::new()
        };
        let slots = self.table(table);
        let spares: Vec<u32> = slots
            .free_slots()
            .rev()
            .filter(|&slot| slots.backed(slot) && !floor.contains(&slot))
            .collect();
        let kept = SPARE_RECORDS_KEPT.saturating_sub(floor.len());
        let past = spares.len().saturating_sub(kept);
        spares.into_iter().take(past).collect()
    }

    /// The dry asks counted ([`Self::count_dry`]).
    #[must_use]
    pub const fn dry(&self) -> u64 {
        self.dry
    }

    /// Counts a ring ask a dry pool could not answer.
    pub fn count_dry(&mut self) {
        self.dry += 1;
    }

    /// The pass clock.
    #[must_use]
    pub const fn clock(&self) -> u64 {
        self.clock
    }
}

/// Whether `held` holds at least `asked`'s bytes at every place `asked` names.
fn holds_at_least(held: &[RecordPart], asked: &[RecordPart]) -> bool {
    let at = |parts: &[RecordPart], place: RecordPlace| -> u64 {
        parts
            .iter()
            .filter(|part| part.place == place)
            .map(|part| part.bytes)
            .sum()
    };
    asked
        .iter()
        .all(|part| at(held, part.place) >= at(asked, part.place))
}
