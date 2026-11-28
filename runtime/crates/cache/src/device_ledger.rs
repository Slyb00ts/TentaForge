// =============================================================================
// File: device_ledger.rs
// Description: One ledger per device for everything it holds: workspaces' shares of the one byte budget `P` as pool
//              accounts (memory plan, acceptance cell A12; evidence/TF-P02-104/shared-device-ledger-design-20261115.md),
//              and since ADR-0069 step 2 the weights, fixed, graph and ordinary classes beside them, every class drawing
//              on the device's one room under a declared room rule
//              (evidence/TF-P02-104/adr0069-device-trait-shape-20261118.md, section 4).
// Example: let ledger = DeviceLedger::new(); let account = ledger.account(p, granule)?; let grant = account.request(bytes)?;
// =============================================================================
//! **One ledger over everything a device holds.**
//!
//! The opened device (the backend's device incarnation) owns one [`DeviceLedger`] and hands every holder an
//! [`Account`] of it ([`DeviceLedger::open`]). An account has a class ([`AccountClass`]):
//!
//! - **`Pool`**: a workspace's share of the device's one byte budget `P` ([`DeviceLedger::account`] is this form).
//!   Every map any pool account makes is a [`Grant`] of the one [`OneBudget`], so `mapped <= P_effective` binds the
//!   whole device, and the bytes an idle account has not mapped are free for the others. The budget exists while a pool
//!   account of it does: dropping the last one lets the next load choose a new `P`; the host writes one `P` a device, so
//!   a workspace attaching with another `P` is refused by name. A model added to a running server would be a new `P` and
//!   is outside this design (the host places every model of the composition before the first load).
//! - **`Weights`, `Fixed`, `Graph`, `Ordinary`** (ADR-0069 step 2, Spark's condition 1): a model's weights spans, its
//!   fixed part, the graph class under its own cap and the ordinary memory API under its rows and largest allocation.
//!   They take nothing of `P`; they draw on the device's room beside it.
//!
//! **One sequence for every class** (the design note's `reserve`/`back`/`unreserve`/`unback`, under today's names,
//! since a thing has one name): [`Account::request`] reserves, [`Account::mapped`] backs, [`Account::cancelled`] gives
//! an unbacked reservation back, [`Account::unmapped`] gives backed bytes back and [`Account::refused`] tells a driver's
//! refusal; [`Grant::split`] and [`Account::unreserve_part`] unwind a partly backed promise in order.
//!
//! **The room rule** ([`RoomRule`], Spark's condition 2): a ledger made with [`DeviceLedger::with_room`] reads the
//! device's live free bytes through a [`RoomSource`]; its room ([`DeviceLedger::room_now`]) is that less every unbacked
//! promise of every account (pending grants and holds ahead). Under [`RoomRule::BeforeMap`] every request and every
//! larger hold ahead is refused in advance when its new unbacked bytes do not fit that room
//! ([`ShortOf::Room`], by name, nothing taken), so a successful allocation is never the proof of room;
//! [`RoomRule::DriverRefuses`] ([`DeviceLedger::new`], AMD and NVIDIA) never reads it, byte for byte the ledger before.
//!
//! There is no global state: the ledger dies with the device that owns it.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::one_budget::{Grant, OneBudget, ShortOf, Shortfall};

/// A workspace could not attach to its device's ledger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mismatch {
    /// The `P` the device's ledger holds.
    pub held: u64,
    /// The `P` the attaching workspace named.
    pub asked: u64,
}

impl fmt::Display for Mismatch {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            out,
            "the device's one byte budget is {} bytes and this workspace was cut under {}: the host writes one P a device",
            self.held, self.asked
        )
    }
}

impl std::error::Error for Mismatch {}

/// **What an account holds of its device** (ADR-0069 step 2, Spark's condition 1): every class draws on the device's one
/// room; only `Pool` accounts share `P`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccountClass {
    /// A workspace's share of the one byte budget `P` ([`DeviceLedger::account`]), capped by ABI 52's `@budget`
    /// ([`Account::cap`]).
    Pool { p: u64 },
    /// A model's weights spans and prepared layouts (the CPU's Q8 tiles, Whisper's planes).
    Weights,
    /// A model's fixed part: a never-backed bookkeeping promise, code, id-bound tables.
    Fixed,
    /// The graph class under its own cap (rounded down to granules; the CPU's 1 GiB quota): its reserved, backed and
    /// held-ahead bytes together never pass it.
    Graph { cap: u64 },
    /// The ordinary memory API: at most `rows` live allocations (a request takes a row, given back with the allocation)
    /// of at most `most` granule-rounded bytes each (the CPU's 128 rows of 4 MiB).
    Ordinary { rows: u32, most: u64 },
}

/// **Who holds an account**: a model or a workspace, as the device numbers them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct OwnerKey(pub u64);

impl OwnerKey {
    /// The owner of an account opened by [`DeviceLedger::account`], which names none.
    pub const UNNAMED: Self = Self(u64::MAX);
}

/// **When the device's room is checked** (ADR-0069 step 2, Spark's condition 2; a device declares it once).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoomRule {
    /// The driver refuses what it cannot give (AMD KFD, CUDA): the ledger grants within `P` and a refused map is
    /// [`Account::refused`]. The live room is never read.
    DriverRefuses,
    /// An allocation may succeed and fail later (Linux overcommit's OOM kill, macOS swap): every request and every larger
    /// hold ahead is first held to the live room ([`DeviceLedger::room_now`]) and refused [`ShortOf::Room`] by name
    /// with nothing taken.
    BeforeMap,
}

/// **The device's live free bytes**, read at every decision and never cached by the ledger (AMD's
/// `device_memory().available()`, CUDA's free figure, Metal's working set less its allocations, the CPU's
/// `MemAvailable` less its resident reserve). It is read before the ledger's lock is taken, so it may itself read the
/// ledger. A device that cannot say answers zero (nothing fits), or `u64::MAX` to bound nothing.
pub trait RoomSource: Send + Sync {
    /// The bytes the device can still give now.
    fn free_now(&self) -> u64;
}

impl<F: Fn() -> u64 + Send + Sync> RoomSource for F {
    fn free_now(&self) -> u64 {
        self()
    }
}

#[derive(Debug)]
struct Live {
    budget: OneBudget,
    /// Bytes each live account has mapped, by account id.
    mapped: HashMap<u64, u64>,
    /// **Bytes each account holds ahead for maps it has promised** ([`Account::hold_ahead`]): free in the budget, but no
    /// other account's to take.
    ahead: HashMap<u64, u64>,
    /// Bytes of an account's pending grants drawn from its own hold ahead, given back to it when a grant is not mapped.
    drawn: HashMap<u64, u64>,
    /// **The most each capped account may hold** ([`Account::cap`]: a model's `@budget`, AMD's decision of 2026-11-16, a hard
    /// cap on its account and not a share of the device): its mapped bytes, its pending grants and its hold ahead together.
    caps: HashMap<u64, u64>,
    /// Bytes of each account's grants not yet mapped, cancelled or refused, for its cap.
    granted: HashMap<u64, u64>,
}

impl Live {
    /// **What account `id` may still take under its cap**, its mapped bytes and pending grants off it; unbounded without one.
    fn under_cap(&self, id: u64) -> u64 {
        self.caps.get(&id).map_or(u64::MAX, |cap| {
            cap.saturating_sub(self.mapped.get(&id).copied().unwrap_or(0))
                .saturating_sub(self.granted.get(&id).copied().unwrap_or(0))
        })
    }

    /// The grant of `bytes` to account `id` is no longer pending.
    fn settle_grant(&mut self, id: u64, bytes: u64) {
        let pending = self.granted.entry(id).or_insert(0);
        *pending -= bytes.min(*pending);
    }

    /// **The shortfall of `asked` (granule-rounded) bytes on pool account `id`'s own bounds**, `None` where they hold it:
    /// what the budget leaves free less the other accounts' holds ahead, within the cap less the account's mapped bytes
    /// and pending grants; [`ShortOf::Cap`] where the cap is below the budget's figure, else [`ShortOf::Budget`]. The one
    /// rule [`Account::request_with_peak`], [`Account::request_transient`] and [`Account::bounds_short`] answer by.
    fn bounds_short(&self, id: u64, asked: u64) -> Option<Shortfall> {
        let pool_free = self.budget.free().saturating_sub(self.others_ahead(id));
        let under_cap = self.under_cap(id);
        let free = pool_free.min(under_cap);
        (asked > free).then_some(Shortfall {
            asked,
            free,
            why: if under_cap < pool_free {
                ShortOf::Cap
            } else {
                ShortOf::Budget
            },
        })
    }

    /// Bytes every account but `id` holds ahead.
    fn others_ahead(&self, id: u64) -> u64 {
        self.ahead
            .iter()
            .filter(|(other, _)| **other != id)
            .map(|(_, bytes)| *bytes)
            .fold(0, u64::saturating_add)
    }

    /// Gives back to account `id`'s hold what it drew for a grant of `bytes` that will not be mapped.
    fn undraw(&mut self, id: u64, bytes: u64) {
        let drawn = self.drawn.entry(id).or_insert(0);
        let back = bytes.min(*drawn);
        *drawn -= back;
        *self.ahead.entry(id).or_insert(0) += back;
    }

    /// Bytes the pool accounts have promised and not backed: their pending grants and their holds ahead.
    fn promised(&self) -> u64 {
        self.granted
            .values()
            .chain(self.ahead.values())
            .copied()
            .fold(0, u64::saturating_add)
    }
}

/// **One account of a class other than `Pool`**: reservations, backing, a hold ahead and rows of its own, nothing of
/// `P`.
#[derive(Debug)]
struct ClassBook {
    class: AccountClass,
    granule: u64,
    /// Bytes requested and not yet mapped, cancelled or refused.
    pending: u64,
    /// Bytes mapped and not yet unmapped.
    backed: u64,
    /// Bytes held ahead ([`Account::hold_ahead`]).
    ahead: u64,
    /// Bytes of the pending grants drawn from the hold, given back to it when a grant is not mapped.
    drawn: u64,
    /// Rows of pending grants and of backed allocations (`Ordinary`'s live allocations).
    pending_rows: u32,
    backed_rows: u32,
}

impl ClassBook {
    fn round_up(&self, bytes: u64) -> u64 {
        bytes.div_ceil(self.granule).saturating_mul(self.granule)
    }

    /// `bytes` rounded up to granules, `None` past `u64::MAX`.
    fn checked_round_up(&self, bytes: u64) -> Option<u64> {
        bytes.div_ceil(self.granule).checked_mul(self.granule)
    }

    /// Bytes this account holds of its class's cap: reserved, backed and held ahead.
    fn held(&self) -> u64 {
        self.pending
            .saturating_add(self.backed)
            .saturating_add(self.ahead)
    }

    /// Bytes promised and not backed.
    fn promised(&self) -> u64 {
        self.pending.saturating_add(self.ahead)
    }

    /// A grant of `bytes`, whose map takes `peak` bytes of the device's room while it is made (`peak` at least `bytes`;
    /// the two are equal for a plain request).
    fn request(&mut self, bytes: u64, peak: u64, room: Option<u64>) -> Result<Grant, Shortfall> {
        let overflow = Shortfall {
            asked: bytes,
            free: 0,
            why: ShortOf::Overflow,
        };
        let Some(asked) = self.checked_round_up(bytes) else {
            return Err(overflow);
        };

        let Some(pending) = self.pending.checked_add(asked) else {
            return Err(overflow);
        };
        let draw = asked.min(self.ahead);
        match self.class {
            AccountClass::Graph { cap } => {
                let free = cap.saturating_sub(self.held()).saturating_add(draw);
                if asked > free {
                    return Err(Shortfall {
                        asked,
                        free,
                        why: ShortOf::ClassCap,
                    });
                }
            }
            AccountClass::Ordinary { rows, most } => {
                if asked > most {
                    return Err(Shortfall {
                        asked,
                        free: most,
                        why: ShortOf::Most,
                    });
                }
                if self.pending_rows.saturating_add(self.backed_rows) >= rows {
                    return Err(Shortfall {
                        asked,
                        free: 0,
                        why: ShortOf::Rows,
                    });
                }
            }
            AccountClass::Pool { .. } | AccountClass::Weights | AccountClass::Fixed => {}
        }
        // the peak is the room's to hold: it is read only where the room is asked, after the class's own bounds
        if let Some(room) = room {
            let Some(peak) = self.checked_round_up(peak.max(bytes)) else {
                return Err(overflow);
            };
            if peak - draw > room {
                return Err(Shortfall {
                    asked: peak,
                    free: room.saturating_add(draw),
                    why: ShortOf::Room,
                });
            }
        }
        self.pending = pending;
        self.ahead -= draw;
        self.drawn += draw;
        if matches!(self.class, AccountClass::Ordinary { .. }) {
            self.pending_rows += 1;
            Ok(Grant::with_row(asked, self.granule))
        } else {
            Ok(Grant::whole(asked, self.granule))
        }
    }

    /// `exempt` bytes of a rise are not asked of the room ([`Account::hold_ahead_after_unmap`]).
    fn hold_ahead(&mut self, bytes: u64, room: Option<u64>, exempt: u64) -> Result<(), Shortfall> {
        let wanted = self.round_up(bytes);
        if wanted > self.ahead {
            let asked = wanted - self.ahead;
            if let AccountClass::Graph { cap } = self.class {
                let free = cap.saturating_sub(self.held());
                if asked > free {
                    return Err(Shortfall {
                        asked,
                        free,
                        why: ShortOf::ClassCap,
                    });
                }
            }
            let of_room = asked.saturating_sub(exempt);
            if let Some(room) = room
                && of_room > room
            {
                return Err(Shortfall {
                    asked: of_room,
                    free: room,
                    why: ShortOf::Room,
                });
            }
        }
        self.ahead = wanted;
        Ok(())
    }

    /// The pending grant will not be mapped: its bytes, its row and what it drew from the hold go back.
    fn cancelled(&mut self, grant: &Grant) {
        let bytes = grant.bytes();
        self.pending -= bytes.min(self.pending);
        let back = bytes.min(self.drawn);
        self.drawn -= back;
        self.ahead += back;
        if grant.row_at_cancel() {
            self.pending_rows = self.pending_rows.saturating_sub(1);
        }
    }

    fn mapped(&mut self, grant: &Grant) {
        let bytes = grant.bytes();
        self.pending -= bytes.min(self.pending);
        self.drawn -= bytes.min(self.drawn);
        self.backed = self.backed.saturating_add(bytes);
        if grant.row_at_map() {
            self.pending_rows = self.pending_rows.saturating_sub(1);
            self.backed_rows += 1;
        }
    }

    /// `bytes` are unmapped. The contract: at most what is backed, and on an `Ordinary` account one allocation's whole
    /// bytes a call, whose row goes back with them (asserted in debug builds; a release build clamps).
    fn unmapped(&mut self, bytes: u64) {
        debug_assert!(
            bytes <= self.backed,
            "unmapped {bytes} bytes of {} backed",
            self.backed
        );
        self.backed -= bytes.min(self.backed);
        if matches!(self.class, AccountClass::Ordinary { .. }) {
            debug_assert!(self.backed_rows > 0, "an ordinary unmap with no backed row");
            self.backed_rows = self.backed_rows.saturating_sub(1);
        }
    }

    /// Bytes the class still admits: a graph account's cap less what it holds; unbounded otherwise.
    fn headroom(&self) -> u64 {
        match self.class {
            AccountClass::Graph { cap } => cap.saturating_sub(self.held()),
            AccountClass::Pool { .. }
            | AccountClass::Weights
            | AccountClass::Fixed
            | AccountClass::Ordinary { .. } => u64::MAX,
        }
    }

    /// The account's report fragment.
    fn report(&self) -> String {
        let class = match self.class {
            AccountClass::Pool { .. } => "pool",
            AccountClass::Weights => "weights",
            AccountClass::Fixed => "fixed",
            AccountClass::Graph { .. } => "graph",
            AccountClass::Ordinary { .. } => "ordinary",
        };
        format!(
            "class={class} pending={} backed={} ahead={}",
            self.pending, self.backed, self.ahead
        )
    }

    /// What this account may hold backed now: its backed bytes and what its class still admits.
    fn reach(&self) -> u64 {
        match self.class {
            AccountClass::Graph { cap } => cap.saturating_sub(self.pending),
            AccountClass::Pool { .. }
            | AccountClass::Weights
            | AccountClass::Fixed
            | AccountClass::Ordinary { .. } => u64::MAX,
        }
    }
}

#[derive(Debug, Default)]
struct State {
    live: Option<Live>,
    /// The accounts of every class but `Pool`, by account id.
    classes: HashMap<u64, ClassBook>,
    /// Who holds each live account.
    owners: HashMap<u64, OwnerKey>,
    next: u64,
    /// **Moves whenever backed bytes change** (a map, an unmap, an account's drop): a room read before the lock is the
    /// device's figure of the moment, and a map between that read and the lock would both lower the device's figure
    /// and take its bytes off the promises, so the room would count them twice. A reader records this before it reads
    /// the device and reads again when it moved ([`Shared::locked_room`]).
    backing: u64,
    /// **What each account unmapped that nobody has claimed since** ([`Account::hold_ahead_after_unmap`]), by account
    /// id.
    released: HashMap<u64, Released>,
}

/// **Bytes an account unmapped, and the ledger as that unmap left it**: they are that account's to hold ahead again
/// without asking the device's room while no backing moved and no promise rose since (nobody mapped, unmapped or
/// promised anything: the bytes the unmap gave are claimed by no one).
#[derive(Clone, Copy, Debug)]
struct Released {
    bytes: u64,
    /// [`State::backing`] right after the account's last unmap.
    backing: u64,
    /// [`State::promised`] right after it.
    promised: u64,
}

impl State {
    /// **The bytes `id` unmapped that are still unclaimed** ([`Released`]): zero once any backing moved or any promise
    /// rose after its last unmap.
    fn unclaimed(&self, id: u64) -> u64 {
        match self.released.get(&id) {
            Some(released)
                if released.backing == self.backing && self.promised() <= released.promised =>
            {
                released.bytes
            }
            _ => 0,
        }
    }

    /// `id` unmapped `bytes` (the backing generation already moved for it, from `before`): added to what it unmapped
    /// just before where nothing else happened between, a new count otherwise.
    fn note_released(&mut self, id: u64, bytes: u64, before: u64) {
        let promised = self.promised();
        let earlier = match self.released.get(&id) {
            Some(released) if released.backing == before && promised <= released.promised => {
                released.bytes
            }
            _ => 0,
        };
        self.released.insert(
            id,
            Released {
                bytes: earlier.saturating_add(bytes),
                backing: self.backing,
                promised,
            },
        );
    }

    /// Bytes every account of the device has promised and not backed.
    fn promised(&self) -> u64 {
        let pool = self.live.as_ref().map_or(0, Live::promised);
        self.classes
            .values()
            .map(ClassBook::promised)
            .fold(pool, u64::saturating_add)
    }

    /// Bytes every account of the device has backed: the pool accounts' maps and every class's backing.
    fn backed(&self) -> u64 {
        let pool = self
            .live
            .as_ref()
            .map_or(0, |live| live.budget.mapped_bytes());
        self.classes
            .values()
            .map(|book| book.backed)
            .fold(pool, u64::saturating_add)
    }
}

/// The ledger's state, its room source and its rule, shared by the ledger's handles and its accounts.
struct Shared {
    state: Mutex<State>,
    room: Option<Arc<dyn RoomSource>>,
    rule: RoomRule,
}

impl fmt::Debug for Shared {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.debug_struct("Shared")
            .field("state", &self.state)
            .field("room", &self.room.as_ref().map(|_| "RoomSource"))
            .field("rule", &self.rule)
            .finish()
    }
}

/// How often a room read is retried when backed bytes moved between the device's read and the lock.
const ROOM_READS: usize = 4;

impl Shared {
    /// **The state under its lock, with the device's room where `held` (the rule holds requests to it)**: the live free
    /// bytes less every unbacked promise, read so that no map or unmap fell between the device's read and the lock (the
    /// backing generation, [`State::backing`], is the same before the read and under the lock); retried
    /// [`ROOM_READS`] times, then answered as no room (a device whose backing keeps moving is refused `room`, never
    /// trusted).
    fn locked_room(&self, held: bool) -> (MutexGuard<'_, State>, Option<u64>) {
        let (state, free) = self.locked_free(held);
        let room = free.map(|free| free.saturating_sub(state.promised()));
        (state, room)
    }

    /// The ledger locked beside the device's live free bytes read for that state (`None` with no room source or where
    /// `held` is false): a reading a backing made between it and the lock would overstate is read again, and after
    /// [`ROOM_READS`] tries answers nothing free.
    fn locked_free(&self, held: bool) -> (MutexGuard<'_, State>, Option<u64>) {
        let room = match (&self.room, held) {
            (Some(room), true) => room,
            _ => return (lock(&self.state), None),
        };
        for _ in 0..ROOM_READS {
            let seen = lock(&self.state).backing;
            let free = room.free_now();
            let state = lock(&self.state);
            if state.backing == seen {
                return (state, Some(free));
            }
        }
        (lock(&self.state), Some(0))
    }

    /// [`Self::locked_room`] under the device's rule.
    fn locked_rule_room(&self) -> (MutexGuard<'_, State>, Option<u64>) {
        self.locked_room(self.rule == RoomRule::BeforeMap)
    }
}

/// **A device's ledger**: cloned handles share one ledger.
#[derive(Clone, Debug)]
pub struct DeviceLedger {
    shared: Arc<Shared>,
}

impl Default for DeviceLedger {
    fn default() -> Self {
        Self::new()
    }
}

fn lock(state: &Mutex<State>) -> MutexGuard<'_, State> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

impl DeviceLedger {
    /// A ledger with no budget yet (the first pool account names it), under [`RoomRule::DriverRefuses`] with no room
    /// source.
    #[must_use]
    pub fn new() -> Self {
        Self {
            shared: Arc::new(Shared {
                state: Mutex::new(State::default()),
                room: None,
                rule: RoomRule::DriverRefuses,
            }),
        }
    }

    /// **A ledger that reads the device's live free bytes through `room`** under `rule`.
    #[must_use]
    pub fn with_room(rule: RoomRule, room: Arc<dyn RoomSource>) -> Self {
        Self {
            shared: Arc::new(Shared {
                state: Mutex::new(State::default()),
                room: Some(room),
                rule,
            }),
        }
    }

    /// **Attaches a new pool account** (`open(OwnerKey::UNNAMED, AccountClass::Pool { p }, granule)`), creating the
    /// budget with `p` bytes in `granule`s when no pool account is alive.
    ///
    /// # Errors
    /// [`Mismatch`] when a live budget holds another `P` or granule.
    ///
    /// # Panics
    /// A zero granule.
    pub fn account(&self, p: u64, granule: u64) -> Result<Account, Mismatch> {
        self.open(OwnerKey::UNNAMED, AccountClass::Pool { p }, granule)
    }

    /// **Opens an account of `class` for `owner`** in `granule`s. A `Pool` account shares `P` (creating the budget when
    /// no pool account is alive); every other class opens beside it and never mismatches.
    ///
    /// # Errors
    /// [`Mismatch`] when a `Pool` account names another `P` or granule than the live budget's.
    ///
    /// # Panics
    /// A zero granule.
    pub fn open(
        &self,
        owner: OwnerKey,
        class: AccountClass,
        granule: u64,
    ) -> Result<Account, Mismatch> {
        assert!(granule > 0, "a zero granule");
        let mut state = lock(&self.shared.state);
        match class {
            AccountClass::Pool { p } => {
                let rounded = p / granule * granule;
                match &state.live {
                    Some(live)
                        if live.budget.p() != rounded || live.budget.granule() != granule =>
                    {
                        return Err(Mismatch {
                            held: live.budget.p(),
                            asked: rounded,
                        });
                    }
                    Some(_) => {}
                    None => {
                        state.live = Some(Live {
                            budget: OneBudget::new(p, granule),
                            mapped: HashMap::new(),
                            ahead: HashMap::new(),
                            drawn: HashMap::new(),
                            caps: HashMap::new(),
                            granted: HashMap::new(),
                        });
                    }
                }
                let id = state.next;
                state.next += 1;
                if let Some(live) = state.live.as_mut() {
                    live.mapped.insert(id, 0);
                }
                state.owners.insert(id, owner);
                drop(state);
                Ok(Account {
                    ledger: Arc::clone(&self.shared),
                    id,
                })
            }
            AccountClass::Weights
            | AccountClass::Fixed
            | AccountClass::Graph { .. }
            | AccountClass::Ordinary { .. } => {
                let class = match class {
                    AccountClass::Graph { cap } => AccountClass::Graph {
                        cap: cap / granule * granule,
                    },
                    other => other,
                };
                let id = state.next;
                state.next += 1;
                state.classes.insert(
                    id,
                    ClassBook {
                        class,
                        granule,
                        pending: 0,
                        backed: 0,
                        ahead: 0,
                        drawn: 0,
                        pending_rows: 0,
                        backed_rows: 0,
                    },
                );
                state.owners.insert(id, owner);
                drop(state);
                Ok(Account {
                    ledger: Arc::clone(&self.shared),
                    id,
                })
            }
        }
    }

    /// Pool accounts alive now (the accounts of `P`; the other classes are not counted).
    #[must_use]
    pub fn accounts(&self) -> usize {
        lock(&self.shared.state)
            .live
            .as_ref()
            .map_or(0, |live| live.mapped.len())
    }

    /// The device's room rule.
    #[must_use]
    pub fn room_rule(&self) -> RoomRule {
        self.shared.rule
    }

    /// Bytes every account of the device has promised and not backed: pending grants and holds ahead, of every class.
    #[must_use]
    pub fn promised(&self) -> u64 {
        lock(&self.shared.state).promised()
    }

    /// Bytes every account of the device has backed: the pool accounts' maps and every class's backing (a device's
    /// group 18 report counts them beside [`Self::promised`]).
    #[must_use]
    pub fn backed(&self) -> u64 {
        lock(&self.shared.state).backed()
    }

    /// **The device's room now**: its live free bytes less every unbacked promise ([`Self::promised`]), whatever the
    /// rule; `None` for a ledger with no room source ([`Self::new`]).
    #[must_use]
    pub fn room_now(&self) -> Option<u64> {
        self.shared.locked_room(true).1
    }

    /// **What the device can still give its one budget**: its live free bytes less every unbacked promise but the pool
    /// accounts' holds ahead, which lie inside `P` already, and but `refused` bytes of a grant being told refused (no
    /// promise any more; zero where none is). This is the figure [`Account::refused_for_room`] and
    /// [`Account::recovered`] are told; [`Self::room_now`] is smaller by those holds. A class account's hold ahead is a
    /// promise like any other and comes off. `None` for a ledger with no room source.
    #[must_use]
    pub fn room_for_the_budget(&self, refused: u64) -> Option<u64> {
        let (state, free) = self.shared.locked_free(true);
        let inside_p = state
            .live
            .as_ref()
            .map_or(0, |live| {
                live.ahead.values().copied().fold(0, u64::saturating_add)
            })
            .saturating_add(refused);
        free.map(|free| free.saturating_sub(state.promised().saturating_sub(inside_p)))
    }
}

/// **One holder's account of its device's ledger.** A pool account's maps are grants of the device's one budget; every
/// account's unbacked bytes are promises on the device's room; dropping the account gives what it still holds back.
#[derive(Debug)]
pub struct Account {
    ledger: Arc<Shared>,
    id: u64,
}

impl Account {
    /// Runs `work` on the device's budget, or answers `gone` when it is not there (it lives while a pool account does,
    /// so only an account whose ledger was reset by its own drop could ask).
    fn with<T>(&self, gone: T, work: impl FnOnce(&mut Live, u64) -> T) -> T {
        let mut state = lock(&self.ledger.state);
        match state.live.as_mut() {
            Some(live) => work(live, self.id),
            None => gone,
        }
    }

    /// Runs `class` on this account's book when it is not a pool account, else `pool` on the device's budget.
    fn dispatch<T>(
        &self,
        class: impl FnOnce(&mut ClassBook) -> T,
        pool: impl FnOnce(&mut State, u64) -> T,
    ) -> T {
        let mut state = lock(&self.ledger.state);
        match state.classes.get_mut(&self.id) {
            Some(book) => class(book),
            None => pool(&mut state, self.id),
        }
    }

    /// Asks for `bytes` (rounded up to granules). A pool account asks the device's budget: what it leaves free less what
    /// the other accounts hold ahead, within its cap ([`ShortOf::Budget`], [`ShortOf::Cap`]); another class asks its
    /// class's bounds ([`ShortOf::ClassCap`], [`ShortOf::Rows`], [`ShortOf::Most`]). A grant draws first on this
    /// account's own hold. Under [`RoomRule::BeforeMap`] the grant's new unbacked bytes (past what it draws from the
    /// hold) must also fit the device's room ([`ShortOf::Room`]).
    ///
    /// # Errors
    /// The [`Shortfall`], naming what it is short of, when they do not fit; nothing is taken.
    pub fn request(&self, bytes: u64) -> Result<Grant, Shortfall> {
        self.request_with_peak(bytes, bytes)
    }

    /// **What a request of `bytes` would be short of on this account's own bounds, read without asking** (ADR-0069
    /// 2b-A, its review's L6): the [`Shortfall`] [`Self::request`] answers for the budget and the cap, by the same rule
    /// (`bytes` rounded up to granules; `P_effective` less the other accounts' holds ahead, within the cap less this
    /// account's mapped bytes and pending grants; [`ShortOf::Cap`] where the cap binds), `None` where they hold it.
    /// Nothing is granted or held. The device's room (`RoomRule::BeforeMap`) is not read, and an account of another
    /// class answers `None`.
    #[must_use]
    pub fn bounds_short(&self, bytes: u64) -> Option<Shortfall> {
        self.dispatch(
            |_| None,
            |state, id| {
                state.live.as_ref().and_then(|live| {
                    let granule = live.budget.granule();
                    live.bounds_short(id, bytes.div_ceil(granule).saturating_mul(granule))
                })
            },
        )
    }

    /// **[`Self::request`] of `charged` bytes whose map takes `peak` bytes of the device while it is made** (`peak` at
    /// least `charged`; a smaller one is read as `charged`): a buffer cut again holds the old and the new one at once
    /// and is charged only their difference. The account's own bounds (the budget, the cap, the class) are asked for
    /// `charged`, and the grant is of `charged`. Under [`RoomRule::BeforeMap`] the device's room is asked for `peak`
    /// (less what the grant draws from this account's hold), so a map whose transient the device cannot hold is
    /// refused before it is made. Under [`RoomRule::DriverRefuses`] it is `request(charged)`: the driver refuses what
    /// it cannot give, and the peak is not read.
    ///
    /// **The transient is asked, not held.** Only `charged` becomes a promise; the bytes of the peak past it are
    /// reserved nowhere. Between this grant and its `mapped`, another request of the same ledger sees the room without
    /// them (with 10 of room, a peak of 10 over a charge of 4 is granted, and a second request of 6 is granted too).
    /// A caller whose maps have a peak therefore runs request, the map and `mapped` one at a time for the ledger.
    ///
    /// # Errors
    /// As [`Self::request`]. A [`ShortOf::Room`] shortfall names the peak as asked and the room beside it as free.
    pub fn request_with_peak(&self, charged: u64, peak: u64) -> Result<Grant, Shortfall> {
        let bytes = charged;
        let (mut state, room) = self.ledger.locked_rule_room();
        if let Some(book) = state.classes.get_mut(&self.id) {
            return book.request(bytes, peak, room);
        }
        let id = self.id;
        let Some(live) = state.live.as_mut() else {
            return Err(Shortfall {
                asked: bytes,
                free: 0,
                why: ShortOf::Budget,
            });
        };
        let granule = live.budget.granule();
        let asked = bytes.div_ceil(granule).saturating_mul(granule);
        if let Some(short) = live.bounds_short(id, asked) {
            return Err(short);
        }
        let own_ahead = live.ahead.get(&id).copied().unwrap_or(0);
        if let Some(room) = room {
            let draw = asked.min(own_ahead);
            // a peak that cannot be rounded is an overflow naming the charge, as on a class account
            let Some(peak) = peak.max(bytes).div_ceil(granule).checked_mul(granule) else {
                return Err(Shortfall {
                    asked: bytes,
                    free: 0,
                    why: ShortOf::Overflow,
                });
            };
            if peak - draw > room {
                return Err(Shortfall {
                    asked: peak,
                    free: room.saturating_add(draw),
                    why: ShortOf::Room,
                });
            }
        }
        let grant = live.budget.request(bytes)?;
        *live.granted.entry(id).or_insert(0) += grant.bytes();
        let own = live.ahead.entry(id).or_insert(0);
        let draw = grant.bytes().min(*own);
        *own -= draw;
        *live.drawn.entry(id).or_insert(0) += draw;
        Ok(grant)
    }

    /// **A map with a transient peak whose room leaves this account's own hold ahead out, and an optional part ahead of
    /// the ask** (ADR-0069 asks 6 and 3, `evidence/TF-P02-104/adr0069-apple-asks-answer-20261121.md`): a buffer cut again
    /// (an arena re-cut that holds the old and the new buffer at once) charged `charged`, holding `peak` bytes of the
    /// device while it is made, and asking `ahead` bytes more that no seat promised (a growth's margin). Answers the grant
    /// and the bytes of it that are the part ahead: the grant is of `charged` and that part, both rounded up to granules.
    ///
    /// **The room.** The account's own bounds (the budget, the cap, the class) are asked for `charged` as
    /// [`Self::request`] asks them. Under [`RoomRule::BeforeMap`] the peak is held to the device's live free bytes less
    /// every unbacked promise **but this account's own hold ahead**, under the ledger's lock: the hold is for blocks and
    /// records this account maps later, and a re-cut's transient is over before they are. Every other account's holds
    /// and pending grants, and this account's own pending grants (a grant kept pending for good, [`Self::keep_pending`],
    /// may be backed at any time), count. This is the condition of that leave: **no other map of this account is made
    /// until the transient ends** (until the old buffer is given back). [`Self::request_with_peak`] and
    /// [`Self::request`] keep their room as it is: leaving the hold out there would refuse a request wholly inside the
    /// hold wherever the device's free bytes fell below it.
    ///
    /// **The part ahead** draws no hold and is promised to no seat. It is granted only where every bound holds it after
    /// the asked range's grant and this account's hold left over that grant: the device's room above, the budget's free
    /// bytes beside every other account's hold, and the cap. Where any bound cannot hold it, or the peak with it does
    /// not fit the room, the call grants `charged` alone and the peak is asked without it (`peak - ahead`): the asked
    /// range is never refused for the part ahead. The peak is one figure for the whole re-cut, asked once, so the asked
    /// range and the part ahead are never two requests.
    ///
    /// Under [`RoomRule::DriverRefuses`] no room is read, as for [`Self::request`]. A class account (not a pool's) grants
    /// no part ahead.
    ///
    /// # Errors
    /// As [`Self::request`] for `charged`; a [`ShortOf::Room`] shortfall names the peak without the part ahead and the
    /// room beside it as free. Nothing is taken. The caller tells its budget what the device can give
    /// ([`DeviceLedger::room_for_the_budget`] of zero) as for any room refusal.
    pub fn request_transient(
        &self,
        charged: u64,
        ahead: u64,
        peak: u64,
    ) -> Result<(Grant, u64), Shortfall> {
        let (mut state, free) = self
            .ledger
            .locked_free(self.ledger.rule == RoomRule::BeforeMap);
        let promised = state.promised();
        let id = self.id;
        if let Some(book) = state.classes.get_mut(&id) {
            let own_ahead = book.ahead;
            if let Some(free) = free {
                let room = free.saturating_sub(promised.saturating_sub(own_ahead));
                let Some(asked_peak) =
                    book.checked_round_up(peak.saturating_sub(ahead).max(charged))
                else {
                    return Err(Shortfall {
                        asked: charged,
                        free: 0,
                        why: ShortOf::Overflow,
                    });
                };
                if asked_peak > room {
                    return Err(Shortfall {
                        asked: asked_peak,
                        free: room,
                        why: ShortOf::Room,
                    });
                }
            }
            return book.request(charged, charged, None).map(|grant| (grant, 0));
        }
        let Some(live) = state.live.as_mut() else {
            return Err(Shortfall {
                asked: charged,
                free: 0,
                why: ShortOf::Budget,
            });
        };
        let granule = live.budget.granule();
        let overflow = Shortfall {
            asked: charged,
            free: 0,
            why: ShortOf::Overflow,
        };
        let round = |bytes: u64| bytes.div_ceil(granule).checked_mul(granule);
        let Some(asked) = round(charged) else {
            return Err(overflow);
        };
        if let Some(short) = live.bounds_short(id, asked) {
            return Err(short);
        }
        // the bounds' figure the rule above held the charge to, which the part ahead is held to after it
        let bound = live
            .budget
            .free()
            .saturating_sub(live.others_ahead(id))
            .min(live.under_cap(id));
        let own_ahead = live.ahead.get(&id).copied().unwrap_or(0);
        let draw = asked.min(own_ahead);
        let hold_left = own_ahead - draw;
        // the device's room for this transient: every unbacked promise off but this account's own hold
        let room = free.map(|free| free.saturating_sub(promised.saturating_sub(own_ahead)));
        // the part ahead, whole granules, after the asked range's grant and the hold left over it on every bound: the
        // budget's free bytes and the cap fall by the whole grant and neither counts the hold; the transient's room counts
        // no hold of this account either (the whole hold is added back to it), so on all three the whole grant and the
        // hold left come off
        let wanted = ahead / granule * granule;
        let past_bound = bound.saturating_sub(asked).saturating_sub(hold_left);
        let past_room = room.map_or(u64::MAX, |room| {
            room.saturating_sub(asked).saturating_sub(hold_left)
        });
        let mut extra = if wanted <= past_bound && wanted <= past_room {
            wanted
        } else {
            0
        };
        let peak_of = |extra: u64| {
            round(
                peak.saturating_sub(ahead)
                    .max(charged)
                    .saturating_add(extra),
            )
        };
        if let Some(room) = room {
            // a peak with the part that cannot be rounded, or does not fit, drops the part
            if extra > 0 && peak_of(extra).is_none_or(|with_extra| with_extra > room) {
                extra = 0;
            }
            let Some(asked_peak) = peak_of(extra) else {
                return Err(overflow);
            };
            if asked_peak > room {
                return Err(Shortfall {
                    asked: asked_peak,
                    free: room,
                    why: ShortOf::Room,
                });
            }
        }
        let grant = live.budget.request(asked + extra)?;
        *live.granted.entry(id).or_insert(0) += grant.bytes();
        let own = live.ahead.entry(id).or_insert(0);
        *own -= draw;
        *live.drawn.entry(id).or_insert(0) += draw;
        Ok((grant, extra))
    }

    /// **Holds `bytes` (rounded up to granules) ahead for maps this account has promised** (blocks the host promised its
    /// seats that the pool has not mapped yet): they stay free in the budget but no other account may take them, so a
    /// promised growth is never short because another workspace of the device mapped first. The hold is set, not added: the
    /// caller states its whole figure each time, and a grant this account is given draws it down. Under
    /// [`RoomRule::BeforeMap`] a larger hold must fit the device's room too.
    ///
    /// # Errors
    /// The [`Shortfall`] (the bytes past the current hold, and what is free beside every hold) when a larger hold does not
    /// fit; the hold is unchanged.
    pub fn hold_ahead(&self, bytes: u64) -> Result<(), Shortfall> {
        self.hold_ahead_exempting(bytes, false)
    }

    /// **[`Self::hold_ahead`] for a hold raised right after this account's own unmap** (the coordinator's ruling (b)
    /// of 2026-11-23 on the CPU's give-backs: a load that unmaps blocks its promises still count must hold their
    /// bytes again in the same step, or another account takes them): of the rise, the bytes this account unmapped
    /// that nobody has claimed since are not asked of the device's room under [`RoomRule::BeforeMap`]. They were the
    /// device's, mapped for this account, a moment ago, so holding them again claims nothing new, whether or not the
    /// device's live figure shows them free yet (an arena whose pages go back lazily does not). **Unclaimed** means
    /// that since this account's last unmap no backing moved (no map or unmap of any account, no account dropped)
    /// and no promise rose (no grant, no larger hold of any account): anything of the kind ends the exemption and
    /// the whole rise is asked of the room, as [`Self::hold_ahead`] asks it. The budget and the cap are asked for the
    /// whole rise either way. A hold that fits ends the exemption (the bytes are held); a refused one leaves it and
    /// the hold as they were. Under [`RoomRule::DriverRefuses`] it is [`Self::hold_ahead`].
    ///
    /// # Errors
    /// As [`Self::hold_ahead`]; a [`ShortOf::Room`] shortfall names the rise past the unclaimed bytes as asked.
    pub fn hold_ahead_after_unmap(&self, bytes: u64) -> Result<(), Shortfall> {
        self.hold_ahead_exempting(bytes, true)
    }

    /// [`Self::hold_ahead`]'s work; `after_unmap` exempts this account's unclaimed unmapped bytes from the room.
    fn hold_ahead_exempting(&self, bytes: u64, after_unmap: bool) -> Result<(), Shortfall> {
        let (mut state, room) = self.ledger.locked_rule_room();
        let id = self.id;
        let exempt = if after_unmap { state.unclaimed(id) } else { 0 };
        let held = Self::hold_in(&mut state, id, bytes, room, exempt);
        if held.is_ok() && after_unmap {
            state.released.remove(&id);
        }
        held
    }

    /// The hold of `id` set to `bytes` in `state`, `exempt` bytes of a rise not asked of `room`.
    fn hold_in(
        state: &mut State,
        id: u64,
        bytes: u64,
        room: Option<u64>,
        exempt: u64,
    ) -> Result<(), Shortfall> {
        if let Some(book) = state.classes.get_mut(&id) {
            return book.hold_ahead(bytes, room, exempt);
        }
        let Some(live) = state.live.as_mut() else {
            return Ok(());
        };
        let granule = live.budget.granule();
        let wanted = bytes.div_ceil(granule).saturating_mul(granule);
        let current = live.ahead.get(&id).copied().unwrap_or(0);
        if wanted > current {
            let asked = wanted - current;
            let pool_free = live
                .budget
                .free()
                .saturating_sub(live.others_ahead(id))
                .saturating_sub(current);
            let under_cap = live.under_cap(id).saturating_sub(current);
            let free = pool_free.min(under_cap);
            if asked > free {
                let why = if under_cap < pool_free {
                    ShortOf::Cap
                } else {
                    ShortOf::Budget
                };
                return Err(Shortfall { asked, free, why });
            }
            let of_room = asked.saturating_sub(exempt);
            if let Some(room) = room
                && of_room > room
            {
                return Err(Shortfall {
                    asked: of_room,
                    free: room,
                    why: ShortOf::Room,
                });
            }
        }
        live.ahead.insert(id, wanted);
        Ok(())
    }

    /// **Whether another pool account shares the device's budget**: a workspace alone on its device has nobody to give its
    /// unmapped tail to. An account of another class shares no `P` and answers `false`.
    #[must_use]
    pub fn shared(&self) -> bool {
        self.dispatch(
            |_| false,
            |state, _| {
                state
                    .live
                    .as_ref()
                    .is_some_and(|live| live.mapped.len() > 1)
            },
        )
    }

    /// **The device's own room now, read at the call**: [`DeviceLedger::room_now`] for a holder that keeps only its
    /// account (the CPU's key/value arena device, built under the pool's book); `None` for a ledger with no room
    /// source.
    #[must_use]
    pub fn room_now(&self) -> Option<u64> {
        self.ledger.locked_room(true).1
    }

    /// Bytes this account holds ahead ([`Self::hold_ahead`]).
    #[must_use]
    pub fn held_ahead(&self) -> u64 {
        self.dispatch(
            |book| book.ahead,
            |state, id| {
                state
                    .live
                    .as_ref()
                    .map_or(0, |live| live.ahead.get(&id).copied().unwrap_or(0))
            },
        )
    }

    /// Bytes this account has promised and not backed: its pending grants and its hold ahead.
    #[must_use]
    pub fn promised(&self) -> u64 {
        self.dispatch(
            |book| book.promised(),
            |state, id| {
                state.live.as_ref().map_or(0, |live| {
                    live.granted
                        .get(&id)
                        .copied()
                        .unwrap_or(0)
                        .saturating_add(live.ahead.get(&id).copied().unwrap_or(0))
                })
            },
        )
    }

    /// The grant will not be mapped: its bytes go back, and what it drew from this account's hold goes back to it.
    pub fn cancelled(&self, grant: Grant) {
        let mut state = lock(&self.ledger.state);
        if let Some(book) = state.classes.get_mut(&self.id) {
            book.cancelled(&grant);
        } else if let Some(live) = state.live.as_mut() {
            live.settle_grant(self.id, grant.bytes());
            live.undraw(self.id, grant.bytes());
            live.budget.cancelled(grant);
        }
    }

    /// **Gives back `bytes` (rounded up to granules, at most what `grant` holds) of a grant and keeps the rest of it**
    /// (ADR-0069 step 2, Spark's review point 4: a part split off `grant` then [`Self::cancelled`]); the bytes given back. The
    /// refund order of a partly backed promise is the caller's: the unbacked part through this or [`Self::cancelled`]
    /// first, then the backed part through [`Self::unmapped`]. A backed part draws this account's hold first
    /// ([`Self::mapped`]), so an unbacked part refunds to the hold only what the hold still covers of it. An
    /// `Ordinary` allocation's row is shared by its parts: it stays while any part is live and moves with the first part
    /// mapped.
    pub fn unreserve_part(&self, grant: &mut Grant, bytes: u64) -> u64 {
        match grant.split(bytes.min(grant.bytes())) {
            Some(part) => {
                let given = part.bytes();
                self.cancelled(part);
                given
            }
            None => 0,
        }
    }

    /// **`grant` stays pending for good** (a part of a promise kept unbacked for its holder's life, the CPU's seat past
    /// what its allocation backs, `Grant::split`): what the account's grants drew from its hold is the hold's no longer by
    /// `grant`'s bytes, so a later [`Self::cancelled`] gives them back to the budget, not to the hold. The hold itself, the
    /// grant and every figure of the budget are unchanged; an account no grant drew from is unchanged.
    ///
    /// **It assumes `grant` is the only pending grant of the account that still carries a draw**: the account keeps one
    /// drawn total (not a draw a grant), so it is called once the rest of the promise `grant` was split from is mapped,
    /// when what is left drawn is `grant`'s alone (true on the CPU, which asks one record at a time under its lock); a
    /// drawn total past `grant`'s bytes then means another grant's draw, which a debug build asserts.
    pub fn keep_pending(&self, grant: &Grant) {
        let bytes = grant.bytes();
        let mut state = lock(&self.ledger.state);
        let drawn = match state.classes.get_mut(&self.id) {
            Some(book) => &mut book.drawn,
            None => match state.live.as_mut() {
                Some(live) => live.drawn.entry(self.id).or_insert(0),
                None => return,
            },
        };
        debug_assert!(
            *drawn <= bytes,
            "another pending grant of the account carries a draw: {drawn} drawn, {bytes} kept"
        );
        *drawn -= bytes.min(*drawn);
    }

    /// The granted bytes are mapped, on this account.
    pub fn mapped(&self, grant: Grant) {
        let id = self.id;
        let mut state = lock(&self.ledger.state);
        state.backing = state.backing.wrapping_add(1);
        if let Some(book) = state.classes.get_mut(&id) {
            book.mapped(&grant);
        } else if let Some(live) = state.live.as_mut() {
            let bytes = grant.bytes();
            live.settle_grant(id, bytes);
            let drawn = live.drawn.entry(id).or_insert(0);
            *drawn -= bytes.min(*drawn);
            live.budget.mapped(grant);
            *live.mapped.entry(id).or_insert(0) += bytes;
        }
    }

    /// The driver refused the grant while it reports `device_free` bytes it can still give: on a pool account
    /// `P_effective` falls for every pool account of the device; on another class the grant is cancelled and the answer
    /// is the room the device reported ([`ShortOf::Room`]).
    pub fn refused(&self, grant: Grant, device_free: u64) -> Shortfall {
        let asked = grant.bytes();
        let id = self.id;
        let mut state = lock(&self.ledger.state);
        if let Some(book) = state.classes.get_mut(&id) {
            book.cancelled(&grant);
            return Shortfall {
                asked,
                free: (device_free / book.granule * book.granule).min(asked),
                why: ShortOf::Room,
            };
        }
        match state.live.as_mut() {
            Some(live) => {
                live.settle_grant(id, asked);
                live.undraw(id, asked);
                live.budget.refused(grant, device_free)
            }
            None => Shortfall {
                asked,
                free: 0,
                why: ShortOf::Budget,
            },
        }
    }

    /// `bytes` of this account are unmapped (at most what it has mapped); on an `Ordinary` account, one allocation's
    /// whole bytes, whose row goes back with them.
    pub fn unmapped(&self, bytes: u64) {
        let id = self.id;
        let mut state = lock(&self.ledger.state);
        let before = state.backing;
        state.backing = state.backing.wrapping_add(1);
        let given = if let Some(book) = state.classes.get_mut(&id) {
            let given = bytes.min(book.backed);
            book.unmapped(bytes);
            given
        } else if let Some(live) = state.live.as_mut() {
            let own = live.mapped.entry(id).or_insert(0);
            let given = bytes.min(*own);
            *own -= given;
            live.budget.unmapped(given);
            given
        } else {
            0
        };
        // what it gave is its own to hold again while nobody claims it ([`Self::hold_ahead_after_unmap`])
        state.note_released(id, given, before);
    }

    /// Runs `work` on the device's budget for a pool account; an account of another class has no `P` and answers
    /// `class`.
    fn pool_only<T>(&self, class: T, work: impl FnOnce(&mut Live) -> T) -> T {
        let mut state = lock(&self.ledger.state);
        if state.classes.contains_key(&self.id) {
            return class;
        }
        match state.live.as_mut() {
            Some(live) => work(live),
            None => class,
        }
    }

    /// **The device's room refused a request of this pool account before any grant was made** (a
    /// [`ShortOf::Room`] shortfall under [`RoomRule::BeforeMap`]) while the device can still give `device_free` bytes:
    /// `P_effective` falls for every pool account of the device to what is mapped and pending plus `device_free`, as
    /// [`Self::refused`] lowers it for a grant the driver refused, with no grant to make and refuse first.
    /// **`device_free` is what the device can still give the budget**: its room less every unbacked promise **except
    /// the pool accounts' own holds ahead** ([`DeviceLedger::room_for_the_budget`]). Those holds lie inside `P`, where
    /// `P_effective` keeps them free for their accounts. A [`ShortOf::Room`] shortfall's `free` has them taken off, so
    /// passing it would take them twice: with `P` 100, 10 of room and another account holding 8 ahead, a request
    /// refused with 2 free would cut `P_effective` to 2 and refuse that account its own promised 8. No effect on an
    /// account of another class.
    pub fn refused_for_room(&self, device_free: u64) {
        self.pool_only((), |live| live.budget.refused_for_room(device_free));
    }

    /// The device reports `device_free` bytes free again (a pool account; no effect on another class).
    pub fn recovered(&self, device_free: u64) {
        self.pool_only((), |live| live.budget.recovered(device_free));
    }

    /// Bytes whose release is uncertain stay charged to the device's `P` (a pool account; no effect on another class).
    pub fn uncertain(&self, bytes: u64) {
        self.pool_only((), |live| live.budget.uncertain(bytes));
    }

    /// Uncertain bytes proved released (a pool account; no effect on another class).
    pub fn settled(&self, bytes: u64) {
        self.pool_only((), |live| live.budget.settled(bytes));
    }

    /// Bytes this account has mapped.
    #[must_use]
    pub fn own_mapped(&self) -> u64 {
        self.dispatch(
            |book| book.backed,
            |state, id| {
                state
                    .live
                    .as_ref()
                    .map_or(0, |live| live.mapped.get(&id).copied().unwrap_or(0))
            },
        )
    }

    /// Bytes free for any pool account of the device: what the budget leaves free less every account's hold ahead. An
    /// account of another class: what its class still admits (a graph account's cap less what it holds; unbounded
    /// otherwise).
    #[must_use]
    pub fn free(&self) -> u64 {
        self.dispatch(
            |book| book.headroom(),
            |state, _| {
                state.live.as_ref().map_or(0, |live| {
                    live.budget
                        .free()
                        .saturating_sub(live.others_ahead(u64::MAX))
                })
            },
        )
    }

    /// What this account may hold mapped now. A pool account: its own bytes plus what the device's budget leaves free less
    /// what the other accounts hold ahead (the bytes an idle account has neither mapped nor promised are among them), within
    /// its cap. Another class: what its class admits (a graph account's cap less its pending grants; unbounded otherwise).
    #[must_use]
    pub fn reach(&self) -> u64 {
        self.dispatch(
            |book| book.reach(),
            |state, id| {
                state.live.as_ref().map_or(0, |live| {
                    let own = live.mapped.get(&id).copied().unwrap_or(0);
                    let reach = own
                        .saturating_add(live.budget.free().saturating_sub(live.others_ahead(id)));
                    live.caps.get(&id).map_or(reach, |cap| reach.min(*cap))
                })
            },
        )
    }

    /// **Caps this pool account at `bytes`** (rounded down to granules; a model's `@budget`, AMD's decision of 2026-11-16):
    /// its mapped bytes, pending grants and hold ahead never pass it, whatever the device's budget leaves free; zero removes
    /// the cap. A cap below what it holds now takes nothing back: it refuses only the next grants. An account of another
    /// class is bounded by its class alone; this has no effect on it.
    pub fn cap(&self, bytes: u64) {
        self.dispatch(
            |_| {},
            |state, id| {
                if let Some(live) = state.live.as_mut() {
                    let granule = live.budget.granule();
                    if bytes == 0 {
                        live.caps.remove(&id);
                    } else {
                        live.caps.insert(id, bytes / granule * granule);
                    }
                }
            },
        );
    }

    /// The account's class (a pool account's `P` as the budget holds it, rounded to granules).
    #[must_use]
    pub fn class(&self) -> AccountClass {
        self.dispatch(
            |book| book.class,
            |state, _| AccountClass::Pool {
                p: state.live.as_ref().map_or(0, |live| live.budget.p()),
            },
        )
    }

    /// Who holds the account.
    #[must_use]
    pub fn owner(&self) -> OwnerKey {
        lock(&self.ledger.state)
            .owners
            .get(&self.id)
            .copied()
            .unwrap_or(OwnerKey::UNNAMED)
    }

    /// `P` of the device (zero on an account of another class, which holds none of it).
    #[must_use]
    pub fn p(&self) -> u64 {
        self.pool_only(0, |live| live.budget.p())
    }

    /// The bytes every map of this account is a whole number of.
    #[must_use]
    pub fn granule(&self) -> u64 {
        self.dispatch(
            |book| book.granule,
            |state, _| state.live.as_ref().map_or(1, |live| live.budget.granule()),
        )
    }

    /// Bytes `P_effective` of the device has lost to refused maps (the `pool_shrunk=` figure).
    #[must_use]
    pub fn pool_shrunk(&self) -> u64 {
        self.pool_only(0, |live| live.budget.pool_shrunk())
    }

    /// `P_effective` of the device (zero on an account of another class).
    #[must_use]
    pub fn p_effective(&self) -> u64 {
        self.pool_only(0, |live| live.budget.p_effective())
    }

    /// The device's mapped bytes over every pool account.
    #[must_use]
    pub fn device_mapped(&self) -> u64 {
        self.with(0, |live, _| live.budget.mapped_bytes())
    }

    /// The start-line fragment of the device's budget; on an account of another class, its own
    /// (`class=<name> pending=<bytes> backed=<bytes> ahead=<bytes>`).
    #[must_use]
    pub fn report(&self) -> String {
        self.dispatch(
            |book| book.report(),
            |state, _| {
                state
                    .live
                    .as_ref()
                    .map_or_else(String::new, |live| live.budget.report())
            },
        )
    }
}

impl Drop for Account {
    fn drop(&mut self) {
        let mut state = lock(&self.ledger.state);
        state.backing = state.backing.wrapping_add(1);
        state.owners.remove(&self.id);
        state.released.remove(&self.id);
        if state.classes.remove(&self.id).is_some() {
            return;
        }
        let Some(live) = state.live.as_mut() else {
            return;
        };
        if let Some(own) = live.mapped.remove(&self.id) {
            live.budget.unmapped(own);
        }
        live.ahead.remove(&self.id);
        live.drawn.remove(&self.id);
        live.caps.remove(&self.id);
        live.granted.remove(&self.id);
        if live.mapped.is_empty() {
            state.live = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = 2 << 20;

    /// **A capped account never holds past its cap, whatever the device leaves free** (a model's `@budget`, AMD's decision of
    /// 2026-11-16): its mapped bytes, pending grants and hold ahead together stay under it, its reach is held to it, the
    /// other account takes what it leaves, and a cancelled grant gives its room back to the cap.
    ///
    /// **Mutation.** Leave the pending grants out of the cap, or the cap out of `reach`: this fails.
    #[test]
    fn a_capped_account_never_holds_past_its_cap() {
        let ledger = DeviceLedger::new();
        let capped = ledger.account(10 * G, G).expect("first");
        let other = ledger.account(10 * G, G).expect("second");
        capped.cap(3 * G + 1);
        assert_eq!(capped.reach(), 3 * G, "rounded down to granules");
        let first = capped.request(2 * G).expect("under the cap");
        assert!(
            capped.request(2 * G).is_err(),
            "a pending grant counts against the cap"
        );
        capped.mapped(first);
        assert!(capped.hold_ahead(2 * G).is_err(), "a hold past the cap");
        capped.hold_ahead(G).expect("a hold to the cap");
        let second = capped.request(G).expect("its hold");
        capped.cancelled(second);
        assert!(
            capped.request(G).is_ok(),
            "a cancelled grant gives its room back"
        );
        assert_eq!(
            other.reach(),
            10 * G - 2 * G - G,
            "the other takes what the cap leaves"
        );
        capped.cap(0);
        assert!(capped.reach() > 3 * G, "a zero cap removes it");
    }

    /// Two accounts of one device share its `P`: the bytes the idle one has not mapped are the busy one's to take, and the
    /// whole device never maps past `P`.
    ///
    /// **Mutation.** Give each account its own `OneBudget`, or charge an account its share up front: this fails.
    #[test]
    fn the_busy_account_takes_the_idle_accounts_room() {
        let ledger = DeviceLedger::new();
        let busy = ledger.account(10 * G, G).expect("first");
        assert!(!busy.shared(), "alone on its device");
        let idle = ledger.account(10 * G, G).expect("second");
        assert!(busy.shared() && idle.shared());
        let held = idle.request(2 * G).expect("idle maps 2");
        idle.mapped(held);
        assert_eq!(busy.reach(), 8 * G);
        let big = busy.request(8 * G).expect("busy takes everything else");
        busy.mapped(big);
        assert_eq!((busy.own_mapped(), idle.own_mapped()), (8 * G, 2 * G));
        assert_eq!(busy.device_mapped(), 10 * G);
        let short = idle.request(G).expect_err("the device is full");
        assert_eq!(short.free, 0);
        // the busy account gives back and the idle one grows
        busy.unmapped(4 * G);
        assert_eq!(idle.reach(), 6 * G);
        assert!(idle.request(4 * G).is_ok());
    }

    /// A grant is the device's: two accounts racing for the last bytes cannot both have them.
    ///
    /// **Mutation.** Skip the pending count across accounts: this fails.
    #[test]
    fn two_accounts_cannot_both_be_granted_the_last_bytes() {
        let ledger = DeviceLedger::new();
        let first = ledger.account(4 * G, G).expect("first");
        let second = ledger.account(4 * G, G).expect("second");
        let a = first.request(3 * G).expect("3 of 4");
        assert!(second.request(2 * G).is_err());
        first.cancelled(a);
        assert!(second.request(2 * G).is_ok());
    }

    /// A refused map shrinks `P_effective` for every account of the device, and a recovery raises it for both; dropping an
    /// account gives its bytes back.
    ///
    /// **Mutation.** Keep the shrink per account, or leak a dropped account's mapped bytes: this fails.
    #[test]
    fn a_refusal_and_a_recovery_move_every_account_and_a_dropped_account_gives_its_bytes_back() {
        let ledger = DeviceLedger::new();
        let a = ledger.account(20 * G, G).expect("a");
        let b = ledger.account(20 * G, G).expect("b");
        let held = a.request(6 * G).expect("6");
        a.mapped(held);
        let want = b.request(10 * G).expect("10");
        let _ = b.refused(want, 3 * G);
        assert_eq!(a.p_effective(), 9 * G);
        assert_eq!(b.p_effective(), 9 * G);
        assert_eq!(b.reach(), 3 * G);
        // the device gives memory back: both accounts see the rise
        b.recovered(1000 * G);
        assert_eq!(a.p_effective(), 20 * G);
        assert_eq!(b.p_effective(), 20 * G);
        drop(a);
        assert_eq!(b.device_mapped(), 0);
        assert_eq!(b.reach(), 20 * G);
    }

    /// A promise held ahead is no other account's to take: the other account's reach, free room and request see the budget
    /// less it, the holder's own grants draw it down, a cancelled grant gives the draw back, a larger hold past the free room
    /// is refused with the hold unchanged, and a dropped account's hold is gone.
    ///
    /// **Mutation.** Leave the hold out of another account's request or reach, or let the holder's grant not draw it down:
    /// this fails.
    #[test]
    fn a_promise_held_ahead_is_no_other_accounts_to_take() {
        let ledger = DeviceLedger::new();
        let promised = ledger.account(10 * G, G).expect("promised");
        let other = ledger.account(10 * G, G).expect("other");
        promised.hold_ahead(6 * G).expect("6 of 10 ahead");
        assert_eq!(other.reach(), 4 * G);
        assert_eq!(promised.reach(), 10 * G);
        assert_eq!(other.free(), 4 * G);
        let short = other.request(5 * G).expect_err("only 4 are the other's");
        assert_eq!((short.asked, short.free), (5 * G, 4 * G));
        let refused = other
            .hold_ahead(5 * G)
            .expect_err("a hold past the free room");
        assert_eq!(refused.free, 4 * G);
        assert_eq!(other.held_ahead(), 0);
        // the holder maps 4 of its 6: its hold falls to 2 and the other's reach does not move
        let grant = promised.request(4 * G).expect("its own hold");
        assert_eq!(promised.held_ahead(), 2 * G);
        promised.mapped(grant);
        assert_eq!(other.reach(), 4 * G);
        // a cancelled grant gives its draw back to the hold
        let back = promised.request(G).expect("one more");
        assert_eq!(promised.held_ahead(), G);
        promised.cancelled(back);
        assert_eq!(promised.held_ahead(), 2 * G);
        // the promise shrinks: the other may take it
        promised.hold_ahead(0).expect("a smaller hold");
        assert_eq!(other.reach(), 6 * G);
        promised.hold_ahead(3 * G).expect("held again");
        drop(promised);
        assert_eq!(other.reach(), 10 * G);
    }

    /// One `P` a device: another is refused by name, another device's ledger is its own, and the last account's drop lets the
    /// next load choose again.
    ///
    /// **Mutation.** Accept a different `P`, share across ledgers, or keep a dead budget: this fails.
    #[test]
    fn one_p_a_device() {
        let device = DeviceLedger::new();
        let first = device.account(8 * G, G).expect("first");
        let refused = device.account(6 * G, G).expect_err("another P");
        assert_eq!((refused.held, refused.asked), (8 * G, 6 * G));
        assert!(refused.to_string().contains("one P a device"));
        let other = DeviceLedger::new()
            .account(6 * G, G)
            .expect("another device");
        assert_eq!(other.p(), 6 * G);
        assert_eq!(device.accounts(), 1);
        drop(first);
        assert_eq!(device.accounts(), 0);
        let again = device
            .account(6 * G, G)
            .expect("the budget died with its accounts");
        assert_eq!(again.p(), 6 * G);
    }

    /// **A ledger is shared across threads**: the Apple GPU keeps one a device in a process-wide table, and a room source
    /// is read from whichever thread asks.
    #[test]
    fn a_ledger_and_its_accounts_are_send_and_sync() {
        fn shared<T: Send + Sync>() {}
        shared::<DeviceLedger>();
        shared::<Account>();
    }

    /// **A part kept pending for good gives its bytes back to the budget, not to the hold** (`Account::keep_pending`): a
    /// promise drawn from its hold is split, its backed part mapped and the rest kept pending; cancelled later, the rest
    /// frees the budget and the hold stays what it is, where without the word it would go back to the hold. A class account
    /// keeps the same rule.
    ///
    /// **Mutation.** `keep_pending` a no-op: the cancelled part comes back as hold and the budget's free bytes stay short.
    #[test]
    fn a_part_kept_pending_gives_its_bytes_back_to_the_budget() {
        let ledger = DeviceLedger::new();
        let pool = ledger.account(10 * G, G).expect("pool");
        let other = ledger.account(10 * G, G).expect("pool");
        pool.hold_ahead(4 * G).expect("held");
        let mut grant = pool.request(4 * G).expect("drawn from the hold");
        assert_eq!(pool.held_ahead(), 0);
        let rest = grant.split(G).expect("split");
        pool.mapped(grant);
        pool.keep_pending(&rest);
        assert_eq!(other.free(), 6 * G);
        pool.cancelled(rest);
        assert_eq!(pool.held_ahead(), 0, "the hold is not given back");
        assert_eq!(other.free(), 7 * G, "the budget is");
        let weights = ledger
            .open(OwnerKey(1), AccountClass::Weights, G)
            .expect("weights");
        weights.hold_ahead(2 * G).expect("held");
        let mut span = weights.request(2 * G).expect("drawn");
        let kept = span.split(G).expect("split");
        weights.mapped(span);
        weights.keep_pending(&kept);
        weights.cancelled(kept);
        assert_eq!(
            (weights.held_ahead(), weights.promised()),
            (0, 0),
            "a class account's kept part goes back to nothing"
        );
    }

    /// **The ledger answers every account's backed bytes** (a device's group 18 report counts them beside the promises):
    /// a pool account's maps and every class's backing, a pending grant or a hold no part of it, an unmap and an account's
    /// drop taking theirs off.
    ///
    /// **Mutation.** Leave the class books or the pool's maps out, or count a pending grant: this fails.
    #[test]
    fn the_ledger_answers_every_accounts_backed_bytes() {
        let ledger = DeviceLedger::new();
        let pool = ledger.account(10 * G, G).expect("pool");
        let weights = ledger
            .open(OwnerKey(1), AccountClass::Weights, G)
            .expect("weights");
        let mapped = pool.request(2 * G).expect("granted");
        pool.mapped(mapped);
        let pending = pool.request(G).expect("granted");
        pool.hold_ahead(G).expect("held");
        let span = weights.request(3 * G).expect("granted");
        weights.mapped(span);
        let unbacked = weights.request(G).expect("granted");
        assert_eq!(ledger.backed(), 5 * G);
        assert_eq!(ledger.promised(), 3 * G);
        weights.unmapped(G);
        assert_eq!(ledger.backed(), 4 * G);
        pool.cancelled(pending);
        weights.cancelled(unbacked);
        drop(pool);
        assert_eq!(ledger.backed(), 2 * G, "the pool's maps go with it");
        drop(weights);
        assert_eq!((ledger.backed(), ledger.promised()), (0, 0));
    }

    /// A device whose free bytes the test moves: what it gives is `free` less what the ledger's accounts backed (a backed
    /// byte is the device's no longer), as a real device's free figure falls by what is allocated.
    fn device(free: u64) -> (Arc<std::sync::atomic::AtomicU64>, Arc<dyn RoomSource>) {
        let figure = Arc::new(std::sync::atomic::AtomicU64::new(free));
        let read = Arc::clone(&figure);
        let room: Arc<dyn RoomSource> =
            Arc::new(move || read.load(std::sync::atomic::Ordering::SeqCst));
        (figure, room)
    }

    fn set(figure: &std::sync::atomic::AtomicU64, free: u64) {
        figure.store(free, std::sync::atomic::Ordering::SeqCst);
    }

    /// **Every class opens beside the pool and takes nothing of `P`** (ADR-0069 step 2, Spark's condition 1): a weights,
    /// a fixed, a graph and an ordinary account beside a pool account leave its reach and the device's free bytes as
    /// they were, are not counted as pool accounts, never mismatch, and the budget dies with its last pool account while
    /// they live. Their own bytes follow request, map, cancel and unmap, and `class`, `owner` and `granule` are theirs.
    ///
    /// **Mutation.** Let a class account's grant draw on `P` (open it as a pool account), count it in `accounts`, or keep
    /// the budget alive through it: this fails.
    #[test]
    fn every_class_opens_beside_the_pool_and_takes_nothing_of_p() {
        let ledger = DeviceLedger::new();
        let pool = ledger
            .open(OwnerKey(7), AccountClass::Pool { p: 10 * G }, G)
            .expect("pool");
        let weights = ledger
            .open(OwnerKey(7), AccountClass::Weights, 4096)
            .expect("weights");
        let fixed = ledger
            .open(OwnerKey(8), AccountClass::Fixed, 4096)
            .expect("fixed");
        assert_eq!(ledger.accounts(), 1, "only pool accounts are counted");
        assert_eq!(
            (pool.owner(), weights.owner(), fixed.owner()),
            (OwnerKey(7), OwnerKey(7), OwnerKey(8))
        );
        assert_eq!(weights.class(), AccountClass::Weights);
        assert_eq!(pool.class(), AccountClass::Pool { p: 10 * G });
        assert_eq!((weights.granule(), pool.granule()), (4096, G));
        let span = weights.request(100 * G + 1).expect("weights draw on no P");
        assert_eq!(span.bytes(), 100 * G + 4096, "rounded to its own granule");
        assert_eq!(weights.promised(), 100 * G + 4096);
        weights.mapped(span);
        assert_eq!(
            (weights.own_mapped(), weights.promised()),
            (100 * G + 4096, 0)
        );
        let promise = fixed.request(3 * G).expect("a never-backed promise");
        assert_eq!(ledger.promised(), 3 * G);
        assert_eq!(pool.reach(), 10 * G, "P is untouched");
        assert_eq!(pool.free(), 10 * G);
        assert!(!pool.shared() && !weights.shared());
        fixed.cancelled(promise);
        assert_eq!(ledger.promised(), 0);
        weights.unmapped(G);
        assert_eq!(weights.own_mapped(), 99 * G + 4096);
        weights.cap(G);
        assert!(weights.request(10 * G).is_ok(), "a cap is a pool account's");
        // the budget dies with its last pool account; the class accounts stay
        drop(pool);
        assert_eq!(ledger.accounts(), 0);
        let again = ledger
            .account(6 * G, G)
            .expect("a new P beside the class accounts");
        assert_eq!(again.p(), 6 * G);
        drop(weights);
        drop(fixed);
        assert_eq!(again.reach(), 6 * G);
    }

    /// **A graph account never holds past its class cap**: its reserved, backed and held-ahead bytes together stay under
    /// the cap (rounded down to granules), a refusal names `class-cap` with the bytes over and takes nothing, a hold ahead
    /// is within the cap and a grant drawing on it passes, and an unmapped byte is room under the cap again.
    ///
    /// **Mutation.** Leave the backed bytes, the pending grants or the hold out of the class cap, or the hold's draw out
    /// of the check: this fails.
    #[test]
    fn a_graph_account_never_holds_past_its_class_cap() {
        let ledger = DeviceLedger::new();
        let graph = ledger
            .open(OwnerKey(1), AccountClass::Graph { cap: 4 * G + 1 }, G)
            .expect("graph");
        assert_eq!(graph.class(), AccountClass::Graph { cap: 4 * G });
        let first = graph.request(2 * G).expect("2 of 4");
        let short = graph.request(3 * G).expect_err("a pending grant counts");
        assert_eq!(
            (short.why, short.why.name(), short.over()),
            (ShortOf::ClassCap, "class-cap", G)
        );
        graph.mapped(first);
        assert_eq!(graph.reach(), 4 * G);
        assert!(graph.request(3 * G).is_err(), "a backed byte counts");
        graph.hold_ahead(2 * G).expect("a hold to the cap");
        assert_eq!(
            graph.hold_ahead(3 * G).expect_err("past the cap").why,
            ShortOf::ClassCap
        );
        assert!(graph.request(G).is_ok(), "a grant drawing on its hold");
        assert_eq!(graph.held_ahead(), G);
        graph.unmapped(2 * G);
        assert!(
            graph.request(2 * G).is_ok(),
            "unmapped bytes are room again"
        );
    }

    /// **An ordinary account holds at most its rows of at most its largest allocation**: a request past `most` is refused
    /// `most`, the row past `rows` is refused `rows` until one allocation is cancelled or unmapped, and a part split off
    /// a grant carries no row, so a partly backed allocation gives exactly one row back.
    ///
    /// **Mutation.** Count rows from bytes, let a split part carry a row, or keep a row after its allocation is unmapped:
    /// this fails.
    #[test]
    fn an_ordinary_account_holds_its_rows_of_its_largest_allocation() {
        let ledger = DeviceLedger::new();
        let ordinary = ledger
            .open(
                OwnerKey(2),
                AccountClass::Ordinary {
                    rows: 2,
                    most: 4 << 20,
                },
                4096,
            )
            .expect("ordinary");
        let past = ordinary.request((4 << 20) + 1).expect_err("past most");
        assert_eq!((past.why, past.why.name()), (ShortOf::Most, "most"));
        let first = ordinary.request(4 << 20).expect("row 1");
        let mut second = ordinary.request(8192).expect("row 2");
        assert_eq!(
            ordinary.request(4096).expect_err("no row left").why,
            ShortOf::Rows
        );
        ordinary.cancelled(first);
        let third = ordinary.request(4096).expect("a cancelled row is free");
        assert!(ordinary.request(4096).is_err());
        // a partly backed allocation: the part is backed, the rest given back, one row in all
        let part = second.split(4096).expect("half");
        ordinary.mapped(part);
        ordinary.cancelled(second);
        assert!(
            ordinary.request(4096).is_err(),
            "the backed part still holds the allocation's row"
        );
        ordinary.unmapped(4096);
        let fourth = ordinary
            .request(4096)
            .expect("the allocation's row is back");
        assert!(ordinary.request(4096).is_err());
        ordinary.mapped(third);
        ordinary.mapped(fourth);
        ordinary.unmapped(4096);
        assert!(ordinary.request(4096).is_ok());
    }

    /// **A hold raised right after an account's own unmap asks the room only past what it unmapped** (the coordinator's
    /// ruling (b) of 2026-11-23): with no room at all, a pool account that unmapped two granules holds two again and is
    /// refused the third by `room`, naming one granule asked and the hold unchanged; the hold that fit ends the
    /// exemption; and the exemption ends as soon as anything is claimed after the unmap (another account's grant,
    /// another account's unmap, its own grant, a larger hold of anyone), after which the rise is asked of the room
    /// whole, as `hold_ahead` asks it. A second unmap right after the first adds to it. A class account follows the
    /// same rule, the plain `hold_ahead` never reads it, and the budget is asked for the whole rise either way.
    ///
    /// **Mutation.** Exempt the bytes without the claim check (the backing or the promises left out), keep the
    /// exemption after a hold that fit, exempt in `hold_ahead` too, name the whole rise as asked, or skip the budget
    /// for the exempt bytes: this fails.
    #[test]
    fn a_hold_after_its_own_unmap_asks_the_room_only_past_what_it_unmapped() {
        let (figure, room) = device(4 * G);
        let ledger = DeviceLedger::with_room(RoomRule::BeforeMap, room);
        let pool = ledger.account(100 * G, G).expect("pool");
        let other = ledger
            .open(OwnerKey(9), AccountClass::Weights, G)
            .expect("weights");
        let back = |account: &Account, bytes: u64| {
            let grant = account.request(bytes).expect("room for it");
            account.mapped(grant);
        };
        back(&pool, 4 * G);
        // the device has nothing more to give, and the unmapped pages do not show as free (a lazy arena)
        set(&figure, 0);
        // no unmap yet: the rise is the room's to refuse, by either word
        for refused in [pool.hold_ahead(G), pool.hold_ahead_after_unmap(G)] {
            let short = refused.expect_err("no room");
            assert_eq!((short.why, short.asked, short.free), (ShortOf::Room, G, 0));
        }
        pool.unmapped(2 * G);
        assert_eq!(
            pool.hold_ahead(G).expect_err("the plain hold").why,
            ShortOf::Room
        );
        let short = pool
            .hold_ahead_after_unmap(3 * G)
            .expect_err("one granule past what it unmapped");
        assert_eq!((short.why, short.asked, short.free), (ShortOf::Room, G, 0));
        assert_eq!(pool.held_ahead(), 0, "the hold is unchanged");
        pool.hold_ahead_after_unmap(2 * G).expect("its own two");
        assert_eq!((pool.held_ahead(), ledger.promised()), (2 * G, 2 * G));
        // the hold that fit ended the exemption: a further rise is the room's
        assert_eq!(
            pool.hold_ahead_after_unmap(3 * G)
                .expect_err("held once")
                .asked,
            G
        );
        // two unmaps in a row add up (a smaller hold between claims nothing)
        pool.unmapped(G);
        pool.hold_ahead(0).expect("a smaller hold");
        pool.unmapped(G);
        pool.hold_ahead_after_unmap(2 * G).expect("both");
        pool.hold_ahead(0).expect("a smaller hold");
        assert_eq!(pool.own_mapped(), 0);
        set(&figure, 8 * G);
        back(&pool, 8 * G);
        set(&figure, 0);

        // **anything claimed after the unmap ends it**; a claim undone before the hold does not (nothing is claimed)
        let undone = || {
            set(&figure, G);
            let grant = other.request(G).expect("the room's one granule");
            other.cancelled(grant);
            set(&figure, 0);
        };
        pool.unmapped(G);
        undone();
        pool.hold_ahead_after_unmap(G)
            .expect("a grant cancelled claimed nothing");
        pool.hold_ahead(0).expect("a smaller hold");
        for what in [
            "another account's grant",
            "another account's map",
            "another account's unmap",
            "a larger hold of another account",
            "its own grant",
        ] {
            pool.unmapped(G);
            set(&figure, G);
            let pending = match what {
                "another account's grant" => Some((&other, other.request(G).expect("granted"))),
                "another account's map" => {
                    back(&other, G);
                    None
                }
                "another account's unmap" => {
                    other.unmapped(0);
                    None
                }
                "a larger hold of another account" => {
                    other.hold_ahead(G).expect("held");
                    None
                }
                _ => Some((&pool, pool.request(G).expect("granted"))),
            };
            set(&figure, 0);
            let short = pool.hold_ahead_after_unmap(G).expect_err(what);
            assert_eq!((short.why, short.asked), (ShortOf::Room, G), "{what}");
            if let Some((account, grant)) = pending {
                account.cancelled(grant);
            }
            other.hold_ahead(0).expect("a smaller hold");
        }
        // the budget is asked for the whole rise: exempt bytes past `P` are refused by the budget
        let (open, room) = device(4 * G);
        let ledger = DeviceLedger::with_room(RoomRule::BeforeMap, room);
        let small = ledger.account(2 * G, G).expect("pool");
        back(&small, 2 * G);
        set(&open, 0);
        small.unmapped(G);
        let short = small
            .hold_ahead_after_unmap(2 * G)
            .expect_err("past the budget");
        assert_eq!(
            (short.why, short.asked, short.free),
            (ShortOf::Budget, 2 * G, G)
        );
        small.hold_ahead_after_unmap(G).expect("within the budget");

        // a class account follows the rule; a device whose driver refuses reads no room at all
        let (figure, room) = device(2 * G);
        let ledger = DeviceLedger::with_room(RoomRule::BeforeMap, room);
        let weights = ledger
            .open(OwnerKey(1), AccountClass::Weights, G)
            .expect("weights");
        back(&weights, 2 * G);
        set(&figure, 0);
        weights.unmapped(G);
        assert_eq!(
            weights
                .hold_ahead_after_unmap(2 * G)
                .expect_err("one past")
                .asked,
            G
        );
        weights.hold_ahead_after_unmap(G).expect("its own");
        let driver = DeviceLedger::new();
        let plain = driver.account(4 * G, G).expect("pool");
        plain
            .hold_ahead_after_unmap(3 * G)
            .expect("no room is read");
        assert_eq!(plain.held_ahead(), 3 * G);
    }

    /// **Under `BeforeMap` the device's live room decides before anything is taken** (ADR-0069 step 2, Spark's condition
    /// 2): the room is the device's free figure, read at every request, less every unbacked promise of every class (a
    /// pool account's pending grant and hold ahead, a weights account's pending span); a request whose new unbacked bytes
    /// pass it is refused `room` by name with the bytes over and nothing taken, though `P` and the class bounds would
    /// grant it; a grant drawing on its own hold asks the room only for what it adds; a backed byte stops being a promise
    /// (the device's figure falls by it instead); and a larger hold ahead is held to the room too.
    ///
    /// **Mutation.** Leave the promises out of the room, read the room once and cache it, check the room after taking the
    /// grant, or charge a grant's draw on its hold to the room again: this fails.
    #[test]
    fn before_map_refuses_on_live_room_with_the_promises_counted() {
        let (figure, room) = device(10 * G);
        let ledger = DeviceLedger::with_room(RoomRule::BeforeMap, room);
        assert_eq!(ledger.room_rule(), RoomRule::BeforeMap);
        let pool = ledger.account(100 * G, G).expect("pool");
        let weights = ledger
            .open(OwnerKey(3), AccountClass::Weights, G)
            .expect("weights");
        assert_eq!(ledger.room_now(), Some(10 * G));
        let span = weights.request(4 * G).expect("4 of 10");
        pool.hold_ahead(3 * G).expect("3 more promised");
        assert_eq!(ledger.promised(), 7 * G);
        assert_eq!(ledger.room_now(), Some(3 * G));
        // an account reads its device's room as the ledger does, whichever account asks
        assert_eq!(
            (pool.room_now(), weights.room_now()),
            (Some(3 * G), Some(3 * G))
        );
        let short = pool
            .request(7 * G)
            .expect_err("P grants it, the room does not");
        assert_eq!(
            (
                short.why,
                short.why.name(),
                short.asked,
                short.free,
                short.over()
            ),
            (ShortOf::Room, "room", 7 * G, 6 * G, G),
            "the 3 it draws from its hold are its own"
        );
        assert_eq!(
            (ledger.promised(), pool.held_ahead(), pool.p_effective()),
            (7 * G, 3 * G, 100 * G),
            "nothing taken"
        );
        let grant = pool.request(6 * G).expect("3 of its hold and 3 of room");
        assert_eq!((pool.held_ahead(), ledger.room_now()), (0, Some(0)));
        assert_eq!(weights.request(1).expect_err("no room").why, ShortOf::Room);
        // the device backs the span: its figure falls by it and the promise is gone
        weights.mapped(span);
        set(&figure, 6 * G);
        assert_eq!(ledger.room_now(), Some(0));
        // memory frees on the device: the next read sees it
        set(&figure, 8 * G);
        assert_eq!(ledger.room_now(), Some(2 * G));
        assert_eq!(
            pool.hold_ahead(3 * G)
                .expect_err("a hold past the room")
                .why,
            ShortOf::Room
        );
        pool.hold_ahead(2 * G).expect("a hold within it");
        // a cancelled grant gives back its bytes, and its draw goes back to the hold (2 set, 3 drawn): 5 promised
        pool.cancelled(grant);
        assert_eq!((pool.held_ahead(), ledger.room_now()), (5 * G, Some(3 * G)));
    }

    /// **A re-cut's transient is held to the room beside every promise but the pool's own hold, so the refusal loop of
    /// the peaked request does not arise** (ADR-0069 ask 6). With 10 free and 6 held ahead by the pool itself, a growth
    /// charged 2 over a peak of 8 fits beside every other holder (nobody else promised anything) but not beside the pool's
    /// own hold: [`Account::request_with_peak`] refuses it, the budget told what the device can give
    /// ([`DeviceLedger::room_for_the_budget`]) does not shrink (the hold lies inside `P`), and the same request is refused
    /// again, every time. [`Account::request_transient`] grants it, draws its charge from the hold and leaves the rest of
    /// the hold standing; another account's hold, and the pool's own grant kept pending, still count against the peak.
    ///
    /// **Mutation.** Leave every promise in the transient's room (`promised` without `- own_ahead`): the growth is refused
    /// as the peaked request refuses it. Leave the other account's hold out too: the peak past it is granted.
    #[test]
    fn a_transient_beside_its_own_hold_is_granted_where_the_peaked_request_loops() {
        let (figure, room) = device(10 * G);
        let ledger = DeviceLedger::with_room(RoomRule::BeforeMap, Arc::clone(&room));
        // a budget the size of the device's room, as a unified device's P is
        let pool = ledger.account(10 * G, G).expect("pool");
        pool.hold_ahead(6 * G).expect("the pool's promised seats");
        let before = pool.free();
        // the peaked request: refused, the budget does not shrink, refused again
        for _ in 0..3 {
            let short = pool
                .request_with_peak(2 * G, 8 * G)
                .expect_err("beside its own hold");
            assert_eq!(short.why, ShortOf::Room);
            let can_give = ledger.room_for_the_budget(0).expect("a room source");
            assert_eq!(
                can_give,
                10 * G,
                "the hold lies inside P: nothing to shrink"
            );
            pool.refused_for_room(can_give);
            assert_eq!(pool.free(), before, "the budget is what it was");
        }
        // the transient: granted, the charge drawn from the hold, the rest of the hold standing
        let (grant, extra) = pool
            .request_transient(2 * G, 0, 8 * G)
            .expect("beside every other holder");
        assert_eq!((grant.bytes(), extra, pool.held_ahead()), (2 * G, 0, 4 * G));
        pool.mapped(grant);
        set(&figure, 8 * G);
        // another account's hold is a promise like any other: 8 free, 3 held by it, leave 5 for a peak
        let fixed = ledger
            .open(OwnerKey(7), AccountClass::Fixed, G)
            .expect("fixed");
        fixed.hold_ahead(3 * G).expect("held");
        let short = pool
            .request_transient(G, 0, 6 * G)
            .expect_err("past the other account's hold");
        assert_eq!(
            (short.why, short.asked, short.free),
            (ShortOf::Room, 6 * G, 5 * G)
        );
        let (fits, _) = pool.request_transient(G, 0, 5 * G).expect("at the room");
        pool.mapped(fits);
        set(&figure, 7 * G);
        // the pool's own grant kept pending for good counts against its peak
        let (kept, _) = pool.request_transient(G, 0, G).expect("a record");
        pool.keep_pending(&kept);
        // 7 free, 3 held by the other account and 1 kept pending: 3 of room (4 had the kept grant been left out)
        let short = pool
            .request_transient(G, 0, 4 * G)
            .expect_err("its pending grants are promises");
        assert_eq!(short.why, ShortOf::Room);
    }

    /// **The part ahead of a transient is granted only where every bound holds it after the asked range and the hold
    /// left, and never refuses the asked range** (ADR-0069 ask 3): granted whole where it fits, in whole granules; dropped
    /// past the budget (beside another account's hold), past the cap and past the device's room, each time with the asked
    /// range granted and the peak asked without the part; a peak whose part ahead does not fit the room is asked without
    /// it; `DriverRefuses` reads no room; a class account grants no part ahead.
    ///
    /// **Mutation.** Leave the hold left out of the bounds: the part ahead takes bytes promised to the pool's seats. Refuse
    /// the call when the part ahead does not fit: the asked range is refused for a margin nobody promised.
    #[test]
    fn a_part_ahead_is_granted_only_beside_every_bound() {
        let (figure, room) = device(100 * G);
        let ledger = DeviceLedger::with_room(RoomRule::BeforeMap, Arc::clone(&room));
        let pool = ledger.account(20 * G, G).expect("pool");
        // the hold left over the asked range is the seats', not the part's: 20 free, a hold of 4 of which 1 asked draws 1,
        // so 16 are left for a part ahead, and one of 17 is dropped
        pool.hold_ahead(4 * G).expect("held");
        let (grant, extra) = pool
            .request_transient(G, 17 * G, G)
            .expect("the asked range");
        assert_eq!((grant.bytes(), extra), (G, 0));
        pool.cancelled(grant);
        pool.hold_ahead(0).expect("none");
        // whole: 4 asked, 3 ahead (rounded down to granules), a peak of 10 with them
        let (grant, extra) = pool
            .request_transient(4 * G, 3 * G + 5, 10 * G)
            .expect("granted");
        assert_eq!((grant.bytes(), extra), (7 * G, 3 * G));
        pool.mapped(grant);
        // the budget beside another pool account's hold: 13 free in P, 5 held by the other, 2 held by this one, which 2
        // asked draw whole
        let other = ledger.account(20 * G, G).expect("another pool");
        other.hold_ahead(5 * G).expect("held");
        pool.hold_ahead(2 * G).expect("held");
        // P free 13, less the other's 5: 8; the grant of 2 and no hold left: 6 for the part ahead
        let (grant, extra) = pool.request_transient(2 * G, 6 * G, 2 * G).expect("fits P");
        assert_eq!((grant.bytes(), extra), (8 * G, 6 * G));
        pool.mapped(grant);
        // P free now 5 (all the other's hold): a part ahead of 1 does not fit, the asked range is still refused only by P
        pool.hold_ahead(0).expect("no hold");
        assert_eq!(
            pool.request_transient(G, G, G)
                .expect_err("P is the other's")
                .why,
            ShortOf::Budget
        );
        other.hold_ahead(3 * G).expect("held");
        // P free 5 less 3: 2; asked 1 leaves 1 for a part ahead of 2: dropped, the asked range granted
        let (grant, extra) = pool
            .request_transient(G, 2 * G, 3 * G)
            .expect("the asked range");
        assert_eq!((grant.bytes(), extra), (G, 0));
        pool.mapped(grant);
        // the device's room beside the hold left: 10 free, a fresh device ledger, a pool holding 6 ahead; 2 asked draw 2,
        // so 4 of the hold are left and the part may have 10 - 2 - 4 = 4, not 6
        let (_held_figure, held_room) = device(10 * G);
        let holding = DeviceLedger::with_room(RoomRule::BeforeMap, held_room);
        let seats = holding.account(20 * G, G).expect("a pool");
        seats.hold_ahead(6 * G).expect("held");
        let (grant, extra) = seats
            .request_transient(2 * G, 6 * G, 2 * G)
            .expect("the asked range");
        assert_eq!(
            (grant.bytes(), extra),
            (2 * G, 0),
            "6 ahead are past the room"
        );
        seats.cancelled(grant);
        let (grant, extra) = seats
            .request_transient(2 * G, 4 * G, 2 * G)
            .expect("the asked range and its part");
        assert_eq!((grant.bytes(), extra), (6 * G, 4 * G));
        assert_eq!(
            holding.room_now(),
            Some(0),
            "every byte free is promised, none over"
        );
        seats.cancelled(grant);
        // the cap binds where the budget does not: a pool capped at 3 of a budget with room
        let (_capped_figure, capped_room) = device(100 * G);
        let capped_ledger = DeviceLedger::with_room(RoomRule::BeforeMap, capped_room);
        let wide = capped_ledger.account(50 * G, G).expect("a pool");
        wide.cap(3 * G);
        let (grant, extra) = wide
            .request_transient(G, 3 * G, G)
            .expect("the asked range");
        assert_eq!(
            (grant.bytes(), extra),
            (G, 0),
            "1 asked leave 2 under the cap"
        );
        wide.cancelled(grant);
        let (grant, extra) = wide.request_transient(G, 2 * G, G).expect("under the cap");
        assert_eq!((grant.bytes(), extra), (3 * G, 2 * G));
        // the device's room: a peak with its part past the room is asked without it
        set(&figure, 5 * G);
        other.hold_ahead(0).expect("none");
        let fresh = ledger.account(20 * G, G).expect("a pool with room");
        // 2 ahead fit every bound (P has 3 free), but the peak with them (6) does not fit the room (5): dropped
        let (grant, extra) = fresh
            .request_transient(G, 2 * G, 6 * G)
            .expect("the peak without the part fits");
        assert_eq!((grant.bytes(), extra), (G, 0));
        fresh.cancelled(grant);
        let short = fresh
            .request_transient(G, 3 * G, 9 * G)
            .expect_err("6 without the part is past the room of 5");
        assert_eq!((short.why, short.asked), (ShortOf::Room, 6 * G));
        // DriverRefuses reads no room
        let (_, nothing) = device(0);
        let driver = DeviceLedger::with_room(RoomRule::DriverRefuses, nothing);
        let any = driver.account(10 * G, G).expect("pool");
        let (grant, extra) = any.request_transient(G, G, 100 * G).expect("no room read");
        assert_eq!((grant.bytes(), extra), (2 * G, G));
        // a class account grants no part ahead
        let fixed = ledger
            .open(OwnerKey(9), AccountClass::Fixed, G)
            .expect("fixed");
        let (grant, extra) = fixed.request_transient(G, 2 * G, G).expect("a class grant");
        assert_eq!((grant.bytes(), extra), (G, 0));
    }

    /// **A request with a peak asks the account for what stays charged and the device's room for the peak**: a map that
    /// holds an old and a new buffer at once is granted its difference only where the room holds both; the room's
    /// refusal names the peak and takes nothing; what the grant draws from the account's own hold is its own; a peak
    /// under the charge is the charge; a class account is held the same way; and `DriverRefuses` reads no room.
    ///
    /// **Mutation.** Ask the room for the charge alone, grant the peak, leave the hold's draw out of the peak, read a
    /// peak under the charge as given, or hold `DriverRefuses` to the room: this fails.
    #[test]
    fn a_peak_is_asked_of_the_room_and_the_charge_of_the_account() {
        let (_figure, room) = device(10 * G);
        let ledger = DeviceLedger::with_room(RoomRule::BeforeMap, room);
        let pool = ledger.account(100 * G, G).expect("pool");
        // 4 stay charged, 11 are held while the map is made: the room holds 10
        let short = pool
            .request_with_peak(4 * G, 11 * G)
            .expect_err("the peak is past the room");
        assert_eq!(
            (short.why, short.asked, short.free),
            (ShortOf::Room, 11 * G, 10 * G)
        );
        assert_eq!(
            (ledger.promised(), pool.free()),
            (0, 100 * G),
            "nothing taken"
        );
        // a peak the room holds: the grant is the charge, and only the charge is promised
        let grant = pool
            .request_with_peak(4 * G, 10 * G)
            .expect("the room holds the peak");
        assert_eq!(grant.bytes(), 4 * G);
        assert_eq!((ledger.promised(), ledger.room_now()), (4 * G, Some(6 * G)));
        // the next peak is held to the room that grant left
        assert_eq!(
            pool.request_with_peak(G, 7 * G)
                .expect_err("6 of room left")
                .free,
            6 * G
        );
        // what a grant draws from the account's own hold is not asked of the room again
        pool.hold_ahead(3 * G).expect("held");
        assert_eq!(ledger.room_now(), Some(3 * G));
        let drawn = pool
            .request_with_peak(3 * G, 6 * G)
            .expect("3 of its hold and 3 of room");
        assert_eq!(
            (drawn.bytes(), pool.held_ahead(), ledger.room_now()),
            (3 * G, 0, Some(3 * G))
        );
        // a peak under the charge is the charge
        let short = pool
            .request_with_peak(5 * G, G)
            .expect_err("the charge itself is past the room");
        assert_eq!((short.why, short.asked), (ShortOf::Room, 5 * G));
        // the account's own bound is asked for the charge, whatever the peak
        assert_eq!(
            pool.request_with_peak(200 * G, 300 * G)
                .expect_err("past P")
                .why,
            ShortOf::Budget
        );
        // a class account is held the same way
        let fixed = ledger
            .open(OwnerKey(7), AccountClass::Fixed, G)
            .expect("fixed");
        assert_eq!(
            fixed
                .request_with_peak(G, 4 * G)
                .expect_err("the peak is past the room")
                .asked,
            4 * G
        );
        assert_eq!(fixed.request_with_peak(G, 3 * G).expect("held").bytes(), G);
        // a class account's own hold is drawn the same way: 2 held ahead leave 2 of room, and a peak of 4 over a
        // charge of 2 draws the 2 and asks the room for the other 2
        fixed.hold_ahead(2 * G).expect("held");
        assert_eq!(ledger.room_now(), Some(0));
        assert_eq!(
            fixed
                .request_with_peak(2 * G, 4 * G)
                .expect_err("2 of its hold, and no room for the peak's other 2")
                .free,
            2 * G
        );
        assert_eq!(
            fixed
                .request_with_peak(2 * G, 2 * G)
                .expect("its hold")
                .bytes(),
            2 * G
        );
        // a plain request is a request whose peak is its charge
        pool.cancelled(grant);
        pool.cancelled(drawn);
        let (_figure, room) = device(10 * G);
        let plain = DeviceLedger::with_room(RoomRule::BeforeMap, room);
        let account = plain.account(100 * G, G).expect("pool");
        assert_eq!(
            account.request(11 * G).expect_err("past the room"),
            account
                .request_with_peak(11 * G, 11 * G)
                .expect_err("past the room")
        );
        // the driver refuses what it cannot give: no room is read
        let (_figure, room) = device(0);
        let driver = DeviceLedger::with_room(RoomRule::DriverRefuses, room);
        let account = driver.account(10 * G, G).expect("pool");
        assert_eq!(
            account
                .request_with_peak(4 * G, 9 * G)
                .expect("the driver's to refuse")
                .bytes(),
            4 * G
        );
    }

    /// **A class's own bound is asked for the charge before the room is asked for the peak, and a peak is read only
    /// where the room is**: a graph past its cap, an ordinary allocation past its most and a row past the rows are
    /// refused by their own names whatever the peak; under `DriverRefuses` a peak of any size, one that cannot even be
    /// rounded, changes nothing; under `BeforeMap` a peak the room cannot hold is the room's refusal, and an ordinary
    /// grant keeps its row.
    ///
    /// **Mutation.** Round the peak before the rule is read, or ask the room before the class: this fails.
    #[test]
    fn a_classes_bound_is_asked_before_the_peak_and_no_peak_is_read_without_a_room() {
        let (_figure, room) = device(10 * G);
        let ledger = DeviceLedger::with_room(RoomRule::BeforeMap, room);
        let graph = ledger
            .open(OwnerKey(1), AccountClass::Graph { cap: 3 * G }, G)
            .expect("graph");
        let ordinary = ledger
            .open(
                OwnerKey(2),
                AccountClass::Ordinary {
                    rows: 1,
                    most: 2 * G,
                },
                G,
            )
            .expect("ordinary");
        assert_eq!(
            graph
                .request_with_peak(4 * G, u64::MAX)
                .expect_err("past the cap")
                .why,
            ShortOf::ClassCap
        );
        assert_eq!(
            ordinary
                .request_with_peak(3 * G, u64::MAX)
                .expect_err("past the most")
                .why,
            ShortOf::Most
        );
        let short = graph
            .request_with_peak(2 * G, 11 * G)
            .expect_err("the peak is past the room");
        assert_eq!(
            (short.why, short.asked, short.free),
            (ShortOf::Room, 11 * G, 10 * G)
        );
        assert_eq!(
            graph
                .request_with_peak(2 * G, 10 * G)
                .expect("held")
                .bytes(),
            2 * G
        );
        let row = ordinary
            .request_with_peak(G, 8 * G)
            .expect("the room holds the peak beside the graph's 2");
        assert_eq!(
            ordinary
                .request_with_peak(G, G)
                .expect_err("its one row is taken")
                .why,
            ShortOf::Rows
        );
        // the rows come before the room: with its one row taken, a peak past the room is still the rows' refusal
        assert_eq!(
            ordinary
                .request_with_peak(G, 100 * G)
                .expect_err("its one row is taken")
                .why,
            ShortOf::Rows
        );
        ordinary.cancelled(row);
        // a peak that cannot be rounded is an overflow naming the charge, on a class account and a pool account alike
        let pool = ledger.account(100 * G, G).expect("pool");
        for short in [
            graph
                .request_with_peak(G, u64::MAX)
                .expect_err("no such peak"),
            pool.request_with_peak(G, u64::MAX)
                .expect_err("no such peak"),
        ] {
            assert_eq!(
                (short.why, short.asked, short.free),
                (ShortOf::Overflow, G, 0)
            );
        }
        // the driver refuses what it cannot give: a peak is not read, not even to be rounded
        let (_figure, room) = device(0);
        let driver = DeviceLedger::with_room(RoomRule::DriverRefuses, room);
        let fixed = driver
            .open(OwnerKey(3), AccountClass::Fixed, G)
            .expect("fixed");
        assert_eq!(
            fixed
                .request_with_peak(G, u64::MAX)
                .expect("no room read")
                .bytes(),
            G
        );
        let pool = driver.account(10 * G, G).expect("pool");
        assert_eq!(
            pool.request_with_peak(G, u64::MAX)
                .expect("no room read")
                .bytes(),
            G
        );
    }

    /// **What the device can give its budget is its room less every promise but the pools' holds ahead**, the figure
    /// a room refusal is told: with `P` 100, 10 of room and one account holding 8 ahead, another's request of 3 is
    /// refused with 2 free; told the ledger's figure (10) the budget keeps the first account's 8, and told the
    /// shortfall's free (2) it would refuse them.
    ///
    /// **Mutation.** Answer `room_now` (the holds taken off), or leave a class's promise in: this fails.
    #[test]
    fn the_budgets_room_keeps_the_pools_own_holds() {
        let (_figure, room) = device(10 * G);
        let ledger = DeviceLedger::with_room(RoomRule::BeforeMap, room);
        let holder = ledger.account(100 * G, G).expect("pool");
        let asker = ledger.account(100 * G, G).expect("the same P");
        holder.hold_ahead(8 * G).expect("held");
        assert_eq!(
            (ledger.room_now(), ledger.room_for_the_budget(0)),
            (Some(2 * G), Some(10 * G))
        );
        let short = asker.request(3 * G).expect_err("2 of room beside the hold");
        assert_eq!((short.why, short.free), (ShortOf::Room, 2 * G));
        asker.refused_for_room(ledger.room_for_the_budget(0).expect("a room"));
        assert_eq!(holder.p_effective(), 10 * G);
        assert_eq!(
            holder.request(8 * G).expect("its own promised 8").bytes(),
            8 * G
        );
        // a promise of another class is the device's still to give no more, a hold ahead of a class account among
        // them (only the POOL accounts' holds lie inside P): each comes off the figure
        let weights = ledger
            .open(OwnerKey(5), AccountClass::Weights, G)
            .expect("weights");
        let span = weights.request(G).expect("1");
        assert_eq!(ledger.room_for_the_budget(0), Some(G));
        weights.hold_ahead(G).expect("a class hold");
        assert_eq!(ledger.room_for_the_budget(0), Some(0));
        // a grant being told refused is no promise any more: its bytes come back on the figure
        assert_eq!(ledger.room_for_the_budget(G), Some(G));
        weights.cancelled(span);
        // a ledger with no room source has no figure
        assert_eq!(DeviceLedger::new().room_for_the_budget(0), None);
        // the other way: told the shortfall's own free, the budget is cut twice and the holder is refused its promise
        let (_figure, room) = device(10 * G);
        let wrong = DeviceLedger::with_room(RoomRule::BeforeMap, room);
        let holder = wrong.account(100 * G, G).expect("pool");
        let asker = wrong.account(100 * G, G).expect("the same P");
        holder.hold_ahead(8 * G).expect("held");
        let short = asker.request(3 * G).expect_err("2 of room beside the hold");
        asker.refused_for_room(short.free);
        assert_eq!(holder.p_effective(), 2 * G);
        assert_eq!(
            holder
                .request(8 * G)
                .expect_err("its own promise, refused")
                .why,
            ShortOf::Budget
        );
    }

    /// **A room refusal told to the budget is the refusal of a grant of nothing**: `refused_for_room(device_free)`
    /// leaves every figure of every pool account where the hand-written idiom did (`request(0)`, then `refused`), over
    /// mapped, pending and held-ahead bytes; it never raises `P_effective`; `recovered` takes it back; and an account
    /// of another class is untouched.
    ///
    /// **Mutation.** Shrink to `device_free` alone (forgetting what is mapped and pending), cancel a pending grant,
    /// shrink a class account, or raise `P_effective` on a larger figure: this fails.
    #[test]
    fn a_room_refusal_is_told_as_the_refusal_of_a_grant_of_nothing() {
        let figures = |account: &Account| {
            (
                account.p_effective(),
                account.pool_shrunk(),
                account.free(),
                account.own_mapped(),
                account.promised(),
                account.report(),
            )
        };
        for device_free in [0, G / 2, 3 * G, 3 * G + 1, 1000 * G, u64::MAX] {
            let build = || {
                let (_figure, room) = device(50 * G);
                let ledger = DeviceLedger::with_room(RoomRule::BeforeMap, room);
                let pool = ledger.account(40 * G, G).expect("pool");
                let other = ledger.account(40 * G, G).expect("the same P");
                let mapped = pool.request(6 * G).expect("6");
                pool.mapped(mapped);
                let pending = pool.request(2 * G).expect("2 pending");
                other.hold_ahead(4 * G).expect("held ahead");
                (ledger, pool, other, pending)
            };
            let (_a, by_hand, by_hand_other, kept_a) = build();
            let nothing = by_hand.request(0).expect("a grant of nothing");
            let _ = by_hand.refused(nothing, device_free);
            let (ledger, told, told_other, kept_b) = build();
            told.refused_for_room(device_free);
            assert_eq!(
                figures(&told),
                figures(&by_hand),
                "device_free {device_free}"
            );
            assert_eq!(figures(&told_other), figures(&by_hand_other));
            // what is mapped and pending stays inside P_effective, whatever the device says
            assert!(told.p_effective() >= 8 * G);
            assert_eq!(
                told.p_effective(),
                (8 * G).saturating_add(device_free / G * G).min(40 * G)
            );
            assert_eq!(told.promised(), 2 * G, "the pending grant stands");
            // a class account has no P to shrink
            let fixed = ledger
                .open(OwnerKey(9), AccountClass::Fixed, G)
                .expect("fixed");
            let before = figures(&told);
            fixed.refused_for_room(0);
            assert_eq!(figures(&told), before);
            // memory frees: the budget takes it back
            told.recovered(u64::MAX);
            assert_eq!((told.p_effective(), told.pool_shrunk()), (40 * G, 0));
            told.cancelled(kept_b);
            by_hand.cancelled(kept_a);
        }
    }

    /// **`DriverRefuses` never reads the room**: the same sequence on a ledger whose device says it has nothing free is
    /// granted within `P` as before (the driver's refusal is `refused`'s), and a pool account's shortfall still names
    /// `budget` or `cap`.
    ///
    /// **Mutation.** Hold `DriverRefuses` to the room, or name every pool shortfall alike: this fails.
    #[test]
    fn driver_refuses_never_reads_the_room() {
        let (_figure, room) = device(0);
        let ledger = DeviceLedger::with_room(RoomRule::DriverRefuses, room);
        let pool = ledger.account(10 * G, G).expect("pool");
        let weights = ledger
            .open(OwnerKey(3), AccountClass::Weights, G)
            .expect("weights");
        assert_eq!(ledger.room_now(), Some(0));
        pool.hold_ahead(3 * G).expect("no room asked");
        let grant = pool.request(8 * G).expect("within P");
        assert!(weights.request(50 * G).is_ok(), "no room asked");
        assert_eq!(
            pool.request(3 * G).expect_err("past P").why,
            ShortOf::Budget
        );
        pool.cancelled(grant);
        pool.cap(2 * G);
        assert_eq!(
            pool.request(3 * G).expect_err("past the cap").why,
            ShortOf::Cap
        );
        assert_eq!(DeviceLedger::new().room_now(), None, "no room source");
        let unread = DeviceLedger::new();
        let account = unread
            .account(G, G)
            .expect("an account of a ledger with no room source");
        assert_eq!(
            account.room_now(),
            None,
            "no room source, asked through an account"
        );
    }

    /// **A partly backed promise unwinds in order with its coverage share** (ADR-0069 step 2, Spark's review point 4): a
    /// grant split into its backed part and the rest keeps the granted bytes over both, the backed part draws the hold
    /// first, `unreserve_part` gives back the unbacked bytes asked (rounded to granules, never past the grant) while the
    /// rest stays granted, and the hold gets back only what it still covers of them; then the backed part's unmap frees
    /// `P`. A split past the grant splits nothing.
    ///
    /// A class account's partly backed promise unwinds the same way.
    ///
    /// **Mutation.** Let a split change the granted total, give the whole draw back to the hold on a partial refund (on a
    /// pool or a class account), refund past the grant, or split past what it holds: this fails.
    #[test]
    fn a_partly_backed_promise_unwinds_in_order_with_its_coverage_share() {
        let ledger = DeviceLedger::new();
        let account = ledger.account(20 * G, G).expect("pool");
        let other = ledger.account(20 * G, G).expect("other");
        account.hold_ahead(4 * G).expect("4 promised");
        let mut promise = account.request(10 * G).expect("10, 4 of them its hold");
        assert_eq!((account.held_ahead(), account.promised()), (0, 10 * G));
        assert!(promise.split(10 * G + 1).is_none(), "past what it holds");
        assert_eq!(promise.bytes(), 10 * G, "nothing split");
        let backed = promise.split(5 * G + 1).expect("6 backed");
        assert_eq!((backed.bytes(), promise.bytes()), (6 * G, 4 * G));
        assert_eq!(account.promised(), 10 * G, "a split moves nothing");
        account.mapped(backed);
        assert_eq!(
            (account.own_mapped(), account.promised(), other.reach()),
            (6 * G, 4 * G, 10 * G)
        );
        // the ledger's unbacked part first: 1 of its 4, then the rest
        assert_eq!(account.unreserve_part(&mut promise, G - 1), G);
        assert_eq!((promise.bytes(), account.promised()), (3 * G, 3 * G));
        assert_eq!(
            account.held_ahead(),
            0,
            "the backed part drew the hold: nothing of it covers the rest"
        );
        assert_eq!(account.unreserve_part(&mut promise, 50 * G), 3 * G);
        assert_eq!((promise.bytes(), account.promised()), (0, 0));
        account.cancelled(promise);
        assert_eq!(other.reach(), 14 * G);
        // then the record's backed part
        account.unmapped(6 * G);
        assert_eq!((account.own_mapped(), other.reach()), (0, 20 * G));
        // a hold still covering the unbacked part gets its share back
        account.hold_ahead(4 * G).expect("4 promised again");
        let mut second = account.request(6 * G).expect("6, 4 of them its hold");
        let small = second.split(G).expect("1 backed");
        account.mapped(small);
        assert_eq!(account.unreserve_part(&mut second, 2 * G), 2 * G);
        assert_eq!(account.held_ahead(), 2 * G, "what the hold still covered");
        account.cancelled(second);
        assert_eq!(account.held_ahead(), 3 * G);
        assert_eq!(account.promised(), 3 * G);
        // a class account unwinds the same way
        let weights = ledger
            .open(OwnerKey(4), AccountClass::Weights, G)
            .expect("weights");
        weights.hold_ahead(4 * G).expect("4 promised");
        let mut spans = weights.request(6 * G).expect("6, 4 of them its hold");
        let landed = spans.split(G).expect("1 landed");
        weights.mapped(landed);
        assert_eq!(weights.unreserve_part(&mut spans, 2 * G), 2 * G);
        assert_eq!(weights.held_ahead(), 2 * G, "what the hold still covered");
        weights.cancelled(spans);
        assert_eq!(
            (
                weights.held_ahead(),
                weights.promised(),
                weights.own_mapped()
            ),
            (3 * G, 3 * G, G)
        );
    }

    /// A device whose read races a map: the first read answers the figure of the moment, then (as another thread would
    /// between that read and the reader's lock) backs a planted grant on another account, the device's figure falling by
    /// its bytes. Every later read answers the figure as it is; with `churn`, every read moves the backing instead
    /// (an unmap of nothing on the planted account).
    struct Racing {
        figure: std::sync::atomic::AtomicU64,
        reads: std::sync::atomic::AtomicU32,
        racer: Mutex<Option<(Arc<Account>, Grant)>>,
        churn: Mutex<Option<Arc<Account>>>,
    }

    impl RoomSource for Racing {
        fn free_now(&self) -> u64 {
            use std::sync::atomic::Ordering::SeqCst;
            self.reads.fetch_add(1, SeqCst);
            let free = self.figure.load(SeqCst);
            let planted = self
                .racer
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            if let Some((account, grant)) = planted {
                self.figure.fetch_sub(grant.bytes(), SeqCst);
                account.mapped(grant);
            }
            if let Some(account) = self
                .churn
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .as_ref()
            {
                account.unmapped(0);
            }
            free
        }
    }

    fn racing(free: u64) -> Arc<Racing> {
        Arc::new(Racing {
            figure: std::sync::atomic::AtomicU64::new(free),
            reads: std::sync::atomic::AtomicU32::new(0),
            racer: Mutex::new(None),
            churn: Mutex::new(None),
        })
    }

    /// **A map between the device's read and the lock never overstates the room** (the fresh review's Medium): the room
    /// read sees the device's figure before another account backs its 4 of 10, and the lock sees that account's promise
    /// gone, so subtracting the promises then would count the 4 as free twice (10 room where 6 is true). The backing
    /// generation moved, so the read is retried and the request past the true room is refused `room`; a device whose
    /// backing moves at every read is answered as no room after the bound, never trusted.
    ///
    /// **Mutation.** Drop the generation check (subtract the promises of the moment from a stale figure), or answer the
    /// last stale read after the bound: this fails.
    #[test]
    fn a_map_between_the_room_read_and_the_lock_never_overstates_the_room() {
        use std::sync::atomic::Ordering::SeqCst;
        let device = racing(10 * G);
        let ledger = DeviceLedger::with_room(
            RoomRule::BeforeMap,
            Arc::clone(&device) as Arc<dyn RoomSource>,
        );
        let other = Arc::new(
            ledger
                .open(OwnerKey(1), AccountClass::Weights, G)
                .expect("weights"),
        );
        let asker = ledger.account(100 * G, G).expect("pool");
        let span = other.request(4 * G).expect("4 of 10");
        device.reads.store(0, SeqCst);
        *device.racer.lock().expect("racer") = Some((Arc::clone(&other), span));
        let short = asker
            .request(8 * G)
            .expect_err("6 are free once the span is backed");
        assert_eq!((short.why, short.free), (ShortOf::Room, 6 * G));
        assert_eq!(
            device.reads.load(SeqCst),
            2,
            "read again once the backing moved"
        );
        assert_eq!(other.own_mapped(), 4 * G);
        let grant = asker.request(6 * G).expect("the true room");
        asker.cancelled(grant);
        // a backing that moves at every read: refused after the bound
        *device.churn.lock().expect("churn") = Some(Arc::clone(&other));
        device.reads.store(0, SeqCst);
        let churned = asker.request(G).expect_err("no stable read");
        assert_eq!(churned.why, ShortOf::Room);
        assert_eq!(device.reads.load(SeqCst) as usize, ROOM_READS);
        assert_eq!(ledger.room_now(), Some(0));
        device.churn.lock().expect("churn").take();
        assert_eq!(ledger.room_now(), Some(6 * G));
    }

    /// **A class account's figures are its own** (the review's Lows): `uncertain`, `settled` and `recovered` on a weights
    /// account leave `P` as it is; its `p`, `p_effective` and `pool_shrunk` are zero, its `free` is what its class admits,
    /// its report names its class; a request past `u64::MAX` is refused `overflow` with nothing taken; and a zero split
    /// splits nothing.
    ///
    /// **Mutation.** Let a class account's `uncertain` reach the budget, or add a class request with a plain `+`: this
    /// fails.
    #[test]
    fn a_class_accounts_figures_are_its_own() {
        let ledger = DeviceLedger::new();
        let pool = ledger.account(10 * G, G).expect("pool");
        let weights = ledger
            .open(OwnerKey(1), AccountClass::Weights, G)
            .expect("weights");
        let graph = ledger
            .open(OwnerKey(1), AccountClass::Graph { cap: 4 * G }, G)
            .expect("graph");
        weights.uncertain(3 * G);
        weights.settled(G);
        weights.recovered(0);
        assert_eq!((pool.p_effective(), pool.pool_shrunk()), (10 * G, 0));
        assert_eq!(
            (weights.p(), weights.p_effective(), weights.pool_shrunk()),
            (0, 0, 0)
        );
        assert_eq!((weights.free(), graph.free()), (u64::MAX, 4 * G));
        let held = graph.request(G).expect("1 of 4");
        assert_eq!(graph.free(), 3 * G);
        assert_eq!(
            graph.report(),
            format!("class=graph pending={G} backed=0 ahead=0")
        );
        assert!(pool.report().starts_with("pool_shrunk="));
        let big = weights.request(u64::MAX - G).expect("near the top");
        let past = weights.request(2 * G).expect_err("past u64::MAX");
        assert_eq!((past.why, past.why.name()), (ShortOf::Overflow, "overflow"));
        assert_eq!(
            weights
                .request(u64::MAX)
                .expect_err("rounds past u64::MAX")
                .why,
            ShortOf::Overflow
        );
        assert_eq!(weights.promised(), big.bytes(), "nothing taken");
        weights.cancelled(big);
        let mut held = held;
        assert!(held.split(0).is_none(), "a zero split splits nothing");
        assert_eq!(held.bytes(), G);
        graph.cancelled(held);
    }

    /// **An ordinary allocation's row goes with whichever part is mapped first** (the review's Lows): mapped through the
    /// rest rather than the part split off, the row moves at that map and the part given back keeps nothing; an
    /// allocation all of whose parts are given back unmapped gives its row back once, at its last part.
    ///
    /// **Mutation.** Give the row to the part split off, or release it at the first part cancelled: this fails.
    #[test]
    fn an_ordinary_allocations_row_goes_with_its_first_part_mapped() {
        let ledger = DeviceLedger::new();
        let ordinary = ledger
            .open(
                OwnerKey(2),
                AccountClass::Ordinary {
                    rows: 1,
                    most: 16 * G,
                },
                G,
            )
            .expect("ordinary");
        let mut first = ordinary.request(4 * G).expect("the one row");
        let part = first.split(G).expect("1 split off");
        ordinary.mapped(first);
        ordinary.cancelled(part);
        assert_eq!(
            ordinary
                .request(G)
                .expect_err("the backed rest holds the row")
                .why,
            ShortOf::Rows
        );
        ordinary.unmapped(3 * G);
        let mut second = ordinary.request(4 * G).expect("the row is back");
        let a = second.split(G).expect("a");
        let b = second.split(G).expect("b");
        ordinary.cancelled(a);
        ordinary.cancelled(second);
        assert!(ordinary.request(G).is_err(), "one part still live");
        ordinary.cancelled(b);
        assert!(
            ordinary.request(G).is_ok(),
            "the last part gives the row back"
        );
    }

    /// **`bounds_short` answers what `request` refuses on the budget and the cap, by the same rule, and takes
    /// nothing** (ADR-0069 2b-A, its review's L6): a cap past what the account maps and its pending grant is the cap's;
    /// the budget less another account's hold is the budget's; a request inside both answers `None`, and the refused
    /// requests change nothing of what the next asks see.
    ///
    /// **Mutation.** Leave the pending grant out of the cap's room, or the other account's hold out of the budget's
    /// figure: this fails.
    #[test]
    fn bounds_short_is_the_refusal_request_answers_and_takes_nothing() {
        let ledger = DeviceLedger::new();
        let account = ledger.account(100, 1).expect("an account");
        let other = ledger.account(100, 1).expect("another account");
        account.cap(50);
        // a grant of 30 still pending: the cap leaves 20, the budget 70
        let pending = account.request(30).expect("granted");
        let capped = Shortfall {
            asked: 25,
            free: 20,
            why: ShortOf::Cap,
        };
        assert_eq!(account.bounds_short(25), Some(capped.clone()));
        assert_eq!(account.request(25).err(), Some(capped));
        assert_eq!(account.bounds_short(20), None);
        // another account holding 60 ahead: the budget leaves 10, below the cap's 20
        other.hold_ahead(60).expect("held");
        let budget = Shortfall {
            asked: 15,
            free: 10,
            why: ShortOf::Budget,
        };
        assert_eq!(account.bounds_short(15), Some(budget.clone()));
        assert_eq!(account.request(15).err(), Some(budget));
        assert_eq!(account.bounds_short(10), None);
        account.cancelled(pending);
        assert_eq!(account.bounds_short(40), None, "nothing was taken");
    }
}
