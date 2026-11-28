// =============================================================================
// File: one_budget.rs
// Description: The one byte budget a device holds for everything a request owns (KV blocks, recurrent state records,
//              verify shadows, drafter rings, snapshot records) and the rule that a granule the device refuses to
//              map shrinks it instead of failing the device (plan: evidence/TF-P02-104/memory-plan-no-seat-counts-20261114.md,
//              sections 3.1 and 3.5).
// Example: let mut budget = OneBudget::new(p, granule); let grant = budget.request(bytes)?; /* map */ budget.mapped(grant);
// =============================================================================
//! **`OneBudget(P)`**: the invariant `mapped granules <= P_effective` over every per-request arena of one device.
//!
//! `P_effective` is `P` less the bytes whose release is uncertain (ADR-0032 keeps them charged) and less what the
//! device refused to map after start (the memory another process took). A request for bytes is answered by a
//! [`Grant`] or a [`Shortfall`]; the budget never lets more be mapped than it grants, and a refusal by the driver is
//! told to the budget ([`OneBudget::refused`]), which lowers `P_effective` to what the device can really give and
//! counts the loss in [`OneBudget::pool_shrunk`]: the shortfall goes to the host (give back, park, wait) and the
//! device is never lost. [`OneBudget::recovered`] raises it again when the device reports free memory.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// **The row an `Ordinary` allocation holds while any part of it is live**, shared by the parts [`Grant::split`] cuts:
/// it moves to the backed allocation when the first part is mapped and goes back when the last part is cancelled with
/// nothing mapped. (The ledger calls it under its lock; the atomics only keep a grant `Send`.)
#[derive(Debug)]
pub(crate) struct RowShare {
    parts: AtomicU32,
    backed: AtomicBool,
}

/// Bytes the budget allows to be mapped now, already rounded to granules and counted as pending until the caller says
/// whether the map happened ([`OneBudget::mapped`]) or the driver refused ([`OneBudget::refused`]).
#[derive(Debug)]
#[must_use = "a grant is pending until it is mapped or refused"]
pub struct Grant {
    bytes: u64,
    /// The granule the bytes are a whole number of, so a part split off stays whole granules.
    granule: u64,
    /// The allocation's row, on an `Ordinary` account of a [`crate::device_ledger::DeviceLedger`] only.
    row: Option<Arc<RowShare>>,
}

impl PartialEq for Grant {
    fn eq(&self, other: &Self) -> bool {
        self.bytes == other.bytes && self.granule == other.granule
    }
}

impl Eq for Grant {}

impl Grant {
    /// A grant of `bytes` (already whole `granule`s) with no row.
    pub(crate) const fn whole(bytes: u64, granule: u64) -> Self {
        Self {
            bytes,
            granule,
            row: None,
        }
    }

    /// A grant of `bytes` (already whole `granule`s) holding its allocation's row.
    pub(crate) fn with_row(bytes: u64, granule: u64) -> Self {
        Self {
            bytes,
            granule,
            row: Some(Arc::new(RowShare {
                parts: AtomicU32::new(1),
                backed: AtomicBool::new(false),
            })),
        }
    }

    /// The granule-rounded bytes to map.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// This part is mapped: whether its allocation's row moves to the backed allocations now (its first part mapped).
    pub(crate) fn row_at_map(&self) -> bool {
        self.row.as_ref().is_some_and(|row| {
            row.parts.fetch_sub(1, Ordering::AcqRel);
            !row.backed.swap(true, Ordering::AcqRel)
        })
    }

    /// This part is cancelled: whether its allocation's row goes back now (its last part, and no part was mapped).
    pub(crate) fn row_at_cancel(&self) -> bool {
        self.row.as_ref().is_some_and(|row| {
            row.parts.fetch_sub(1, Ordering::AcqRel) == 1 && !row.backed.load(Ordering::Acquire)
        })
    }

    /// **Splits `bytes` (rounded up to granules) off this grant** (ADR-0069 step 2, Spark's review point 4): a partly
    /// backed promise is two grants, the part backed and the rest, so each is mapped, cancelled or refused on its own and
    /// the account refunds them in order. The granted bytes over both stay what they were; an `Ordinary` allocation's
    /// row is shared by the parts and goes with whichever is mapped first. `None`, with nothing split, for zero bytes
    /// or more than this grant holds.
    pub fn split(&mut self, bytes: u64) -> Option<Self> {
        if bytes == 0 {
            return None;
        }
        let rounded = bytes.div_ceil(self.granule).checked_mul(self.granule)?;
        if rounded > self.bytes {
            return None;
        }
        self.bytes -= rounded;
        if let Some(row) = &self.row {
            row.parts.fetch_add(1, Ordering::AcqRel);
        }
        Some(Self {
            bytes: rounded,
            granule: self.granule,
            row: self.row.clone(),
        })
    }
}

/// **What a shortfall is short of**, so a refusal names it (ADR-0069 step 2: `Busy { why, over }`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShortOf {
    /// The one byte budget `P_effective` (less the other accounts' holds ahead): the host frees, parks or waits.
    Budget,
    /// The account's own cap (ABI 52's `@budget`).
    Cap,
    /// The device's live room under `RoomRule::BeforeMap`: what the device can give now less every unbacked promise.
    Room,
    /// The cap of the account's class (the graph class's quota).
    ClassCap,
    /// The ordinary memory API's live rows.
    Rows,
    /// The ordinary memory API's largest allocation.
    Most,
    /// A figure past what the ledger can count (a request near `u64::MAX`).
    Overflow,
}

impl ShortOf {
    /// The name a refusal carries.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Budget => "budget",
            Self::Cap => "cap",
            Self::Room => "room",
            Self::ClassCap => "class-cap",
            Self::Rows => "rows",
            Self::Most => "most",
            Self::Overflow => "overflow",
        }
    }
}

/// A request the budget cannot grant: the bytes over `P_effective` (what the host must free, park or wait for).
/// `Clone` so a pool refusal can carry the shortfall that ended a backing (ADR-0069 2b-A, ask 7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shortfall {
    /// Granule-rounded bytes asked.
    pub asked: u64,
    /// Bytes still free under `P_effective`.
    pub free: u64,
    /// What the request is short of.
    pub why: ShortOf,
}

impl Shortfall {
    /// What must be given back before the request fits.
    pub fn over(&self) -> u64 {
        self.asked - self.free
    }
}

/// **How the pool a workspace is cut with is accounted** (ADR-0067 step 2, the memory plan's S2,
/// `evidence/TF-P02-104/memory-plan-no-seat-counts-20261114.md`): one definition for every backend.
/// [`Self::Seats`] is every pool kind on the wire today, whose working set prices the records of the
/// asked seats (recurrent states, verify checkpoints or shadows); [`Self::OneBudget`] is the one byte
/// budget `P` every record a sequence holds is drawn from, whose working set prices none of them.
/// Nothing on the wire selects the second until S2's pool kind exists; it is reached from tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolMode {
    Seats,
    OneBudget,
}

/// The one byte budget of a device.
#[derive(Debug)]
pub struct OneBudget {
    p: u64,
    granule: u64,
    mapped: u64,
    pending: u64,
    uncertain: u64,
    shrunk: u64,
}

impl OneBudget {
    /// A budget of `p` bytes over a device whose maps are whole `granule`s (`p` is rounded down to one).
    ///
    /// # Panics
    /// A zero granule.
    pub fn new(p: u64, granule: u64) -> Self {
        assert!(granule > 0, "a zero granule");
        Self {
            p: p / granule * granule,
            granule,
            mapped: 0,
            pending: 0,
            uncertain: 0,
            shrunk: 0,
        }
    }

    fn round_up(&self, bytes: u64) -> u64 {
        bytes.div_ceil(self.granule) * self.granule
    }

    /// The bytes a map is a whole number of.
    pub fn granule(&self) -> u64 {
        self.granule
    }

    /// `P` as sized at start.
    pub fn p(&self) -> u64 {
        self.p
    }

    /// `P` less the uncertain bytes and the bytes the device refused: what may be mapped now.
    pub fn p_effective(&self) -> u64 {
        self.p.saturating_sub(self.uncertain + self.shrunk)
    }

    /// Bytes mapped over every arena.
    pub fn mapped_bytes(&self) -> u64 {
        self.mapped
    }

    /// Bytes still free under `P_effective` (pending grants counted as taken).
    pub fn free(&self) -> u64 {
        self.p_effective()
            .saturating_sub(self.mapped + self.pending)
    }

    /// Bytes `P_effective` has lost to refused maps (the `pool_shrunk=` figure).
    pub fn pool_shrunk(&self) -> u64 {
        self.shrunk
    }

    /// Asks for `bytes` (rounded up to granules).
    ///
    /// # Errors
    /// The [`Shortfall`] when they do not fit `P_effective`; nothing is taken.
    pub fn request(&mut self, bytes: u64) -> Result<Grant, Shortfall> {
        let asked = self.round_up(bytes);
        let free = self.free();
        if asked > free {
            return Err(Shortfall {
                asked,
                free,
                why: ShortOf::Budget,
            });
        }
        self.pending += asked;
        Ok(Grant::whole(asked, self.granule))
    }

    /// The granted bytes will not be mapped (the caller dropped the request for a reason that is not the device's).
    pub fn cancelled(&mut self, grant: Grant) {
        self.pending -= grant.bytes;
    }

    /// The granted bytes are mapped.
    pub fn mapped(&mut self, grant: Grant) {
        self.pending -= grant.bytes;
        self.mapped += grant.bytes;
    }

    /// The driver refused the granted bytes while it reports `device_free` bytes it can still give (its free-memory
    /// read): the grant is cancelled and `P_effective` falls to what is mapped plus what the device can give, in whole
    /// granules, so nothing asks again for what the device just refused. The answer is the new
    /// [`Shortfall`] for the same bytes, which the caller hands to the host.
    pub fn refused(&mut self, grant: Grant, device_free: u64) -> Shortfall {
        self.pending -= grant.bytes;
        self.refused_for_room(device_free);
        Shortfall {
            asked: grant.bytes,
            free: self.free(),
            why: ShortOf::Budget,
        }
    }

    /// **The device's room refused a request before any grant was made** (a device whose ledger asks the room first,
    /// `RoomRule::BeforeMap`) while the device can still give `device_free` bytes: `P_effective` falls to what is mapped
    /// and pending plus that, in whole granules, exactly as [`Self::refused`] lowers it for a grant the driver refused.
    /// Nothing is cancelled, since nothing was granted.
    pub fn refused_for_room(&mut self, device_free: u64) {
        let can_still_map = device_free / self.granule * self.granule;
        // saturating: a device that says it can give everything (`u64::MAX`) never wraps the ceiling below what is mapped
        let ceiling = self
            .mapped
            .saturating_add(self.pending)
            .saturating_add(can_still_map);
        let effective = self.p_effective();
        if ceiling < effective {
            self.shrunk += effective - ceiling;
        }
    }

    /// `bytes` are unmapped (rounded down to the mapped amount).
    pub fn unmapped(&mut self, bytes: u64) {
        self.mapped = self.mapped.saturating_sub(bytes);
    }

    /// The device reports `device_free` bytes free: what a refusal took away comes back, up to what the device can
    /// give beside the bytes mapped now. `P_effective` already holds the bytes the device could give at the refusal and
    /// nobody has mapped since, so only what lies past them comes back (the new ceiling is what is mapped and pending
    /// plus `device_free`, never past `P`).
    pub fn recovered(&mut self, device_free: u64) {
        let ceiling = self
            .mapped
            .saturating_add(self.pending)
            .saturating_add(device_free / self.granule * self.granule);
        let back = ceiling.saturating_sub(self.p_effective()).min(self.shrunk);
        self.shrunk -= back;
    }

    /// Bytes whose release is uncertain stay charged (ADR-0032): they leave `P_effective` until [`Self::settled`].
    pub fn uncertain(&mut self, bytes: u64) {
        self.uncertain += bytes;
    }

    /// Uncertain bytes proved released.
    pub fn settled(&mut self, bytes: u64) {
        self.uncertain = self.uncertain.saturating_sub(bytes);
    }

    /// The start-line and report fragment: `pool_shrunk=<bytes> p=<bytes> p_effective=<bytes> mapped=<bytes>`.
    pub fn report(&self) -> String {
        format!(
            "pool_shrunk={} p={} p_effective={} mapped={}",
            self.shrunk,
            self.p,
            self.p_effective(),
            self.mapped
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = 2 << 20;

    /// **A device that says it can give everything never wraps the budget** (`device_free` of `u64::MAX`): a refusal
    /// shrinks nothing, a recovery takes nothing back that was not lost, and the next request is granted.
    ///
    /// **Mutation.** Add the ceiling with a plain `+`: it wraps below what is mapped (a debug build panics), every
    /// request answers a shortfall of nothing free, and nothing recovers; this fails.
    #[test]
    fn a_device_that_can_give_everything_never_wraps_the_budget() {
        let mut budget = OneBudget::new(100 * G, G);
        let held = budget.request(10 * G).expect("10 of 100");
        budget.mapped(held);
        let refused = budget.request(10 * G).expect("10 more");
        let short = budget.refused(refused, u64::MAX);
        assert_eq!(short.free, 90 * G);
        assert_eq!((budget.pool_shrunk(), budget.p_effective()), (0, 100 * G));
        budget.recovered(u64::MAX);
        assert_eq!((budget.pool_shrunk(), budget.p_effective()), (0, 100 * G));
        assert_eq!(budget.request(G).expect("granted").bytes(), G);
    }

    /// A request is rounded to granules, taken from `P_effective`, and the budget never grants past it: the invariant
    /// `mapped <= P_effective` holds over any sequence of requests, maps and unmaps.
    ///
    /// **Mutation.** Skip the pending count in `free`, or round down instead of up: this fails.
    #[test]
    fn the_budget_never_grants_past_p() {
        let mut b = OneBudget::new(10 * G + 5, G);
        assert_eq!(b.p(), 10 * G);
        let a = b.request(3 * G + 1).expect("4 granules");
        assert_eq!(a.bytes(), 4 * G);
        let c = b.request(6 * G).expect("the last 6");
        assert_eq!(b.free(), 0);
        let s = b.request(1).expect_err("nothing left");
        assert_eq!((s.asked, s.free, s.over()), (G, 0, G));
        b.mapped(a);
        b.mapped(c);
        assert_eq!(b.mapped_bytes(), 10 * G);
        b.unmapped(4 * G);
        assert_eq!(b.free(), 4 * G);
        assert!(b.request(4 * G).is_ok());
    }

    /// A refused map lowers `P_effective` to what is mapped plus what the device can still give, reports the loss, and
    /// leaves every other byte usable: the shortfall is the host's, never a failure of the device.
    ///
    /// **Mutation.** Leave `P_effective` as it was after a refusal, or shrink by the refused bytes alone: this fails.
    #[test]
    fn a_refused_map_shrinks_p_effective_to_what_the_device_can_give() {
        let mut b = OneBudget::new(100 * G, G);
        let first = b.request(40 * G).unwrap();
        b.mapped(first);
        // the device now has only 7 granules and a half free although P says 60 more
        let want = b.request(20 * G).unwrap();
        let shortfall = b.refused(want, 7 * G + G / 2);
        assert_eq!(b.p_effective(), 47 * G);
        assert_eq!(b.pool_shrunk(), 53 * G);
        assert_eq!(shortfall.asked, 20 * G);
        assert_eq!(shortfall.free, 7 * G);
        assert!(b.report().starts_with("pool_shrunk="));
        // what the device can give is still grantable, and no more
        assert!(b.request(7 * G).is_ok());
        assert!(b.request(G).is_err());
    }

    /// Memory the device gives back raises `P_effective` again, never past `P`; uncertain bytes stay charged until
    /// settled.
    ///
    /// **Mutation.** Recover past `P`, count again the free bytes `P_effective` already holds, or let `settled` free
    /// more than was uncertain: this fails.
    #[test]
    fn recovered_memory_and_settled_bytes_come_back_but_never_past_p() {
        let mut b = OneBudget::new(20 * G, G);
        let g = b.request(10 * G).unwrap();
        b.mapped(g);
        let w = b.request(10 * G).unwrap();
        let _ = b.refused(w, 2 * G);
        assert_eq!(b.p_effective(), 12 * G);
        // the device reads 2 GiB free still: the 2 already in `P_effective`, nothing comes back
        b.recovered(2 * G);
        assert_eq!(b.p_effective(), 12 * G);
        // 5 GiB free: the ceiling is what is mapped plus 5, not 12 plus 5
        b.recovered(5 * G);
        assert_eq!(b.p_effective(), 15 * G);
        b.recovered(1000 * G);
        assert_eq!(b.p_effective(), 20 * G);
        b.uncertain(3 * G);
        assert_eq!(b.p_effective(), 17 * G);
        b.settled(30 * G);
        assert_eq!(b.p_effective(), 20 * G);
    }
}
