// =============================================================================
// File: graph_charges.rs
// Description: The host's running account of what its graph loads hold on one device
//              (TF-P02-080 S3, contract 7.1 and 7.2): a limit read once from the host tier, the
//              bytes charged, the transients reserved (S4d), and one locked step that checks a
//              demand and charges or reserves it.
// Example: let charge = charges.check_and_charge(demand, 0)?; ...; charges.refund(charge)?;
// =============================================================================

//! **Where it lives.** Beside its one user, `GraphSession`, rather than in `tenta-placement-host`
//! as the packet first named it: that crate's census pins its files and its public surface to the
//! host-tier rules (`a_served_window_has_one_constructor_a_shipped_build_can_reach`), and a running
//! account is state, not a rule.
//!
//! **Who owns a graph load's memory on the host.** ADR-0045 says the host charges
//! `arena_bytes_per_seat × seats` "to the placement ledger"; this account is that charge. One
//! account per opened device is shared by every graph session on it.
//!
//! **One reading, then a running sum.** The account reads the host tier once, when it is made:
//! that reading is its limit. Every load must satisfy `charged + demand ≤ limit`, and the account
//! then counts what this process's graph loads hold. A fresh reading for every load would count
//! the earlier loads twice — once in the device's free figure and once here. Memory other
//! processes take after the reading is not seen, the same known limit the decoder path has.
//!
//! **Check and charge are one step** (the confirmation review's note N-1): two
//! sessions on one device share the account, and a check followed by a separate charge would let
//! both pass the check before either charged. [`GraphCharges::check_and_charge`] does both under
//! the account's lock; [`GraphCharges::check`] only reads, for the check before the call whose
//! demand is not yet known in full.
//!
//! **Held and transient** (TF-P02-080 S4d; S4-4 revision 4, review R3-M3). A held [`GraphCharge`]
//! is what a sealed load keeps; it is refunded only explicitly, because after a failed abort the
//! backend may still hold the memory. A transient is memory one load or one request needs while it
//! runs (the document, the staging, a run's copies and output buffers, an answer's bytes). It is a
//! [`TransientCharge`], reserved by [`GraphCharges::reserve_transient`] before the memory is
//! allocated, and **given back when the guard is dropped, on every path**: a return, an early
//! return, a refusal, or a panic that unwinds. Every check counts `held + transient`, so two
//! transients that do not fit together are never both admitted: "one transient at a time" is a
//! property of the account, not of the serving loop.
//!
//! **Every held graph can always run** (S4d review finding 1). A load is charged with its worst
//! single run as `headroom`: the held bytes after the charge plus the largest headroom of every
//! held load must fit the limit. So a run's transient never exceeds `limit − held`, and a run that
//! does not fit is contention — other transients — which clears; [`HostTierRefusal::exceeds_room`]
//! names the case that would not.
//!
//! **Retained custody** (S4d construction review, finding 2). A transient whose owner outlives the
//! request that reserved it — a refused load's [`crate::graph::GraphLoadFailure`], which keeps the
//! construction as custody for as long as its holder keeps it — is not given back by waiting. Such
//! a guard is converted with [`TransientCharge::retain`]: from then on it counts as held, both for
//! the headroom rule and for [`HostTierRefusal::exceeds_room`], and the conversion is admitted only
//! if every held load's worst run still fits beside it. A retained guard is given back when it is
//! dropped, like any other.
//!
//! **Two tiers** (TF-P02-080 S6 packet §8, decision S6-3). A device with its own memory beside the
//! host's (AMD, `TWO_TIERS`) gets an account with two limits read once from the same report: a
//! **device** limit for what a graph holds in device memory (its weights span and its arenas) and
//! the **host** limit every other figure above keeps (transients, retained custody, and the pinned
//! host staging the host computes from the load's ports). A held [`GraphCharge`] carries a part on
//! each tier and is refunded as one. Device bytes are never transient: only a held load holds them,
//! so a device refusal is never cleared by waiting. A one-tier account (the CPU, Apple's unified
//! memory) has one room, and a load's device part is charged to it as before.
//!
//! **One queue per security envelope** (TF-P02-082, ADR-0039 amendment of 2026-11-02). A backend
//! whose graph loads share their GPU queue (AMD: one queue a card, security context, tenant and
//! device incarnation; `tenta_schedule::graph::backend_queue_shared_per_envelope`) has the queue's
//! host bytes counted once: the first live load of a [`SharedQueueKey`] holds them inside its own
//! charge, every later load of the key joins that entry ([`GraphCharges::hold_queue`]) and is
//! charged without them, and the entry is given back with its last holder, in any order, as a
//! weights span is. The account is one opened device (one card and incarnation), so the key is the
//! envelope alone. A backend whose loads each own a queue never calls it and keeps the figure in
//! every load's charge. One known gap: after a run fences an AMD queue, a new load of the same
//! key starts a fresh queue beside the fenced one, which lives until the fenced loads (every run of
//! which is refused as a lost device) are released; the account counts one ring for the key
//! meanwhile, so each such fence leaves one ring (8 MiB of GTT) uncounted until its loads go. The
//! bound is the operating system's allocation at the fresh queue's seal, which refuses `BUSY`
//! (retryable, nothing created), never a lost device (the ADR amendment's "The host side").
//!
//! **A broken account fails closed** (S4d construction review, finding 3; round 3, F4). Giving
//! back more than a figure holds — a double release — is never erased: the figure is kept, the
//! first such fault is recorded ([`GraphCharges::fault`]) and written once to standard error, and
//! from then on every check, charge, reservation and retention is refused with
//! [`HostTierRefusal::fault`] set, which waiting never clears and which `GraphSession` reports as
//! its own refusal, not as a capacity one. Guards already issued still give their bytes back. A
//! held charge carries its account's identity, so a refund to another account is refused and
//! handed back rather than faulting an account that owes nothing. This holds in every build
//! profile.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// Why a demand does not fit. `charged` is everything in use when it was refused (held, retained
/// and reserved transient bytes) and `held` the part waiting does not give back (held loads and
/// retained custody). `fault` is the account's first recorded double release, when there was one:
/// then the refusal is the account's, not the demand's. `tier` names the limit that refused: the
/// host's (every one-tier refusal) or a two-tier account's device limit, whose figures are then
/// the device's (TF-P02-080 S6, decision S6-3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostTierRefusal {
    pub demand: u64,
    pub charged: u64,
    pub held: u64,
    pub limit: u64,
    pub fault: Option<AccountFault>,
    pub tier: GraphTier,
}

/// Which of a graph account's limits a figure belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphTier {
    /// Host memory: the one room of a one-tier device, or a two-tier device's host side.
    Host,
    /// A two-tier device's own memory.
    Device,
}

/// **The limits of a graph account, read once from the device's report** (S4-4, S6 packet §8 rule
/// 4): `device` is `None` for a one-tier device, whose one room is `host`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphAccountLimits {
    pub host: u64,
    pub device: Option<u64>,
}

impl HostTierRefusal {
    /// Whether the demand cannot fit even once every transient is given back: waiting would not
    /// clear it. A faulted account never clears.
    #[must_use]
    pub const fn exceeds_room(&self) -> bool {
        if self.fault.is_some() {
            return true;
        }
        match self.held.checked_add(self.demand) {
            Some(total) => total > self.limit,
            None => true,
        }
    }
}

/// The first release the account refused to erase: `bytes` given back from a figure of `figure`
/// bytes (`which` names it), or a refund of a headroom that was never charged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccountFault {
    pub which: &'static str,
    pub figure: u64,
    pub bytes: u64,
}

/// A charge that is refunded exactly once, to the account that made it: it is not `Clone`, and
/// [`GraphCharges::refund`] takes it by value.
#[derive(Debug, PartialEq, Eq)]
#[must_use = "a charge that is dropped is never refunded"]
pub struct GraphCharge {
    account: u64,
    bytes: u64,
    /// The part charged to a two-tier account's device limit; zero on a one-tier account.
    device: u64,
    headroom: u64,
    /// The weights span this charge holds a reference on (ABI 39), when the load registered one.
    span: Option<SpanHolding>,
    /// The shared queue this charge holds a reference on, when its backend shares one.
    queue: Option<QueueHolding>,
}

/// **Whose shared GPU queue a load runs on, within one device's account**: the security envelope
/// (context and tenant) of the session that loaded it. The account is the device (card and
/// incarnation), so the backend's whole key is this pair on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct SharedQueueKey {
    pub(crate) security_context: u64,
    pub(crate) tenant: u64,
}

/// A load's reference on a shared queue: `owner` is the load whose `bytes` include the queue's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct QueueHolding {
    key: SharedQueueKey,
    owner: bool,
}

/// A shared queue in the account's table: its host bytes (inside `charged`) and its holders.
#[derive(Debug)]
struct QueueEntry {
    host: u64,
    holders: u64,
}

/// A load's reference on a weights span the account counts once (ABI 39, ADR-0013 amendment of
/// 2026-11-01, section 3). `owner` is the load that allocated the span: its `bytes` and `device`
/// include the span, and a sharing load's do not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SpanHolding {
    id: u64,
    owner: bool,
}

/// The identity of a weights span the account counts once: what a sharing load names, and what a
/// sealed graph reports as its own span ([`GraphCharges::span_of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SpanId(u64);

/// A span in the account's table: the bytes it is charged (inside `charged` and `device_charged`)
/// and the loads that hold it. It is given back with its last holder, in any order.
#[derive(Debug)]
struct SpanEntry {
    host: u64,
    device: u64,
    holders: u64,
}

impl GraphCharge {
    /// The bytes charged to the host limit (on a one-tier account, everything).
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The bytes charged to a two-tier account's device limit (zero on a one-tier account).
    #[must_use]
    pub const fn device_bytes(&self) -> u64 {
        self.device
    }
}

#[derive(Debug)]
struct Account {
    /// The account's identity, carried by its held charges.
    id: u64,
    limit: u64,
    charged: u64,
    /// Bytes reserved by live [`TransientCharge`] guards.
    transient: u64,
    /// Bytes of guards converted by [`TransientCharge::retain`]: counted as held.
    retained: u64,
    /// The headroom of every held charge, as a multiset: its largest entry must stay free of held
    /// bytes.
    headrooms: BTreeMap<u64, usize>,
    /// The first release the account refused to erase, and how many there were.
    fault: Option<AccountFault>,
    faults: u64,
    /// A two-tier account's device limit; `None` for one tier.
    device_limit: Option<u64>,
    /// Device bytes held by charges (two tiers only).
    device_charged: u64,
    /// The weights spans the held charges reference, each counted once (ABI 39).
    spans: BTreeMap<u64, SpanEntry>,
    next_span: u64,
    /// The shared queues the held charges reference, each counted once.
    queues: BTreeMap<SharedQueueKey, QueueEntry>,
}

impl Account {
    /// Takes `bytes` off one of the account's figures. More than the figure holds is a broken
    /// account — a double release — and is never erased silently: the figure is kept (it
    /// over-counts rather than promising memory twice) and the fault is recorded, which closes
    /// the account to every new demand.
    fn give_back(&mut self, which: &'static str, bytes: u64) {
        let figure = match which {
            CHARGED => &mut self.charged,
            RETAINED => &mut self.retained,
            DEVICE => &mut self.device_charged,
            _ => &mut self.transient,
        };
        match figure.checked_sub(bytes) {
            Some(remaining) => *figure = remaining,
            None => {
                let fault = AccountFault {
                    which,
                    figure: *figure,
                    bytes,
                };
                self.record(fault);
            }
        }
    }

    /// Records a fault; the first is kept, every one is counted, and the first is written to
    /// standard error once (the serving crate has no logging dependency; a closed account is an
    /// operator's matter, not a request's).
    fn record(&mut self, fault: AccountFault) {
        if self.fault.is_none() {
            self.fault = Some(fault);
            // Best effort: a closed standard error (EPIPE) must not panic under the account lock.
            let _ = writeln!(
                std::io::stderr(),
                "tenta-serving: graph account {} closed: {} B given back from its {} figure of \
                 {} B (a double release); every later demand is refused",
                self.id,
                fault.bytes,
                fault.which,
                fault.figure
            );
        }
        self.faults = self.faults.saturating_add(1);
    }

    /// Held loads and retained custody: what waiting does not give back.
    const fn held(&self) -> u64 {
        self.charged.saturating_add(self.retained)
    }

    /// The largest headroom of every held load, or `headroom` if larger.
    fn largest_headroom(&self, headroom: u64) -> u64 {
        self.headrooms
            .last_key_value()
            .map_or(headroom, |(largest, _)| headroom.max(*largest))
    }
}

const CHARGED: &str = "charged";
const TRANSIENT: &str = "transient";
const RETAINED: &str = "retained";
const DEVICE: &str = "device";

/// A transient reservation, given back when it is dropped (S4-4 revision 4, review R3-M3).
///
/// It holds its account, so it can travel with the memory it funds — from a run into the answer
/// that owns the output bytes — and the refund happens where that memory is dropped.
#[derive(Debug)]
#[must_use = "a transient reservation is given back as soon as it is dropped"]
pub struct TransientCharge {
    account: Arc<GraphCharges>,
    bytes: u64,
    /// Converted by [`Self::retain`]: the bytes are on the account's retained figure.
    retained: bool,
}

impl TransientCharge {
    /// The bytes reserved now.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Whether the guard was converted to retained custody.
    #[must_use]
    pub const fn is_retained(&self) -> bool {
        self.retained
    }

    const fn figure(&self) -> &'static str {
        if self.retained { RETAINED } else { TRANSIENT }
    }

    /// Whether this guard was reserved from `account`.
    #[must_use]
    pub fn is_of(&self, account: &Arc<GraphCharges>) -> bool {
        Arc::ptr_eq(&self.account, account)
    }

    /// **Grows this reservation by `bytes`, checked in one locked step** (S4d E4), for memory that
    /// is allocated *on top of* what this guard already funds — a run on a received body, or an
    /// answer's serialization beside the answer.
    ///
    /// The growth is admitted as part of this guard's request: the account must fit
    /// `everything in use + bytes` (this guard's own bytes are already in use, so nothing is
    /// counted twice), and a refusal names `self.bytes() + bytes` as its demand, so
    /// [`HostTierRefusal::exceeds_room`] classifies the whole request — body and run together —
    /// rather than only its last part. A request that could never fit is therefore never told to
    /// wait.
    ///
    /// The growth comes back as its own guard, so each part is given back where its own memory is
    /// dropped: the body with the request that owns it, the run's answer with the answer. It is
    /// always transient, even when this guard was retained.
    ///
    /// # Errors
    /// The request's whole demand, the account's figures and the limit when the growth does not
    /// fit, or a faulted account; nothing is reserved.
    pub fn grow(&self, bytes: u64) -> Result<Self, HostTierRefusal> {
        let mut account = self.account.lock();
        if fits(&account, bytes).is_err() {
            return Err(refusal(&account, self.bytes.saturating_add(bytes)));
        }
        account.transient += bytes;
        drop(account);
        Ok(Self {
            account: Arc::clone(&self.account),
            bytes,
            retained: false,
        })
    }

    /// Gives back everything above `bytes`, after the owner has dropped that memory. A figure at or
    /// above the current one changes nothing: a guard never grows without a check.
    pub fn shrink_to(&mut self, bytes: u64) {
        if bytes >= self.bytes {
            return;
        }
        let released = self.bytes - bytes;
        let figure = self.figure();
        self.account.lock().give_back(figure, released);
        self.bytes = bytes;
    }

    /// Converts the guard into retained custody **in one locked step**, for an owner that outlives
    /// its request: the bytes move from the transient figure to the retained one, which counts as
    /// held. Admitted only if the held and retained bytes after it still leave the largest
    /// headroom of every held load free, so no held graph's worst run is ever blocked by it for
    /// longer than its own transients. Retaining a retained guard changes nothing.
    ///
    /// # Errors
    /// The guard's bytes, the account's figures and the limit when it does not fit, or a faulted
    /// account; the guard stays transient.
    pub fn retain(&mut self) -> Result<(), HostTierRefusal> {
        if self.retained {
            return Ok(());
        }
        let mut account = self.account.lock();
        let largest = account.largest_headroom(0);
        if account.fault.is_some() {
            return Err(refusal(&account, self.bytes));
        }
        match account
            .held()
            .checked_add(self.bytes)
            .and_then(|held| held.checked_add(largest))
        {
            Some(total) if total <= account.limit => {}
            _ => return Err(refusal(&account, self.bytes.saturating_add(largest))),
        }
        account.give_back(TRANSIENT, self.bytes);
        account.retained += self.bytes;
        drop(account);
        self.retained = true;
        Ok(())
    }
}

impl TransientCharge {
    /// **Converts this reservation into a held load charge in one locked step**, adding `device`
    /// bytes (S6 packet §8 rule 3): the bytes reserved before `begin_graph_load` — a two-tier
    /// load's pinned host staging — become the host part of the load's charge without being
    /// counted twice, and `device` is charged to the device limit (on a one-tier account, to the
    /// one room). `headroom` is the load's worst single run, kept free of held host bytes as
    /// [`GraphCharges::check_and_charge`] keeps it. On a refusal nothing changes and the guard is
    /// handed back, still reserved, so its owner gives it back when it drops it.
    ///
    /// # Errors
    /// The refusal of the tier that does not fit (or a faulted account), with the guard.
    pub fn into_held(
        mut self,
        device: u64,
        headroom: u64,
    ) -> Result<GraphCharge, (HostTierRefusal, Self)> {
        if self.retained {
            // Retained custody belongs to an owner that outlives a request, never to a load.
            let refusal = refusal(&self.account.lock(), self.bytes);
            return Err((refusal, self));
        }
        let account = Arc::clone(&self.account);
        let mut held = account.lock();
        let (room_part, device_part) = if held.device_limit.is_some() {
            (0, device)
        } else {
            (device, 0)
        };
        if let Err(refused) = fits(&held, room_part) {
            drop(held);
            return Err((refused, self));
        }
        if let Err(refused) = fits_device(&held, device_part) {
            drop(held);
            return Err((refused, self));
        }
        let largest = held.largest_headroom(headroom);
        let host = self.bytes.saturating_add(room_part);
        match held
            .held()
            .checked_add(host)
            .and_then(|total| total.checked_add(largest))
        {
            Some(total) if total <= held.limit => {}
            _ => {
                let refused = refusal(&held, host.saturating_add(largest));
                drop(held);
                return Err((refused, self));
            }
        }
        held.give_back(TRANSIENT, self.bytes);
        held.charged += host;
        held.device_charged += device_part;
        *held.headrooms.entry(headroom).or_insert(0) += 1;
        let charge = GraphCharge {
            account: held.id,
            bytes: host,
            device: device_part,
            headroom,
            span: None,
            queue: None,
        };
        drop(held);
        // The bytes now belong to the charge: the guard gives nothing back when it drops.
        self.bytes = 0;
        Ok(charge)
    }
}

impl Drop for TransientCharge {
    fn drop(&mut self) {
        let figure = self.figure();
        self.account.lock().give_back(figure, self.bytes);
    }
}

/// The running account of one device's graph loads.
#[derive(Debug)]
pub struct GraphCharges {
    account: Mutex<Account>,
}

/// The identity of the next account made in this process.
static NEXT_ACCOUNT: AtomicU64 = AtomicU64::new(1);

impl GraphCharges {
    /// A one-tier account whose limit is the host tier's usable bytes, read now by the caller.
    #[must_use]
    pub fn new(limit: u64) -> Self {
        Self::of_limits(GraphAccountLimits {
            host: limit,
            device: None,
        })
    }

    /// An account with the limits read once off the device's report: one tier when
    /// `limits.device` is `None`, two otherwise (S6 packet §8).
    #[must_use]
    pub fn of_limits(limits: GraphAccountLimits) -> Self {
        Self {
            account: Mutex::new(Account {
                id: NEXT_ACCOUNT.fetch_add(1, Ordering::Relaxed),
                limit: limits.host,
                charged: 0,
                transient: 0,
                retained: 0,
                headrooms: BTreeMap::new(),
                fault: None,
                faults: 0,
                device_limit: limits.device,
                device_charged: 0,
                spans: BTreeMap::new(),
                next_span: 1,
                queues: BTreeMap::new(),
            }),
        }
    }

    /// Whether the account has a device limit beside its host limit.
    #[must_use]
    pub fn is_two_tier(&self) -> bool {
        self.lock().device_limit.is_some()
    }

    /// A two-tier account's device limit; `None` for one tier.
    #[must_use]
    pub fn device_limit(&self) -> Option<u64> {
        self.lock().device_limit
    }

    /// The device bytes held now (always zero on a one-tier account).
    #[must_use]
    pub fn device_charged(&self) -> u64 {
        self.lock().device_charged
    }

    /// Whether `host` more host bytes and `device` more device bytes fit beside what is held and
    /// reserved now, without charging them (the check before `begin_graph_load`). On a one-tier
    /// account both are checked against its one room.
    ///
    /// # Errors
    /// The refusal of the tier that does not fit.
    pub fn check_tiers(&self, host: u64, device: u64) -> Result<(), HostTierRefusal> {
        let account = self.lock();
        if account.device_limit.is_some() {
            fits(&account, host)?;
            fits_device(&account, device)
        } else {
            fits(&account, host.saturating_add(device))
        }
    }

    fn lock(&self) -> MutexGuard<'_, Account> {
        match self.account.lock() {
            Ok(guard) => guard,
            // A panic while holding the lock left a consistent sum: every write is one addition or
            // one subtraction under the lock.
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// The limit the account was made with.
    #[must_use]
    pub fn limit(&self) -> u64 {
        self.lock().limit
    }

    /// The bytes charged now (held loads only).
    #[must_use]
    pub fn charged(&self) -> u64 {
        self.lock().charged
    }

    /// The bytes reserved now by live transient guards.
    #[must_use]
    pub fn transient(&self) -> u64 {
        self.lock().transient
    }

    /// The bytes of retained custody now (guards converted by [`TransientCharge::retain`]).
    #[must_use]
    pub fn retained(&self) -> u64 {
        self.lock().retained
    }

    /// The first release the account refused to erase, and how many there were; `None` while the
    /// account is sound.
    #[must_use]
    pub fn fault(&self) -> Option<(AccountFault, u64)> {
        let account = self.lock();
        account.fault.map(|fault| (fault, account.faults))
    }

    /// Reserves `bytes` of transient memory if `held + transient + bytes` fits, **in one locked
    /// step**, before the memory is allocated. The guard gives the bytes back when it is dropped.
    ///
    /// # Errors
    /// The demand, the held and transient bytes, and the limit when it does not fit; nothing is
    /// reserved.
    pub fn reserve_transient(
        self: &Arc<Self>,
        bytes: u64,
    ) -> Result<TransientCharge, HostTierRefusal> {
        let mut account = self.lock();
        fits(&account, bytes)?;
        account.transient += bytes;
        drop(account);
        Ok(TransientCharge {
            account: Arc::clone(self),
            bytes,
            retained: false,
        })
    }

    /// Whether `demand` fits beside what is held and reserved now, without charging it (the check
    /// before the call).
    ///
    /// # Errors
    /// The demand, the charged bytes and the limit when it does not fit.
    pub fn check(&self, demand: u64) -> Result<(), HostTierRefusal> {
        let account = self.lock();
        fits(&account, demand)
    }

    /// Charges `charge` **in one locked step** if it fits beside everything in use, and if the held
    /// bytes after it still leave free the largest `headroom` of every held load, this one's
    /// included. `headroom` is the load's worst single run (S4d): with it free of held bytes, every
    /// held graph can run once the transients around it are given back.
    ///
    /// # Errors
    /// The demand, the bytes in use and the limit when it does not fit; nothing is charged.
    pub fn check_and_charge(
        &self,
        charge: u64,
        headroom: u64,
    ) -> Result<GraphCharge, HostTierRefusal> {
        let mut account = self.lock();
        fits(&account, charge)?;
        let largest = account.largest_headroom(headroom);
        match account
            .held()
            .checked_add(charge)
            .and_then(|held| held.checked_add(largest))
        {
            Some(total) if total <= account.limit => {}
            _ => return Err(refusal(&account, charge.saturating_add(largest))),
        }
        account.charged += charge;
        *account.headrooms.entry(headroom).or_insert(0) += 1;
        Ok(GraphCharge {
            account: account.id,
            bytes: charge,
            device: 0,
            headroom,
            span: None,
            queue: None,
        })
    }

    /// **Registers the weights span this charge allocated** (ABI 39): `span_bytes` of the charge
    /// are the span, now held once by a table entry with one holder, the charge's own. A sharing
    /// load later joins it ([`Self::join_span`]); the span is given back with its last holder.
    /// Registering twice, or a charge of another account, changes nothing and answers `None`.
    pub fn register_span(&self, charge: &mut GraphCharge, span_bytes: u64) -> Option<SpanId> {
        let mut account = self.lock();
        if charge.account != account.id || charge.span.is_some() {
            return None;
        }
        // A span lives where the load's weights are charged: the device part of a two-tier
        // charge (which holds the arenas and the span), the one room otherwise.
        let (host, device) = if account.device_limit.is_some() {
            (0, span_bytes.min(charge.device))
        } else {
            (span_bytes.min(charge.bytes), 0)
        };
        let id = account.next_span;
        account.next_span += 1;
        account.spans.insert(
            id,
            SpanEntry {
                host,
                device,
                holders: 1,
            },
        );
        charge.span = Some(SpanHolding { id, owner: true });
        Some(SpanId(id))
    }

    /// **Joins a sharing load's charge to the span another charge holds** (ABI 39): the charge was
    /// made for the arenas only, and the span is not charged again. Answers `false`, changing
    /// nothing, when the span is not live in this account or the charge is another account's
    /// or already holds a span.
    pub fn join_span(&self, charge: &mut GraphCharge, span: SpanId) -> bool {
        let mut account = self.lock();
        if charge.account != account.id || charge.span.is_some() {
            return false;
        }
        match account.spans.get_mut(&span.0) {
            Some(entry) if entry.holders > 0 => {
                entry.holders += 1;
                charge.span = Some(SpanHolding {
                    id: span.0,
                    owner: false,
                });
                true
            }
            _ => false,
        }
    }

    /// The span `charge` holds, when it holds one in this account and the span is live.
    #[must_use]
    pub fn span_of(&self, charge: &GraphCharge) -> Option<SpanId> {
        let account = self.lock();
        let holding = charge.span?;
        if charge.account != account.id {
            return None;
        }
        account
            .spans
            .get(&holding.id)
            .filter(|entry| entry.holders > 0)
            .map(|_| SpanId(holding.id))
    }

    /// How many charges hold `span` now; zero for a span that is gone.
    #[must_use]
    pub fn span_holders(&self, span: SpanId) -> u64 {
        self.lock()
            .spans
            .get(&span.0)
            .map_or(0, |entry| entry.holders)
    }

    /// **Holds the shared queue of `key` with `charge`, in one locked step**, for a backend whose
    /// loads of one security envelope share a queue. `queue_bytes` of the charge's host part are
    /// the queue's: when the key has a live queue in the account the charge joins it and those
    /// bytes are given back (the queue is counted once), otherwise the charge becomes its owner and
    /// the table holds them until the key's last holder is refunded. Answers `false`, changing
    /// nothing, for a charge of another account or one that already holds a queue.
    pub(crate) fn hold_queue(
        &self,
        charge: &mut GraphCharge,
        key: SharedQueueKey,
        queue_bytes: u64,
    ) -> bool {
        let mut account = self.lock();
        if charge.account != account.id || charge.queue.is_some() {
            return false;
        }
        let part = queue_bytes.min(charge.bytes);
        match account.queues.get_mut(&key) {
            Some(entry) if entry.holders > 0 => {
                entry.holders += 1;
                account.give_back(CHARGED, part);
                charge.bytes -= part;
                charge.queue = Some(QueueHolding { key, owner: false });
            }
            _ => {
                account.queues.insert(
                    key,
                    QueueEntry {
                        host: part,
                        holders: 1,
                    },
                );
                charge.queue = Some(QueueHolding { key, owner: true });
            }
        }
        true
    }

    /// How many charges hold the shared queue of `key` now; zero when it has none.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn queue_holders(&self, key: SharedQueueKey) -> u64 {
        self.lock()
            .queues
            .get(&key)
            .map_or(0, |entry| entry.holders)
    }

    /// Returns a charge to the account that made it.
    ///
    /// # Errors
    /// A charge another account made, handed back unchanged: this account owes it nothing, and
    /// neither account's figures change.
    pub fn refund(&self, charge: GraphCharge) -> Result<(), GraphCharge> {
        let mut account = self.lock();
        if charge.account != account.id {
            return Err(charge);
        }
        // The span is not this charge's to give back unless it is the last holder: the owner's
        // figures include it, a sharer's do not, and the table gives it back once.
        let (mut host, mut device) = (charge.bytes, charge.device);
        let mut span_last = None;
        if let Some(holding) = charge.span {
            match account.spans.get_mut(&holding.id) {
                Some(entry) if entry.holders > 0 => {
                    entry.holders -= 1;
                    if holding.owner {
                        host = host.saturating_sub(entry.host);
                        device = device.saturating_sub(entry.device);
                    }
                    if entry.holders == 0 {
                        span_last = Some((holding.id, entry.host, entry.device));
                    }
                }
                _ => account.record(AccountFault {
                    which: "span",
                    figure: 0,
                    bytes: 1,
                }),
            }
        }
        // The queue likewise: the owner's bytes include it, and the last holder gives it back.
        let mut queue_last = None;
        if let Some(holding) = charge.queue {
            match account.queues.get_mut(&holding.key) {
                Some(entry) if entry.holders > 0 => {
                    entry.holders -= 1;
                    if holding.owner {
                        host = host.saturating_sub(entry.host);
                    }
                    if entry.holders == 0 {
                        queue_last = Some((holding.key, entry.host));
                    }
                }
                _ => account.record(AccountFault {
                    which: "queue",
                    figure: 0,
                    bytes: 1,
                }),
            }
        }
        account.give_back(CHARGED, host);
        if device > 0 {
            account.give_back(DEVICE, device);
        }
        if let Some((key, queue_host)) = queue_last {
            account.queues.remove(&key);
            account.give_back(CHARGED, queue_host);
        }
        if let Some((id, span_host, span_device)) = span_last {
            account.spans.remove(&id);
            account.give_back(CHARGED, span_host);
            if span_device > 0 {
                account.give_back(DEVICE, span_device);
            }
        }
        match account.headrooms.get_mut(&charge.headroom) {
            Some(count) => {
                *count -= 1;
                if *count == 0 {
                    account.headrooms.remove(&charge.headroom);
                }
            }
            None => account.record(AccountFault {
                which: "headroom",
                figure: 0,
                bytes: charge.headroom,
            }),
        }
        Ok(())
    }
}

/// Held, retained and reserved transient bytes; each sum is bounded by the limit, so the addition
/// cannot wrap, and saturating keeps that true even for a corrupt account.
const fn in_use(account: &Account) -> u64 {
    account.held().saturating_add(account.transient)
}

const fn refusal(account: &Account, demand: u64) -> HostTierRefusal {
    HostTierRefusal {
        demand,
        charged: in_use(account),
        held: account.held(),
        limit: account.limit,
        fault: account.fault,
        tier: GraphTier::Host,
    }
}

/// Whether `demand` device bytes fit a two-tier account's device limit; a one-tier account has no
/// device limit and refuses nothing here. Device bytes are held only, so `charged` and `held` are
/// the same figure.
fn fits_device(account: &Account, demand: u64) -> Result<(), HostTierRefusal> {
    let Some(limit) = account.device_limit else {
        return Ok(());
    };
    let refused = HostTierRefusal {
        demand,
        charged: account.device_charged,
        held: account.device_charged,
        limit,
        fault: account.fault,
        tier: GraphTier::Device,
    };
    if account.fault.is_some() {
        return Err(refused);
    }
    match account.device_charged.checked_add(demand) {
        Some(total) if total <= limit => Ok(()),
        _ => Err(refused),
    }
}

fn fits(account: &Account, demand: u64) -> Result<(), HostTierRefusal> {
    if account.fault.is_some() {
        return Err(refusal(account, demand));
    }
    match in_use(account).checked_add(demand) {
        Some(total) if total <= account.limit => Ok(()),
        _ => Err(refusal(account, demand)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    #[test]
    fn a_charge_fits_the_limit_and_comes_back_exactly() {
        let charges = GraphCharges::new(100);
        assert!(charges.check(100).is_ok());
        assert!(charges.check(101).is_err());
        let first = charges.check_and_charge(60, 0).expect("fits");
        assert_eq!(charges.charged(), 60);
        assert_eq!(
            charges.check_and_charge(41, 0),
            Err(HostTierRefusal {
                demand: 41,
                charged: 60,
                held: 60,
                limit: 100,
                fault: None,
                tier: GraphTier::Host,
            })
        );
        assert_eq!(charges.charged(), 60, "a refused charge charges nothing");
        assert!(
            charges.check_and_charge(30, 11).is_err(),
            "the headroom must stay free of held bytes"
        );
        let second = charges
            .check_and_charge(30, 10)
            .expect("fits to the byte, headroom included");
        charges.refund(first).expect("its own account");
        assert_eq!(
            charges.charged(),
            30,
            "only the charge is held, not the headroom"
        );
        charges.refund(second).expect("its own account");
        assert_eq!(charges.charged(), 0);
        assert!(
            charges.check_and_charge(u64::MAX, 1).is_err(),
            "no overflow"
        );
    }

    /// **S4-C44, the guard itself**: a transient is counted by every check while it lives and is
    /// given back exactly on a normal drop, an early return, a refusal and an unwinding panic;
    /// `shrink_to` gives back only the difference and never grows.
    ///
    /// **Mutation.** Make `Drop` give back nothing, or `fits` ignore `transient`: the figures below
    /// stop returning to zero, or the second reservation is admitted.
    #[test]
    fn a_transient_is_counted_while_it_lives_and_given_back_on_every_path() {
        let charges = Arc::new(GraphCharges::new(100));
        let held = charges.check_and_charge(30, 0).expect("held");
        // A normal drop.
        {
            let transient = charges.reserve_transient(50).expect("fits");
            assert_eq!(transient.bytes(), 50);
            assert_eq!(charges.transient(), 50);
            assert_eq!(charges.charged(), 30, "a transient is not a held charge");
            assert_eq!(
                charges.check(21),
                Err(HostTierRefusal {
                    demand: 21,
                    charged: 80,
                    held: 30,
                    limit: 100,
                    fault: None,
                    tier: GraphTier::Host,
                }),
                "the check counts the transient"
            );
            assert!(charges.check_and_charge(21, 0).is_err());
            assert!(
                charges.reserve_transient(21).is_err(),
                "a second transient that does not fit beside the first is refused"
            );
            assert_eq!(
                charges.transient(),
                50,
                "a refused reservation reserves nothing"
            );
            assert!(
                charges.reserve_transient(20).is_ok(),
                "one that fits is admitted"
            );
        }
        assert_eq!(charges.transient(), 0);
        // An early return.
        let early = |charges: &Arc<GraphCharges>| -> Result<(), ()> {
            let _transient = charges.reserve_transient(70).map_err(|_| ())?;
            Err(())
        };
        assert!(early(&charges).is_err());
        assert_eq!(charges.transient(), 0, "back after an early return");
        // An unwinding panic.
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _transient = charges.reserve_transient(70).expect("fits");
            panic!("a stage panicked while its transient was reserved");
        }));
        assert!(unwound.is_err());
        assert_eq!(charges.transient(), 0, "back after a panic that unwinds");
        // Shrinking gives back only the difference, and never grows.
        let mut transient = charges.reserve_transient(70).expect("fits");
        transient.shrink_to(90);
        assert_eq!((transient.bytes(), charges.transient()), (70, 70));
        transient.shrink_to(25);
        assert_eq!((transient.bytes(), charges.transient()), (25, 25));
        assert!(
            charges.reserve_transient(45).is_ok(),
            "the difference is free again"
        );
        drop(transient);
        assert_eq!(charges.transient(), 0);
        assert!(charges.reserve_transient(u64::MAX).is_err(), "no overflow");
        charges.refund(held).expect("its own account");
        assert_eq!((charges.charged(), charges.transient()), (0, 0));
    }

    /// **Every held graph can always run** (S4d review finding 1): a charge is refused when the
    /// held bytes after it would leave less than the largest headroom free; a refund gives the
    /// headroom back; a refusal reports whether waiting could ever clear it.
    ///
    /// **Mutation.** Ignore the existing headrooms: the second charge is admitted.
    #[test]
    fn a_charge_keeps_every_held_load_able_to_run() {
        let charges = Arc::new(GraphCharges::new(100));
        let first = charges.check_and_charge(40, 50).expect("40 + 50 fits");
        let refused = charges
            .check_and_charge(20, 10)
            .expect_err("60 held would leave 40, the first load needs 50");
        assert_eq!(refused.held, 40);
        assert!(refused.exceeds_room());
        let second = charges.check_and_charge(10, 10).expect("50 + 50 fits");
        assert_eq!(charges.charged(), 50);
        // A transient that only contention blocks.
        let blocker = charges.reserve_transient(30).expect("fits");
        let contended = charges.reserve_transient(50).expect_err("contention");
        assert!(
            !contended.exceeds_room(),
            "waiting clears it: {contended:?}"
        );
        drop(blocker);
        assert!(charges.reserve_transient(50).is_ok(), "the worst run fits");
        charges.refund(first).expect("its own account");
        assert!(
            charges.check_and_charge(40, 10).is_ok(),
            "the refunded headroom no longer binds"
        );
        charges.refund(second).expect("its own account");
    }

    /// **A weights span is charged once and given back with its last holder** (ABI 39): the owner's
    /// charge includes the span, a sharer's does not, the order of the releases does not matter,
    /// and a span that is not live or is another account's is not joined.
    ///
    /// **Mutation.** Let the owner's refund give back its whole charge: the span leaves while the
    /// sharer lives, and the figures below change.
    #[test]
    fn a_span_is_charged_once_and_given_back_with_its_last_holder() {
        let charges = GraphCharges::new(1000);
        for owner_first in [true, false] {
            let mut owner = charges
                .check_and_charge(100 + 30, 0)
                .expect("span and arenas");
            let span = charges.register_span(&mut owner, 100).expect("registered");
            assert_eq!(charges.span_holders(span), 1);
            assert_eq!(charges.register_span(&mut owner, 100), None, "once");
            let mut sharer = charges.check_and_charge(30, 0).expect("arenas only");
            assert_eq!(charges.span_of(&owner), Some(span));
            assert!(charges.join_span(&mut sharer, span));
            assert_eq!(charges.span_holders(span), 2);
            assert_eq!(charges.charged(), 160, "the span once, two arenas");
            let (first, second) = if owner_first {
                (owner, sharer)
            } else {
                (sharer, owner)
            };
            charges.refund(first).expect("its own account");
            assert_eq!(
                charges.charged(),
                130,
                "the span stays with the holder left"
            );
            assert_eq!(charges.span_holders(span), 1);
            charges.refund(second).expect("its own account");
            assert_eq!(charges.charged(), 0, "the last holder gives it back");
            assert_eq!(charges.span_holders(span), 0);
            assert_eq!(charges.fault(), None);
            // A span that is gone cannot be joined.
            let mut late = charges.check_and_charge(30, 0).expect("fits");
            assert!(!charges.join_span(&mut late, span));
            charges.refund(late).expect("its own account");
        }
        // Another account's charge neither registers nor joins.
        let other = GraphCharges::new(1000);
        let mut foreign = other.check_and_charge(50, 0).expect("fits");
        assert_eq!(charges.register_span(&mut foreign, 10), None);
        let mut home = charges.check_and_charge(50, 0).expect("fits");
        let span = charges.register_span(&mut home, 10).expect("registered");
        assert!(!charges.join_span(&mut foreign, span));
        assert_eq!(charges.span_of(&foreign), None);
        other.refund(foreign).expect("its own account");
        charges.refund(home).expect("its own account");
        assert_eq!(charges.charged(), 0);
    }

    /// **A shared queue is charged once per envelope and given back with its last holder**
    /// (TF-P02-082, ADR-0039 amendment of 2026-11-02): every load reserves its pinned staging with
    /// the queue (10 + 8 here); the first of an envelope keeps the queue in its charge, a joiner of
    /// the same envelope gives it back at once, another envelope's load holds a queue of its own,
    /// and the queue stays charged while any holder of its key lives, in either refund order. A
    /// load after the last holder owns a fresh one.
    ///
    /// **Mutations.** Let a joiner keep the queue, let the owner's refund give back the whole
    /// charge, or key the table by the device alone: a figure below changes.
    #[test]
    fn a_shared_queue_is_charged_once_per_envelope_and_given_back_with_its_last_holder() {
        const QUEUE: u64 = 8;
        let one = SharedQueueKey {
            security_context: 1,
            tenant: 1,
        };
        let other = SharedQueueKey {
            security_context: 1,
            tenant: 2,
        };
        let charges = Arc::new(GraphCharges::of_limits(GraphAccountLimits {
            host: 1000,
            device: Some(1000),
        }));
        let load = |key| {
            let mut charge = charges
                .reserve_transient(10 + QUEUE)
                .expect("pinned")
                .into_held(30, 0)
                .map_err(|(refusal, _)| refusal)
                .expect("fits");
            assert!(charges.hold_queue(&mut charge, key, QUEUE));
            assert!(!charges.hold_queue(&mut charge, key, QUEUE), "once");
            charge
        };
        for owner_first in [true, false] {
            let owner = load(one);
            assert_eq!(owner.bytes(), 18);
            let joiner = load(one);
            assert_eq!(
                joiner.bytes(),
                10,
                "the joiner is charged without the queue"
            );
            assert_eq!(charges.queue_holders(one), 2);
            assert_eq!(charges.charged(), 28, "two stagings, one queue");
            let stranger = load(other);
            assert_eq!(stranger.bytes(), 18, "another envelope holds its own queue");
            assert_eq!(charges.charged(), 46);
            assert_eq!(charges.device_charged(), 90, "the device part is untouched");
            let (first, second) = if owner_first {
                (owner, joiner)
            } else {
                (joiner, owner)
            };
            charges.refund(first).expect("its own account");
            assert_eq!(
                charges.charged(),
                36,
                "the queue stays with the holder left"
            );
            assert_eq!(charges.queue_holders(one), 1);
            charges.refund(second).expect("its own account");
            assert_eq!(charges.charged(), 18, "the last holder gives it back");
            assert_eq!(charges.queue_holders(one), 0);
            charges.refund(stranger).expect("its own account");
            assert_eq!((charges.charged(), charges.device_charged()), (0, 0));
            assert_eq!(charges.transient(), 0);
            assert_eq!(charges.fault(), None);
        }
        // A charge of another account holds nothing here.
        let foreign_account = GraphCharges::new(1000);
        let mut foreign = foreign_account.check_and_charge(18, 0).expect("fits");
        assert!(!charges.hold_queue(&mut foreign, one, QUEUE));
        assert_eq!(charges.queue_holders(one), 0);
        foreign_account.refund(foreign).expect("its own account");
    }

    /// On a two-tier account the span is the device part of the owner's charge: it stays charged
    /// to the device while a sharer holds it, and the host part of each load goes with that load.
    #[test]
    fn a_span_on_a_two_tier_account_stays_on_the_device_until_its_last_holder() {
        let charges = Arc::new(GraphCharges::of_limits(GraphAccountLimits {
            host: 1000,
            device: Some(1000),
        }));
        let mut owner = charges
            .reserve_transient(20)
            .expect("pinned")
            .into_held(100 + 30, 0)
            .map_err(|(refusal, _)| refusal)
            .expect("fits");
        let span = charges.register_span(&mut owner, 100).expect("registered");
        let mut sharer = charges
            .reserve_transient(20)
            .expect("pinned")
            .into_held(30, 0)
            .map_err(|(refusal, _)| refusal)
            .expect("arenas only");
        assert!(charges.join_span(&mut sharer, span));
        assert_eq!((charges.charged(), charges.device_charged()), (40, 160));
        charges.refund(owner).expect("its own account");
        assert_eq!((charges.charged(), charges.device_charged()), (20, 130));
        charges.refund(sharer).expect("its own account");
        assert_eq!((charges.charged(), charges.device_charged()), (0, 0));
        assert_eq!(charges.fault(), None);
    }

    /// **A double release is never erased, in any build profile** (S4d construction review,
    /// finding 3): the figure is kept, the first fault is recorded with its count, and the account
    /// refuses every new check, charge, reservation and retention with that fault — a refusal
    /// waiting never clears. Guards already issued still give their bytes back.
    ///
    /// **Mutation.** Erase the figure (`saturating_sub`), or stop `fits` refusing a faulted
    /// account: the figure or the refusals below change.
    #[test]
    fn a_double_release_is_recorded_and_closes_the_account() {
        let charges = Arc::new(GraphCharges::new(100));
        let held = charges.check_and_charge(10, 0).expect("held");
        let survivor = charges.reserve_transient(20).expect("fits");
        assert_eq!(charges.fault(), None);
        // A release of more than the figure holds: what a second give-back of one guard is.
        charges.lock().give_back(TRANSIENT, 25);
        assert_eq!(charges.transient(), 20, "the figure is kept, not erased");
        let fault = AccountFault {
            which: TRANSIENT,
            figure: 20,
            bytes: 25,
        };
        assert_eq!(charges.fault(), Some((fault, 1)));
        charges.lock().give_back(CHARGED, 11);
        assert_eq!(
            charges.fault(),
            Some((fault, 2)),
            "the first fault is kept, every one is counted"
        );
        let refused = charges
            .check(1)
            .expect_err("a faulted account admits nothing");
        assert_eq!(refused.fault, Some(fault));
        assert!(refused.exceeds_room());
        assert!(charges.reserve_transient(1).is_err());
        assert!(charges.check_and_charge(1, 0).is_err());
        let mut other = Arc::new(GraphCharges::new(100))
            .reserve_transient(1)
            .expect("another account is unaffected");
        assert!(other.retain().is_ok());
        drop(survivor);
        assert_eq!(charges.transient(), 0, "an issued guard still gives back");
        charges.refund(held).expect("its own account");
        assert_eq!(charges.charged(), 0);
        // A refund of a headroom never charged is recorded too.
        let fresh = GraphCharges::new(100);
        let id = fresh.lock().id;
        fresh
            .refund(GraphCharge {
                account: id,
                bytes: 0,
                device: 0,
                headroom: 7,
                span: None,
                queue: None,
            })
            .expect("its own account");
        assert_eq!(
            fresh.fault(),
            Some((
                AccountFault {
                    which: "headroom",
                    figure: 0,
                    bytes: 7
                },
                1
            ))
        );
    }

    /// **Retained custody counts as held** (S4d construction review, finding 2): a retained guard
    /// is admitted only beside every held load's worst run, a run blocked by it is therefore always
    /// contention, and it is given back when dropped.
    ///
    /// **Mutation.** Leave retained bytes out of `held`, or skip the headroom in `retain`: the
    /// refusals below are admitted or reported as clearing.
    #[test]
    fn retained_custody_counts_as_held_and_keeps_every_worst_run_free() {
        let charges = Arc::new(GraphCharges::new(100));
        let graph = charges
            .check_and_charge(20, 50)
            .expect("20 held, 50 worst run");
        // 31 retained would leave 49 for a worst run of 50.
        let mut too_much = charges.reserve_transient(31).expect("transient fits");
        let refused = too_much.retain().expect_err("would block the worst run");
        assert!(!too_much.is_retained());
        assert_eq!((refused.held, refused.demand), (20, 81));
        assert_eq!(
            charges.transient(),
            31,
            "a refused retention stays transient"
        );
        drop(too_much);
        let mut kept = charges.reserve_transient(30).expect("fits");
        kept.retain().expect("30 retained leaves exactly 50");
        assert!(kept.is_retained());
        assert_eq!((charges.transient(), charges.retained()), (0, 30));
        assert!(kept.retain().is_ok(), "retaining again changes nothing");
        assert_eq!(charges.retained(), 30);
        // The graph's worst run fits beside the retained custody once transients clear.
        let blocker = charges.reserve_transient(1).expect("fits");
        let contended = charges.reserve_transient(50).expect_err("contention");
        assert_eq!(contended.held, 50, "held counts the retained custody");
        assert!(
            !contended.exceeds_room(),
            "waiting clears it: {contended:?}"
        );
        drop(blocker);
        let run = charges.reserve_transient(50).expect("the worst run fits");
        drop(run);
        // A new held load must leave room for the worst run beside the retained custody.
        assert!(charges.check_and_charge(1, 0).is_err());
        kept.shrink_to(10);
        assert_eq!(charges.retained(), 10);
        drop(kept);
        assert_eq!((charges.retained(), charges.transient()), (0, 0));
        charges.refund(graph).expect("its own account");
        assert_eq!(charges.fault(), None);
    }

    /// **A growth is checked as part of its request** (S4d E4): a body's reservation grows by a
    /// run's demand in one locked step; the growth is never counted twice, comes back on its own
    /// drop, and a refused growth names the whole request so that a request past the room is never
    /// told to wait, while one that only meets contention is.
    ///
    /// **Mutations.** Count the base twice in the check: the exact fit is refused. Name only the
    /// growth in the refusal: the past-room request reads as contention. Skip the check: the
    /// over-limit growth is granted.
    #[test]
    fn a_growth_is_checked_as_part_of_its_request() {
        let charges = Arc::new(GraphCharges::new(100));
        let held = charges.check_and_charge(20, 0).expect("held");
        let body = charges.reserve_transient(30).expect("the body");
        assert!(body.is_of(&charges));
        assert!(!body.is_of(&Arc::new(GraphCharges::new(100))));
        // Exactly the room left beside held and body: 100 - 20 - 30.
        let run = body.grow(50).expect("the run on its body");
        assert_eq!(
            (charges.transient(), run.bytes(), body.bytes()),
            (80, 50, 30)
        );
        assert!(body.grow(1).is_err(), "nothing is left");
        drop(run);
        assert_eq!(charges.transient(), 30, "the growth came back alone");
        // Contention: a blocker holds the room; the whole request (30 + 40) fits beside the held
        // bytes once it goes, so waiting clears it.
        let blocker = charges.reserve_transient(40).expect("a blocker");
        let contended = body.grow(40).expect_err("the blocker holds the room");
        assert_eq!(contended.demand, 70, "the refusal names the whole request");
        assert!(!contended.exceeds_room(), "{contended:?}");
        drop(blocker);
        // Past the room: body and growth together exceed limit - held, so it is never told to
        // wait, even though the growth alone (60) would fit beside the held bytes.
        let past = body.grow(60).expect_err("past the room");
        assert_eq!(past.demand, 90);
        assert!(past.exceeds_room(), "{past:?}");
        assert_eq!(charges.transient(), 30, "a refused growth reserves nothing");
        drop(body);
        assert_eq!((charges.charged(), charges.transient()), (20, 0));
        charges.refund(held).expect("its own account");
        assert_eq!(charges.fault(), None);
    }

    /// **S4-C44, concurrency**: transients racing for one account never reserve past its limit.
    #[test]
    fn racing_transients_never_reserve_past_the_limit() {
        for _ in 0..50 {
            let charges = Arc::new(GraphCharges::new(10));
            let barrier = Arc::new(Barrier::new(8));
            let threads: Vec<_> = (0..8)
                .map(|_| {
                    let charges = Arc::clone(&charges);
                    let barrier = Arc::clone(&barrier);
                    std::thread::spawn(move || {
                        barrier.wait();
                        charges.reserve_transient(4).ok()
                    })
                })
                .collect();
            let granted: Vec<TransientCharge> = threads
                .into_iter()
                .filter_map(|thread| thread.join().ok().flatten())
                .collect();
            assert_eq!(granted.len(), 2, "two of 4 bytes fit 10, a third does not");
            assert_eq!(charges.transient(), 8);
            drop(granted);
            assert_eq!(charges.transient(), 0);
        }
    }

    /// Review N-1: many sessions racing for one account never charge past its limit.
    #[test]
    fn racing_sessions_never_charge_past_the_limit() {
        for _ in 0..50 {
            let charges = Arc::new(GraphCharges::new(10));
            let barrier = Arc::new(Barrier::new(8));
            let threads: Vec<_> = (0..8)
                .map(|_| {
                    let charges = Arc::clone(&charges);
                    let barrier = Arc::clone(&barrier);
                    std::thread::spawn(move || {
                        barrier.wait();
                        charges.check_and_charge(4, 0).ok()
                    })
                })
                .collect();
            let granted: Vec<GraphCharge> = threads
                .into_iter()
                .filter_map(|thread| thread.join().ok().flatten())
                .collect();
            assert_eq!(granted.len(), 2, "two of 4 bytes fit 10, a third does not");
            assert_eq!(charges.charged(), 8);
        }
    }

    /// **A charge is refunded only to its own account** (S4d construction review, round 3, F4): a
    /// charge of one account handed to another is handed back unchanged, and neither account is
    /// faulted or changes a figure; its own account then takes it.
    ///
    /// **Mutation.** Drop the identity check in `refund`: the foreign refund faults the innocent
    /// account.
    #[test]
    fn a_charge_is_refunded_only_to_its_own_account() {
        let first = GraphCharges::new(100);
        let second = GraphCharges::new(100);
        let charge = first.check_and_charge(10, 5).expect("held");
        let charge = second
            .refund(charge)
            .expect_err("another account's charge is handed back");
        assert_eq!((second.charged(), second.fault()), (0, None));
        assert_eq!((first.charged(), first.fault()), (10, None));
        first.refund(charge).expect("its own account");
        assert_eq!((first.charged(), first.fault()), (0, None));
    }

    /// **A two-tier account** (TF-P02-080 S6 packet §8, decision S6-3): device bytes are checked
    /// against the device limit only and host bytes against the host limit only; the pinned
    /// staging reserved before the begin becomes the host part of the load's charge without being
    /// counted twice; a refused conversion changes nothing and hands the guard back; the refund
    /// returns both parts.
    ///
    /// **Mutation.** Charge the device part to the host figure, count the guard twice in the
    /// conversion, or forget the device part at the refund: a figure below changes.
    #[test]
    fn a_two_tier_account_charges_each_tier_against_its_own_limit() {
        let charges = Arc::new(GraphCharges::of_limits(GraphAccountLimits {
            host: 100,
            device: Some(1_000),
        }));
        assert!(charges.is_two_tier());
        assert_eq!(charges.device_limit(), Some(1_000));
        assert!(charges.check_tiers(100, 1_000).is_ok());
        assert_eq!(
            charges.check_tiers(0, 1_001).map_err(|r| r.tier),
            Err(GraphTier::Device)
        );
        assert_eq!(
            charges.check_tiers(101, 0).map_err(|r| r.tier),
            Err(GraphTier::Host)
        );
        // The pinned staging: reserved, then converted with the device part.
        let pinned = charges.reserve_transient(30).expect("fits");
        let charge = pinned.into_held(900, 20).expect("both tiers fit");
        assert_eq!((charge.bytes(), charge.device_bytes()), (30, 900));
        assert_eq!(
            (
                charges.charged(),
                charges.transient(),
                charges.device_charged()
            ),
            (30, 0, 900),
            "converted once, not counted twice"
        );
        // The device has 100 left: a second load of 101 device bytes is refused, its guard back.
        let pinned = charges.reserve_transient(10).expect("fits");
        let (refused, pinned) = pinned.into_held(101, 0).expect_err("the device is full");
        assert_eq!(refused.tier, GraphTier::Device);
        assert_eq!(
            (refused.demand, refused.held, refused.limit),
            (101, 900, 1_000)
        );
        assert!(
            refused.exceeds_room(),
            "device bytes never clear by waiting"
        );
        assert_eq!(
            (
                charges.charged(),
                charges.transient(),
                charges.device_charged()
            ),
            (30, 10, 900),
            "a refused conversion changes nothing"
        );
        // The host side keeps the headroom rule: 30 held + 10 + the first load's 20 fit 100, a
        // headroom of 61 does not.
        let (refused, pinned) = pinned.into_held(0, 61).expect_err("the headroom");
        assert_eq!(refused.tier, GraphTier::Host);
        let second = pinned.into_held(100, 60).expect("fits to the byte");
        assert_eq!(charges.device_charged(), 1_000);
        charges.refund(second).expect("its own account");
        charges.refund(charge).expect("its own account");
        assert_eq!(
            (
                charges.charged(),
                charges.transient(),
                charges.device_charged()
            ),
            (0, 0, 0)
        );
        assert!(charges.fault().is_none());
    }

    /// On a one-tier account the device part of a conversion goes to the one room, as the CPU's
    /// load has always charged its arenas and span.
    #[test]
    fn a_one_tier_conversion_charges_the_device_part_to_the_one_room() {
        let charges = Arc::new(GraphCharges::new(100));
        assert!(!charges.is_two_tier());
        assert_eq!(charges.device_limit(), None);
        assert!(charges.check_tiers(50, 50).is_ok());
        assert!(charges.check_tiers(50, 51).is_err());
        let guard = charges.reserve_transient(10).expect("fits");
        let (refused, guard) = guard.into_held(91, 0).expect_err("one room");
        assert_eq!(refused.tier, GraphTier::Host);
        let charge = guard.into_held(90, 0).expect("fits to the byte");
        assert_eq!((charge.bytes(), charge.device_bytes()), (100, 0));
        assert_eq!((charges.charged(), charges.transient()), (100, 0));
        charges.refund(charge).expect("its own account");
        assert_eq!(charges.charged(), 0);
    }
}
