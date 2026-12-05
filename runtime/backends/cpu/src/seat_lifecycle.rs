// =============================================================================
// File: seat_lifecycle.rs
// Description: The CPU backend's side of ABI 41 group 38 (ADR-0067 step 3): seats taken from the workspace's memory on demand and given back. A decoder seat (`qwen35-hybrid` or dense: attention caches, recurrent states and windows, working buffers) is allocated at `acquire_seat` and freed at `retire_seat`, the ledger charged and refunded with it, and under ABI 50's one budget a Whisper seat too, every seat (the first included: the begin reserves none, the memory contract's C2.2) a record of the CPU device's one `P` (an account of its `DeviceLedger`, shared by every one-budget workspace on the device); every other family provisions its seats at the seal and keeps only the ids.
// Example: let taken = seat_lifecycle::acquire(&mut backend, &workspace_context)?;
// =============================================================================

//! **A hybrid seat costs memory only while it is acquired.** The begin reserves the model and
//! *one* seat's worth of workspace (so a model that loads can serve a request); each further
//! `acquire_seat` reserves one seat's charge in the device's ledger (refused when the operating
//! system has no room, answered as the exhausted `kv-blocks` pool with nothing taken), allocates
//! the seat and backs the charge; `retire_seat` frees the seat and refunds. The ids run
//! `0..policy.seats`, the soft cap's backing and no reservation.
//!
//! **A seat that is used without having been acquired is acquired implicitly** by [`ensure`] at
//! the head of the step words, so a host that has not learned the group yet serves exactly as
//! before; the only difference is that memory is taken at first use rather than at the seal.
//! The rows of a seat never depend on how many seats are live or on the order they were
//! acquired in: a seat is the same buffers whenever it is made.
//!
//! **Under one budget** (ABI 50, `WorkspacePolicyRepr::POOL_ONE_BUDGET`) the ids are an id bound:
//! the begin reserves no seat, only the id-bound tables (the working set `plan_working_set_bytes` answers,
//! which grows with the ids by exactly those tables; a Whisper load's encoder planes are its model's), and every made
//! seat, the first included, is a **record of `P`** (the memory contract's C2.2), the policy's
//! `pool_value` (a hybrid's published snapshot pages are host copies under the host's snapshot
//! budget, not records of `P`). A seat whose record `P` cannot hold is answered as the
//! exhausted `kv-blocks` pool with nothing taken, exactly as a seat the ledger cannot back; `P` is
//! the `Pool` accounts of the device's one ledger (ADR-0069 step 2a), whose every request and hold
//! is held to the device's room, so a record is charged once, there. A Whisper seat is made on demand there too (under
//! every other pool kind the seal makes every id's seat).
//!
//! **`P` is the device's** (the memory plan's A12): every one-budget workspace is an account of the
//! CPU device's one [`tenta_cache::device_ledger::DeviceLedger`] ([`join_device_budget`]), every
//! record a grant of it, so two models on the one CPU draw their records from one `P` and the records
//! an idle model has not taken are a busy one's. **Where another workspace shares the device's budget**
//! ([`tenta_cache::device_ledger::Account::shared`]) a decoder seat holds its record only while it
//! holds something: `acquire_seat` hands out the id, the promise (`reserve_seat`) holds the record
//! ahead ([`hold_promise`], `Account::hold_ahead`; refused, not granted, where the device's budget
//! or its room cannot hold it, so the host's room road asks the other models), the first word that steps the seat
//! makes it from that hold, and a release or a cut to nothing gives the record back ([`trim`]). Alone
//! on the device every seat is made at `acquire_seat` and kept until `retire_seat`, as before.

use crate::encoder_load::{CpuResidentError, CpuResidentLoad};
use crate::executor::CpuBackend;
use std::sync::Arc;
use tenta_cache::device_ledger::Account;
use tenta_cache::one_budget::{Grant, Shortfall};
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    SeatAcquireRepr, SeatContextRepr, SeatSupplyRepr, WorkspacePolicyRepr,
};

fn invalid(reason: &str) -> CpuResidentError {
    CpuResidentError::invalid(reason)
}

/// What one seat made on demand reserves and backs, page charged.
#[derive(Clone, Copy, Debug)]
struct SeatCharge {
    /// What `acquire_seat` reserves in the ledger (the seat's buffers and its products' tiles).
    reserve: u64,
    /// What the seat's buffers back once allocated.
    backed: u64,
    /// The part of the begin's workspace reservation that is no seat's: under one budget the id-bound
    /// tables; zero for a decoder under every other pool kind.
    fixed: u64,
    /// **The part of `reserve` and `backed` that is the seat's window of key/value blocks where the load's
    /// pool charges its extents to the account** (ADR-0069 step 4): figured with the seat (its record of
    /// `P`, what a promise holds and a give-back frees), granted by the pool's extents, never by the seat.
    kv: u64,
}

impl SeatCharge {
    /// What the seat's own grant takes of `P`: its record less the blocks the pool's extents grant.
    const fn own(&self) -> u64 {
        self.reserve.saturating_sub(self.kv)
    }

    /// What the seat's own buffers back once allocated: its backed part less the blocks.
    const fn own_backed(&self) -> u64 {
        self.backed.saturating_sub(self.kv)
    }
}

/// **One seat's key/value caches of `row` where its pool's extents are grants of the load's account**: the
/// page-charged planes of the family's seat list (a key and a value plane an attention layer, its first
/// allocations), and what a record's blocks take of the account (`CpuKvArenas::record_charge`: a promise is a
/// record's blocks).
/// `None` for a pool whose seats charge their windows, and for a load with no pool.
fn pooled_kv_charge(row: &CpuResidentLoad) -> Option<(u64, u64)> {
    let pool = row.kv_pool.as_ref()?;
    let account = pool.account()?;
    let page = crate::placement::page_bytes();
    let planes: Vec<u64> = if let Some(program) = row.hybrid.as_ref() {
        let attention = program.attention_layers();
        crate::hybrid_engine::seat_allocations(
            &program.widths,
            program.layers.len(),
            attention,
            row.positions,
        )?
        .into_iter()
        .take(2 * attention)
        .map(|(_, bytes)| bytes)
        .collect()
    } else if row.dense.is_some() {
        let widths = crate::dense_resident::declared_shape(&row.snapshot.shape).ok()?;
        let layers = usize::try_from(widths.layers.checked_mul(2)?).ok()?;
        crate::dense_resident::seat_allocations(&widths, row.positions as u64)?
            .into_iter()
            .take(layers)
            .collect()
    } else {
        return None;
    };
    let listed = planes.iter().try_fold(0_u64, |total, bytes| {
        total.checked_add(crate::memory_budget::charge(*bytes, page).ok()?)
    })?;
    Some((listed, pool.record_charge(account.granule())))
}

fn charge_of(row: &CpuResidentLoad) -> Option<SeatCharge> {
    // under one budget the begin reserves no seat (C2.2): the part of its reservation that is no seat's is the id-bound
    // tables; every other pool kind's begin reserved one seat beside nothing else
    let tables =
        if crate::placement::pool_mode(&row.policy) == crate::placement::PoolMode::OneBudget {
            begin_tables(row)?
        } else {
            0
        };
    if let Some((reserve, backed)) = crate::hybrid_resident::seat_charges(row)
        .or_else(|| crate::dense_resident::seat_charges(row))
    {
        // a pool of the account charges a window in its extents, in place of the seat list's planes
        let Some((listed, kv)) = pooled_kv_charge(row) else {
            return Some(SeatCharge {
                reserve,
                backed,
                fixed: tables,
                kv: 0,
            });
        };
        let (reserve, backed) = (
            reserve.checked_sub(listed)?.checked_add(kv)?,
            backed.checked_sub(listed)?.checked_add(kv)?,
        );
        return Some(SeatCharge {
            reserve,
            backed,
            fixed: tables,
            kv,
        });
    }
    // a Whisper load's encoder planes are the model's (C1.1), never the workspace's
    let seat = crate::whisper_resident::seat_charges(row)?;
    Some(SeatCharge {
        reserve: seat,
        backed: seat,
        fixed: tables,
        kv: 0,
    })
}

/// **The id-bound tables a workspace of `ids` seat ids holds** (the memory contract's C1; ABI 50's slope rule), page
/// charged a table: whether each id is acquired and claimed, its promise, its held blocks and its occupancy, and its
/// slot of seats (`slot_bytes` an id: the family's `Option` of a seat). Under one budget these are the whole of a decoder's
/// and of a Whisper load's working set; they grow with the ids and nothing else does.
pub(crate) fn id_table_bytes(ids: u64, slot_bytes: u64, page: u64) -> Option<u64> {
    let tables = [
        std::mem::size_of::<bool>() as u64,
        std::mem::size_of::<bool>() as u64,
        std::mem::size_of::<usize>() as u64,
        std::mem::size_of::<usize>() as u64,
        std::mem::size_of::<u64>() as u64,
        slot_bytes,
    ];
    tables.iter().try_fold(0_u64, |total, element| {
        let bytes = crate::memory_budget::charge(ids.checked_mul(*element)?, page).ok()?;
        total.checked_add(bytes)
    })
}

/// The id-bound tables' count (the working set's allocations under one budget).
pub(crate) const ID_TABLES: u64 = 6;

/// The id-bound tables of `row`'s workspace ([`id_table_bytes`] at its ids, for its family's seat).
fn begin_tables(row: &CpuResidentLoad) -> Option<u64> {
    let slot = if row.hybrid.is_some() {
        std::mem::size_of::<Option<crate::hybrid_engine::HybridSeat>>()
    } else if row.dense.is_some() {
        std::mem::size_of::<Option<crate::dense_engine::DenseSeat>>()
    } else {
        std::mem::size_of::<Option<crate::whisper_engine::WhisperSeat>>()
    };
    id_table_bytes(
        u64::from(row.policy.seats),
        slot as u64,
        crate::placement::page_bytes(),
    )
}

/// Whether the load's seats are allocated on demand: a decoder's (a hybrid or a dense one) always,
/// a Whisper load's under one budget (ABI 50).
fn on_demand(row: &CpuResidentLoad) -> bool {
    row.hybrid.is_some()
        || row.dense.is_some()
        || (row.whisper.is_some()
            && crate::placement::pool_mode(&row.policy) == crate::placement::PoolMode::OneBudget)
}

/// **Whether seat `slot` of a load whose seats are made on demand is made**: its buffers are at home,
/// or a word holds them (a claimed seat's buffers are the word's while it runs).
pub(crate) fn is_made(row: &CpuResidentLoad, slot: usize) -> bool {
    row.claimed.get(slot).copied().unwrap_or(false)
        || row.hybrid_seats.get(slot).is_some_and(Option::is_some)
        || row.dense_seats.get(slot).is_some_and(Option::is_some)
        || row.speech_seats.get(slot).is_some_and(Option::is_some)
}

/// **The seats of a load made on demand that are made now** (claimed seats included) **and its spare records**: what
/// its buffers hold, which the placement ledger counts (an id acquired alone holds none; a spare holds a whole seat).
pub(crate) fn made_count(row: &CpuResidentLoad) -> u64 {
    (0..row.acquired.len())
        .filter(|slot| is_made(row, *slot))
        .count() as u64
        + row.spare_seats.len() as u64
}

/// **The promised seats not made yet that need a record of their own** ([`promised_unmade`] past the spares, which such
/// a seat takes with no new memory, ADR-0069 step 4): what the promises hold ahead. The spares that serve promises are
/// never trimmed or given ([`serving_spares`]), and a seat nobody promised takes one only with a hold raised in its
/// place ([`make_live`]).
fn promised_past_spares(row: &CpuResidentLoad) -> u64 {
    promised_unmade(row).saturating_sub(row.spare_seats.len() as u64)
}

/// **The spares that serve the workspace's promises**: as many as its promised seats not made yet, at most its spares.
fn serving_spares(row: &CpuResidentLoad) -> usize {
    usize::try_from(promised_unmade(row))
        .unwrap_or(usize::MAX)
        .min(row.spare_seats.len())
}

/// The seats promised blocks that are not made yet (acquired or not: a word naming one makes it).
fn promised_unmade(row: &CpuResidentLoad) -> u64 {
    (0..row.acquired.len())
        .filter(|slot| {
            row.promises.get(*slot).is_some_and(|wanted| *wanted > 0) && !is_made(row, *slot)
        })
        .count() as u64
}

/// **Whether seat `slot` is acquired and holds no buffers** (ABI 50, the memory plan's A12): a decoder
/// seat whose record went back to the device's budget while another workspace shares it ([`trim`]), or
/// one acquired as an id alone; it holds no positions, and the next word that steps it makes it.
pub(crate) fn unmade(row: &CpuResidentLoad, slot: usize) -> bool {
    on_demand(row) && row.acquired.get(slot).copied().unwrap_or(false) && !is_made(row, slot)
}

/// **Whether another workspace shares this load's device budget** ([`Account::shared`]): only then is
/// a seat made on demand (a decoder's, or a Whisper seat under one budget) held at its promise and
/// given back when it holds nothing.
pub(crate) fn shares_device(row: &CpuResidentLoad) -> bool {
    on_demand(row)
        && row
            .budget_account
            .as_ref()
            .is_some_and(|account| account.shared())
}

/// The granule of the device's budget: the page every record is charged in.
fn granule() -> u64 {
    crate::placement::page_bytes().max(1)
}

/// **A grant of the device's budget held until it is mapped**: dropped unmapped (an early return, a
/// refusal or a panic of the seat's allocation unwinding, or a text encoder's load aborted or refused at its
/// seal), it goes back to the account, so no grant leaks past the word, or the load, that asked for it.
#[derive(Debug)]
pub(crate) struct HeldGrant {
    account: Arc<Account>,
    grant: Option<Grant>,
}

impl HeldGrant {
    fn request(account: &Arc<Account>, bytes: u64) -> Result<Self, Shortfall> {
        let grant = account.request(bytes)?;
        Ok(Self {
            account: Arc::clone(account),
            grant: Some(grant),
        })
    }

    /// The granted bytes, not mapped yet.
    pub(crate) fn bytes(&self) -> u64 {
        self.grant.as_ref().map_or(0, Grant::bytes)
    }

    /// **Splits `bytes` off this grant as a grant of its own** ([`Grant::split`]): a seat maps what its allocation
    /// backs and keeps the rest of its record pending for its life ([`Self::kept`]). `None`, nothing split, for zero
    /// bytes.
    fn split_off(&mut self, bytes: u64) -> Option<Self> {
        let part = self.grant.as_mut()?.split(bytes)?;
        Some(Self {
            account: Arc::clone(&self.account),
            grant: Some(part),
        })
    }

    /// **This grant stays pending for its holder's life** ([`Account::keep_pending`]), once the rest of the record it was
    /// split from is mapped: what the record drew from a promise's hold is consumed, so freeing the seat later gives these
    /// bytes back to `P`, not to the hold.
    fn kept(self) -> Self {
        if let Some(grant) = self.grant.as_ref() {
            self.account.keep_pending(grant);
        }
        self
    }

    /// **The grant itself, held by another owner from now** (the pool's extents of a seat's window): its cancel
    /// or its map is that owner's.
    fn into_grant(mut self) -> Option<Grant> {
        self.grant.take()
    }

    /// The granted bytes are mapped.
    pub(crate) fn mapped(mut self) {
        if let Some(grant) = self.grant.take() {
            self.account.mapped(grant);
        }
    }
}

/// **A seat whose record the device's room refuses before it is allocated** (ADR-0069 step 2a: the device's ledger
/// holds every request to `MemAvailable` less the resident reserve and every unbacked promise, `RoomRule::BeforeMap`):
/// the device cannot give the record, so the budget is told as a refused map is (a refused make's grant given back,
/// then the same shrink) with nothing granted
/// ([`Account::refused_for_room`]), and `P_effective` falls to what the device can give; where the operating system
/// does not say, nothing shrinks.
fn refuse_room(backend: &CpuBackend, account: &Arc<Account>) {
    let told = format!("{ROOM} does not hold a seat's record beside every unbacked promise");
    let told = told.as_str();
    match backend.device_room() {
        Some(device_free) => {
            let before = account.pool_shrunk();
            account.refused_for_room(device_free);
            name_the_shrink(account, before, told);
        }
        None => crate::plugin::note_refusal(&format_args!(
            "{told}; the operating system does not say what the device can still give, so the device's one byte \
             budget is not shrunk"
        )),
    }
}

/// Names what the budget was just told on stderr, where `P_effective` fell from `before`, and in the device's group 39
/// record.
fn name_the_shrink(account: &Account, before: u64, told: &str) {
    let report = account.report();
    if account.pool_shrunk() != before {
        eprintln!("tenta-backend-cpu one_budget {report}");
    }
    crate::plugin::note_refusal(&format_args!("{told}: {report}"));
}

/// **The device's budget takes back what refused seats took from `P_effective`** ([`Account::recovered`], the
/// Apple GPU's `SeatPool::recover`), up to what the host can give now, before a record or a promise's raise is
/// asked; the ledger is read only while the budget is shrunk.
fn recover(backend: &CpuBackend, account: &Account) {
    if account.pool_shrunk() == 0 {
        return;
    }
    // an operating system that does not say what the device can give recovers nothing
    let Some(device_free) = backend.device_room() else {
        return;
    };
    account.recovered(device_free);
    if account.pool_shrunk() == 0 {
        eprintln!("tenta-backend-cpu one_budget {}", account.report());
    }
}

impl Drop for HeldGrant {
    fn drop(&mut self) {
        if let Some(grant) = self.grant.take() {
            self.account.cancelled(grant);
        }
    }
}

/// **Holds a one-budget begin to a model that can serve one request out of `P`** (the memory contract's C2.2; as the
/// text encoders hold their running requests' caches to `P`): the begin reserves no seat, so `P` itself must hold one
/// seat's record (`record`: what one made seat draws from `P`; a Whisper load's encoder planes are its model's,
/// reserved in the ledger with the model and never a record of `P`), or the server would start and answer nothing. `UNSUPPORTED` naming both figures where it does not; nothing under every other pool kind.
pub(crate) fn admit_one_seat(
    profile: &str,
    policy: &WorkspacePolicyRepr,
    record: u64,
) -> Result<(), CpuResidentError> {
    let Some(p) = crate::placement::one_budget(policy) else {
        return Ok(());
    };
    // `P` as the device's budget holds it: whole granules
    let held = p / granule() * granule();
    if record > held {
        return Err(CpuResidentError::unsupported(format!(
            "{profile} on the CPU: one seat's record, {record} bytes, exceeds the one byte budget P = {p} bytes \
                 ({held} in whole pages) every seat is drawn from, so no request could be served; nothing was loaded"
        )));
    }
    Ok(())
}

/// **The cap the load's plan puts on its account of the device's budget** (ABI 52, `pool-accounting`'s `parameters[1]`:
/// the model's `@budget`), zero for none.
fn account_cap(row: &CpuResidentLoad) -> u64 {
    row.precision
        .as_ref()
        .map_or(0, |precision| precision.account_cap)
}

/// **Holds a model's `@budget` to a model that can serve one request under it** (ABI 52, ADR-0050 amendment of
/// 2026-11-16; the rule [`admit_one_seat`] holds `P` to, applied to the cap): the cap, in whole pages as the account holds
/// it, must hold the records the workspace mapped at its begin (a text encoder's running requests' caches) and one seat's
/// record ([`CpuResidentLoad::one_seat_record`]), or the server would start and answer nothing. `UNSUPPORTED` naming the
/// figures where it does not; nothing for no cap. A cap is reached only through `pool-accounting`, which the workspace's
/// pool kind must be `POOL_ONE_BUDGET` to take (`placement::accounting_is_the_workspaces`), so a capped load always has
/// an account.
///
/// # Errors
///
/// `UNSUPPORTED` for a cap short of those records; `INVALID` for a capped load with no account or figures that overflow.
pub(crate) fn admit_account_cap(
    row: &CpuResidentLoad,
    cap: u64,
    tiered: bool,
) -> Result<(), CpuResidentError> {
    if cap == 0 {
        return Ok(());
    }
    let account = row
        .budget_account
        .as_ref()
        .ok_or_else(|| invalid("a capped load holds no account of the device's one byte budget"))?;
    let held = cap / granule() * granule();
    // the records it mapped, and those its begin was granted and its seal has not mapped yet
    let fixed = account
        .own_mapped()
        .saturating_add(row.loading_records.as_ref().map_or(0, HeldGrant::bytes));
    // (under a plan that names the key/value disk store, the seat at the tier's floor: `served_seat_record`)
    let record = row.served_seat_record(tiered)?;
    let needed = fixed
        .checked_add(record)
        .ok_or_else(|| invalid("a capped load's records overflow"))?;
    if needed > held {
        return Err(CpuResidentError::unsupported(format!(
            "the model's @budget caps its account of the CPU device's one byte budget at {cap} bytes ({held} in \
                 whole pages), and it holds {fixed} bytes of records from its begin and one seat's record is {record} \
                 bytes, so no request could be served under it; nothing was changed"
        )));
    }
    Ok(())
}

/// **Caps the load's account of the device's budget at its plan's `@budget`** (ABI 52; at the seal, as NVIDIA caps its
/// account): held to [`admit_account_cap`] again, then [`Account::cap`], so every record the model takes after it (its
/// seats, their promises' holds) stays under the cap whatever the device's budget leaves free; a cap is a ceiling, not a
/// reservation, so the bytes under it that the model has not mapped stay any workspace's. Nothing for a load without a cap.
///
/// # Errors
///
/// As [`admit_account_cap`], with nothing changed.
pub(crate) fn cap_account(row: &CpuResidentLoad) -> Result<(), CpuResidentError> {
    let cap = account_cap(row);
    let tiered = row
        .precision
        .as_ref()
        .is_some_and(|precision| precision.disk_bytes > 0);
    admit_account_cap(row, cap, tiered)?;
    if cap > 0
        && let Some(account) = row.budget_account.as_ref()
    {
        account.cap(cap);
    }
    Ok(())
}

/// **Joins the CPU device's one byte budget** (ABI 50, the memory plan's A12): under `POOL_ONE_BUDGET`
/// an account of [`CpuBackend::device_budget`] with the policy's `P`, and the `fixed` bytes of records the
/// workspace holds from its begin (a text encoder's running requests' caches): granted now where they fit (a grant
/// the load keeps, pending, until its seal maps it, [`CpuResidentLoad::loading_records`]), or all of them deferred
/// where they fit only once other workspaces' idle seats go back, which the begin does with [`map_deferred`] once it
/// can no longer be refused. `None` under every other pool kind. The begin that joins calls [`sweep_shared`] once its
/// row is in, so a begin refused later changes no other workspace.
///
/// # Errors
///
/// `INVALID` naming both figures where the device's budget holds another `P` (the host writes one `P`
/// a device), `BUSY` naming the shortfall where the device's budget, beside the other workspaces' idle seats, or the
/// device's room no longer holds the fixed records; nothing is taken either way.
pub(crate) fn join_device_budget(
    backend: &mut CpuBackend,
    policy: &WorkspacePolicyRepr,
    fixed: u64,
) -> Result<Option<Joined>, CpuResidentError> {
    let Some(p) = crate::placement::one_budget(policy) else {
        return Ok(None);
    };
    let account = Arc::new(
        backend
            .device_budget()
            .account(p, granule())
            .map_err(|mismatch| CpuResidentError::invalid(mismatch.to_string()))?,
    );
    if fixed > 0 {
        // what refused seats took from `P_effective` comes back first, and what other pools owe, so the records read the
        // budget now
        recover(backend, &account);
        collect_owed_give_backs(backend);
        // a begin's account carries no cap yet (the seal puts the plan's on it, [`cap_account`])
        let free = grantable(&account, 0, 0);
        if free < fixed {
            // the idle seats other workspaces keep mapped may make the room, but only once the begin cannot be refused
            // any more ([`map_deferred`]); where even they cannot, nothing is freed and the begin is refused
            let idle = reclaimable(backend, u64::MAX, Ask::Records).records;
            if free.saturating_add(idle) < fixed {
                return Err(CpuResidentError::busy(format!(
                    "the CPU device's one byte budget leaves {free} bytes beside its other workspaces, {idle} more in \
                     their idle seats, and this workspace's records need {fixed}"
                )));
            }
            return Ok(Some(Joined {
                account,
                granted: None,
                deferred: fixed,
            }));
        }
        // `P` holds them; where the device's room does not but would once other workspaces' idle seats give their
        // unbacked parts back, they are deferred to [`map_deferred`]'s give-back (which frees what both need, once the
        // begin can no longer be refused); where even that would not hold them, nothing is freed and the begin is refused
        if !room_after(backend, fixed, Freed::default()) {
            let freeable = reclaimable(backend, u64::MAX, Ask::Records);
            if !room_after(backend, fixed, freeable) {
                return Err(CpuResidentError::busy(format!(
                    "{ROOM} leaves {} bytes beside every \
                     unbacked promise, {} more once other workspaces' idle seats go back, and this workspace's records \
                     need {fixed}",
                    backend.room_now(),
                    freeable.promised
                )));
            }
            return Ok(Some(Joined {
                account,
                granted: None,
                deferred: fixed,
            }));
        }
        let granted = HeldGrant::request(&account, fixed).map_err(|short| records_short(&short))?;
        return Ok(Some(Joined {
            account,
            granted: Some(granted),
            deferred: 0,
        }));
    }
    Ok(Some(Joined {
        account,
        granted: None,
        deferred: 0,
    }))
}

/// **A workspace joined to the device's one byte budget** ([`join_device_budget`]): its account, the records granted
/// at once (pending until the seal maps them), and the records deferred to [`map_deferred`].
#[derive(Debug)]
pub(crate) struct Joined {
    pub account: Arc<Account>,
    pub granted: Option<HeldGrant>,
    pub deferred: u64,
}

/// **The device's room, as every refusal for want of it names it.** The word `memory` is what the shared classifier
/// reads the group 39 code off, so a room refusal records memory and the host waits for room.
pub(crate) const ROOM: &str =
    "the CPU device's room in memory (MemAvailable less the resident reserve)";

/// **Why a workspace's fixed records were not granted**: the device's budget beside its other workspaces, or the
/// device's room (`MemAvailable` less the resident reserve) beside every unbacked promise.
pub(crate) fn records_short(short: &Shortfall) -> CpuResidentError {
    if short.why == tenta_cache::one_budget::ShortOf::Room {
        CpuResidentError::busy(format!(
            "{ROOM} leaves {} bytes beside every unbacked \
             promise and this workspace's records need {}",
            short.free, short.asked
        ))
    } else {
        CpuResidentError::busy(format!(
            "the CPU device's one byte budget leaves {} bytes beside its other workspaces and this workspace's \
             records need {}",
            short.free, short.asked
        ))
    }
}

/// **Grants a joining begin's fixed records once it can no longer be refused** ([`join_device_budget`] answered them
/// deferred: they fit only with other workspaces' idle seats given back): the idle seats the records need go back
/// ([`give_back_idle`]) and the records are granted, pending until the seal maps them. Nothing else of the device moves
/// in between (one lock holds the whole begin), so the records fit; `BUSY` with nothing freed where they would not.
pub(crate) fn map_deferred(
    backend: &mut CpuBackend,
    account: &Arc<Account>,
    fixed: u64,
) -> Result<Option<HeldGrant>, CpuResidentError> {
    if fixed == 0 {
        return Ok(None);
    }
    // **the device's room first**, beside every unbacked promise and what the idle seats' give-back would free of them:
    // a begin the room will refuse changes no other workspace
    let freeable = reclaimable(backend, u64::MAX, Ask::Records);
    if !room_after(backend, fixed, freeable) {
        return Err(CpuResidentError::busy(format!(
            "{ROOM} leaves {} bytes beside every unbacked \
             promise, {} more once other workspaces' idle seats go back, and this workspace's records need {fixed}",
            backend.room_now(),
            freeable.promised
        )));
    }
    // the give-back frees what `P` and the room both need, or nothing
    let givers = give_back_idle(backend, u64::MAX, Ask::Records, |backend, freed| {
        grantable(account, 0, freed.records) >= fixed && room_after(backend, fixed, freed)
    })
    .ok_or_else(|| {
        CpuResidentError::busy(format!(
            "the CPU device's one byte budget leaves {} bytes beside its other workspaces and their idle seats, and \
             this workspace's records need {fixed}",
            grantable(account, 0, 0)
        ))
    })?;
    let granted = HeldGrant::request(account, fixed);
    givers.settle(backend);
    granted.map(Some).map_err(|short| records_short(&short))
}

/// **Lets every one-budget workspace's empty made seats give their records back once the device's
/// budget is shared** ([`trim`]; called by the begin that made it shared, after its row is in): seats
/// made while a workspace was alone are no other model's room otherwise, and the host takes back only
/// idle seats that hold blocks. Each workspace keeps its last made seat mapped (the hysteresis of [`trim`]);
/// another workspace's shortfall takes it back ([`give_back_idle`]).
pub(crate) fn sweep_shared(backend: &mut CpuBackend) {
    let loads: Vec<(u64, usize)> = backend
        .residents()
        .loads
        .iter()
        .filter(|(_, row)| shares_device(row))
        .map(|(load, row)| (*load, row.acquired.len()))
        .collect();
    for (load, slots) in loads {
        for slot in 0..slots {
            let _ = trim(backend, load, slot);
        }
        // and the spares kept while it was alone, past the one the hysteresis keeps
        let _ = trim_spares(backend, load);
        // promises made while the workspace was alone are held now, in `P`
        settle(backend, load);
    }
}

/// **States the bytes this load's promises may still map** ([`Account::hold_ahead`]): the records the
/// seats promised blocks and not made yet will take when a word makes them, beyond the records the
/// made seats hold, so no other workspace of the device maps them first. Nothing for a load without an
/// account.
fn restate_hold(row: &CpuResidentLoad) -> Result<(), Shortfall> {
    let Some(account) = row.budget_account.as_ref() else {
        return Ok(());
    };
    let Some(charge) = charge_of(row).filter(|_| on_demand(row)) else {
        return account.hold_ahead(0);
    };
    debug_assert!(
        charge.reserve.is_multiple_of(granule()),
        "a seat's charge is whole pages"
    );
    // every promised seat not made yet takes a record when a word makes it, a spare's where one stands
    account.hold_ahead(promise_hold(row, &charge, promised_past_spares(row)))
}

/// **What `seats` promised seats not made yet hold in `P`** (ADR-0067: a promise is a promise; the review of
/// 1d5006fae, Medium 1): what their makes can ask, so no promised seat is refused at its make. Where the load's pool
/// charges its extents to the account, each seat's own part and the extents their windows need backed now, the partial
/// extent included: the shared pool's rule, free blocks below the table's limit first
/// ([`crate::kv_arena::CpuKvArenas::backing_for_blocks`]); otherwise a record each. A settle restates it to what the
/// promises still need: a seat nobody promised that takes free blocks the promises counted is charged the extents it
/// moves past them ([`unpromised_ask`]) and the hold raised to cover them before it is allocated.
fn promise_hold(row: &CpuResidentLoad, charge: &SeatCharge, seats: u64) -> u64 {
    match row.kv_pool.as_ref().filter(|_| charge.kv > 0) {
        // (and the card blocks the table's own promises still map, over a pool whose store is the disk tier:
        // [`hold_tier_promise`])
        Some(pool) => seats.saturating_mul(charge.own()).saturating_add(
            pool.backing_for_blocks(
                seats
                    .saturating_mul(pool.record_blocks() as u64)
                    .saturating_add(pool.promised_card_unmapped() as u64),
            ),
        ),
        None => seats.saturating_mul(charge.reserve),
    }
}

/// **What the load's promised seats not made yet hold once records holding `released` blocks are released and the
/// give-back unmaps what no block needs** ([`promise_hold`] over
/// [`crate::kv_arena::CpuKvArenas::backing_after_releasing`]; `released` zero is the hold as the pool stands): a
/// give-back whose unmap takes free blocks the promises counted raises it (the review of ace4026af, its High). Zero
/// for a load whose seats are made at its seal.
fn promises_hold_after(row: &CpuResidentLoad, released: usize) -> u64 {
    let Some(charge) = charge_of(row).filter(|_| on_demand(row)) else {
        return 0;
    };
    let promised = promised_past_spares(row);
    match row.kv_pool.as_ref().filter(|_| charge.kv > 0) {
        Some(pool) => promised.saturating_mul(charge.own()).saturating_add(
            pool.backing_after_releasing(
                promised
                    .saturating_mul(pool.record_blocks() as u64)
                    .saturating_add(pool.promised_card_unmapped() as u64),
                released,
            ),
        ),
        None => promised.saturating_mul(charge.reserve),
    }
}

/// **A load's promise hold before something may unmap its pool's extents** ([`unmap_keeping_promises`]): the one rule
/// of the reviews of ace4026af and 3237188c8 (their Highs) for every road that unmaps (a give-back owed or collected, a
/// spill's commit, a make refused, a record given back to another model's ask): an unmap that takes free blocks the
/// load's promises counted raises what they need, and the load's hold is raised by that rise in the same step, before
/// anything else counts the bytes (the unmap freed at least as much).
pub(crate) struct UnmapMark(u64);

impl UnmapMark {
    /// The load's promise hold as its pool stands now.
    pub(crate) fn of(row: &CpuResidentLoad) -> Self {
        Self(promises_hold_after(row, 0))
    }

    /// **Raises the load's hold by what its promises' need rose since the mark**, nothing where it did not: the bytes
    /// the load just unmapped and nobody claimed since are held again without asking the device's room
    /// (`Account::hold_ahead_after_unmap`, ruling (b) of 2026-11-23: an arena's pages go back lazily, so the live room
    /// may not show them yet).
    ///
    /// # Errors
    /// The ledger's shortfall where the device's budget, the cap or (past the unclaimed bytes) the room no longer gives
    /// the rise.
    pub(crate) fn keep(self, row: &CpuResidentLoad) -> Result<(), Shortfall> {
        let rise = promises_hold_after(row, 0).saturating_sub(self.0);
        match row.budget_account.as_ref() {
            // a zero rise states the same hold, which ends the unmap's exemption (the review of 96d17b335, Medium 3)
            Some(account) => {
                account.hold_ahead_after_unmap(account.held_ahead().saturating_add(rise))
            }
            _ => Ok(()),
        }
    }
}

/// **Runs `unmap` on `row`'s pool and keeps its promises' hold whole** ([`UnmapMark`]); a rise the ledger refuses is
/// named on stderr (the unmap freed at least as much, so it is an invariant broken, never a promise given up silently).
pub(crate) fn unmap_keeping_promises<R>(row: &CpuResidentLoad, unmap: impl FnOnce() -> R) -> R {
    let mark = UnmapMark::of(row);
    let answer = unmap();
    if let Err(short) = mark.keep(row) {
        eprintln!("tenta-backend-cpu kv_unmap_promise_raise refused={short:?}");
    }
    answer
}

#[cfg(test)]
thread_local! {
    static REFUSED_MAKE_HOLDS_FOR_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Tests: the refused-make holds the ledger refused on this thread so far (each also named on stderr).
#[cfg(test)]
pub(crate) fn refused_make_holds_for_test() -> usize {
    REFUSED_MAKE_HOLDS_FOR_TEST.with(std::cell::Cell::get)
}

/// **Sets the load's hold to its promises' exact need once a refused make or growth unmapped its extents** (asked before
/// a shrink and stated again once the grant is gone; a growth's undo, [`map_keeping_promises`]) (the review of
/// 3237188c8's Medium (a)): the make's grant is gone (its draw back on the hold) and the extents it mapped unmapped, so
/// neither a mark taken with them mapped nor the undrawn grant may leave more held than the promises need. Set, not
/// added, through `Account::hold_ahead_after_unmap` (the unmapped bytes nobody claimed since are not asked of the room);
/// a refusal is named on stderr. Nothing for a load without an account.
fn hold_exactly_after_refused_make(row: &CpuResidentLoad) {
    let Some(account) = row.budget_account.as_ref() else {
        return;
    };
    if let Err(short) = account.hold_ahead_after_unmap(promises_hold_after(row, 0)) {
        #[cfg(test)]
        REFUSED_MAKE_HOLDS_FOR_TEST.with(|count| count.set(count.get() + 1));
        eprintln!("tenta-backend-cpu kv_refused_make_hold refused={short:?}");
    }
}

/// **What a seat nobody promised asks beside every hold for a make of `blocks` blocks** (the shared rule's marginal,
/// ruling (a) of 2026-11-23): its own part and the extents those blocks add to what the promised seats not made yet
/// need, so the promises keep their blocks whatever it takes first; a record where the pool charges no extents.
fn unpromised_ask(row: &CpuResidentLoad, charge: &SeatCharge, blocks: usize) -> u64 {
    let promised = promised_past_spares(row);
    match row.kv_pool.as_ref().filter(|_| charge.kv > 0) {
        Some(pool) => {
            let windows = promised.saturating_mul(pool.record_blocks() as u64);
            charge.own().saturating_add(
                pool.backing_for_blocks(windows.saturating_add(blocks as u64))
                    .saturating_sub(pool.backing_for_blocks(windows)),
            )
        }
        None => charge.reserve,
    }
}

/// **States again the promise hold of the load whose pool is `kv`** (the shared room road's `hold_promised_records`,
/// `kv_tier::CpuRoomHost`): [`restate_hold`] for the load that holds the pool, nothing for a pool no load holds.
///
/// # Errors
/// The ledger's shortfall where the device's budget, the cap or the room does not give the hold.
pub(crate) fn restate_promises(
    backend: &CpuBackend,
    kv: &crate::kv_arena::CpuKvArenas,
) -> Result<(), Shortfall> {
    let row = backend.residents().loads.values().find(|row| {
        row.kv_pool
            .as_ref()
            .is_some_and(|pool| std::ptr::eq(&**pool, kv))
    });
    row.map_or(Ok(()), restate_hold)
}

/// **Whether a growth short of `P` may take records from elsewhere first** ([`map_keeping_promises`]): a step's or a
/// promise's growth frees its load's spares that serve no promise and asks other workspaces' idle seats; a trim's growth
/// of a spare asks nothing of anybody (the review of d7c43a871, Medium 2: no trade of records between models with no
/// promise behind it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Gives {
    /// It may free and give back first.
    First,
    /// It answers its shortage with nothing given.
    Nothing,
}

/// **One claimed seat's growth before its step** ([`grow_claimed`]): its record, the position the step writes from and
/// the position it reaches, and the positions the seat is promised (zero for none), which the room road reads over a
/// pool with a disk tier ([`make_card_room`]). `held` is what the seat holds now, where its next write lands whatever
/// the word names (a step is admitted only where its seat's cache ends): the base the write's word is asked with
/// ([`make_writes_ready`]).
pub(crate) struct Growth<'r> {
    pub(crate) record: &'r mut crate::kv_arena::KvRecord,
    pub(crate) held: usize,
    pub(crate) position: usize,
    pub(crate) reach: usize,
    pub(crate) promise: usize,
}

/// **The positions seat `slot` of `row` is promised** (its promise is kept in blocks of
/// [`crate::placement::CPU_CACHE_BLOCK_POSITIONS`]), as the shared pool's `granted` states a promise.
pub(crate) fn promised_positions(row: &CpuResidentLoad, slot: usize) -> usize {
    row.promises
        .get(slot)
        .copied()
        .unwrap_or(0)
        .saturating_mul(crate::placement::CPU_CACHE_BLOCK_POSITIONS)
}

/// **Grows every claimed seat of `load` to what its step reaches, all or none** (ADR-0069 step 4, block-by-block growth;
/// the coordinator's ruling Q1 of 2026-11-23): each record past what it maps grows by [`map_keeping_promises`] (its
/// whole window at most, the step's own check refusing a reach past it), and a refusal cuts every seat this call grew
/// back to what it mapped, the load's hold set to its promises' exact need, and answers the refusal: the step is `BUSY`
/// with no effect, the host waiting or preempting at its round boundary. Growth changes no kernel and no bit: a row
/// reads its blocks wherever they lie.
///
/// **The write's word first, then the room** (ADR-0069's amendment of 2026-11-25, the order of AMD's
/// `room_for_pass`): over a pool with a disk tier every seat's blocks from where it writes are made the card's before
/// anything grows ([`make_writes_ready`]).
///
/// # Errors
/// The growth's MEMORY shortage (`records-short bytes=<N> need=state`, or the room road's `pool_room_short`); the
/// write's word's wait or refusal.
pub(crate) fn grow_claimed(
    backend: &mut CpuBackend,
    load: u64,
    seats: &mut [Growth<'_>],
    gives: Gives,
) -> Result<(), CpuResidentError> {
    make_writes_ready(backend, load, seats)?;
    let mut grown: Vec<(usize, usize)> = Vec::new();
    // what the step tells the room road of its members (they are claimed, so the load's row no longer names them)
    let writes: Vec<(usize, usize)> = seats
        .iter()
        .map(|growth| (growth.record.region(), growth.position))
        .collect();
    let members: Vec<(usize, usize)> = seats
        .iter()
        .map(|growth| (growth.record.region(), growth.promise))
        .collect();
    fill_ahead_of_need(backend, load, &members)?;
    for index in 0..seats.len() {
        let growth = &mut seats[index];
        let reach = growth.reach.min(growth.record.pool().capacity());
        let before = growth.record.mapped();
        if reach <= before {
            continue;
        }
        let facts = (growth.position, (writes.as_slice(), members.as_slice()));
        if let Err(refused) =
            map_keeping_promises(backend, load, growth.record, reach, gives, facts)
        {
            for (at, before) in grown.into_iter().rev() {
                let record = &mut *seats[at].record;
                let pool = Arc::clone(record.pool());
                if let Err(error) = pool.shrink(record, before) {
                    eprintln!("tenta-backend-cpu kv_growth_undo refused={error}");
                }
            }
            if let Some(row) = backend.residents().loads.get(&load) {
                hold_exactly_after_refused_make(row);
            }
            return Err(refused);
        }
        grown.push((index, before));
    }
    Ok(())
}

/// **Makes the blocks each claimed seat's step writes the card's, over a pool with a disk tier** (ADR-0069's amendment
/// of 2026-11-25, decision 2; the shared `SeatPool::write_ready_before_step` through [`crate::kv_tier::CpuKvTier::write_ready`]):
/// a seat that rewinds is cut by its truncate word to what it keeps (`DenseSeat::truncate` moves its count alone), and
/// its record still holds the blocks past that, some of them on the tier since the seat sat idle. Before its step, the
/// blocks at or past its base are cut (**once, on the word's `Cut` alone**: a cut repeated would void the fill), the
/// arena's cut for a write leaving its extents backed for the fill ([`crate::kv_arena::CpuKvArenas::cut_for_write`]), and
/// the block the base lies inside fills back, landed in the word. A seat that cannot rewind holds nothing past its
/// base and its base's block is its newest, so it is answered from one read of the table; a load with no tier asks
/// nothing.
///
/// # Errors
/// The shared word's; `BUSY` `a step is in flight: a-transfer-in-flight` where the fill did not land in the word
/// (nothing of the step has run); a seat still holding blocks below the card after its cut, by name.
fn make_writes_ready(
    backend: &mut CpuBackend,
    load: u64,
    seats: &mut [Growth<'_>],
) -> Result<(), CpuResidentError> {
    use tenta_pool_runtime::StepWrite;
    if backend
        .residents()
        .loads
        .get(&load)
        .is_none_or(|row| row.kv_tier.is_none())
    {
        return Ok(());
    }
    let before = backed_extents_of(backend, load);
    let mut ready = Ok(());
    for growth in seats.iter_mut() {
        let (region, base) = (growth.record.region(), growth.held);
        ready = make_write_ready(growth.record, || {
            with_tier(backend, load, |tier, backend| {
                tier.write_ready(backend, region, base)
            })
            .unwrap_or(Ok(StepWrite::Ready))
        });
        if ready.is_err() {
            break;
        }
    }
    // (the hold is stated again whatever the word answered: a fill that backed an extent and then did not land left
    // the extent backed, and the next ask reads it as backed before)
    let held = hold_after_backing(backend, load, before);
    ready.and(held)
}

/// The extents `load`'s key/value pool has backed, zero for a load with none.
fn backed_extents_of(backend: &CpuBackend, load: u64) -> usize {
    backend
        .residents()
        .loads
        .get(&load)
        .and_then(|row| row.kv_pool.as_ref())
        .map_or(0, |pool| pool.backed_extents())
}

/// **A fill that backed an extent states the load's hold again** (the review of 03576e10d, its first Medium: the
/// extent's grant is drawn from the hold as every request's is, and a step that then maps nothing new would leave
/// the hold under the promises' need until some later growth): the growth's own restatement, and its shortage.
/// `before` is [`backed_extents_of`] read before the fill.
fn hold_after_backing(
    backend: &CpuBackend,
    load: u64,
    before: usize,
) -> Result<(), CpuResidentError> {
    if backed_extents_of(backend, load) > before
        && let Some(row) = backend.residents().loads.get(&load)
        && let Some(account) = row.budget_account.as_ref()
        && let Err(short) = account.hold_ahead(promises_hold_after(row, 0))
    {
        return Err(growth_short(short.asked.saturating_sub(short.free)));
    }
    Ok(())
}

/// **The fill-back before a step, over a pool with a disk tier** ([`crate::kv_tier::CpuKvTier::fill_ahead`], the
/// shared `SeatPool::fill_ahead`): the promised seats' blocks on the tier come back to the card where it has room
/// past its free-room mark and past what the promises still map. **The fill is not the step's need and can still
/// stop it**: it lands in the word as the tier's every job, so one that does not land in time answers the step's
/// ordinary `BUSY`, and a queue or a table that refuses it refuses the step (the review of this change, a Medium). Asked after the write's word
/// ([`make_writes_ready`]: a seat's cut gives its tier blocks past its base back first) and before the growth,
/// which finds its promise's card blocks left free. `members` are the step's seats with their promises, the load's
/// row naming every other ([`room_facts`]). A load with no tier asks nothing.
///
/// # Errors
/// The shared road's; `BUSY` `a step is in flight: a-transfer-in-flight` where the fill did not land in the word.
fn fill_ahead_of_need(
    backend: &mut CpuBackend,
    load: u64,
    members: &[(usize, usize)],
) -> Result<(), CpuResidentError> {
    let Some(row) = backend.residents().loads.get(&load) else {
        return Ok(());
    };
    if row.kv_tier.is_none() {
        return Ok(());
    }
    let (mut granted, _) = room_facts(row);
    granted.extend_from_slice(members);
    let before = backed_extents_of(backend, load);
    let filled = with_tier(backend, load, |tier, backend| {
        tier.fill_ahead(backend, &granted)
    })
    .unwrap_or(Ok(0));
    // (stated again whatever the fill answered, as [`make_writes_ready`]'s)
    let held = hold_after_backing(backend, load, before);
    filled.and(held)
}

/// **One seat's turn of [`make_writes_ready`]**: `ask` is the write's word for the record's region at its step's
/// base. The cut runs on the word's `Cut` alone and once, the word is asked again, and the record reads its row
/// before anything counts its blocks (the fill's commit renamed one).
///
/// # Errors
/// As [`make_writes_ready`].
pub(crate) fn make_write_ready(
    record: &mut crate::kv_arena::KvRecord,
    mut ask: impl FnMut() -> Result<tenta_pool_runtime::StepWrite, CpuResidentError>,
) -> Result<(), CpuResidentError> {
    use tenta_pool_runtime::StepWrite;
    let mut answer = ask()?;
    if let StepWrite::Cut { to, .. } = answer {
        let pool = Arc::clone(record.pool());
        pool.cut_for_write(record, to)
            .map_err(|error| invalid(&error.to_string()))?;
        answer = ask()?;
    }
    match answer {
        StepWrite::Ready => {}
        StepWrite::InFlight => return Err(CpuResidentError::transfer_in_flight()),
        StepWrite::Cut { to, past } => {
            return Err(invalid(&format!(
                "a seat cut to {to} for its step still holds {past} blocks below the card from there"
            )));
        }
    }
    record
        .refresh()
        .map_err(|error| invalid(&error.to_string()))
}

/// **Lends the load's key/value disk tier out of its row for one road** (the road reads the backend) and puts it back
/// whatever it answers, a panic included; `None` and nothing asked for a load without one.
fn with_tier<R>(
    backend: &mut CpuBackend,
    load: u64,
    road: impl FnOnce(&mut crate::kv_tier::CpuKvTier, &CpuBackend) -> R,
) -> Option<R> {
    let mut tier = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .and_then(|row| row.kv_tier.take())?;
    let answer =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| road(&mut tier, backend)));
    if let Some(row) = backend.residents_mut().loads.get_mut(&load) {
        row.kv_tier = Some(tier);
    }
    Some(answer.unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
}

/// **Grows the home seat `slot` of `load` through `reach`** (an unpark's or an attach's copy written into it, a spare made
/// whole): the seat is claimed for its growth ([`grow_claimed`], its MEMORY shortage answered) and put back whatever it
/// answers. A seat with no key/value record grows nothing.
///
/// # Errors
/// The growth's shortage; `BUSY` for a seat a word holds.
pub(crate) fn grow_home(
    backend: &mut CpuBackend,
    load: u64,
    slot: usize,
    reach: usize,
    gives: Gives,
) -> Result<(), CpuResidentError> {
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the load"))?;
    if row.claimed.get(slot).copied().unwrap_or(true) {
        return Err(CpuResidentError::busy("the seat is in use"));
    }
    let promise = promised_positions(row, slot);
    let Some(mut seat) = take_made(row, slot) else {
        return Ok(());
    };
    row.claimed[slot] = true;
    let position = match &seat {
        Made::Hybrid(seat) => seat.held,
        Made::Dense(seat) => seat.positions(),
        Made::Speech(_) => 0,
    };
    let record = match &mut seat {
        Made::Hybrid(seat) => Some(&mut seat.kv),
        Made::Dense(seat) => Some(seat.kv_mut()),
        Made::Speech(_) => None,
    };
    // (a home seat writes nothing below what it holds: an unpark's or an attach's copy starts at zero in an empty seat)
    let grown = record.map_or(Ok(()), |record| {
        let growth = Growth {
            record,
            held: position,
            position,
            reach,
            promise,
        };
        grow_claimed(backend, load, &mut [growth], gives)
    });
    if let Some(row) = backend.residents_mut().loads.get_mut(&load) {
        put_made(row, slot, seat);
        row.claimed[slot] = false;
    }
    grown
}

/// **What a growth's step tells the room road** ([`make_card_room`]): each member's region and the position it writes
/// from, and each member's region and its promise (positions, zero for none).
type StepFacts<'s> = (&'s [(usize, usize)], &'s [(usize, usize)]);

/// **Grows `record` through `reach` and keeps the load's promises whole** (ruling Q1 of 2026-11-23, the mirror of
/// [`unmap_keeping_promises`]): **it spills nothing** (the coordinator's ruling of 2026-11-23 on the second High of
/// 74e53aeef's review: the CPU has no road that fills a spilled block back before a write below it, so a growth never
/// asks the shared spill road, and over a pool with a store it is the same growth into free and backed blocks, its
/// shortage answered at once); the record grows (`CpuKvArenas::grow`: its extents' grants drawn
/// from the load's hold first, as every request draws), and the hold is stated again to the promises' exact need
/// ([`promises_hold_after`]). A made seat's growth is held by nobody: where the growth or that restatement is refused,
/// the growth is unmapped whole (`CpuKvArenas::shrink`), the hold set to the exact need again through
/// `Account::hold_ahead_after_unmap` (the bytes the undo just unmapped are not asked of the room, so the undo is never
/// refused by it). Before it answers short it asks what a make asks: the owed give-backs collected and other
/// workspaces' idle seats given back ([`give_back_idle`]), then the growth once more; still short, the step answers the
/// MEMORY shortage `records-short bytes=<N> need=state`, `N` what the restatement was short, or what the growth asked
/// of `P` where its backing was refused.
fn map_keeping_promises(
    backend: &mut CpuBackend,
    load: u64,
    record: &mut crate::kv_arena::KvRecord,
    reach: usize,
    gives: Gives,
    (position, step): (usize, StepFacts<'_>),
) -> Result<(), CpuResidentError> {
    let pool = Arc::clone(record.pool());
    let before = record.mapped();
    let wanted = reach
        .div_ceil(crate::placement::CPU_CACHE_BLOCK_POSITIONS)
        .saturating_sub(record.blocks().len());
    let asked = pool.backing_for_blocks(wanted as u64);
    let Err(mut short) = grow_once(backend, load, record, reach, before, asked) else {
        return Ok(());
    };
    if gives == Gives::Nothing {
        // (a trim's growth of a spare: optional, no step's answer, so nothing of it goes to stderr)
        return Err(growth_short(short.bytes));
    }
    // **the load's own spares that serve no promise go back first** (the review of 74e53aeef, Medium 1: a whole spare
    // held its window while a seat of its own load was answered short), its promises kept whole by the one rule of
    // every unmap, and the growth asked once more
    let own: Vec<u32> = backend
        .residents()
        .loads
        .get(&load)
        .map_or_else(Vec::new, |row| {
            row.spare_seats
                .keys()
                .copied()
                .skip(serving_spares(row))
                .collect()
        });
    if !own.is_empty() {
        for spare in own {
            let mark = backend.residents().loads.get(&load).map(UnmapMark::of);
            // (a refund the ledger refuses leaves the spare as it was: the growth goes on to the shortage's sentence,
            // the refusal on stderr; the review of d7c43a871, Medium 3)
            if let Err(error) = free_spare(backend, load, spare) {
                eprintln!("tenta-backend-cpu kv_growth_spare_free refused={error}");
                break;
            }
            if let (Some(mark), Some(row)) = (mark, backend.residents().loads.get(&load))
                && let Err(short) = mark.keep(row)
            {
                eprintln!("tenta-backend-cpu kv_unmap_promise_raise refused={short:?}");
            }
        }
        // the latest figures decide what follows (the review of d7c43a871, Medium 1)
        match grow_once(backend, load, record, reach, before, asked) {
            Ok(()) => return Ok(()),
            Err(latest) => short = latest,
        }
    }
    // **over a pool with a disk tier, blocks move to the tier before another workspace is asked** (ADR-0069 B3; the
    // shared ladder: a live seat is spilled before another model's idle seat is asked): the shared room road spills the
    // idle seats' written blocks, then this seat's own oldest below the block its step writes, then the other live
    // seats', each below its keep tail, and the growth is asked once more on the card blocks they left. A road that is
    // itself short changes nothing here (the growth goes on to the give-back and its own sentence); any other refusal
    // of it (a copy that failed, a tier lost) is the word's
    match make_card_room(backend, load, record.region(), position, reach, step) {
        Ok(true) => match grow_once(backend, load, record, reach, before, asked) {
            Ok(()) => return Ok(()),
            Err(latest) => short = latest,
        },
        Ok(false) => {}
        Err(refused) if crate::pool_device::cpu_ordinary_busy(&refused) => {}
        Err(refused) => return Err(refused),
    }
    // **a growth `P` cannot give asks what a make asks before it answers short** (the coordinator's ruling of
    // 2026-11-23, gap 1 of commit A): the owed give-backs are collected and other workspaces' idle seats whose records
    // close the gap (or, `P` holding, whose unbacked promises close the room's) are given back ([`give_back_idle`]), and
    // the growth is asked once more; their holds are stated again once it is answered
    let account = backend.residents().loads.get(&load).and_then(|row| {
        row.budget_account
            .clone()
            .map(|account| (account, account_cap(row)))
    });
    if let Some((account, cap)) = account {
        let need = short.need;
        let budget_holds = |freed: Freed| beside_holds(&account, cap, freed.records) >= need;
        let ask = if budget_holds(Freed::default()) {
            Ask::Room
        } else {
            Ask::Records
        };
        let enough = |backend: &CpuBackend, freed: Freed| {
            budget_holds(freed) && room_after(backend, need, freed)
        };
        if let Some(givers) = give_back_idle(backend, load, ask, enough) {
            let again = grow_once(backend, load, record, reach, before, asked);
            givers.settle(backend);
            match again {
                Ok(()) => return Ok(()),
                Err(latest) => short = latest,
            }
        }
    }
    Err(short.refusal())
}

/// **The growth's MEMORY shortage**, the whole sentence the host matches: `records-short bytes=<N> need=state`, `BUSY`.
fn growth_short(bytes: u64) -> CpuResidentError {
    crate::pool_device::cpu_pool_refusal(tenta_pool_runtime::PoolRefusal::RoomShort {
        detail: format!("records-short bytes={bytes} need=state"),
        short: None,
        bytes_short: bytes,
    })
}

/// **A growth that did not stand** ([`grow_once`]): what the shortage names (what the restatement was short, or what
/// the growth asked of `P` where its backing was refused), what a give-back must leave beside every hold for it to fit
/// (the growth's own ask and what the restatement then lacked), and the backing's own answer where it was the backing
/// that refused.
#[derive(Debug, PartialEq, Eq)]
struct GrowthShort {
    bytes: u64,
    need: u64,
    backing: Option<String>,
}

impl GrowthShort {
    /// **The backing's answer, as stderr names it**: `None` where the growth was mapped and the restatement of the
    /// hold was what fell short (the record's sentence says all of it).
    fn line(&self) -> Option<String> {
        self.backing.as_ref().map(|backing| {
            format!(
                "tenta-backend-cpu kv_growth_refused bytes={} backing={backing}",
                self.bytes
            )
        })
    }

    /// **The step's answer for a growth nothing served**: the MEMORY shortage ([`growth_short`]), and the backing's
    /// own answer on stderr, **here and nowhere before**. [`grow_once`] printed it at every refused try, so a tiered
    /// request printed it before every step's spill (10 to 13 lines a run of the served cells): a growth the room
    /// road, a spare or a give-back then served is no refusal, and a client never saw one. The answer is the last
    /// try's: a backing an earlier try was refused is not named where the last try was mapped and only the hold's
    /// restatement fell short (the record's sentence says what was short then).
    fn refusal(self) -> CpuResidentError {
        if let Some(line) = self.line() {
            #[cfg(test)]
            GROWTH_REFUSALS_NAMED_FOR_TEST.with(|count| count.set(count.get() + 1));
            eprintln!("{line}");
        }
        growth_short(self.bytes)
    }
}

#[cfg(test)]
thread_local! {
    static GROWTH_REFUSALS_NAMED_FOR_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many growths this thread named on stderr as refused by their backing ([`GrowthShort::refusal`]).
#[cfg(test)]
pub(crate) fn growth_refusals_named_for_test() -> usize {
    GROWTH_REFUSALS_NAMED_FOR_TEST.with(std::cell::Cell::get)
}

/// **One growth of `record` through `reach` with the load's hold stated again after it** ([`map_keeping_promises`]):
/// `Ok` where it stands; otherwise the growth unmapped whole (back to `before` positions), the hold set to the promises'
/// exact need again, and what fell short ([`GrowthShort`]). It prints nothing of the shortage: whether it is the
/// step's answer is the caller's to know.
fn grow_once(
    backend: &CpuBackend,
    load: u64,
    record: &mut crate::kv_arena::KvRecord,
    reach: usize,
    before: usize,
    asked: u64,
) -> Result<(), GrowthShort> {
    let pool = Arc::clone(record.pool());
    let grown = pool.grow(record, reach);
    let Some(row) = backend.residents().loads.get(&load) else {
        return grown.map_err(|error| GrowthShort {
            bytes: asked,
            need: asked,
            backing: Some(error.to_string()),
        });
    };
    let short = match (&grown, row.budget_account.as_ref()) {
        (Err(_), _) => Some(0),
        (Ok(()), Some(account)) => account
            .hold_ahead(promises_hold_after(row, 0))
            .err()
            .map(|short| short.asked.saturating_sub(short.free)),
        (Ok(()), None) => None,
    };
    let Some(short) = short else {
        return Ok(());
    };
    if let Err(error) = pool.shrink(record, before) {
        eprintln!("tenta-backend-cpu kv_growth_undo refused={error}");
    }
    hold_exactly_after_refused_make(row);
    // (never a figure made up: what the growth asked where neither names a gap)
    let bytes = if short == 0 { asked } else { short };
    // (the record is the whole sentence the host matches; what the backing answered is the caller's to print)
    Err(GrowthShort {
        bytes,
        need: asked.saturating_add(short),
        backing: grown.err().map(|error| error.to_string()),
    })
}

/// **The card's room for a growth over a pool with a store** ([`crate::kv_tier::CpuKvTier::room_for`]), `false` and
/// nothing asked for a load without a tier ([`with_tier`]).
///
/// A growth asks it only once `P` cannot back the blocks ([`map_keeping_promises`]). What made it safe to ask: a seat
/// cut to nothing keeps no block on the tier ([`forget_tier_blocks`]), and a seat that rewinds is cut to its step's
/// base before its growth ([`make_writes_ready`]), so no step writes below a spilled block.
fn make_card_room(
    backend: &mut CpuBackend,
    load: u64,
    seat: usize,
    position: usize,
    reach: usize,
    (writes, members): StepFacts<'_>,
) -> Result<bool, CpuResidentError> {
    let Some(row) = backend.residents().loads.get(&load) else {
        return Ok(false);
    };
    if row.kv_tier.is_none() {
        return Ok(false);
    }
    // **the room road reads promises and written positions, never mapped blocks** (the review of 74e53aeef, High; the
    // shared contract: a device states its promises in `granted`, and no block a seat mapped but has not written
    // spills): the step's members as the word holds them, every other made seat and spare of the load as its row does
    let (mut granted, mut written) = room_facts(row);
    granted.extend_from_slice(members);
    written.extend_from_slice(writes);
    with_tier(backend, load, |tier, backend| {
        tier.room_for(backend, seat, position, reach, &written, &granted)
    })
    .map_or(Ok(false), |answer| answer.map(|()| true))
}

/// **What the shared room road reads of `row`'s seats at home** ([`make_card_room`]): each made seat's region with its
/// promise (positions, zero for none) and with the positions it has written, and each spare's region with neither (a
/// spare's record serves its next seat from position zero, so none of its blocks holds anything to keep).
#[allow(clippy::type_complexity)] // (promises, written positions), each by region
fn room_facts(row: &CpuResidentLoad) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    let mut granted = Vec::new();
    let mut written = Vec::new();
    let home = row
        .hybrid_seats
        .iter()
        .enumerate()
        .filter_map(|(slot, seat)| seat.as_ref().map(|seat| (slot, &seat.kv, seat.held)))
        .chain(
            row.dense_seats
                .iter()
                .enumerate()
                .filter_map(|(slot, seat)| {
                    seat.as_ref()
                        .map(|seat| (slot, seat.kv(), seat.positions()))
                }),
        );
    for (slot, kv, held) in home {
        granted.push((kv.region(), promised_positions(row, slot)));
        written.push((kv.region(), held));
    }
    for spare in row.spare_seats.values() {
        if let Some(kv) = spare.seat.kv() {
            granted.push((kv.region(), 0));
            written.push((kv.region(), 0));
        }
    }
    (granted, written)
}

/// **States the load's promise holds again** in the device's budget, after a promise, a seat or the device's sharing
/// changed. A smaller figure is never refused; a larger one the budget or the device's room cannot give stays as it was
/// (the step that makes the seat asks for what is missing).
pub(crate) fn settle(backend: &mut CpuBackend, load: u64) {
    if let Some(row) = backend.residents().loads.get(&load) {
        // a give-back a transfer in flight refused is asked again (the review of 1d5006fae, Medium 2)
        if let Some(pool) = row.kv_pool.as_ref() {
            // **a seat whose promise went back holds none in the table** (a release, a promise of zero, a promise
            // taken back: every one of them settles before the seat is cut), over a pool whose store is the disk tier
            // ([`hold_tier_promise`]); a claimed seat is out of the row and keeps its own
            if pool.tiers_one_region() {
                for slot in 0..row.promises.len() {
                    if let Some(kv) = home_kv(row, slot)
                        && row.promises[slot] == 0
                    {
                        let _ = pool.promise(kv.region(), 0, 0);
                    }
                }
            }
            let _ = pool.settle_give_back();
        }
        let _ = restate_hold(row);
    }
}

/// A seat made for a load whose seats are made on demand.
pub(crate) enum Made {
    Hybrid(crate::hybrid_engine::HybridSeat),
    Dense(crate::dense_engine::DenseSeat),
    Speech(crate::whisper_engine::WhisperSeat),
}

impl Made {
    /// The seat's key/value record, `None` for a seat with none.
    const fn kv(&self) -> Option<&crate::kv_arena::KvRecord> {
        match self {
            Self::Hybrid(seat) => Some(&seat.kv),
            Self::Dense(seat) => Some(seat.kv()),
            Self::Speech(_) => None,
        }
    }

    /// Every byte zeroed and no position held, as a spare handed to another seat is ([`take_spare`]).
    ///
    /// # Errors
    /// A key/value row with a block on the disk tier ([`crate::kv_arena::KvRecord::zero`]).
    fn zero(&mut self) -> std::io::Result<()> {
        match self {
            Self::Hybrid(seat) => seat.zero(),
            Self::Dense(seat) => seat.zero(),
            Self::Speech(seat) => {
                seat.zero();
                Ok(())
            }
        }
    }
}

/// **A spare record** (ADR-0069 step 4): a whole seat its id gave back while it held nothing, its buffers and the part of
/// its charge its allocation does not back, kept until another seat takes it or a trim or a give-back frees it.
pub(crate) struct SpareSeat {
    seat: Made,
    unbacked: Option<HeldGrant>,
}

impl SpareSeat {
    /// The part of the spare's charge its allocation does not back, pending in `P` beside its mapped part.
    pub(crate) fn unbacked_bytes(&self) -> u64 {
        self.unbacked.as_ref().map_or(0, HeldGrant::bytes)
    }
}

/// **The record pools of a workspace of `ids` seat ids** (ADR-0069 step 4, `tenta_pool_runtime::records`): a CPU seat
/// made on demand is one `State` record, the whole seat (its caches, with or without a recurrent part: Spark's answer
/// of 2026-11-22); no shadow, lane, ring or replay (the CPU declares no verify and no drafter). The CPU's memory alone
/// bounds the records (no slot cap); the records are charged by the CPU's own seat charge, so the rule wants nothing.
/// The give-back order is the default (the States table alone: the slot a take reaches last first), and no floor of
/// spare states: a give-back under another workspace's shortfall may take the last spare, as the CPU's did.
pub(crate) fn seat_records(ids: usize) -> tenta_pool_runtime::PoolRecords {
    tenta_pool_runtime::PoolRecords::new(
        ids,
        tenta_pool_runtime::RecordCaps::ONE_BUDGET,
        tenta_pool_runtime::RecordRule {
            granule: None,
            state: None,
            shadow: None,
            lane: None,
            ring: None,
            replay: None,
        },
    )
}

/// **Notes a record for every seat made outside [`make_live`]** (a test's installer, which makes every id's seat at once):
/// each made seat takes its `State` slot with the memory behind it, as [`make_live`] notes a seat it allocates.
#[cfg(test)]
pub(crate) fn adopt_made_seats(row: &mut CpuResidentLoad) {
    let Some(charge) = charge_of(row) else {
        return;
    };
    for slot in 0..row.acquired.len() {
        if is_made(row, slot)
            && row
                .records
                .slot(tenta_pool_runtime::RecordKind::State, slot)
                .is_none()
            && let tenta_pool_runtime::TakeOutcome::Taken { slot: record, .. } = row
                .records
                .take(tenta_pool_runtime::RecordKind::State, slot)
        {
            row.records.set_backing(
                state_slot(record),
                Some(tenta_pool_runtime::SlotBacking {
                    parts: vec![tenta_pool_runtime::RecordPart {
                        place: tenta_pool_runtime::RecordPlace::Host,
                        bytes: charge.reserve,
                    }],
                    backed: charge.backed,
                    reserve: charge.reserve,
                }),
            );
        }
    }
}

/// The record slot `slot` names in the `States` table.
const fn state_slot(slot: u32) -> tenta_pool_runtime::RecordSlot {
    tenta_pool_runtime::RecordSlot {
        table: tenta_pool_runtime::RecordTable::States,
        slot,
    }
}

/// Takes seat `slot`'s buffers out of their id, `None` where it holds none.
fn take_made(row: &mut CpuResidentLoad, slot: usize) -> Option<Made> {
    if let Some(seat) = row.hybrid_seats.get_mut(slot).and_then(Option::take) {
        return Some(Made::Hybrid(seat));
    }
    if let Some(seat) = row.dense_seats.get_mut(slot).and_then(Option::take) {
        return Some(Made::Dense(seat));
    }
    row.speech_seats
        .get_mut(slot)
        .and_then(Option::take)
        .map(Made::Speech)
}

/// Puts `seat`'s buffers at id `slot`.
fn put_made(row: &mut CpuResidentLoad, slot: usize, seat: Made) {
    match seat {
        Made::Hybrid(seat) => row.hybrid_seats[slot] = Some(seat),
        Made::Dense(seat) => row.dense_seats[slot] = Some(seat),
        Made::Speech(seat) => row.speech_seats[slot] = Some(seat),
    }
}

/// **Gives made seat `slot`'s record back as a spare**: its buffers and its unbacked part move off the id, kept with
/// their charge (no ledger moves), the record a free slot that still holds memory. Answers the record slot; `None`, and
/// nothing moved, for a seat that holds no record.
fn to_spare(row: &mut CpuResidentLoad, slot: usize) -> Option<u32> {
    let record = row
        .records
        .slot(tenta_pool_runtime::RecordKind::State, slot)?;
    let seat = take_made(row, slot)?;
    row.records
        .give(tenta_pool_runtime::RecordKind::State, slot);
    let unbacked = row.seat_unbacked.remove(&slot);
    row.spare_seats.insert(record, SpareSeat { seat, unbacked });
    Some(record)
}

/// **Seat `slot` takes the spare `record`** (the record pools' take answered a slot that holds memory, zeroed by the
/// device's `zero_record` first: [`CpuRecordDevice`]): its buffers move to the id, its unbacked part with them.
fn take_spare(row: &mut CpuResidentLoad, slot: usize, record: u32) -> bool {
    let Some(spare) = row.spare_seats.remove(&record) else {
        return false;
    };
    put_made(row, slot, spare.seat);
    if let Some(unbacked) = spare.unbacked {
        row.seat_unbacked.insert(slot, unbacked);
    }
    true
}

/// **The spares past the one a trim keeps** freed (the record pools' `spares_past_kept`, the slot a take reaches last
/// first), only where another workspace shares the device's budget: alone on the device nobody would take the bytes, so
/// every spare stays, as every idle seat stayed made.
fn trim_spares(backend: &mut CpuBackend, load: u64) -> Result<(), CpuResidentError> {
    let Some(row) = backend.residents().loads.get(&load) else {
        return Ok(());
    };
    if !shares_device(row) {
        return Ok(());
    }
    // **a spare that serves a promise is never trimmed** (its hold counts it, [`promised_past_spares`]): those a take
    // reaches first stay, past the one kept
    let mut past = row
        .records
        .spares_past_kept(tenta_pool_runtime::RecordTable::States);
    past.truncate(
        past.len()
            .saturating_sub(serving_spares(row).saturating_sub(1)),
    );
    for record in past {
        free_spare(backend, load, record)?;
    }
    settle(backend, load);
    Ok(())
}

/// The pool a refusal of the ledger names: the seat's key/value caches and states are one memory.
const MEMORY_POOL: u32 = SeatAcquireRepr::EXHAUSTED_BLOCKS;

/// **How a seat was made live** ([`make_live`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Took {
    /// It stood made (or its load's seats are the seal's).
    Standing,
    /// It took a spare record, moved and zeroed.
    Spare,
    /// It was allocated, a new record.
    Allocated,
}

/// **Makes seat `slot` of `load` live** (ADR-0069 step 4: the record pools' take): a spare record of the workspace is
/// taken first, moved and zeroed, with no allocation and no charge; otherwise a seat made on demand is allocated and
/// charged, under one budget a record of the device's budget, drawn from its promise's holds where it was promised, its
/// record slot noted with the memory behind it; or the pool that could not give is answered with nothing taken.
fn make_live(
    backend: &mut CpuBackend,
    load: u64,
    slot: usize,
) -> Result<Result<Took, u32>, CpuResidentError> {
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the load"))?;
    if slot >= row.acquired.len() {
        return Ok(Ok(Took::Standing));
    }
    if !on_demand(row) || is_made(row, slot) {
        row.acquired[slot] = true;
        return Ok(Ok(Took::Standing));
    }
    let charge = charge_of(row).ok_or_else(|| invalid("a seat's figures overflow"))?;
    // **a seat nobody promised takes a spare that serves a promise only with that promise's hold raised in its place**
    // (the spare's record moves to it, the promised seat's to the hold): one more record held beside every hold, as a seat
    // nobody promised always was, other workspaces' spares and idle seats given back for it where it does not fit, and
    // the pool answered short with nothing taken where even that does not
    let promised = row.promises.get(slot).is_some_and(|wanted| *wanted > 0);
    if !promised
        && !row.spare_seats.is_empty()
        && row.spare_seats.len() <= serving_spares(row)
        && let Some(account) = row.budget_account.clone()
    {
        let cap = account_cap(row);
        // the promise the spare served holds what its make can ask in the spare's place
        let past = promised_past_spares(row);
        let raised = account.held_ahead().saturating_add(
            promise_hold(row, &charge, past + 1).saturating_sub(promise_hold(row, &charge, past)),
        );
        if account.hold_ahead(raised).is_err() {
            let enough = |backend: &CpuBackend, freed: Freed| {
                beside_holds(&account, cap, freed.records) >= charge.reserve
                    && room_after(backend, charge.reserve, freed)
            };
            let held = give_back_idle(backend, load, Ask::Records, enough).map(|givers| {
                let held = account.hold_ahead(raised).is_ok();
                givers.settle(backend);
                held
            });
            if held != Some(true) {
                return Ok(Err(MEMORY_POOL));
            }
        }
    }
    // **the record pools' take with the CPU's device** (ADR-0069 step 4, `RecordDevice`): a spare is zeroed and taken
    // with no map; a slot with no memory is mapped by the CPU's own road ([`allocate`], `map_record`), refused with
    // nothing taken where it cannot be. The pools are the load's own, held out of its row while the device steps the
    // backend (which never reads this load's pools), and put back whatever the take answers, a panic included.
    let mut records = std::mem::replace(
        &mut backend
            .residents_mut()
            .loads
            .get_mut(&load)
            .ok_or_else(|| invalid("the load"))?
            .records,
        seat_records(0),
    );
    let parts = [tenta_pool_runtime::RecordPart {
        place: tenta_pool_runtime::RecordPlace::Host,
        bytes: charge.reserve,
    }];
    let taken = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        records.take_mapped(
            &mut CpuRecordDevice {
                backend: &mut *backend,
                load,
                charge,
            },
            tenta_pool_runtime::RecordKind::State,
            slot,
            &parts,
            (charge.backed, charge.reserve),
        )
    }));
    let row = backend.residents_mut().loads.get_mut(&load);
    if let Some(row) = row {
        row.records = records;
    }
    let taken = match taken {
        Ok(taken) => taken?,
        Err(panic) => std::panic::resume_unwind(panic),
    };
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the load"))?;
    match taken {
        tenta_pool_runtime::TakeOutcome::Taken { slot: record, .. }
            if row.spare_seats.contains_key(&record) =>
        {
            take_spare(row, slot, record);
            row.acquired[slot] = true;
            // the seat's promise, if it had one, is mapped now: its holds fall
            settle(backend, load);
            Ok(Ok(Took::Spare))
        }
        // made by the map: its buffers stand at its id
        tenta_pool_runtime::TakeOutcome::Taken { .. } if is_made(row, slot) => {
            Ok(Ok(Took::Allocated))
        }
        // **a slot the pools hold backed with no spare's buffers** (a disagreement of the pools and the CPU's spares: the
        // review of 3e82513dd, its Medium): the slot is given back and the word refused, as before the device road
        tenta_pool_runtime::TakeOutcome::Taken { .. } => {
            row.records
                .give(tenta_pool_runtime::RecordKind::State, slot);
            Err(invalid("a spare record with no seat's buffers"))
        }
        tenta_pool_runtime::TakeOutcome::Dry { .. } => Ok(Err(MEMORY_POOL)),
        tenta_pool_runtime::TakeOutcome::NoSlot => {
            Err(invalid("a seat id past the workspace's records"))
        }
    }
}

/// **The CPU's side of the record pools** (ADR-0069 step 4, `tenta_pool_runtime::RecordDevice`) for load `load`'s seats,
/// each record charged `charge`: a map is [`allocate`] (the CPU's grant road: the seat's record of `P` drawn from its
/// promise's hold or beside every hold, other workspaces' spares and idle seats given back for it, the room checked, the
/// seat's buffers made at its id), a want of room answered `NeedsRoom` with nothing taken; a zero clears a spare's every
/// byte; an unmap frees a spare with its charge ([`free_spare`]). A CPU record is never resized (a workspace's seats are
/// one size: Spark's answer of 2026-11-22).
struct CpuRecordDevice<'a> {
    backend: &'a mut CpuBackend,
    load: u64,
    charge: SeatCharge,
}

impl tenta_pool_runtime::DeviceErrors for CpuRecordDevice<'_> {
    type Error = CpuResidentError;

    fn pool_refusal(refusal: tenta_pool_runtime::PoolRefusal) -> Self::Error {
        crate::pool_device::cpu_pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &Self::Error) -> bool {
        crate::pool_device::cpu_ordinary_busy(error)
    }

    fn torn(error: Self::Error) -> Self::Error {
        error
    }
}

impl tenta_pool_runtime::RecordDevice for CpuRecordDevice<'_> {
    fn map_record(
        &mut self,
        ask: tenta_pool_runtime::RecordAsk<'_>,
    ) -> Result<tenta_pool_runtime::RecordMapped, Self::Error> {
        Ok(
            match allocate(self.backend, self.load, ask.owner, self.charge)? {
                Ok(()) => tenta_pool_runtime::RecordMapped::Mapped,
                // (the CPU's road gave back what could move the ask before it answered short)
                Err(_) => tenta_pool_runtime::RecordMapped::NeedsRoom {
                    short: tenta_pool_runtime::Short::Device,
                },
            },
        )
    }

    fn resize_record(
        &mut self,
        _ask: tenta_pool_runtime::RecordResize<'_>,
    ) -> Result<tenta_pool_runtime::RecordMapped, Self::Error> {
        Err(crate::pool_device::cpu_pool_refusal(
            tenta_pool_runtime::PoolRefusal::Fault {
                detail: "a CPU seat record is never resized: a workspace's seats are one size"
                    .to_owned(),
            },
        ))
    }

    fn unmap_record(&mut self, slot: tenta_pool_runtime::RecordSlot) -> Result<u64, Self::Error> {
        free_spare(self.backend, self.load, slot.slot)?;
        Ok(self.charge.reserve)
    }

    fn zero_record(&mut self, slot: tenta_pool_runtime::RecordSlot) -> Result<(), Self::Error> {
        if let Some(spare) = self
            .backend
            .residents_mut()
            .loads
            .get_mut(&self.load)
            .and_then(|row| row.spare_seats.get_mut(&slot.slot))
        {
            spare
                .seat
                .zero()
                .map_err(|error| CpuResidentError::invalid(error.to_string()))?;
        }
        Ok(())
    }
}

/// **Allocates seat `slot` of `load`** ([`make_live`]'s road where no spare stands), charged `charge`.
fn allocate(
    backend: &mut CpuBackend,
    load: u64,
    slot: usize,
    charge: SeatCharge,
) -> Result<Result<(), u32>, CpuResidentError> {
    let row = backend
        .residents()
        .loads
        .get(&load)
        .ok_or_else(|| invalid("the load"))?;
    let (hybrid, dense, whisper) = (row.hybrid.clone(), row.dense.clone(), row.whisper.clone());
    // a decoder seat's caches are a record of its load's key/value pool (ADR-0069 B3)
    let kv_pool = row.kv_pool.clone();
    let positions = row.positions;
    let made = made_count(row);
    // **only a promised seat draws what promises hold** (its own promise's): a seat nobody promised is one more seat beside
    // every promised one and takes a record of its own beside them, never another seat's hold
    let promised = row.promises.get(slot).is_some_and(|wanted| *wanted > 0);
    // **under one budget the seat is a record of the device's `P`, and nothing else** (ABI 50, A12; ADR-0069 step 2a):
    // refused with nothing taken where the device's budget, beside what every other workspace holds and holds ahead, or
    // the device's room cannot grant it; the grant goes back by itself on every road that does not map it. Under every
    // other pool kind the seat is the workspace's charge in the device's ledger: every other pool kind's begin reserved
    // the first made seat, so a seat reserves what is missing
    let (one_budget, account, cap) = (
        crate::placement::one_budget(&row.policy),
        row.budget_account.clone(),
        account_cap(row),
    );
    let missing = if one_budget.is_some() {
        0
    } else {
        (made + 1)
            .checked_mul(charge.reserve)
            .and_then(|seats| seats.checked_add(charge.fixed))
            .ok_or_else(|| invalid("a seat's figures overflow"))?
            .saturating_sub(row.workspace_reserved)
    };
    // **a seat nobody promised maps its first block at its make** (ADR-0069 step 4, block-by-block growth: the first
    // block every first step writes): its record grows before each step to what the step reaches (`grow_claimed`); a
    // promised seat maps its whole window, which its promise held (ADR-0055's promise lands next), and a pool whose
    // seats charge their windows maps the window it charged
    let grows = !promised && charge.kv > 0 && kv_pool.is_some();
    let made_blocks = match kv_pool.as_ref() {
        Some(_) if grows => 1,
        Some(pool) => pool.record_blocks(),
        None => 0,
    };
    // **the extents a pool of the account must back for the blocks the make maps** (ADR-0069 step 4, ruling (a)): the
    // seat asks `P` for its own part and those, never for blocks its pool's backed extents already hold
    let backing = kv_pool
        .as_ref()
        .filter(|_| charge.kv > 0)
        .map_or(0, |pool| pool.backing_for_blocks(made_blocks as u64));
    let grant = match (one_budget, account) {
        (None, _) => None,
        (Some(_), None) => {
            return Err(invalid(
                "a one-budget workspace holds no account of the device's budget",
            ));
        }
        (Some(_), Some(account)) => {
            recover(backend, &account);
            let reserve = if charge.kv > 0 {
                charge.own() + backing
            } else {
                charge.reserve
            };
            // **what the record asks beside the holds**: a promised seat its make (drawn from its hold); a seat nobody
            // promised its whole marginal (its own part and the extents one more window adds to the promises' need), never
            // cut to its make: where it takes free blocks the promises counted, the extent they then need is asked here and
            // held before it is allocated (the review of e6d4de788, its High)
            let row = backend
                .residents()
                .loads
                .get(&load)
                .ok_or_else(|| invalid("the load"))?;
            let asked = if promised {
                reserve
            } else {
                unpromised_ask(row, &charge, made_blocks)
            };
            // **what the record asks of `P` and of the device's room**: a promised seat draws its own promise's hold (the
            // budget's grant and the room it adds past that hold); a seat nobody promised is one more seat beside every hold,
            // this load's own included, in `P` and in the room alike (a request draws the account's hold first and asks the
            // room only for the rest, so the room is checked here, or the seat would take the room a promised seat holds)
            let room_asked = if promised {
                reserve.saturating_sub(account.held_ahead().min(reserve))
            } else {
                asked
            };
            let budget_holds = |freed: Freed| {
                if promised {
                    grantable(&account, cap, freed.records) >= reserve
                } else {
                    beside_holds(&account, cap, freed.records) >= asked
                }
            };
            let enough = |backend: &CpuBackend, freed: Freed| {
                budget_holds(freed) && room_after(backend, room_asked, freed)
            };
            // where either falls short, one give-back frees what both need, or nothing: the idle seats whose records close
            // a gap of `P`, or (`P` holding) those whose unbacked promises close the room's
            let ask = if budget_holds(Freed::default()) {
                Ask::Room
            } else {
                Ask::Records
            };
            let Some(givers) = give_back_idle(backend, load, ask, enough) else {
                // **a record the device's room refuses is refused before it allocates**, and shrinks the budget as a
                // refused map does
                if !room_after(backend, room_asked, Freed::default()) {
                    refuse_room(backend, &account);
                }
                return Ok(Err(MEMORY_POOL));
            };
            // every made seat is a record, the first included (C2.2); the givers' holds are stated again once the grant is
            // answered
            let hold = account.held_ahead();
            let granted = HeldGrant::request(&account, reserve);
            // **a seat nobody promised drew its load's hold** (a request draws the account's own hold first): the hold is
            // stated at once to what the promises need once this seat stands (the hold, its marginal, less its make),
            // before the givers' holds and before the seat is allocated, so the promised seats keep it whatever the
            // device's room does meanwhile; where the budget or the room no longer gives it, the grant goes back (and its
            // draw with it to the hold) and the seat nobody promised is refused, never a promise
            let held_after = hold.saturating_add(asked).saturating_sub(reserve);
            let granted = match granted {
                Ok(grant) if !promised && account.held_ahead() != held_after => {
                    if account.hold_ahead(held_after).is_err() {
                        drop(grant);
                        givers.settle(backend);
                        return Ok(Err(MEMORY_POOL));
                    }
                    Ok(grant)
                }
                answer => answer,
            };
            givers.settle(backend);
            match granted {
                Ok(grant) => Some(grant),
                Err(short) => {
                    if short.why == tenta_cache::one_budget::ShortOf::Room {
                        refuse_room(backend, &account);
                    }
                    return Ok(Err(MEMORY_POOL));
                }
            }
        }
    };
    // **the extents the seat's window needs backed are its grant's part the pool maps** (a pool of the account, ADR-0069
    // step 4): split off the seat's grant and handed to the pool, whose extents draw their grants from it as the record
    // is made, pending with the seat's and mapped or cancelled with it
    let mut grant = grant;
    if let (Some(pool), Some(seat)) = (kv_pool.as_ref().filter(|_| charge.kv > 0), grant.as_mut())
        && let Some(window) = seat.split_off(backing).and_then(HeldGrant::into_grant)
    {
        pool.prepay(window);
    }
    let fixed = crate::memory_budget::ChargeClass::Fixed;
    // **a seat of the workspace's charge short of the device's room** asks the idle seats of one-budget workspaces whose
    // unbacked promises close the gap, and asks once more
    if missing > 0
        && let Err(refusal) = backend.reserve_memory(fixed, missing)
    {
        // only a shortfall of the room is asked of the idle seats (an overflowing or too large charge is no room's), held
        // to the bytes the reservation really asks
        let asked = crate::memory_budget::charge(missing, crate::placement::page_bytes());
        let (crate::error::CpuRefusal::OutOfDeviceMemory, Ok(asked)) = (refusal, asked) else {
            return Ok(Err(MEMORY_POOL));
        };
        let Some(givers) = give_back_idle(backend, load, Ask::Room, |backend, freed| {
            room_after(backend, asked, freed)
        }) else {
            return Ok(Err(MEMORY_POOL));
        };
        let reserved = backend.reserve_memory(fixed, missing).is_ok();
        givers.settle(backend);
        if !reserved {
            return Ok(Err(MEMORY_POOL));
        }
    }
    // tests: the device's room moves while the seat is allocated (its pages zeroed), as a live `MemAvailable` may
    #[cfg(test)]
    if let Some(room) = tests_fault::room_at_allocation() {
        backend.set_physical_room_for_test(Some(Some(room)));
    }
    // a panic of the allocation gives the ledger reservation back before it unwinds on (the grant goes back by itself)
    let allocated = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // `Err(true)`: the allocation found no memory (the budget shrinks); `Err(false)`: any other refusal
        #[cfg(test)]
        if let Some(out_of_memory) = tests_fault::seat_allocation() {
            return Err(out_of_memory);
        }
        // the shared rule: the kind (an engine's own sentence kept it, or the OS's code mapped to it), then the platform's code
        let out_of_memory = tenta_device::plugin::refusal::out_of_memory;
        let no_pool = || std::io::Error::other("a decoder load holds no key/value pool");
        match (hybrid, dense, whisper) {
            (Some(program), _, _) => kv_pool
                .as_ref()
                .ok_or_else(no_pool)
                .and_then(|pool| {
                    program.seat_of(
                        pool.record_through(
                            (made_blocks * crate::placement::CPU_CACHE_BLOCK_POSITIONS)
                                .min(pool.capacity()),
                        )?,
                    )
                })
                .map(Made::Hybrid)
                .map_err(|error| out_of_memory(&error)),
            (None, Some(program), _) => kv_pool
                .as_ref()
                .ok_or_else(no_pool)
                .and_then(|pool| {
                    program.seat_of(
                        pool.record_through(
                            (made_blocks * crate::placement::CPU_CACHE_BLOCK_POSITIONS)
                                .min(pool.capacity()),
                        )?,
                    )
                })
                .map(Made::Dense)
                .map_err(|error| out_of_memory(&error)),
            (None, None, Some(model)) => model.seat(positions).map(Made::Speech).map_err(|error| {
                matches!(error, crate::whisper_engine::WhisperRefusal::OutOfMemory(_))
            }),
            (None, None, None) => Err(false),
        }
    }));
    let made_seat = match allocated {
        Ok(made_seat) => made_seat,
        Err(panic) => {
            if missing > 0 {
                let _ = backend.refund_memory(fixed, missing, 0);
            }
            drop(grant);
            if let Some(pool) = kv_pool.as_ref() {
                pool.settle_prepaid(false);
            }
            if let Some(row) = backend.residents().loads.get(&load) {
                hold_exactly_after_refused_make(row);
            }
            std::panic::resume_unwind(panic);
        }
    };
    // a seat of the workspace's charge is backed in the ledger; a record of `P` is its grant, mapped below
    let backed = if grant.is_some() {
        Ok(())
    } else {
        backend.back_memory(fixed, charge.backed)
    };
    let out_of_memory = match made_seat {
        Ok(seat) if backed.is_ok() => Ok(seat),
        // a seat made but not backed is a ledger invariant, not memory: the seat is dropped and nothing shrinks
        Ok(_) => Err(false),
        Err(out_of_memory) => Err(out_of_memory),
    };
    let seat = match out_of_memory {
        Ok(seat) => seat,
        Err(out_of_memory) => {
            if missing > 0 {
                let _ = backend.refund_memory(fixed, missing, 0);
            }
            // the window's extents a seat not made backed go back with its grant
            if let Some(pool) = kv_pool.as_ref() {
                pool.settle_prepaid(false);
            }
            // **only an allocation that found no memory shrinks the device's budget**, and only where the operating
            // system says what the device can still give (named, BUSY, nothing taken), read with the grant still
            // pending; any other refusal gives the grant back
            let account = backend
                .residents()
                .loads
                .get(&load)
                .and_then(|row| row.budget_account.clone());
            let shrinks = (out_of_memory && grant.is_some())
                .then(|| account.clone())
                .flatten()
                .map(|account| {
                    let refused = grant.as_ref().map_or(0, HeldGrant::bytes);
                    (account, backend.device_room_beside(refused))
                });
            // **the grant goes back first, its draw on the hold with it, and the promises' exact need is held before
            // the shrink** (the reviews of 02bdc28cb, Medium 1, and f20d11cc6): asked while `P_effective` is whole and
            // with no pending grant counted beside its own draw, then the shrink a refused grant makes
            // (`Account::refused` is the cancel and `refused_for_room` with the same room). **Accepted under-shrink**: an
            // account granted between the cancel and the shrink raises what is pending, so the ceiling the shrink reads
            // (mapped, pending and the room read before the cancel) can sit above what `Account::refused` would have set,
            // and `P_effective` falls less; the next refused map or room read shrinks it the rest of the way
            drop(grant);
            if let Some(row) = backend.residents().loads.get(&load) {
                hold_exactly_after_refused_make(row);
            }
            match shrinks {
                Some((account, Some(device_free))) => {
                    let before = account.pool_shrunk();
                    account.refused_for_room(device_free);
                    name_the_shrink(
                        &account,
                        before,
                        "the CPU could not allocate a seat its device's one byte budget had granted",
                    );
                }
                Some((_, None)) => crate::plugin::note_refusal(
                    &"the CPU could not allocate a seat; the operating system does not say what the device can still \
                      give, so the device's one byte budget is not shrunk",
                ),
                // a seat with no grant is no record of `P` (a load not under one budget): nothing to shrink
                None => {}
            }
            return Ok(Err(MEMORY_POOL));
        }
    };
    let Some(row) = backend.residents_mut().loads.get_mut(&load) else {
        if missing > 0 {
            let _ = backend.refund_memory(fixed, missing, charge.backed.min(missing));
        }
        return Err(invalid("the load"));
    };
    put_made(row, slot, seat);
    row.acquired[slot] = true;
    if let Some(pool) = row.kv_pool.as_ref() {
        pool.settle_prepaid(true);
    }
    row.workspace_backed += charge.backed;
    if let Some(mut grant) = grant {
        // **the seat's record: its whole charge in `P`, none of it in the device's other accounts**: the part its
        // allocation backs is mapped, and the rest (the products' tiles, the worker's peak) stays pending for the seat's
        // life, a promise against the device's room that every other request is held beside; its window's blocks are
        // the pool's extents, mapped on the account as they were backed (the figures are the seat's whole record)
        row.workspace_reserved += charge.reserve;
        row.pool_reserved += charge.reserve;
        row.pool_backed += charge.backed;
        let unbacked = grant.split_off(charge.own() - charge.own_backed());
        grant.mapped();
        if let Some(unbacked) = unbacked {
            row.seat_unbacked.insert(slot, unbacked.kept());
        }
    } else {
        row.workspace_reserved += missing;
    }
    // the seat's promise, if it had one, is mapped now: its holds fall
    settle(backend, load);
    Ok(Ok(()))
}

/// **Implicitly acquires (or makes again) the seats `slots` of a load that no word made** (a host that
/// does not call `acquire_seat`, or a seat whose record went back to the device's budget), all or
/// none. A pool that cannot give is `BUSY`, and every seat this call made before it is given back, so
/// nothing is taken.
pub(crate) fn ensure(
    backend: &mut CpuBackend,
    load: u64,
    slots: &[u32],
) -> Result<(), CpuResidentError> {
    // **all or none**: a seat this call made is given back when a later one cannot be made (unmade
    // again where it was acquired before, given back whole where it was not), so a refused word leaves
    // every seat as it found it
    let mut made: Vec<(usize, bool, Took)> = Vec::new();
    for slot in slots {
        let slot = *slot as usize;
        let before = backend.residents().loads.get(&load).map(|row| {
            let acquired = row.acquired.get(slot).copied().unwrap_or(true);
            (
                acquired,
                acquired && (!on_demand(row) || is_made(row, slot)),
            )
        });
        let (acquired, standing) = before.unwrap_or((true, true));
        // a panic of one seat's allocation gives back every seat this call made before it unwinds on: all or none
        let outcome = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            make_live(backend, load, slot)
        })) {
            Ok(outcome) => outcome,
            Err(panic) => {
                roll_back(backend, load, made);
                std::panic::resume_unwind(panic);
            }
        };
        let refused = match outcome {
            Ok(Ok(took)) => {
                if !standing {
                    made.push((slot, acquired, took));
                }
                None
            }
            Ok(Err(_)) => Some(CpuResidentError::busy(shortfall_reason(backend, load))),
            Err(error) => Some(error),
        };
        if let Some(error) = refused {
            roll_back(backend, load, made);
            return Err(error);
        }
    }
    Ok(())
}

/// **Why a seat could not be made**, the words' `BUSY` reason (and so the device's group 39 record): where a refused
/// seat shrank the device's one budget, its `pool_shrunk=` line is named.
fn shortfall_reason(backend: &CpuBackend, load: u64) -> String {
    let shrunk = backend
        .residents()
        .loads
        .get(&load)
        .and_then(|row| row.budget_account.as_ref())
        .filter(|account| account.pool_shrunk() > 0);
    shrunk.map_or_else(
        || "the memory of a seat is not there to give".to_owned(),
        |account| {
            format!(
                "the memory of a seat is not there to give: tenta-backend-cpu one_budget {}",
                account.report()
            )
        },
    )
}

/// [`ensure`]'s rollback: the seats `made` (whether each was acquired before, and how it was made) given back as they
/// were found, last first: a spare it took back as a spare, an allocated seat freed with its charge; acquired again only
/// where it was acquired before.
fn roll_back(backend: &mut CpuBackend, load: u64, made: Vec<(usize, bool, Took)>) {
    for (slot, acquired, took) in made.into_iter().rev() {
        if took == Took::Spare {
            if let Some(row) = backend.residents_mut().loads.get_mut(&load) {
                to_spare(row, slot);
            }
        } else {
            let _ = unmake(backend, load, slot);
        }
        if !acquired && let Some(row) = backend.residents_mut().loads.get_mut(&load) {
            row.acquired[slot] = false;
            row.occupancy[slot] = u64::MAX;
        }
        settle(backend, load);
    }
}

/// **Makes an acquired seat whose record went back to the device's budget again** (A12), for a word
/// that writes a whole seat into it (`unpark_prefix`); a seat that is made, or one nobody acquired, is
/// left as it is (the word answers what it always did). `BUSY` with nothing taken where it cannot be
/// made.
pub(crate) fn remake(
    backend: &mut CpuBackend,
    load: u64,
    slot: u32,
) -> Result<(), CpuResidentError> {
    let unmade_now = backend
        .residents()
        .loads
        .get(&load)
        .is_some_and(|row| unmade(row, slot as usize));
    if unmade_now {
        ensure(backend, load, &[slot])?;
    }
    Ok(())
}

/// **Gives back what a word made and left empty** (A12): every seat of `slots` that holds nothing
/// once the word is done ([`trim`]), after a miss, a refusal or a failed step. A seat that holds
/// positions, blocks or a promise is left as it is.
pub(crate) fn trim_all(backend: &mut CpuBackend, load: u64, slots: &[u32], growth: SpareGrowth) {
    for slot in slots {
        let _ = trim_seat(backend, load, *slot as usize, growth);
    }
}

/// **Whether a trim may grow a released partial seat whole into the spare a promised seat waits for** ([`trim`]): only
/// where one waits, and never inside a claim that just answered a growth shortage (the coordinator's ruling of
/// 2026-11-23 on 74e53aeef's Medium 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpareGrowth {
    /// A promised seat not made yet waits for a spare: the seat grows whole into it.
    WhenAPromiseWaits,
    /// A claim that answered a growth shortage: no growth, the seat goes back.
    Never,
}

fn workspace_load(
    backend: &CpuBackend,
    context: &SeatContextRepr,
    function: GroupFunction,
) -> Result<u64, CpuResidentError> {
    crate::encoder_runtime::seat_load(backend, context, function)
}

/// **`acquire_seat`**: the lowest id nobody holds, with its memory, or the pool that is empty. Where
/// another workspace shares the device's budget a decoder's id is handed out alone: its record is held
/// at its promise ([`hold_promise`]) and its buffers made by the first word that steps it.
pub(crate) fn acquire(
    backend: &mut CpuBackend,
    context: &SeatContextRepr,
) -> Result<SeatAcquireRepr, CpuResidentError> {
    if context.slot != 0 {
        return Err(invalid("acquire_seat names the workspace, slot zero"));
    }
    let load = workspace_load(backend, context, GroupFunction::AcquireSeat)?;
    let row = backend
        .residents()
        .loads
        .get(&load)
        .ok_or_else(|| invalid("the load"))?;
    let Some(slot) = row.acquired.iter().position(|live| !*live) else {
        return Ok(SeatAcquireRepr {
            struct_size: std::mem::size_of::<SeatAcquireRepr>(),
            seat: SeatAcquireRepr::NO_SEAT,
            exhausted: SeatAcquireRepr::EXHAUSTED_SEAT_IDS,
        });
    };
    let answered = if shares_device(row) {
        let row = backend
            .residents_mut()
            .loads
            .get_mut(&load)
            .ok_or_else(|| invalid("the load"))?;
        row.acquired[slot] = true;
        Ok(())
    } else {
        make_live(backend, load, slot)?.map(|_| ())
    };
    Ok(match answered {
        Ok(()) => SeatAcquireRepr {
            struct_size: std::mem::size_of::<SeatAcquireRepr>(),
            seat: u32::try_from(slot).map_err(|_| invalid("a seat id"))?,
            exhausted: SeatAcquireRepr::EXHAUSTED_NONE,
        },
        Err(pool) => SeatAcquireRepr {
            struct_size: std::mem::size_of::<SeatAcquireRepr>(),
            seat: SeatAcquireRepr::NO_SEAT,
            exhausted: pool,
        },
    })
}

/// **`retire_seat`**: gives an acquired seat and its memory back. `INVALID` for a seat never
/// acquired or already retired; `BUSY` with no effect while it is in use, holds blocks or
/// positions, or is verify-pending.
pub(crate) fn retire(
    backend: &mut CpuBackend,
    context: &SeatContextRepr,
) -> Result<(), CpuResidentError> {
    let load = workspace_load(backend, context, GroupFunction::RetireSeat)?;
    let slot = context.slot as usize;
    let row = backend
        .residents()
        .loads
        .get(&load)
        .ok_or_else(|| invalid("the load"))?;
    if slot >= row.acquired.len() || !row.acquired[slot] {
        return Err(invalid("a seat nobody acquired, or already retired"));
    }
    if row.claimed[slot] || row.held[slot] != 0 || row.promises[slot] != 0 {
        return Err(CpuResidentError::busy("the seat is in use or holds blocks"));
    }
    if let Some(seat) = row.hybrid_seats.get(slot).and_then(Option::as_ref)
        && seat.held != 0
    {
        return Err(CpuResidentError::busy("the hybrid seat holds positions"));
    }
    if let Some(seat) = row.dense_seats.get(slot).and_then(Option::as_ref)
        && seat.positions() != 0
    {
        return Err(CpuResidentError::busy("the dense seat holds positions"));
    }
    if let Some(seat) = row.speech_seats.get(slot).and_then(Option::as_ref)
        && on_demand(row)
        && (seat.positions() != 0 || seat.cross_positions() != 0)
    {
        return Err(CpuResidentError::busy(
            "the speech seat holds positions or a cross region",
        ));
    }
    give_back(backend, load, slot)
}

/// **Frees the buffers of made seat `slot`** with their charge, the seat staying as acquired as it was: its record goes
/// back as a spare ([`to_spare`]) and the spare is freed at once ([`free_spare`]).
fn unmake(backend: &mut CpuBackend, load: u64, slot: usize) -> Result<(), CpuResidentError> {
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the load"))?;
    if !on_demand(row) || !is_made(row, slot) || row.claimed.get(slot).copied().unwrap_or(true) {
        return Ok(());
    }
    let Some(record) = to_spare(row, slot) else {
        return Err(invalid("a made seat that holds no record"));
    };
    free_spare(backend, load, record)
}

/// **Frees spare `record`'s buffers with their charge** (ADR-0069 step 4: the record unmapped and noted with no memory):
/// under one budget its record goes back to the device's budget (ABI 50, A12), where another workspace of the device
/// may take it; under every other pool kind the charge is refunded to the device's ledger and the last made seat's
/// charge is reserved again (the begin's promise that a loaded model serves a request).
fn free_spare(backend: &mut CpuBackend, load: u64, record: u32) -> Result<(), CpuResidentError> {
    let row = backend
        .residents()
        .loads
        .get(&load)
        .ok_or_else(|| invalid("the load"))?;
    if !row.spare_seats.contains_key(&record) {
        return Ok(());
    }
    let charge = charge_of(row).ok_or_else(|| invalid("a seat's figures overflow"))?;
    let made = made_count(row);
    let one_budget = row.budget_account.is_some();
    // the seat's whole charge goes back first (a ledger cannot unback without unreserving): a refund
    // the ledger refuses leaves the spare made and every figure as it was
    if !one_budget {
        backend
            .refund_memory(
                crate::memory_budget::ChargeClass::Fixed,
                charge.reserve,
                charge.backed,
            )
            .map_err(CpuResidentError::from)?;
    }
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the load"))?;
    let spare = row.spare_seats.remove(&record);
    row.records.set_backing(state_slot(record), None);
    row.workspace_backed = row.workspace_backed.saturating_sub(charge.backed);
    row.workspace_reserved = row.workspace_reserved.saturating_sub(charge.reserve);
    // under one budget every made seat's record goes back to the device's budget (C2.2)
    if let Some(account) = row.budget_account.clone() {
        // the unbacked part goes back first, then the backed part (its window's blocks go back with its record, to
        // the pool, whose top extents are the account's)
        drop(spare);
        account.unmapped(charge.own_backed());
        row.pool_reserved = row.pool_reserved.saturating_sub(charge.reserve);
        row.pool_backed = row.pool_backed.saturating_sub(charge.backed);
    }
    // under every other pool kind the last one's reservation is taken again, the begin's promise that a loaded model
    // serves a request; under one budget the begin reserved no seat
    if !one_budget
        && made == 1
        && backend
            .reserve_memory(crate::memory_budget::ChargeClass::Fixed, charge.reserve)
            .is_ok()
        && let Some(row) = backend.residents_mut().loads.get_mut(&load)
    {
        row.workspace_reserved += charge.reserve;
    }
    Ok(())
}

/// **Gives seat `slot` of `load` back** with its memory, its checks already passed (`retire_seat`, which gives a seat's
/// resources back): the seat is no longer acquired, and a seat made on demand is freed with its charge ([`unmake`]), never
/// kept as a spare (a spare is what a seat that holds nothing keeps for its workspace's next request, [`trim`]).
fn give_back(backend: &mut CpuBackend, load: u64, slot: usize) -> Result<(), CpuResidentError> {
    unmake(backend, load, slot)?;
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the load"))?;
    row.acquired[slot] = false;
    row.occupancy[slot] = u64::MAX;
    fit_spares_to_ids(backend, load)?;
    settle(backend, load);
    Ok(())
}

/// **No more spares than seats that could take them** (a retire's give-back, ADR-0069 step 4): a spare is kept for the
/// workspace's next request on one of its acquired seats that holds no buffers or a promised seat not made yet, so the
/// spares past their count are freed, in the record pools' give-back order; once every seat is retired and no promise
/// stands none is left.
fn fit_spares_to_ids(backend: &mut CpuBackend, load: u64) -> Result<(), CpuResidentError> {
    let Some(row) = backend.residents().loads.get(&load) else {
        return Ok(());
    };
    // (an acquired seat with no buffers, or a promised seat not made yet, acquired or not: the review of 8decf663d, its
    // Low, a spare serving a promise of a seat nobody had acquired was freed)
    let takers = (0..row.acquired.len())
        .filter(|slot| {
            unmade(row, *slot)
                || (row.promises.get(*slot).is_some_and(|wanted| *wanted > 0)
                    && !is_made(row, *slot))
        })
        .count();
    let past = row.spare_seats.len().saturating_sub(takers);
    let excess: Vec<u32> = row
        .records
        .give_back_candidates(tenta_pool_runtime::GiveAsk::Records)
        .into_iter()
        .map(|(at, _)| at.slot)
        .filter(|record| row.spare_seats.contains_key(record))
        .take(past)
        .collect();
    for record in excess {
        free_spare(backend, load, record)?;
    }
    Ok(())
}

/// **Whether made seat `slot` holds nothing**: acquired, unclaimed, no positions, no blocks, no promise and (a
/// Whisper seat) no cross region, so its record could go back to the device's budget.
fn idle(row: &CpuResidentLoad, slot: usize) -> bool {
    is_made(row, slot)
        && row.acquired.get(slot).copied().unwrap_or(false)
        && !row.claimed.get(slot).copied().unwrap_or(true)
        && row.held.get(slot).is_some_and(|held| *held == 0)
        && row
            .promises
            .get(slot)
            .is_some_and(|promised| *promised == 0)
        && row
            .hybrid_seats
            .get(slot)
            .and_then(Option::as_ref)
            .is_none_or(|seat| seat.held == 0)
        && row
            .dense_seats
            .get(slot)
            .and_then(Option::as_ref)
            .is_none_or(|seat| seat.positions() == 0)
        && row
            .speech_seats
            .get(slot)
            .and_then(Option::as_ref)
            .is_none_or(|seat| seat.positions() == 0 && seat.cross_positions() == 0)
}

/// **Gives a made seat's record back as a spare once the seat holds nothing, keeping one spare** (ADR-0069 step 4, the
/// record pools' one hysteresis rule; ABI 50, the memory plan's A12; the memory contract's C2: "given back, or kept
/// mapped with hysteresis"): after a release, a cut to nothing or a promise given back, an [`idle`] seat (no positions,
/// no blocks, no promise, no cross region: a seat that holds anything is never a spare) gives its record to the
/// workspace's spares and stays acquired; the next word that steps any seat of the workspace takes a spare (moved and
/// zeroed) before it allocates ([`make_live`]). Where another workspace shares the device's budget ([`Account::shared`]:
/// alone on the device nobody would take the bytes, so every spare stays) the spares past one are freed
/// ([`trim_spares`]), and the one kept goes back only when another workspace's record or hold falls short
/// ([`give_back_idle`]). That hysteresis is for the case it was written for, a seat that maps its window and becomes a
/// spare with no new byte of `P`; a seat a growth mapped partway is grown into a spare only for a promised seat that
/// waits for one ([`SpareGrowth`]). A seat that holds something costs a few reads.
pub(crate) fn trim(
    backend: &mut CpuBackend,
    load: u64,
    slot: usize,
) -> Result<(), CpuResidentError> {
    trim_seat(backend, load, slot, SpareGrowth::WhenAPromiseWaits)
}

/// [`trim`] of seat `slot`, a partial seat grown into a spare only as `growth` allows.
fn trim_seat(
    backend: &mut CpuBackend,
    load: u64,
    slot: usize,
    growth: SpareGrowth,
) -> Result<(), CpuResidentError> {
    forget_tier_blocks(backend, load, slot);
    let Some(row) = backend.residents_mut().loads.get_mut(&load) else {
        return Ok(());
    };
    if !on_demand(row) || !idle(row, slot) {
        return Ok(());
    }
    // **a spare holds its whole window** (it serves a promise as a promised seat's record, [`promised_past_spares`]): a
    // seat a growth mapped partway stays at its id, made and idle (its next request grows it on), and where another
    // workspace shares the device's budget is grown whole into a spare only for a promised seat not made yet that
    // waits for one (the coordinator's ruling of 2026-11-23 on Medium 3: never a window of `P` for a spare nobody waits
    // for, never inside a claim that answered a growth shortage, and asking nothing of other workspaces, [`Gives`]);
    // otherwise it goes back under [`UnmapMark`] (the growth keeps the promises whole, [`map_keeping_promises`])
    if !maps_its_window(row, slot) {
        if !shares_device(row) {
            // **an idle seat kept at its id maps no block it has not written** (the review of 74e53aeef, High): a
            // release or a cut leaves its record mapped past its positions, and over a pool with a store the room road
            // would spill those blocks; they go back now (its first block kept, as a seat is made), its promises kept
            // whole by the one rule of every unmap
            unmap_unwritten(backend, load, slot);
            return Ok(());
        }
        let window = row
            .kv_pool
            .as_ref()
            .map_or(row.positions, |pool| pool.capacity());
        // (never over a pool with a store)
        // (inside a claim that just answered a growth shortage nothing grows: the seat goes back, the word leaving `P`
        // as it was)
        let waits = growth == SpareGrowth::WhenAPromiseWaits
            && usize::try_from(promised_unmade(row)).unwrap_or(usize::MAX) > row.spare_seats.len();
        if waits
            && row.kv_tier.is_none()
            && grow_home(backend, load, slot, window, Gives::Nothing).is_ok()
        {
            if let Some(row) = backend.residents_mut().loads.get_mut(&load)
                && to_spare(row, slot).is_some()
            {
                trim_spares(backend, load)?;
            }
            return Ok(());
        }
        let Some(row) = backend.residents().loads.get(&load) else {
            return Ok(());
        };
        // (its unmap keeps the load's promises whole: the one rule of every road that unmaps)
        let mark = UnmapMark::of(row);
        unmake(backend, load, slot)?;
        if let Some(row) = backend.residents().loads.get(&load)
            && let Err(short) = mark.keep(row)
        {
            eprintln!("tenta-backend-cpu kv_unmap_promise_raise refused={short:?}");
        }
        settle(backend, load);
        return Ok(());
    }
    if to_spare(row, slot).is_some() {
        trim_spares(backend, load)?;
    }
    Ok(())
}

/// **A made seat that holds no positions keeps no block on the disk tier** (ADR-0069 B3; asked by every [`trim`], so
/// after a release, a cut to nothing and a word that left its seat at zero, a panic's included). Its next step writes
/// from position zero, and no pass writes a block on the tier (`kv_arena::TIERED`, a terminal refusal): a record whose
/// row names a store slot gives every block back, the store's slots with them (the table's cut, as the Apple GPU's
/// `truncate` to nothing), the load's promises kept whole by the one rule of every unmap ([`UnmapMark`]), and its next
/// step maps it again from its first block. A record wholly on the card is left to the hysteresis below, and a seat
/// that holds positions is never touched (its tier blocks are read through a pass's stream window).
fn forget_tier_blocks(backend: &mut CpuBackend, load: u64, slot: usize) {
    let Some(row) = backend.residents_mut().loads.get_mut(&load) else {
        return;
    };
    if row.kv_tier.is_none() || row.claimed.get(slot).copied().unwrap_or(true) {
        return;
    }
    let mark = UnmapMark::of(row);
    let record = match (
        row.hybrid_seats.get_mut(slot).and_then(Option::as_mut),
        row.dense_seats.get_mut(slot).and_then(Option::as_mut),
    ) {
        (Some(seat), _) if seat.held == 0 => Some(&mut seat.kv),
        (None, Some(seat)) if seat.positions() == 0 => Some(seat.kv_mut()),
        _ => None,
    };
    let Some(record) = record else {
        return;
    };
    if !record.on_tier_now() {
        return;
    }
    let pool = Arc::clone(record.pool());
    if let Err(error) = pool.shrink(record, 0) {
        eprintln!("tenta-backend-cpu kv_tier_forget refused={error}");
        return;
    }
    if let Some(row) = backend.residents().loads.get(&load)
        && let Err(short) = mark.keep(row)
    {
        eprintln!("tenta-backend-cpu kv_unmap_promise_raise refused={short:?}");
    }
    settle(backend, load);
}

/// **Unmaps what made seat `slot` of `load` maps past the positions it holds** ([`trim`]'s seat kept at its id): its
/// record shrinks to them (at least its first block) under [`UnmapMark`], the load's holds stated again. A shrink the
/// pool refuses leaves the record as it was, named on stderr.
fn unmap_unwritten(backend: &mut CpuBackend, load: u64, slot: usize) {
    let Some(row) = backend.residents_mut().loads.get_mut(&load) else {
        return;
    };
    let mark = UnmapMark::of(row);
    let record = match (
        row.hybrid_seats.get_mut(slot).and_then(Option::as_mut),
        row.dense_seats.get_mut(slot).and_then(Option::as_mut),
    ) {
        (Some(seat), _) => Some((seat.held, &mut seat.kv)),
        (None, Some(seat)) => Some((seat.positions(), seat.kv_mut())),
        (None, None) => None,
    };
    let Some((held, record)) = record else {
        return;
    };
    let keep = held.max(1);
    if record.mapped() <= keep.next_multiple_of(crate::placement::CPU_CACHE_BLOCK_POSITIONS) {
        return;
    }
    let pool = Arc::clone(record.pool());
    if let Err(error) = pool.shrink(record, keep) {
        eprintln!("tenta-backend-cpu kv_unwritten_unmap refused={error}");
        return;
    }
    if let Some(row) = backend.residents().loads.get(&load)
        && let Err(short) = mark.keep(row)
    {
        eprintln!("tenta-backend-cpu kv_unmap_promise_raise refused={short:?}");
    }
    settle(backend, load);
}

/// **The key/value record of made seat `slot` at home in `row`** (either decoder's), `None` for a seat not made, one a
/// word holds, or one with no record.
fn home_kv(row: &CpuResidentLoad, slot: usize) -> Option<&crate::kv_arena::KvRecord> {
    row.hybrid_seats
        .get(slot)
        .and_then(Option::as_ref)
        .map(|seat| &seat.kv)
        .or_else(|| {
            row.dense_seats
                .get(slot)
                .and_then(Option::as_ref)
                .map(crate::dense_engine::DenseSeat::kv)
        })
}

/// **Whether made seat `slot`'s key/value record maps its whole window** (a seat with no record does).
fn maps_its_window(row: &CpuResidentLoad, slot: usize) -> bool {
    home_kv(row, slot).is_none_or(|kv| kv.mapped() == kv.pool().capacity())
}

/// **What giving records back would free** (the record pools' `RecordsFreed`): their records of `P`, and the unbacked
/// promises among them (each made seat's part past what its allocation backs, pending in `P` for its life).
type Freed = tenta_pool_runtime::RecordsFreed;

/// **What an ask is short of** (the record pools' `GiveAsk`): records of `P` (any spare's record moves it), or the
/// device's room (only a record's unbacked promise moves it, since a backed seat's pages are not counted as available
/// before they are).
type Ask = tenta_pool_runtime::GiveAsk;

/// `freed` and a record of `reserve` bytes, `backed` of them allocated.
const fn freeing(mut freed: Freed, reserve: u64, backed: u64) -> Freed {
    freed.records = freed.records.saturating_add(reserve);
    freed.promised = freed
        .promised
        .saturating_add(reserve.saturating_sub(backed));
    freed
}

/// **Whether giving back a seat of `charge` moves what `ask` is short of** (the record pools' rule for a spare's
/// backing, for a seat still at its id): any seat for records of `P`; for the device's room only a seat carrying an
/// unbacked promise.
const fn moves(ask: Ask, charge: &SeatCharge) -> bool {
    match ask {
        Ask::Records => true,
        Ask::Room => charge.reserve > charge.backed,
    }
}

/// **A record a give-back may take**: a spare of a workspace (by its record slot), or an [`idle`] seat still at its id
/// (one made before the device was shared, which no trim gave back yet).
#[derive(Clone, Copy)]
enum Given {
    Spare(u32),
    Seat(usize),
}

/// **The records every one-budget workspace but `load` keeps whose give-back moves `ask`**, each with its charge
/// `(reserve, backed)`, in load order: a workspace's spares in the record pools' give-back order (the slot a take
/// reaches last first), then its [`idle`] seats by id.
fn idle_seats(backend: &CpuBackend, load: u64, ask: Ask) -> Vec<(u64, Given, u64, u64)> {
    backend
        .residents()
        .loads
        .iter()
        .filter(|(other, row)| **other != load && row.budget_account.is_some() && on_demand(row))
        .flat_map(|(other, row)| {
            // **a spare that serves a promise of its workspace is never given** (its hold counts it,
            // [`promised_past_spares`]): those a take reaches first stay
            let mut candidates: Vec<_> = row
                .records
                .give_back_candidates(ask)
                .into_iter()
                .filter(|(at, _)| row.spare_seats.contains_key(&at.slot))
                .collect();
            let givable = row.spare_seats.len().saturating_sub(serving_spares(row));
            candidates.truncate(givable.min(candidates.len()));
            let spares = candidates.into_iter().map(|(at, backing)| {
                (
                    *other,
                    Given::Spare(at.slot),
                    backing.reserve,
                    backing.backed,
                )
            });
            let charge = charge_of(row).filter(|charge| moves(ask, charge));
            let seats = (0..row.acquired.len())
                .filter(|slot| idle(row, *slot))
                .filter_map(move |slot| {
                    charge.map(|charge| (*other, Given::Seat(slot), charge.reserve, charge.backed))
                });
            // **a record's blocks count only as the extents their release would unmap** (the review of 1d5006fae,
            // Medium 2): the n-th record given back frees its own part and what the n-th release adds to the pool's
            // give-back, zero while a transfer in flight refuses the compaction
            // **less what the release raises the load's own promises' hold** (the review of ace4026af, its High): an
            // unmap that takes free blocks they counted is theirs, never the asker's
            let kv = charge_of(row).map_or(0, |charge| charge.kv);
            let pool = row.kv_pool.as_ref().filter(|_| kv > 0);
            let given: Vec<_> = spares.chain(seats).collect();
            // each count once a record, `n` records released: the extents their release unmaps (a prediction refused
            // by name counts nothing, never more than a release frees, and is named once a load) and the hold their
            // load's promises then need
            let mut refused_once = false;
            // (counted in blocks: a record a growth mapped partway frees what it holds, a spare its whole window)
            let released: Vec<usize> = std::iter::once(0)
                .chain(given.iter().scan(0, |blocks, (_, given, _, _)| {
                    *blocks += given_blocks(row, *given);
                    Some(*blocks)
                }))
                .collect();
            let counts: Vec<(u64, u64)> = released
                .into_iter()
                .map(|released| {
                    let Some(pool) = pool else {
                        return (0, 0);
                    };
                    let freed = pool.freed_by_releasing(released).unwrap_or_else(|refused| {
                        if !refused_once {
                            refused_once = true;
                            eprintln!(
                                "tenta-backend-cpu kv_give_back_prediction refused={refused}"
                            );
                        }
                        0
                    });
                    (freed, promises_hold_after(row, released))
                })
                .collect();
            given
                .into_iter()
                .enumerate()
                .map(|(index, (other, given, reserve, backed))| {
                    if pool.is_none() {
                        return (other, given, reserve, backed);
                    }
                    let ((freed, held), (freed_next, held_next)) =
                        (counts[index], counts[index + 1]);
                    let unmaps = freed_next
                        .saturating_sub(freed)
                        .saturating_sub(held_next.saturating_sub(held));
                    (
                        other,
                        given,
                        reserve.saturating_sub(kv).saturating_add(unmaps),
                        backed.saturating_sub(kv).saturating_add(unmaps),
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// **The key/value blocks the record `given` of `row` holds**: a spare's or an idle seat's record (a seat a growth mapped
/// partway holds fewer than its window).
fn given_blocks(row: &CpuResidentLoad, given: Given) -> usize {
    let made = match given {
        Given::Spare(record) => row.spare_seats.get(&record).map(|spare| &spare.seat),
        Given::Seat(_) => None,
    };
    let kv = match (given, made) {
        (_, Some(Made::Hybrid(seat))) => Some(&seat.kv),
        (_, Some(Made::Dense(seat))) => Some(seat.kv()),
        (Given::Seat(slot), None) => row
            .hybrid_seats
            .get(slot)
            .and_then(Option::as_ref)
            .map(|seat| &seat.kv)
            .or_else(|| {
                row.dense_seats
                    .get(slot)
                    .and_then(Option::as_ref)
                    .map(crate::dense_engine::DenseSeat::kv)
            }),
        _ => None,
    };
    kv.map_or(0, |kv| kv.blocks().len())
}

/// **Collects every give-back a pool of the device owes** (the coordinator's ruling of 2026-11-23, the shared pool's
/// `settle_ahead` shape): at the start of every word of a load ([`crate::encoder_runtime::seat_load`]) and before any
/// count of what another model could give ([`reclaimable`], [`give_back_idle`], a begin's room), so no extent no block
/// needs stays mapped across a word and an ask counts what the collection really unmapped. A give-back a transfer in
/// flight still refuses stays owed.
pub(crate) fn collect_owed_give_backs(backend: &CpuBackend) {
    for row in backend.residents().loads.values() {
        if let Some(pool) = row.kv_pool.as_ref() {
            unmap_keeping_promises(row, || pool.settle_give_back());
        }
    }
}

/// **What giving back the records of the workspaces but `load` that move `ask` would free** ([`idle_seats`]), every
/// owed give-back collected first.
fn reclaimable(backend: &CpuBackend, load: u64, ask: Ask) -> Freed {
    collect_owed_give_backs(backend);
    idle_seats(backend, load, ask)
        .iter()
        .fold(Freed::default(), |freed, (_, _, reserve, backed)| {
            freeing(freed, *reserve, *backed)
        })
}

/// Tests: the records a give-back for `load` could free, for an ask of records of `P` (`room` false) or of the device's
/// room (`room` true).
#[cfg(test)]
pub(crate) fn reclaimable_records(backend: &CpuBackend, load: u64, room: bool) -> u64 {
    let ask = if room { Ask::Room } else { Ask::Records };
    reclaimable(backend, load, ask).records
}

/// **Whether the device's room admits `asked` new unbacked bytes once other workspaces' idle seats give back `freed`**:
/// what giving them back moves is their unbacked promises (the operating system's figure is read as it stands, a freed
/// seat's pages not counted as available before they are).
fn room_after(backend: &CpuBackend, asked: u64, freed: Freed) -> bool {
    backend.room_beside(freed.promised) >= asked
}

/// **The workspaces a give-back took seats from, whose holds are stated again only once the ask is answered**: stated
/// at once, a giver whose promise had stood with a smaller hold or reservation than it needs would take the freed bytes
/// back before the ask that freed them ([`settle`] raises what it can).
#[must_use = "the givers' holds are stated again once the ask is answered"]
struct Givers(Vec<u64>);

impl Givers {
    const fn none() -> Self {
        Self(Vec::new())
    }

    /// The ask is answered: every giver's holds are stated again.
    fn settle(self, backend: &mut CpuBackend) {
        for load in self.0 {
            settle(backend, load);
        }
    }
}

/// **Takes back other workspaces' spare records and idle seats until the asking record fits, and none where it would
/// not** (the memory contract's C2: "a give-back takes only what the asking record needs"; ADR-0069 step 4: the walk
/// across the workspaces is the device's, each workspace's spares in its record pools' give-back order): where `load`'s
/// record or hold is refused, `enough` is asked first with what every spare and [`idle`] seat other one-budget
/// workspaces of the CPU keep ([`trim`]'s hysteresis; a spare that serves a promise of its workspace never counts) and
/// whose give-back moves `ask` would free ([`reclaimable`]); where even that is short nothing is freed and the answer is
/// `None`. The records are freed in load order, one at a time, until `enough` holds: an ask
/// short of both `P` and the room (`Ask::Records` with a room term in `enough`) may free a seat whose unbacked part is
/// smaller than a later one's, so it takes no more seats than load order needs, not the fewest seats that would do. Otherwise those seats are freed one at a time until `enough` says the ask fits now,
/// and the answer is the [`Givers`], whose holds the caller states again once it has asked once more. The asking load's
/// own seats are never touched, so its figures stand.
fn give_back_idle(
    backend: &mut CpuBackend,
    load: u64,
    ask: Ask,
    enough: impl Fn(&CpuBackend, Freed) -> bool,
) -> Option<Givers> {
    collect_owed_give_backs(backend);
    if enough(backend, Freed::default()) {
        return Some(Givers::none());
    }
    if !enough(backend, reclaimable(backend, load, ask)) {
        return None;
    }
    let mut givers = Givers::none();
    for (other, given, _, _) in idle_seats(backend, load, ask) {
        let mark = backend.residents().loads.get(&other).map(UnmapMark::of);
        let freed = match given {
            Given::Spare(record) => free_spare(backend, other, record),
            Given::Seat(slot) => unmake(backend, other, slot),
        };
        if freed.is_ok() && !givers.0.contains(&other) {
            givers.0.push(other);
        }
        // **the giver's promises keep what its unmap took from them, in the same step** ([`UnmapMark`]): raised
        // before the asker sees the bytes; the rest of the giver's holds is stated again once the ask is answered
        if let (Some(mark), Some(row)) = (mark, backend.residents().loads.get(&other))
            && mark.keep(row).is_err()
        {
            givers.settle(backend);
            return None;
        }
        if enough(backend, Freed::default()) {
            return Some(givers);
        }
    }
    // the prediction held more than the seats gave (a refund the ledger refused): the givers' holds are stated again
    // and the ask is short
    givers.settle(backend);
    None
}

/// **What the load's cap still leaves its account** beside `beside` bytes of its own (ABI 52): the cap in whole pages, as
/// the account holds it, less what the account has mapped and `beside`; unbounded for no cap (`cap` zero).
fn under_cap(account: &Account, cap: u64, beside: u64) -> u64 {
    if cap == 0 {
        return u64::MAX;
    }
    let granule = account.granule().max(1);
    // its mapped bytes and its pending grants (a made seat's unbacked part), as the account's cap counts them
    let pending = account.promised().saturating_sub(account.held_ahead());
    (cap / granule * granule)
        .saturating_sub(account.own_mapped())
        .saturating_sub(pending)
        .saturating_sub(beside)
}

/// What `account` may still take beside every hold, its own included, once other workspaces give back `freed` bytes of
/// records: the room a new hold, or a record nobody promised, draws from. What they free raises only the device's room,
/// never the load's cap (`cap`, zero for none: [`account_cap`]), so an account short of its own cap counts nothing another
/// workspace could give back (a cap is the model's ceiling, never a claim on another model's seats).
fn beside_holds(account: &Account, cap: u64, freed: u64) -> u64 {
    let held = account.held_ahead();
    account
        .reach()
        .saturating_sub(account.own_mapped())
        .saturating_sub(held)
        .saturating_add(freed)
        .min(under_cap(account, cap, held))
}

/// What `account` may still be granted once other workspaces give back `freed` bytes of records: what the device's budget
/// leaves free beside the other accounts' holds (a grant draws its own hold first), raised by what they free only up to
/// the load's cap ([`beside_holds`]).
fn grantable(account: &Account, cap: u64, freed: u64) -> u64 {
    account
        .reach()
        .saturating_sub(account.own_mapped())
        .saturating_add(freed)
        .min(under_cap(account, cap, 0))
}

/// **A promise over a pool whose store is the key/value disk tier is the block table's** (decision 9 of ADR-0069's
/// amendment of 2026-11-23, the shared rule `BlockTable::hold_the_store_for_one_region`, as the Apple GPU's): the store
/// is promised to one request at a time, the one whose own window passes what the load's budget backs; every other is
/// promised from the card alone and waits for it in its queue (no rotation through the disk).
///
/// A new promise makes the seat (a region is a made seat's), sets the rule at the load's first (the card what the
/// budget backs then, the floor the keep tail a spill leaves), and asks the table for the seat's whole window (the CPU's
/// promise, [`hold_promise`]); the card blocks the table's promises still map are held in the device's budget with the
/// load's other holds ([`promise_hold`]). **No window is mapped at the promise**: a step maps what it writes, the tiered
/// request moving its own oldest blocks to the tier where `P` cannot back them ([`make_card_room`]). A promise the table
/// or the budget cannot give is the shortage it is (the group 39 MEMORY sentence, the promise as it was, the seat given
/// back). A top-up of a standing promise changes nothing (it is the window already); a promise given back falls with
/// the seat's ([`settle`]).
fn hold_tier_promise(
    backend: &mut CpuBackend,
    load: u64,
    slot: usize,
    (previous, now): (usize, usize),
) -> Result<Option<u64>, CpuResidentError> {
    if now == 0 || previous != 0 {
        settle(backend, load);
        if now == 0 {
            trim(backend, load, slot)?;
        }
        return Ok(None);
    }
    let set = |backend: &mut CpuBackend, promise: usize| {
        if let Some(row) = backend.residents_mut().loads.get_mut(&load) {
            row.promises[slot] = promise;
        }
    };
    // (the promise as it was, the table's given back by the settle, the seat cut as a seat nobody promised)
    let take_back = |backend: &mut CpuBackend, sentence: &str| {
        set(backend, previous);
        crate::plugin::note_refusal(&sentence);
        // what the refused promise backed goes back under the one rule of every unmap, the standing promises' hold
        // kept whole ([`unmap_keeping_promises`])
        if let Some(row) = backend.residents().loads.get(&load)
            && let Some(pool) = row.kv_pool.as_ref()
        {
            unmap_keeping_promises(row, || pool.settle_give_back());
        }
        settle(backend, load);
        let _ = trim(backend, load, slot);
        Ok(Some(0))
    };
    // a region is a made seat's: the seat is made as a seat nobody promised yet (its record asks the budget itself)
    if backend
        .residents()
        .loads
        .get(&load)
        .is_some_and(|row| !is_made(row, slot))
    {
        set(backend, previous);
        let made = ensure(backend, load, &[u32::try_from(slot).unwrap_or(u32::MAX)]);
        set(backend, now);
        match made {
            Ok(()) => {}
            Err(refused) if crate::pool_device::cpu_ordinary_busy(&refused) => {
                return take_back(backend, &refused.to_string());
            }
            Err(refused) => {
                set(backend, previous);
                return Err(refused);
            }
        }
    }
    let Some(row) = backend.residents().loads.get(&load) else {
        return Ok(None);
    };
    let (Some(pool), Some(kv), Some(tier)) = (
        row.kv_pool.clone(),
        home_kv(row, slot),
        row.kv_tier.as_ref(),
    ) else {
        return Ok(None);
    };
    let (region, floor) = (kv.region(), tier.floor_blocks());
    if !pool.tiers_one_region() {
        let card = pool.budget_card_blocks().max(floor);
        if let Err(error) = pool.hold_the_store_for_one_region(card, floor) {
            set(backend, previous);
            return Err(invalid(&error.to_string()));
        }
        eprintln!(
            "tenta-backend-cpu kv_disk_tier tier_card_blocks={card} tier_floor_blocks={floor}"
        );
    }
    let block = pool.block_bytes() * 2 * pool.layers() as u64;
    match pool.promise(region, pool.capacity(), floor) {
        Ok(None) => {}
        Ok(Some((wanted, free))) => {
            let short = (wanted.saturating_sub(free).max(1) as u64).saturating_mul(block);
            return take_back(backend, &format!("records-short bytes={short} need=state"));
        }
        Err(error) => {
            set(backend, previous);
            return Err(invalid(&error.to_string()));
        }
    }
    if let Err(short) = restate_hold(row) {
        let bytes = short.asked.saturating_sub(short.free).max(1);
        return take_back(backend, &format!("records-short bytes={bytes} need=state"));
    }
    settle(backend, load);
    Ok(None)
}

/// **Holds what seat `slot`'s new promise may still take** (ABI 50, A12; `reserve_seat` has just
/// written it over `previous`): where another workspace shares the device's budget and this promise
/// turns a seat with neither buffers nor a promise into a promised one, the raise it makes is held, its
/// record in the device's budget (`hold_ahead`, held to the device's room as every promise of its ledger
/// is), so a record fits both at the promise. A new promise on a made seat a growth mapped partway, alone or shared, grows
/// it to its window first (the CPU's whole-window promise). Only that raise or that growth can refuse it: the promise is then taken back (`previous`
/// again) and answered with the blocks the device's budget still holds for the load, so the host's room
/// road asks the other models for room. Any other promise (a top-up of a made or promised seat, one
/// alone on the device) stands as it always did, the load's holds stated again as far as they can be. A
/// promise given back (zero) lets the seat give its record back ([`trim`]). `None`: the promise stands.
pub(crate) fn hold_promise(
    backend: &mut CpuBackend,
    load: u64,
    slot: usize,
    previous: usize,
) -> Result<Option<u64>, CpuResidentError> {
    let Some(row) = backend.residents().loads.get(&load) else {
        return Ok(None);
    };
    let Some(account) = row.budget_account.clone() else {
        return Ok(None);
    };
    // what refused seats took from `P_effective` comes back first, so the raise and its answer read the budget now
    recover(backend, &account);
    let now = row.promises.get(slot).copied().unwrap_or(0);
    // (either decoder's: a load with a tier holds a pool of records)
    if row.kv_tier.is_some() {
        return hold_tier_promise(backend, load, slot, (previous, now));
    }
    // **a promise on a made seat a growth mapped partway maps its window now** (ADR-0069 step 4, the coordinator's
    // decision of 2026-11-23: the CPU promises a request its whole window until the CPU declares a seat image (group 43);
    // then ADR-0055's promise; a made seat's growth is held by nobody): the seat grows whole by the one rule
    // ([`grow_home`], the promises kept whole), and a growth `P` cannot give refuses the promise as the shortage it is,
    // the promise as it was (alone on the device or shared: a made seat's growth is held by nobody either way)
    if previous == 0 && now > 0 && is_made(row, slot) && !maps_its_window(row, slot) {
        let window = row
            .kv_pool
            .as_ref()
            .map_or(row.positions, |pool| pool.capacity());
        if let Err(refused) = grow_home(backend, load, slot, window, Gives::First) {
            if let Some(row) = backend.residents_mut().loads.get_mut(&load) {
                row.promises[slot] = previous;
            }
            crate::plugin::note_refusal(&refused.to_string());
            return Ok(Some(0));
        }
    }
    let Some(row) = backend.residents().loads.get(&load) else {
        return Ok(None);
    };
    let raises = shares_device(row) && previous == 0 && now > 0 && !is_made(row, slot);
    if let (true, Some(charge)) = (raises, charge_of(row)) {
        // (a spare record serves a promised seat with no new memory, ADR-0069 step 4)
        let after = promised_past_spares(row);
        // every promised seat not made yet is held ahead as what its make can ask (C2.2): the hold is raised to what
        // they all need, in full, so an earlier shortfall of the hold cannot outlive a new promise (the review of
        // ace4026af)
        let full = promise_hold(row, &charge, after);
        let window = row.positions.div_ceil(16) as u64;
        let (current, cap) = (account.held_ahead(), account_cap(row));
        let in_p = full.saturating_sub(current);
        let room = beside_holds(&account, cap, 0) / charge.reserve.max(1) * window;
        let refuse = |backend: &mut CpuBackend| {
            if let Some(row) = backend.residents_mut().loads.get_mut(&load) {
                row.promises[slot] = previous;
            }
            // **a promise the budget cannot hold now is a shortage, never a terminal refusal**: the group 39 MEMORY
            // sentence the host's give rule and its wait read (no `429` while a settle or a give-back can free it),
            // its bytes what the raise is really short, the largest of its gaps: of `P` beside every hold, of the load's
            // cap beside its own, of the device's room beside every unbacked promise; the raise itself where none names
            // a gap (a hold the ledger refused otherwise), never a figure made up (the raise is above zero on this road)
            let held = account.held_ahead();
            let of_p = account
                .reach()
                .saturating_sub(account.own_mapped())
                .saturating_sub(held);
            crate::plugin::note_refusal(&promise_short_sentence(
                in_p,
                (
                    in_p.saturating_sub(of_p),
                    in_p.saturating_sub(under_cap(&account, cap, held)),
                    in_p.saturating_sub(backend.room_beside(0)),
                ),
            ));
            Ok(Some(room))
        };
        // a raise the device's budget or its room refuses asks once more after other workspaces' idle seats went back: one
        // give-back frees what both need (records closing a gap of `P`, unbacked promises closing the room's), or nothing
        if in_p > 0 && account.hold_ahead(full).is_err() {
            let budget_holds = |freed: Freed| beside_holds(&account, cap, freed.records) >= in_p;
            let ask = if budget_holds(Freed::default()) {
                Ask::Room
            } else {
                Ask::Records
            };
            let given = give_back_idle(backend, load, ask, |backend, freed| {
                budget_holds(freed) && room_after(backend, in_p, freed)
            });
            let held = given.map(|givers| {
                let held = account.hold_ahead(full).is_ok();
                givers.settle(backend);
                held
            });
            if held != Some(true) {
                return refuse(backend);
            }
        }
    }
    settle(backend, load);
    if now == 0 {
        trim(backend, load, slot)?;
    }
    Ok(None)
}

/// **The group 39 sentence of a promise the device's budget could not hold** (`in_p` the raise, the gaps of `P` beside
/// every hold, of the load's cap and of the device's room beside every unbacked promise): `need=state` with the largest
/// gap (the raise itself where none names one), which the host's give rule reads; **`need=room` where only the device's
/// live room is short** (ADR-0013 amendment of 2026-12-05): `P` and the cap hold the raise, the idle seats of this
/// process were already asked, and what is missing is memory held outside this server, which the host waits for and
/// never answers as never fitting.
pub(crate) fn promise_short_sentence(
    in_p: u64,
    (of_p, of_cap, of_room): (u64, u64, u64),
) -> String {
    if of_p == 0 && of_cap == 0 && of_room > 0 {
        return format!("records-short bytes={of_room} need=room");
    }
    let short = of_p.max(of_cap).max(of_room);
    let short = if short == 0 { in_p } else { short };
    format!("records-short bytes={short} need=state")
}

/// **What the device's one budget leaves a load's seats now** (ABI 50, A12; `get_seat_capacity`): the
/// free blocks the made seats and the records `P` still holds for it can back (`None` for a load whose
/// seats are made at its seal, whose figures stand), and the bytes its records and seats hold (the
/// records of `P`, every made seat one). `None` under every other pool kind.
pub(crate) fn one_budget_room(
    backend: &CpuBackend,
    row: &CpuResidentLoad,
) -> Option<(Option<u64>, u64)> {
    let account = row.budget_account.as_ref()?;
    // the figures read the budget as the device can give it now (a refused seat's shrink recovered)
    recover(backend, account);
    let mapped = account.own_mapped();
    let Some(charge) = charge_of(row).filter(|_| on_demand(row)) else {
        return Some((None, mapped));
    };
    // the bytes the seats really hold: their records of `P`, every made seat one (C2.2), mapped and the unbacked part
    // pending beside it
    let held = mapped
        .saturating_add(
            row.seat_unbacked
                .values()
                .map(HeldGrant::bytes)
                .fold(0, u64::saturating_add),
        )
        .saturating_add(
            row.spare_seats
                .values()
                .map(SpareSeat::unbacked_bytes)
                .fold(0, u64::saturating_add),
        );
    let window = row.positions.div_ceil(16) as u64;
    // the made seats' windows less what they hold or are promised, and every spare record's whole window (a seat takes
    // it with no new memory, ADR-0069 step 4)
    let spare_free = (row.spare_seats.len() as u64).saturating_mul(window);
    let made_free: u64 = spare_free
        + (0..row.acquired.len())
            .filter(|slot| is_made(row, *slot))
            .map(|slot| {
                let used = row
                    .held
                    .get(slot)
                    .copied()
                    .unwrap_or(0)
                    .max(row.promises.get(slot).copied().unwrap_or(0));
                window.saturating_sub(used as u64)
            })
            .sum::<u64>();
    // the records the device's budget still holds for this load, beside its own hold (no seat of it is free of `P`),
    // within its cap
    let left = beside_holds(account, account_cap(row), 0);
    let seats = left / charge.reserve.max(1);
    Some((
        Some(made_free.saturating_add(seats.saturating_mul(window))),
        held,
    ))
}

/// **`get_seat_supply`** (advisory): the ids not acquired, the id range's bound and what a seat
/// costs at acquire.
pub(crate) fn supply(
    backend: &CpuBackend,
    context: &SeatContextRepr,
) -> Result<SeatSupplyRepr, CpuResidentError> {
    if context.slot != 0 {
        return Err(invalid("get_seat_supply names the workspace, slot zero"));
    }
    let load = workspace_load(backend, context, GroupFunction::GetSeatSupply)?;
    let row = backend
        .residents()
        .loads
        .get(&load)
        .ok_or_else(|| invalid("the load"))?;
    let ids = row.acquired.len() as u64;
    let free_ids = row.acquired.iter().filter(|live| !**live).count() as u64;
    // where another workspace shares the device's budget a decoder's id costs nothing at acquire (its record and its memory
    // are asked at its promise)
    let cost = charge_of(row)
        .filter(|_| on_demand(row) && !shares_device(row))
        .map_or(0, |c| c.reserve);
    // the room the ledger could still promise, in whole seats, when a seat costs memory: the device's room less every
    // unbacked promise, every growth's rule (ADR-0016 amendment of 2026-11-17)
    // a spare record is a seat the workspace takes with no new memory (ADR-0069 step 4)
    let spares = row.spare_seats.len() as u64;
    let mut free = backend
        .room_now()
        .checked_div(cost)
        .map_or(free_ids, |seats| free_ids.min(seats.saturating_add(spares)));
    // **under one budget (ABI 50) the seats the device's `P` still holds for this workspace** (A12): what the device's
    // budget leaves it beside every other workspace's maps and holds and its own hold, in whole records (every seat one,
    // C2.2); where another workspace shares the budget an id costs nothing at acquire (`cost` is zero), so only the ids
    // bound it
    if let Some(account) = row.budget_account.as_ref() {
        // the supply reads the budget as the device can give it now (a refused seat's shrink recovered)
        recover(backend, account);
    }
    if let Some(account) = row.budget_account.as_ref()
        && cost > 0
    {
        let left = beside_holds(account, account_cap(row), 0);
        free = free.min((left / cost).saturating_add(spares));
    }
    Ok(SeatSupplyRepr {
        struct_size: std::mem::size_of::<SeatSupplyRepr>(),
        free_seats: free,
        id_bound: ids.max(1),
        seat_acquire_bytes: cost,
        reserved: 0,
    })
}

/// Tests: **joins the device's budget again under the load's policy as it stands now** (a test that
/// turns a sealed load into a one-budget one, or changes its `P`), its made seats' records mapped on the
/// new account; the old account is given back first.
#[cfg(test)]
pub(crate) fn rejoin_device_budget(backend: &mut CpuBackend, load: u64) {
    let device = backend.device_budget().clone();
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .expect("the load");
    let made: Vec<usize> = (0..row.acquired.len())
        .filter(|slot| is_made(row, *slot))
        .collect();
    let charge = charge_of(row).filter(|_| on_demand(row));
    let (seat_reserve, seat_backed) = charge.map_or((0, 0), |c| (c.reserve, c.backed));
    // the records of `P` beside the seats are the begin's (a text encoder's caches, pending until its seal); a seat made
    // under another pool kind is charged to the device's `Fixed` account, and a rejoin that made it a record of `P` too
    // would hold it twice, so it is refused (a test makes its seats under one budget, or drops them first)
    // a spare record is a made seat too (ADR-0069 step 4)
    let records = made.len() as u64 + row.spare_seats.len() as u64;
    let begin_records = row
        .pool_reserved
        .checked_sub(records * seat_reserve)
        .expect("a rejoin with seats made outside the device's one budget");
    let begin_backed = row.pool_backed.saturating_sub(records * seat_backed);
    let begin_pending = row.loading_records.is_some();
    row.seat_unbacked.clear();
    for spare in row.spare_seats.values_mut() {
        spare.unbacked = None;
    }
    row.loading_records = None;
    // the old account goes back whole: the pool's extents leave it first
    if let Some(pool) = row.kv_pool.as_ref() {
        pool.adopt_account(None).expect("no account refuses");
    }
    row.budget_account = None;
    let Some(p) = crate::placement::one_budget(&row.policy) else {
        row.pool_reserved = 0;
        row.pool_backed = 0;
        return;
    };
    let account = Arc::new(device.account(p, granule()).expect("one P a device"));
    // the plan's cap, as the seal puts it on the account ([`cap_account`])
    let cap = account_cap(row);
    if cap > 0 {
        account.cap(cap);
    }
    // the pool's backed extents are the new account's grants first, then the seats' own parts as the new account
    // figures them (a pool of an account takes the seats' windows)
    if let Some(pool) = row.kv_pool.as_ref() {
        pool.adopt_account(on_demand(row).then(|| Arc::clone(&account)))
            .expect("the extents fit P");
    }
    let charge = charge_of(row).filter(|_| on_demand(row));
    // the seats' figures are their whole records, their grants their own parts (the windows are the extents')
    let (seat_reserve, seat_backed) = charge.map_or((0, 0), |c| (c.reserve, c.backed));
    let (own_reserve, own_backed) = charge.map_or((0, 0), |c| (c.own(), c.own_backed()));
    // the begin's records move across as they stood: granted and pending before the seal, mapped after it
    if begin_records > 0 {
        let granted = HeldGrant::request(&account, begin_records).expect("the records fit P");
        if begin_pending {
            row.loading_records = Some(granted);
        } else {
            granted.mapped();
        }
    }
    // every made seat's record as `make_live` takes it: its backed part mapped, the rest pending on the seat
    if charge.is_some() {
        for slot in &made {
            let mut grant = HeldGrant::request(&account, own_reserve).expect("the records fit P");
            let unbacked = grant.split_off(own_reserve - own_backed);
            grant.mapped();
            if let Some(unbacked) = unbacked {
                row.seat_unbacked.insert(*slot, unbacked.kept());
            }
        }
        for spare in row.spare_seats.values_mut() {
            let mut grant = HeldGrant::request(&account, own_reserve).expect("the records fit P");
            spare.unbacked = grant
                .split_off(own_reserve - own_backed)
                .map(HeldGrant::kept);
            grant.mapped();
        }
    }
    row.pool_reserved = begin_records + records * seat_reserve;
    row.pool_backed = begin_backed + records * seat_backed;
    row.budget_account = Some(account);
}

/// Tests: **a fault a test injects into the next seat allocations** (`make_live`), counted down: the
/// allocation that brings the count to zero panics, as an allocator that fails mid-way would.
#[cfg(test)]
pub(crate) mod tests_fault {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

    static PANIC_AT: AtomicU32 = AtomicU32::new(0);
    static ROOM_AT: AtomicU64 = AtomicU64::new(u64::MAX);
    static FAIL_AT: AtomicU32 = AtomicU32::new(0);
    static REFUSE_AT: AtomicU32 = AtomicU32::new(0);

    /// The fault, disarmed when dropped, so a test that fails cannot leave it armed for the next one.
    pub(crate) struct Armed;

    impl Drop for Armed {
        fn drop(&mut self) {
            PANIC_AT.store(0, Ordering::SeqCst);
            FAIL_AT.store(0, Ordering::SeqCst);
            REFUSE_AT.store(0, Ordering::SeqCst);
            ROOM_AT.store(u64::MAX, Ordering::SeqCst);
        }
    }

    /// The next seat allocation finds the device's room stated at `room` (a live `MemAvailable` that fell while the seat
    /// is made), once, while the answer lives.
    #[must_use = "the fault is disarmed when this is dropped"]
    pub(crate) fn room_falls_at_allocation(room: u64) -> Armed {
        ROOM_AT.store(room, Ordering::SeqCst);
        Armed
    }

    /// The room the next seat allocation finds, once.
    pub(super) fn room_at_allocation() -> Option<u64> {
        let room = ROOM_AT.swap(u64::MAX, Ordering::SeqCst);
        (room != u64::MAX).then_some(room)
    }

    /// The `n`th seat allocation from now fails (an allocator that has no memory to give; zero: none), while the
    /// answer lives.
    #[must_use = "the fault is disarmed when this is dropped"]
    pub(crate) fn fail_at_allocation(n: u32) -> Armed {
        FAIL_AT.store(n, Ordering::SeqCst);
        Armed
    }

    /// The `n`th seat allocation from now is refused for a reason other than memory (zero: none), while the answer
    /// lives.
    #[must_use = "the fault is disarmed when this is dropped"]
    pub(crate) fn refuse_at_allocation(n: u32) -> Armed {
        REFUSE_AT.store(n, Ordering::SeqCst);
        Armed
    }

    /// The `n`th seat allocation from now panics (zero: none), while the answer lives.
    #[must_use = "the fault is disarmed when this is dropped"]
    pub(crate) fn panic_at_allocation(n: u32) -> Armed {
        PANIC_AT.store(n, Ordering::SeqCst);
        Armed
    }

    /// Counts one seat allocation down: panics at the armed panic; `Some(true)` at the armed failure for want of
    /// memory, `Some(false)` at the armed refusal for another reason.
    pub(super) fn seat_allocation() -> Option<bool> {
        let left = PANIC_AT.load(Ordering::SeqCst);
        if left > 0 {
            PANIC_AT.store(left - 1, Ordering::SeqCst);
            assert!(left != 1, "an injected seat-allocation fault");
        }
        let left = FAIL_AT.load(Ordering::SeqCst);
        if left > 0 {
            FAIL_AT.store(left - 1, Ordering::SeqCst);
            if left == 1 {
                return Some(true);
            }
        }
        let left = REFUSE_AT.load(Ordering::SeqCst);
        if left > 0 {
            REFUSE_AT.store(left - 1, Ordering::SeqCst);
            if left == 1 {
                return Some(false);
            }
        }
        None
    }
}

#[cfg(test)]
mod cap_room_tests {
    use super::{beside_holds, grantable};
    use tenta_cache::device_ledger::DeviceLedger;

    /// **What freed records add to a capped account is held to its cap** (ABI 52): an account of a 100-granule device
    /// budget, capped at four granules, holding one mapped and one ahead, beside another account holding 90 mapped: with
    /// nothing freed both figures are the device's (nine granules free, eight beside its own hold); freeing 50 granules of the
    /// other's records raises them only to what the cap leaves (three granules to be granted, two beside its hold), and with
    /// no cap to the device's room; a cap already reached leaves nothing to count.
    ///
    /// **Mutation caught:** either figure without the cap, the cap read without what the account holds ahead, or the cap
    /// read in bytes not whole granules.
    #[test]
    fn freed_records_raise_a_capped_accounts_room_only_to_its_cap() {
        let granule = 4096;
        let ledger = DeviceLedger::new();
        let capped = ledger.account(100 * granule, granule).expect("an account");
        let other = ledger
            .account(100 * granule, granule)
            .expect("a second account");
        other.mapped(other.request(90 * granule).expect("the other's records"));
        capped.mapped(capped.request(granule).expect("one granule"));
        capped.hold_ahead(granule).expect("one ahead");
        let cap = 4 * granule + granule / 2;
        capped.cap(cap);
        assert_eq!(
            grantable(&capped, cap, 0),
            3 * granule,
            "the cap binds before the device's nine"
        );
        assert_eq!(beside_holds(&capped, cap, 0), 2 * granule);
        assert_eq!(
            grantable(&capped, cap, 50 * granule),
            3 * granule,
            "freed records do not raise a cap"
        );
        assert_eq!(beside_holds(&capped, cap, 50 * granule), 2 * granule);
        capped.cap(0);
        assert_eq!(
            grantable(&capped, 0, 0),
            9 * granule,
            "the device's free room beside the other's holds"
        );
        assert_eq!(beside_holds(&capped, 0, 0), 8 * granule);
        assert_eq!(grantable(&capped, 0, 50 * granule), 59 * granule);
        capped.cap(2 * granule);
        assert_eq!(grantable(&capped, 2 * granule, 50 * granule), granule);
        assert_eq!(
            beside_holds(&capped, 2 * granule, 50 * granule),
            0,
            "at its cap with its hold"
        );
    }
}

#[cfg(test)]
mod ask_tests {
    use super::{Ask, Freed, SeatCharge, freeing, moves};

    /// **One ledger: what an idle seat's give-back moves** (ADR-0016 amendment of 2026-11-17; ADR-0069 step 2a): any seat
    /// moves an ask of records of `P`; an ask the device's room refuses is moved only by a seat that carries an unbacked
    /// promise, since a backed seat's pages are not counted available before they are. What a give-back frees is the
    /// seat's records and its unbacked part.
    ///
    /// **Mutation caught:** a fully backed seat counted for an ask the device's room refuses.
    #[test]
    fn a_room_short_ask_is_moved_only_by_an_unbacked_promise() {
        let backed = SeatCharge {
            reserve: 8 << 20,
            backed: 8 << 20,
            fixed: 0,
            kv: 0,
        };
        let promising = SeatCharge {
            reserve: 8 << 20,
            backed: 6 << 20,
            fixed: 0,
            kv: 0,
        };
        for charge in [&backed, &promising] {
            assert!(moves(Ask::Records, charge));
        }
        assert!(!moves(Ask::Room, &backed));
        assert!(moves(Ask::Room, &promising));
        let freed = [&backed, &promising]
            .iter()
            .fold(Freed::default(), |freed, charge| {
                freeing(freed, charge.reserve, charge.backed)
            });
        assert_eq!((freed.records, freed.promised), (16 << 20, 2 << 20));
    }

    /// **A promise short of the device's room alone says `need=room`; any gap of `P` or the cap says `need=state`**
    /// (ADR-0013 amendment of 2026-12-05): the host waits for room held outside the server and gives its own records
    /// for a gap of the budget.
    ///
    /// **Mutation.** Answer `need=state` for the room alone, or `need=room` beside a gap of `P`: this fails.
    #[test]
    fn a_promise_short_of_the_devices_room_alone_names_it() {
        use super::promise_short_sentence;
        assert_eq!(
            promise_short_sentence(8192, (0, 0, 4096)),
            "records-short bytes=4096 need=room"
        );
        assert_eq!(
            promise_short_sentence(8192, (2048, 0, 4096)),
            "records-short bytes=4096 need=state"
        );
        assert_eq!(
            promise_short_sentence(8192, (0, 1024, 0)),
            "records-short bytes=1024 need=state"
        );
        assert_eq!(
            promise_short_sentence(8192, (0, 0, 0)),
            "records-short bytes=8192 need=state"
        );
    }
}
