// =============================================================================
// File: snapshot_words.rs
// Description: ABI 27 group 29 on Metal (ADR-0053): the budget and the shape of the host-memory
//              store that holds one snapshot page of recurrent state for each prefix handle a
//              hybrid seat publishes.
// Example: backend.set_snapshot_budget(&seat, 4 << 30)?; let store = backend.get_snapshot_store(&seat)?;
// =============================================================================

//! **The pages themselves live with their handles** ([`super::share_words`]): publishing takes a
//! page when the budget holds one, a drop gives it back zeroed. This layer is the host's view of the
//! store: what it may hold, what a page costs, how many are held.
//!
//! Both words name a seat context and act on its workspace; which of its seats is named is not read
//! (the ABI's rule, as group 16's budget and ledger).

use super::share_words::SharedPrefix;
use super::{AppleBackend, AppleHandleKind, AppleRefusal, AppleResult};

use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{SeatContextRepr, SnapshotStoreRepr};

impl AppleBackend {
    /// **`set_snapshot_budget`**: the host bytes the model's store may hold; zero switches it off,
    /// so every publication of a seat that folds a recurrence is a miss. Refused `BUSY` while any
    /// snapshot is held: the host owns the records of those handles, and a store that gave their
    /// pages up under it would answer an attach with no state.
    pub fn set_snapshot_budget(&mut self, seat: &SeatContextRepr, bytes: u64) -> AppleResult<()> {
        let model = self.admit_seat(seat, GroupFunction::SetSnapshotBudget)?;
        self.engine_of(model)?.seat_figures(0)?;
        let record = self
            .engines
            .get_mut(&model)
            .ok_or(AppleRefusal::NoEngine("no engine for this model"))?;
        if SharedPrefix::pages(&record.shares) != 0 {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        record.engine.keep_snapshots(bytes != 0)?;
        record.snapshot_budget = bytes;
        Ok(())
    }

    /// **`get_snapshot_store`**: what one page costs, how many the budget holds, how many live
    /// handles hold now, the grid a seat is snapshotted on, where the pages are (host memory, or
    /// under the pool's budget the device's, records of it), and whether this load promises that a
    /// prompt cut at any multiple of the grid answers the uncut prompt's bits.
    /// A model whose seats rewind has no store to describe.
    pub fn get_snapshot_store(&mut self, seat: &SeatContextRepr) -> AppleResult<SnapshotStoreRepr> {
        let model = self.admit_seat(seat, GroupFunction::GetSnapshotStore)?;
        self.engine_of(model)?.seat_figures(0)?;
        let record = self
            .engines
            .get(&model)
            .ok_or(AppleRefusal::NoEngine("no engine for this model"))?;
        let page_bytes = record.engine.snapshot_page_bytes() as u64;
        if !record.engine.folds_recurrence() || page_bytes == 0 {
            return Err(AppleRefusal::NoEngine(
                "this model's seats rewind: no snapshot store",
            ));
        }
        // **Under the pool's budget the pages are records of it** (`OneBudget(P)`, the memory plan's
        // S5): on the one unified memory they are the only store, held on the device. The page count
        // is advisory there (what the budget's free bytes hold now beside the pages held; a cut of
        // the caches can make more room); a zero snapshot budget still switches the store off.
        let (pages, residence) = match record.engine.snapshot_record_bytes() {
            Some(bytes) => (
                record
                    .engine
                    .budget_free_bytes()
                    .map_or(0, |free| free / bytes.max(1))
                    + SharedPrefix::pages(&record.shares) as u64,
                SnapshotStoreRepr::RESIDENCE_DEVICE,
            ),
            None => (
                record.snapshot_budget / page_bytes,
                SnapshotStoreRepr::RESIDENCE_HOST,
            ),
        };
        Ok(SnapshotStoreRepr {
            struct_size: std::mem::size_of::<SnapshotStoreRepr>(),
            page_bytes,
            pages,
            held: SharedPrefix::pages(&record.shares) as u64,
            grid_positions: record.engine.snapshot_grid(),
            residence,
            // the promise the host cuts a prompt's last snapshot by, for this load alone, and whether it needs no cut
            flags: [
                (
                    record.engine.standing_cut_exact(record.chunk),
                    SnapshotStoreRepr::FLAG_STANDING_CUT_EXACT,
                ),
                (
                    record.engine.snapshots_in_pass(),
                    SnapshotStoreRepr::FLAG_IN_PASS_SNAPSHOTS,
                ),
            ]
            .into_iter()
            .fold(0, |flags, (set, own)| if set { flags | own } else { flags }),
        })
    }
}
