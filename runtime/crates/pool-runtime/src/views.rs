// =============================================================================
// File: views.rs
// Description: The engine state the pool manager reads but does not own (ADR-0069 step 2b-1, plan §3.1 items 6-9): what holds blocks in flight, the table a row is sent to, the engine's hooks, the seats and blocks a transfer holds, and the record pools' demand on the one budget.
// Example: if !device.in_flight().at_rest() { return Ok(0); }
// =============================================================================

//! **Engine state is reached, not moved** (ADR-0069: a backend supplies its device trait and its
//! kernels). The manager asks these views where today's AMD code reads the engine's fields: the
//! chained passes, the draft run ahead and the pending verifies; a transfer's holds; the state
//! records', verify shadows' and rings' charges. Each view moves into shared code with the step
//! that owns its state (step 3 the transfer holds, step 4 the records).

use std::collections::BTreeSet;

/// **What holds blocks in flight** (AMD `chained_in_flight()`, `ahead`, `pending`). The roads read
/// the three apart: relocation refuses on any of them, a room road refuses on `chained` and settles
/// `ahead`, a spill job commits only with `chained == 0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InFlight {
    /// Chained passes in flight.
    pub chained: usize,
    /// A draft run ahead and still on the card.
    pub ahead: bool,
    /// A verify that has run and is not committed.
    pub pending_verify: bool,
}

impl InFlight {
    /// **At a committed safe point**: nothing of the three in flight.
    #[must_use]
    pub const fn at_rest(self) -> bool {
        self.chained == 0 && !self.ahead && !self.pending_verify
    }
}

/// **Which device table a row is sent to** ([`crate::ComputeOrder::send_row`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowTable {
    /// The pool's block table the kernels read.
    Pool,
    /// A grid card's append table by true block (AMD's `KvTable::take_append` row, ADR-0049 S24-8).
    GridAppend,
}

/// **The engine's hooks**: work only the engine can do, which a pool road asks for.
pub trait EngineHooks {
    /// **Reads a draft run ahead into its proposals** (AMD `settle_ahead`), so the blocks it holds
    /// may move.
    fn settle_ahead(&mut self);

    /// **Tells the drafter whether `seat` holds a promise now**, so its dry ring pool hands a
    /// newcomer the ring of a seat whose request is over first (AMD `note_drafter_promise`).
    fn note_promise(&mut self, seat: usize, promised: bool);

    /// **Takes back a streamed pass a failed word left in flight** (AMD `recover_kv_ring`: its
    /// gates opened and its copies waited a bounded time, or the ring given up): what makes
    /// [`crate::ComputeOrder::quiesce`] cover the streamed copies after a failure. Nothing for a ring
    /// at rest, and nothing on a device without one.
    fn recover_ring(&mut self);
}

/// **What a transfer holds**, which no spill, relocation or renumbering may touch (the transfer
/// engine owns it from step 3).
pub trait MoveHolds {
    /// Whether a transfer holds `seat` (AMD `transfer_holds_seat`).
    fn holds_seat(&self, seat: usize) -> bool;

    /// The card blocks an asynchronous import's chain has planned (AMD `import_chain_blocks`).
    fn chain_blocks(&self) -> BTreeSet<u32>;
}

/// **How a block move is ordered against the card's copy queue** (the plan §3.1 item 10): the
/// device's until the transfer engine owns its banks and jobs (step 3). A relocation asks it before
/// the block table moves anything ([`crate::SeatPool::relocate_and_cut`]).
pub trait BlockMoveOrder: crate::DeviceErrors {
    /// **Whether no copy job of the card is pending**: a relocation moves single-holder blocks an
    /// export's copies may read, so it runs only where none is (AMD `CardTransfer::jobs_idle`). A
    /// device with no copy queue answers `true`.
    fn jobs_idle(&self) -> bool;

    /// **Orders a move of the blocks at `touched` (device ranges) after every copy that names them**
    /// (AMD `CardTransfer::order_before_block_moves`: the staging banks waited, every touching job
    /// drained); `&[]` drains none and only checks the queue. A device with no copy queue answers
    /// `Ok(())`.
    ///
    /// # Errors
    /// A queue lost without a certain retirement, now or before: no block may move (ADR-0032).
    fn order_before_block_moves(
        &mut self,
        touched: &[(crate::DeviceAddr, crate::DeviceAddr)],
    ) -> Result<(), Self::Error>;
}

/// **What one seat's records charge the one budget** (AMD `seat_record_charges`): its state page,
/// its verify shadow and its drafter ring, each zero where it is not a record of `P`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecordCharges {
    pub state: u64,
    pub shadow: u64,
    pub ring: u64,
}

/// **The record pools' demand on the one budget** (state pages, verify shadows, drafter rings),
/// until step 4 moves the record pools into shared code.
pub trait RecordDemand: crate::DeviceErrors {
    /// The granule the records are charged in, `None` where they are backed at the cut.
    fn record_granule(&self) -> Option<u64>;

    /// The bytes of records mapped and held by no seat, which a give-back can free.
    fn spare_record_bytes(&self, granule: u64) -> u64;

    /// **The record bytes the promised seats (and `region`, where named) still need mapped**, less
    /// what the spare records cover; `optional` counts the drafting records too.
    fn records_still_wanted(&self, region: Option<usize>, optional: bool) -> u64;

    /// What one seat's records charge.
    fn seat_record_charges(&self) -> RecordCharges;

    /// **The bytes `seat`'s verify records add to [`Self::records_still_wanted`]** with `seat` named
    /// (its shadow; `PoolRecords::verify_records_of`): what its request leaves of the budget by
    /// running undrafted. Zero for a device that charges no verify record.
    fn verify_records_of(&self, _seat: usize) -> u64 {
        0
    }

    /// **Gives the spare records back** (and the drafter's spare rings): the `make_room` of
    /// [`crate::PoolArena::map_extent`].
    ///
    /// # Errors
    /// The device's refusal to unmap.
    fn give_back_spare_records(&mut self) -> Result<(), Self::Error>;
}

#[cfg(test)]
mod tests {
    use super::InFlight;

    /// **At rest is none of the three**: a chained pass, a draft ahead or a pending verify each
    /// keeps the pool from moving blocks.
    #[test]
    fn at_rest_is_none_of_the_three() {
        assert!(InFlight::default().at_rest());
        for held in [
            InFlight {
                chained: 1,
                ..InFlight::default()
            },
            InFlight {
                ahead: true,
                ..InFlight::default()
            },
            InFlight {
                pending_verify: true,
                ..InFlight::default()
            },
        ] {
            assert!(!held.at_rest(), "{held:?}");
        }
    }
}
