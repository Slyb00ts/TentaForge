// =============================================================================
// File: pricing.rs
// Description: The one part-list model of a working set every backend prices by (ADR-0069 step 7; ABI 51's parts): a backend's allocations listed by part (code, tables, pass scratch, graphs, exchange) with the figures outside the budget, priced once by the device's charge (each allocation to the page as a ledger counts it, then to the granule as the driver charges it) into the `WorkingSetRepr` `plan_working_set_bytes` answers; and the records of `P` a seat takes, through one trait a backend implements from its own constants. Moved from AMD's `placement::counted` and `runner_working_set`.
// Example: let working = price(&parts, AllocationCharge { page: 4_096, granule: 2 << 20 })?;
// =============================================================================

//! **The arithmetic is the shared crate's, the lists the backend's.** A backend lists every device allocation its
//! runner and its engine make beside the weights and the cache, by the part ABI 51 names it under, from the byte
//! lists those allocations are cut from; [`price`] turns the lists into the answer, so no backend writes the rounding
//! or the sums again. **The parts add up to `budgeted`** (`WorkingSetRepr::attributed_bytes`, which ABI 51's `admit`
//! holds to it) **less what the backend lists as no part's** ([`WorkingParts::unattributed`]): every allocation is in
//! one list. A backend whose entries are already its ledger's charges (the CPU's, sums of a seat's allocations each
//! charged to the page) prices them under a charge of one byte, its own count of allocations stated.
//!
//! **Tables are code** (the coordinator's ruling of 2026-11-22, no ABI field for them): an engine's vector table,
//! counters and row tables ([`WorkingParts::tables`]) are priced into `code_bytes` beside the runner's code, each its
//! own allocation, never a share of another list.
//!
//! **The seams a backend fills** ([`Pricing`]): its charge, its parts for a shape and a query of its own, and the
//! records of `P` one seat takes. AMD, NVIDIA and the Apple GPU answer through it, and the host's
//! `backend::stated_seat_records` reads their seat records through it; the CPU adopts it in its own slice.

use std::fmt;
use tenta_device::plugin::repr::WorkingSetRepr;

/// **How the device counts and charges one allocation**: rounded up to `page` as its ledger records it, then to
/// `granule` as the driver charges a budget for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocationCharge {
    pub page: u64,
    pub granule: u64,
}

/// **A working set's allocations, by the part ABI 51 names each under**: each list one entry an allocation, its
/// requested bytes; and the figures that are no device allocation of the budget.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkingParts {
    /// The runner's code, argument arenas and queue buffers.
    pub code: Vec<u64>,
    /// The engine's vector table, counters and row tables: priced as code.
    pub tables: Vec<u64>,
    /// Every other engine buffer a pass reads and writes.
    pub pass_scratch: Vec<u64>,
    /// Recorded graphs.
    pub graphs: Vec<u64>,
    /// An exchange's or a seam's buffers on this device.
    pub exchange: Vec<u64>,
    /// **Allocations no part of ABI 51 names**, counted in `bytes` and `budgeted` and in no part (the remainder the
    /// host prints as `unattributed`): the CPU's hybrid seats' states and windows and Whisper's cross regions and self
    /// caches, a sequence's state until they are records of `P` (ADR-0069 step 4), when this list shrinks.
    pub unattributed: Vec<u64>,
    /// **The allocations the backend counts, where it states them** (`None`: one an entry of the lists): the host's
    /// charge of a working set prices a granule an allocation where the backend's budget prices less
    /// (`charged_working_set`), so a backend whose entries are sums of several allocations (the CPU's) states its own
    /// count, the figure byte for byte.
    pub allocations: Option<u64>,
    /// A second weight layout sized at the load (outside the budget's rule).
    pub weights_prepared: u64,
    /// Host bytes the backend allocates for the workspace beyond its weights.
    pub host_held: u64,
    /// The part of the weight arena kept in host memory.
    pub host_resident_weights: u64,
    /// The weights uploaded to the device, zero for the manifest's arena.
    pub device_weights: u64,
}

/// **A working set past sixty-four bits**: a figure that does not fit, which a backend answers as its own refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PricedPastSixtyFourBits;

impl fmt::Display for PricedPastSixtyFourBits {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a working set past sixty-four bits")
    }
}

impl std::error::Error for PricedPastSixtyFourBits {}

/// **The working set `parts` cost under `charge`**: `allocations` every entry of every list (or the backend's stated
/// count); `bytes` their sum each rounded to the page; `budgeted` their sum each rounded to the page and then the
/// granule; each part its own lists' charged sum (`code_bytes` the code's and the tables'), so the parts are `budgeted`
/// exactly, less the [`WorkingParts::unattributed`] the backend lists.
///
/// # Errors
/// A figure past sixty-four bits.
pub fn price(
    parts: &WorkingParts,
    charge: AllocationCharge,
) -> Result<WorkingSetRepr, PricedPastSixtyFourBits> {
    let aligned = |requested: u64| {
        requested
            .checked_next_multiple_of(charge.page.max(1))
            .ok_or(PricedPastSixtyFourBits)
    };
    let charged = |requested: u64| {
        aligned(requested)?
            .checked_next_multiple_of(charge.granule.max(1))
            .ok_or(PricedPastSixtyFourBits)
    };
    let sum = |list: &[u64], each: &dyn Fn(u64) -> Result<u64, PricedPastSixtyFourBits>| {
        list.iter().try_fold(0_u64, |total, requested| {
            total
                .checked_add(each(*requested)?)
                .ok_or(PricedPastSixtyFourBits)
        })
    };
    let lists = [
        &parts.code,
        &parts.tables,
        &parts.pass_scratch,
        &parts.graphs,
        &parts.exchange,
        &parts.unattributed,
    ];
    let mut bytes = 0_u64;
    let mut allocations = 0_u64;
    for list in lists {
        bytes = bytes
            .checked_add(sum(list, &aligned)?)
            .ok_or(PricedPastSixtyFourBits)?;
        allocations = allocations
            .checked_add(list.len() as u64)
            .ok_or(PricedPastSixtyFourBits)?;
    }
    let code = sum(&parts.code, &charged)?
        .checked_add(sum(&parts.tables, &charged)?)
        .ok_or(PricedPastSixtyFourBits)?;
    let pass_scratch = sum(&parts.pass_scratch, &charged)?;
    let graphs = sum(&parts.graphs, &charged)?;
    let exchange = sum(&parts.exchange, &charged)?;
    let unattributed = sum(&parts.unattributed, &charged)?;
    let budgeted = [pass_scratch, graphs, exchange, unattributed]
        .into_iter()
        .try_fold(code, u64::checked_add)
        .ok_or(PricedPastSixtyFourBits)?;
    Ok(WorkingSetRepr {
        struct_size: std::mem::size_of::<WorkingSetRepr>(),
        allocations: parts.allocations.unwrap_or(allocations),
        bytes,
        budgeted,
        host_resident_weight_bytes: parts.host_resident_weights,
        host_held_bytes: parts.host_held,
        pass_scratch_bytes: pass_scratch,
        graph_bytes: graphs,
        code_bytes: code,
        exchange_bytes: exchange,
        weights_prepared_bytes: parts.weights_prepared,
        device_weight_bytes: parts.device_weights,
    })
}

/// **The allocations of `list` that are not `taken`**, each entry of `taken` removing one equal entry of `list` (an
/// engine's buffers less its tables, where a backend lists the tables among the engine's buffers); `None` where an
/// entry of `taken` is no allocation of `list`, so a table is always its own allocation and never a share of another.
#[must_use]
pub fn without(list: &[u64], taken: &[u64]) -> Option<Vec<u64>> {
    let mut rest = list.to_vec();
    for table in taken {
        let at = rest.iter().position(|bytes| bytes == table)?;
        rest.remove(at);
    }
    Some(rest)
}

/// **The records of `P` one seat takes**, as a backend states them: its state record and, where the model verifies,
/// what its verify takes beside it (AMD's shadow; the Apple GPU's checkpoint and replay rows), each in whole granules
/// as the backend maps them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeatRecords {
    pub state: u64,
    pub verify: u64,
}

impl SeatRecords {
    /// What one seat takes from `P`: its state, and its verify's records where it `verifies`.
    #[must_use]
    pub const fn of(&self, verifies: bool) -> u64 {
        if verifies {
            self.state.saturating_add(self.verify)
        } else {
            self.state
        }
    }
}

/// **A backend's pricing, filled from its own constants and allocations**: the charge its device counts by, its
/// working set's parts for a model `Shape` under a `Query` of its own (its pool kind, seats, positions, precision, card
/// and group), and the records of `P` a seat of that shape takes.
pub trait Pricing {
    /// What a backend prices a model by (its shape's representation).
    type Shape: ?Sized;
    /// What else a backend's figure depends on.
    type Query;
    /// The backend's refusal.
    type Error: From<PricedPastSixtyFourBits>;

    /// How the device counts and charges one allocation.
    fn charge(&self) -> AllocationCharge;

    /// **The working set's allocations, by part**, for `shape` under `query`.
    ///
    /// # Errors
    /// A shape or a query the backend does not price.
    fn parts(&self, shape: &Self::Shape, query: &Self::Query) -> Result<WorkingParts, Self::Error>;

    /// **The records of `P` one seat of `shape` takes**, where the backend states them; `None`, and the host's estimate
    /// stands.
    fn seat_records(&self, shape: &Self::Shape) -> Option<SeatRecords>;

    /// **`plan_working_set_bytes`' answer**: [`Self::parts`] priced by [`price`] under [`Self::charge`].
    ///
    /// # Errors
    /// What [`Self::parts`] refuses, or a figure past sixty-four bits.
    fn working_set(
        &self,
        shape: &Self::Shape,
        query: &Self::Query,
    ) -> Result<WorkingSetRepr, Self::Error> {
        Ok(price(&self.parts(shape, query)?, self.charge())?)
    }
}
