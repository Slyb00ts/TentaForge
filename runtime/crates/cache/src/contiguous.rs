// =============================================================================
// File: contiguous.rs
// Description: block gather -> contiguous materialization -> bind, as three steps with a cost.
// Example: BlockGather::over(&blocks)?.materialize(budget)?.bind(state)?
// =============================================================================

//! A backend that needs its key/value state contiguous does not get it for free, and the cost is
//! not an implementation detail of a copy somewhere. Chapter 18 makes it a step of the plan, with
//! its bytes and its extra memory declared, because that cost is what decides whether the placement
//! is worth having at all — a materialisation that does not fit in the memory budget invalidates
//! the placement rather than being paid for anyway.
//!
//! The three steps are three types. There is no `materialize` on a plan that has not gathered and
//! no `bind` on one that has not materialised, so the order is not a rule anybody has to follow.
//!
//! The last line of the chapter is the one that is easy to lose: the contiguous copy is **not**
//! block-shared state. It is a private, dense image of a moment, and recording it in the radix as
//! if it were shared blocks would let a fork take a lease on something no other node can see. So
//! [`BoundContiguous`] does not carry a [`tenta_state::LogicalStateHandle`] — it carries the state's
//! identity and nothing the radix will accept — and there is no function in [`crate::radix`] that
//! takes one.

use crate::capacity::CacheGeometry;
use crate::error::{CacheRefusal, CacheResult};
use tenta_core_types::StateVersion;
use tenta_state::identity::StateId;

/// What a materialisation costs, in the units a placement decision is made in.
///
/// Three numbers rather than one: the bytes that have to be copied are time, the bytes that have to
/// exist at once are the constraint that fails, and the number of blocks is what makes a gather
/// expensive independently of its size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MaterializationCost {
    copied_bytes: u64,
    resident_bytes: u64,
    blocks: usize,
}

impl MaterializationCost {
    #[must_use]
    pub const fn copied_bytes(self) -> u64 {
        self.copied_bytes
    }

    /// The bytes that must exist at the same time: the blocks and their dense copy together.
    #[must_use]
    pub const fn resident_bytes(self) -> u64 {
        self.resident_bytes
    }

    #[must_use]
    pub const fn blocks(self) -> usize {
        self.blocks
    }
}

/// Step one: the blocks that will be gathered, and what gathering them costs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockGather {
    geometry: CacheGeometry,
    blocks: usize,
    element_bytes: u64,
}

impl BlockGather {
    /// Declares a gather over the blocks a prefix occupies.
    ///
    /// The number of blocks comes from the geometry, so a gather cannot describe more blocks than
    /// the cache has.
    pub fn over(geometry: CacheGeometry, blocks: usize, element_bytes: u64) -> CacheResult<Self> {
        if blocks == 0 || blocks > geometry.blocks() {
            return Err(CacheRefusal::MaterializationBlocksOutsideCache {
                blocks,
                available: geometry.blocks(),
            });
        }
        if element_bytes == 0 {
            return Err(CacheRefusal::MaterializationElementOfNoBytes { blocks });
        }
        Ok(Self {
            geometry,
            blocks,
            element_bytes,
        })
    }

    /// What this gather and the copy after it will cost.
    pub fn cost(self) -> CacheResult<MaterializationCost> {
        // The extent of the run comes from the descriptor, not from two of its accessors
        // multiplied here. Until 2026-08-25 this read
        // `blocks.checked_mul(block_positions()).checked_mul(row_elements())`, which is the cache's
        // extent derived a second time outside `capacity.rs` — and `capacity_has_one_source` read
        // only the `*` operator, so the method spelling walked past the rule that exists for it.
        let elements = self
            .geometry
            .block_run_elements(self.blocks)
            .map_err(CacheRefusal::Capacity)?;
        let copied =
            (elements as u64)
                .checked_mul(self.element_bytes)
                .ok_or(CacheRefusal::Capacity(
                    crate::capacity::CapacityRefusal::OffsetOverflow { at: elements },
                ))?;
        // The source blocks and the dense copy are both resident while the copy runs. That is the
        // number a budget fails on, and reporting only the copy is how a materialisation fits on
        // paper and does not fit on the device.
        let resident = copied.checked_mul(2).ok_or(CacheRefusal::Capacity(
            crate::capacity::CapacityRefusal::OffsetOverflow { at: elements },
        ))?;
        Ok(MaterializationCost {
            copied_bytes: copied,
            resident_bytes: resident,
            blocks: self.blocks,
        })
    }

    /// Step two, if the budget admits it.
    ///
    /// A budget that does not admit the cost is not a reason to copy anyway: the refusal is what
    /// invalidates the placement, and the planner picks another one.
    pub fn materialize(self, budget_bytes: u64) -> CacheResult<ContiguousImage> {
        let cost = self.cost()?;
        if cost.resident_bytes() > budget_bytes {
            return Err(CacheRefusal::MaterializationExceedsBudget {
                needed: cost.resident_bytes(),
                available: budget_bytes,
            });
        }
        Ok(ContiguousImage { cost })
    }
}

/// Step two: a dense image exists, and it cost what the plan said.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContiguousImage {
    cost: MaterializationCost,
}

impl ContiguousImage {
    #[must_use]
    pub const fn cost(self) -> MaterializationCost {
        self.cost
    }

    /// Step three: the image is bound to the state and version it is an image of.
    #[must_use]
    pub const fn bind(self, state: StateId, version: StateVersion) -> BoundContiguous {
        BoundContiguous {
            state,
            version,
            cost: self.cost,
        }
    }
}

/// Step three: a bound contiguous image.
///
/// It names the state and the version it was taken from and carries nothing the radix accepts. That
/// absence is the contract: a dense image is one submit's private copy, and a node that shared it
/// would be offering a lease on memory no other node can reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundContiguous {
    state: StateId,
    version: StateVersion,
    cost: MaterializationCost,
}

impl BoundContiguous {
    #[must_use]
    pub const fn state(self) -> StateId {
        self.state
    }

    #[must_use]
    pub const fn version(self) -> StateVersion {
        self.version
    }

    #[must_use]
    pub const fn cost(self) -> MaterializationCost {
        self.cost
    }
}
