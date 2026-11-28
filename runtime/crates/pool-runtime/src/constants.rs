// =============================================================================
// File: constants.rs
// Description: The per-device constants the pool manager reads (ADR-0069 step 2b-1, plan §3.1 item 12): block positions, extent and granule bytes, the pieces bound, the spill figures (the quantum and the waits, none on a device that spills nothing: 2b-A, ask 4), the compute copies a submission, the engine's widest pass, the host store's geometry and the log prefix; the keep tail and the free marks derived from them; and a device's caps beside its constants, checked together (DeviceRow).
// Example: let tail = constants.keep_tail_blocks();
// =============================================================================

//! **One row a device, its backend's constant tables verbatim** (AMD's row is today's constants,
//! `backends/amd/src/kernels/schedule/pool_device.rs`). The manager reads them and declares no
//! number of its own, so a backend's tables stay where its kernels read them.
//!
//! The shape's `image_order`, `verify_max_tokens`, `graph_widths`, `max_rows_a_call`, `ring` and
//! `id_tables` are not here yet: nothing of the pool manager reads them in step 2b. They come with
//! the slice that reads them (the transfer engine in step 3, the pass planner in step 6, the CPU's
//! adoption for the id-bound tables).

use crate::caps::{DeviceCaps, SpillRoad};
use std::fmt;
use std::time::Duration;
use tenta_cache::kv_extents::ExtentConstants;

/// **What the pool manager reads of a device's constants.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolConstants {
    /// **The extent arithmetic's constants** (`tenta_cache::kv_extents`, ADR-0069 step 2b-0): the
    /// block positions, the extent's bytes, the granule, the page, the most pieces and the extents
    /// a budget holds at least (AMD's `AMD_EXTENTS` row).
    pub extents: ExtentConstants,
    /// **The spill figures**, `None` for a device that spills nothing
    /// ([`DeviceCaps::spill_road`] `None`; ADR-0069 2b-A, ask 4): present exactly where the device
    /// has a spill road ([`DeviceRow::new`]).
    pub spill: Option<SpillConstants>,
    /// Copies one compute submission of a host-tier move carries (AMD `HOST_TIER_COPIES_A_SUBMIT`).
    pub copies_a_compute_submit: usize,
    /// The engine's widest prompt pass in positions (AMD: the schedule engine's `pass`): what a
    /// seat's keep tail covers.
    pub prompt_pass: usize,
    /// The host store's geometry; `None` for a pool without one.
    pub store: Option<StoreGeometry>,
    /// What the pool's log lines start with (AMD `tenta-backend-amd`): the lines are read by
    /// scripts, so their text is an interface.
    pub log_prefix: &'static str,
}

impl PoolConstants {
    /// **A seat's keep tail, in blocks**: the blocks of the engine's widest pass and one more,
    /// which a spill of another seat never moves (AMD: the schedule engine's `keep_tail_blocks`).
    #[must_use]
    pub const fn keep_tail_blocks(&self) -> usize {
        let block = if self.extents.block_positions == 0 {
            1
        } else {
            self.extents.block_positions
        };
        self.prompt_pass.div_ceil(block) + 1
    }

    /// **The free-room marks of the spill ahead**: the low mark is the keep tail and the promised
    /// seats' verify shadows in blocks, the high mark twice it (AMD: the schedule engine's
    /// `free_marks`, which reads the shadows from the record view).
    #[must_use]
    pub const fn free_marks(&self, shadow_blocks: usize) -> (usize, usize) {
        let low = self.keep_tail_blocks().saturating_add(shadow_blocks);
        (low, low.saturating_mul(2))
    }
}

/// **What a device that spills reads of its spill road** (ADR-0069 2b-A, ask 4: apart from the
/// paged figures, so a device with no host store states none).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpillConstants {
    /// The spill quantum in blocks (AMD `SPILL_BLOCKS`).
    pub spill_blocks: usize,
    /// The longest a step waits in its word for the spill job that makes its room (AMD
    /// `STEP_SPILL_WAIT`).
    pub step_spill_wait: Duration,
    /// The longest a synchronous import waits for the spills that make its card room (AMD
    /// `IMPORT_SPILL_WAIT`).
    pub import_spill_wait: Duration,
}

/// **A device's caps beside its pool constants, checked together** (ADR-0069 2b-A, ask 4): the
/// constructor holds only what is true on every backend. A pool's own `host_extents` is not a
/// device fact (AMD answers it a pool, NVIDIA by whether its engine streams), so a device with a
/// spill road may answer `host_extents` false for a pool with no store; only `spill_road: None`
/// implies it false.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceRow {
    caps: DeviceCaps,
    constants: PoolConstants,
}

/// **Why [`DeviceRow::new`] refused a pairing.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceRowRefusal {
    /// The device has no spill road but addresses a host store (`host_extents`).
    HostStoreWithoutSpillRoad,
    /// The device has a spill road but the constants state no spill figures.
    SpillRoadWithoutFigures(SpillRoad),
    /// The constants state spill figures for a device with no spill road.
    FiguresWithoutSpillRoad,
}

impl fmt::Display for DeviceRowRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HostStoreWithoutSpillRoad => formatter.write_str(
                "device_row: a device with no spill road addresses a host store (host_extents)",
            ),
            Self::SpillRoadWithoutFigures(road) => write!(
                formatter,
                "device_row: a device spilling on {road:?} states no spill figures"
            ),
            Self::FiguresWithoutSpillRoad => formatter
                .write_str("device_row: spill figures stated for a device with no spill road"),
        }
    }
}

impl std::error::Error for DeviceRowRefusal {}

impl DeviceRow {
    /// **The pairing, checked**: `spill_road: None` implies `host_extents` false, and the spill
    /// figures are present exactly where the spill road is.
    ///
    /// # Errors
    /// The [`DeviceRowRefusal`] naming the first check that fails.
    pub const fn new(caps: DeviceCaps, constants: PoolConstants) -> Result<Self, DeviceRowRefusal> {
        match (caps.spill_road, constants.spill.is_some()) {
            (None, _) if caps.host_extents => Err(DeviceRowRefusal::HostStoreWithoutSpillRoad),
            (Some(road), false) => Err(DeviceRowRefusal::SpillRoadWithoutFigures(road)),
            (None, true) => Err(DeviceRowRefusal::FiguresWithoutSpillRoad),
            _ => Ok(Self { caps, constants }),
        }
    }

    /// What the device has.
    #[must_use]
    pub const fn caps(&self) -> DeviceCaps {
        self.caps
    }

    /// Its constants.
    #[must_use]
    pub const fn constants(&self) -> &PoolConstants {
        &self.constants
    }

    /// **The spill road and its figures**, `None` for a device that spills nothing.
    #[must_use]
    pub const fn spill(&self) -> Option<(SpillRoad, SpillConstants)> {
        match (self.caps.spill_road, self.constants.spill) {
            (Some(road), Some(figures)) => Some((road, figures)),
            _ => None,
        }
    }
}

/// **Where a device keeps its host store** (the 3090's point 2d): the manager knows only ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreGeometry {
    /// The bytes one store chunk holds over every arena (AMD: one host extent of every arena;
    /// NVIDIA: 256 MiB).
    pub chunk_bytes: u64,
    /// **The store ids one store extent holds** (the 3090's ask, the trait shape §6.2 item 5): a
    /// store extent is a chunk, which need not hold a card extent's blocks (NVIDIA: 256 MiB over one
    /// slot of every arena); AMD's is the card extent's blocks, so nothing moves there.
    /// [`crate::PoolArena::map_host_extent`]'s index counts store extents from [`Self::base`] in
    /// these.
    pub chunk_blocks: u32,
    /// Where store ids start.
    pub base: StoreBase,
    /// How a store chunk lays its blocks out.
    pub order: StoreOrder,
}

/// **Where store ids start.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreBase {
    /// Right after the card's extents in every arena (AMD).
    PastCardExtents,
    /// At this block id (NVIDIA's `store_base`).
    At(u32),
}

/// **How a store chunk lays its blocks out.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreOrder {
    /// A store block is a block of its own arena at that arena's addresses (AMD: host extents of
    /// the same arena, `base + id * block_bytes`).
    InItsArena,
    /// `[layer][side][slot]` chunks apart from the card arenas (NVIDIA's `HostStore`).
    LayerSideSlot,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn constants(prompt_pass: usize) -> PoolConstants {
        PoolConstants {
            extents: ExtentConstants {
                extent_bytes: 32 << 20,
                granule: 2 << 20,
                page_bytes: 4096,
                block_positions: 16,
                most_pieces: 16_384,
                extents_in_p: 8,
            },
            spill: Some(SpillConstants {
                spill_blocks: 64,
                step_spill_wait: Duration::from_millis(20),
                import_spill_wait: Duration::from_secs(10),
            }),
            copies_a_compute_submit: 256,
            prompt_pass,
            store: None,
            log_prefix: "test",
        }
    }

    /// **The keep tail is the widest pass in blocks and one more, and the marks follow it**: AMD's
    /// `keep_tail_blocks` and `free_marks` arithmetic, which the AMD row is held to.
    ///
    /// **Mutation caught:** a keep tail without its one more block, a pass rounded down, or a high
    /// mark that is not twice the low one.
    #[test]
    fn the_keep_tail_is_the_widest_pass_and_one_block_more() {
        assert_eq!(constants(256).keep_tail_blocks(), 17);
        assert_eq!(constants(257).keep_tail_blocks(), 18);
        assert_eq!(constants(0).keep_tail_blocks(), 1);
        assert_eq!(constants(256).free_marks(3), (20, 40));
        assert_eq!(
            constants(256).free_marks(usize::MAX),
            (usize::MAX, usize::MAX)
        );
    }
}
