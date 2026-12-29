// =============================================================================
// File: lib.rs
// Description: The device traits the shared seat and key/value pool manager runs over (ADR-0069 step 2b-1): what a device has (DeviceCaps), its arenas' geometry, the places a copy names, the per-device constants, the pool's refusals, the four traits (PoolArena, CopyQueue, ComputeOrder, HostRegions) and the engine views, plus the one expansion of block moves into copies.
// Example: let expansion = expand_moves(&moves, &arenas, &device, device.copy_bytes_most());
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! **What this crate is.** ADR-0069 moves the seat and key/value pool manager out of AMD's
//! schedule engine into one shared manager every backend runs. The manager owns ids and the block
//! table; a device owns memory, queues and registrations. This crate is the line between them: the
//! traits a device implements, the small value types both sides speak, and the one place where a
//! block move becomes copies ([`expand_moves`]).
//!
//! **Slice 2b-1** (`evidence/TF-P02-104/adr0069-step2b-plan-20261119.md`) landed the traits and an
//! AMD implementation that wraps today's calls. **Slice 2b-2** moves the pool's state and its
//! backing and give-back onto [`SeatPool`] ([`seat_pool`]), which AMD's engine holds and drives its
//! arenas through; the spill jobs, the room road, relocation, the trims and the import room stay
//! AMD's until slices 2b-3 and 2b-4.
//!
//! **Slice 2b-3b's commit 3b-1** moved the spill jobs' state here ([`spill_jobs`]: what asked for a
//! job and ABI 62's `leaving` of it, a job's plans and reach, a card's jobs with the floor a lost
//! queue leaves and their counters), a job's copies the one expansion of its moves; **commit 3b-2**
//! moved the roads that start, land and commit a job ([`spill_roads`]: [`SeatPool::settle`], the
//! fill-back and the watermark's spill ahead, over a device's [`SpillDevice`] and the engine as its
//! [`SpillHost`]), the jobs held by the pool ([`SeatPool::spill_jobs`]).
//!
//! **Slice 3a-0** moved a card's job table here ([`Jobs`]); **slice 3a-1** moved the transfer
//! image's codec ([`transfer`]: the pieces of an image over [`Resolve::pieces`], the span cut into
//! copies, a card's part of the host's spans, and the `TFPXFER1` and `TFSIAM01` headers). The book
//! of moves stays AMD's until slice 3a-2
//! (`evidence/TF-P02-104/adr0069-step3-transfer-engine-20261120.md` §5).
//!
//! **Step 5** moved the asynchronous step's ticket book here ([`tickets`]: group 35's plain step in flight and group
//! 41's chained greedy rounds, from AMD's `plugin::async_step`), generic over the backend's refusal
//! ([`TicketErrors`]), its limits ([`TicketLimits`]) and what its device holds of a pass; each backend adopts it in its
//! own slice.
//!
//! **Step 7** moved the working set's pricing here ([`pricing`]: ABI 51's parts as allocation lists, priced once by
//! the device's charge, and a seat's records of `P`, through [`Pricing`]), from AMD's `placement::counted`.
//! **Step 4a** moved the record pools' bookkeeping here ([`records`], [`record_demand`]: state
//! records, verify shadows and checkpoints, verify lanes and drafter rings as slot tables, the one
//! ring reclaim policy, the records' demand on the one budget, the give-back of spares and the
//! [`RecordDevice`] trait); no backend reads them yet (4b moves NVIDIA, a later step AMD and the
//! Apple GPU; `evidence/TF-P02-104/adr0069-step4a-record-pools-20261122.md`).
//!
//! **The four traits**, as the trait shape names them
//! (`evidence/TF-P02-104/adr0069-device-trait-shape-20261118.md` §3.2), adjusted by the plan §3.1:
//!
//! - [`PoolArena`] (the shape's `DeviceArena`; renamed because the NVIDIA backend already has a
//!   type of that name): map and unmap extents of every arena of the pool; the device draws and
//!   settles its own grants on the account it answers.
//! - [`CopyQueue`]: an asynchronous queue of copy lists with monotonic fences, under a card's
//!   job table ([`Jobs`], slice 3a-0).
//! - [`ComputeOrder`]: what the manager needs of the compute queue (quiesce, synchronous copies,
//!   table rows).
//! - [`HostRegions`]: registered host memory (the transfer engine uses it from step 3 on).
//!
//! Every trait shares one error type through [`DeviceErrors`]: a device's own error, built from a
//! [`PoolRefusal`] where the manager refuses, so the backend's refusal texts and classes stay its
//! own byte for byte.

pub mod block_reach;
pub mod caps;
pub mod card_jobs;
pub mod constants;
pub mod deep_queue;
pub mod deep_roads;
pub mod device;
pub mod draft_contexts;
pub mod draft_vocabulary;
pub mod expand;
pub mod group;
pub mod group_map;
pub mod head_chance;
pub mod head_drafts;
pub mod host_copy;
pub mod import_fit;
pub mod import_room;
pub mod jobs;
pub mod kv_disk;
pub mod kv_rows;
pub mod lane_rings;
pub mod paired;
pub mod park_store;
pub mod pass_scratch;
pub mod place;
pub mod pricing;
pub mod push_out;
pub mod record_demand;
pub mod records;
pub mod refusal;
pub mod relocate;
pub mod renumber;
pub mod room_road;
pub mod seat_lanes;
pub mod seat_pool;
pub mod selector;
pub mod side_rows;
pub mod speech_seats;
pub mod spill_jobs;
pub mod spill_order;
pub mod spill_roads;
pub mod stage_reads;
pub mod staged_legs;
pub mod staged_pass;
pub mod state_slots;
pub mod stored_hold;
pub mod stored_lanes;
pub mod stream_plan;
pub mod tickets;
pub mod transfer;
pub mod views;
pub mod weights;
pub mod write_roads;

pub use block_reach::{BlockOffset, table_reach};
pub use caps::{DeviceCaps, GiveRule, SpillRoad, UnmapCredit};
pub use card_jobs::{CardJobs, JobQueue, JobsPerCall, LendJobs, LentJobs};
pub use constants::{
    DeviceRow, DeviceRowRefusal, PoolConstants, SpillConstants, StoreBase, StoreGeometry,
    StoreOrder,
};
pub use deep_roads::StepRise;
pub use device::{
    BatchAt, BlockMove, ComputeOrder, CopyQueue, Cut, CutDone, CutError, DeviceErrors, ExtentRoom,
    ExtentStep, ExtentsMapped, Failure, FenceState, HostRegions, MapOutcome, PoolArena, PoolCut,
    Resolve, Short, Submitted, cut_in_place,
};
pub use expand::{MoveExpansion, UnresolvedRun, expand_each_move, expand_moves, move_runs};
pub use group::{CardFigures, GroupReportRefusal, group_report};
pub use group_map::{
    GroupCaps, GroupExtentsDiffer, RankReading, extents_agree, group_caps, refused_floors,
};
pub use import_fit::{ImportFit, blocks_paid};
pub use import_room::ImportRoom;
pub use jobs::{CardJob, JobError, JobKey, JobProgress, JobState, JobWay, Jobs, Ordered};
pub use kv_disk::{KvDisk, KvDiskGeometry};
pub use kv_rows::{
    KvLane, KvLanes, KvRows, LAYOUT_OF_NO_SIZE, LAYOUT_ROPE_BASE_NOT_POSITIVE, LayeredShape,
    MUSE_GLIMMER_PRICED_BY_NO_ROAD, RowPlace, gemma4_or_refused, layered_of,
};
pub use lane_rings::{
    RING_CHAIN, RING_PROMPT_WORDS, RING_WORD_REFUSED, RingMarks, block_table_bytes,
    image_blocks_of, image_lanes_of, lane_pool, next_pass_first, ring_word_rows,
};
pub use paired::Paired;
pub use park_store::{ParkRange, ParkRanges};
pub use pass_scratch::PassScratchWords;
pub use place::{ArenaGeometry, ArenaId, ArenaKind, CopyOp, DeviceAddr, Fence, HostRegionId, Loc};
pub use pricing::{
    AllocationCharge, PricedPastSixtyFourBits, Pricing, SeatRecords, WorkingParts, price, without,
};
pub use record_demand::{
    GiveAsk, GiveBack, RecordAsk, RecordDevice, RecordGivers, RecordMapped, RecordResize,
    RecordRule, RecordsFreed, RecordsOn, RoomDevice, RoomOrder, RoomStep, RoomWalk,
    riding_ring_bytes, walk_room,
};
pub use records::{
    FreeOrder, GiveBackOrder, PoolRecords, PromiseMark, RING_RECLAIM_PASSES, RecordCaps,
    RecordKind, RecordPart, RecordPlace, RecordSlot, RecordTable, SPARE_RECORDS_KEPT, SlotBacking,
    TakeOutcome,
};
pub use refusal::PoolRefusal;
pub use relocate::{
    Give, Relocated, Relocation, RelocationRefused, compaction_boundary, compose_moves,
    spill_compaction_bound,
};
pub use renumber::{CutMoves, RelocationRule};
pub use room_road::{ExtentAim, RoomHost, spill_answer, spill_room_bytes, spill_word_keep};
pub use seat_lanes::{
    ImageRuns, LaneMark, RequestBlocks, Rewound, RunKind, SeatLanes, lane_reach, promise_backed,
    ring_blocks, seat_at_the_widest_word, tiled_entries, tiled_lanes,
};
pub use seat_pool::{
    Backing, ClaimRoom, PoolHost, SeatPool, back_kv, back_kv_past_records, budget_free, recut_wait,
};
pub use spill_jobs::{SpillCause, SpillJob, SpillJobs, job_moves, leaving_of, release_moves};
pub use spill_order::{SeatHold, SpillOrder, spill_order};
pub use spill_roads::{
    SpillDevice, SpillHost, SpillQueue, TOP_UP_QUANTUM, WRITE_THROUGH_BLOCKS_A_WORD,
    prefix_store_room, window_reach,
};
pub use staged_legs::{SPILL_SETS, TierStaging};
pub use stored_hold::StoredHold;
pub use stored_lanes::{LaneLanding, StoredLanes};
pub use tickets::{
    ChainedAsk, ChainedCollected, ChainedPick, ChainedRounds, ChainedStep, ChainedWord, Collected,
    FlightSlot, StepPoll, TicketAnswer, TicketBook, TicketErrors, TicketKey, TicketLimits,
    TicketRefusal,
};
pub use views::{
    BlockMoveOrder, EngineHooks, InFlight, MoveHolds, RecordCharges, RecordDemand, RowTable,
};
pub use write_roads::StepWrite;

#[cfg(test)]
mod deep_roads_tests;
#[cfg(test)]
mod group_map_tests;
#[cfg(test)]
mod jobs_tests;
#[cfg(test)]
mod lane_roads_tests;
#[cfg(test)]
mod park_store_tests;
#[cfg(test)]
mod pricing_tests;
#[cfg(test)]
mod records_tests;
#[cfg(test)]
mod relocate_tests;
#[cfg(test)]
mod room_road_tests;
#[cfg(test)]
mod scripted_tests;
#[cfg(test)]
mod seat_pool_tests;
#[cfg(test)]
mod spill_jobs_tests;
#[cfg(test)]
mod spill_order_tests;
#[cfg(test)]
mod spill_roads_tests;
#[cfg(test)]
mod staged_legs_tests;
#[cfg(test)]
mod stream_plan_tests;
#[cfg(test)]
mod tickets_tests;
#[cfg(test)]
mod write_roads_tests;
