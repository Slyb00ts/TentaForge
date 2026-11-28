// =============================================================================
// File: scripted_tests.rs
// Description: Host tests of the device traits against a scripted device (ADR-0069 step 2b-1): the traits are implementable with no unsafe and usable as objects, an arena that needs room gets one give-back from the manager and the extent goes back whole when it needs room again, a synchronous spill and a job run in the order AMD's roads run them today; and (2b-A) a re-cutting device: a whole-range map answered all or none, a growth ahead counted by mapped_to, a job left pending refused by name, the ahead floor kept at an ordinary trim and given back on a room road and by the shared-card rule, the device row's construction checks, the backing's three answers and a dry budget's cap against its budget.
// Example: cargo test -p tenta-pool-runtime scripted
// =============================================================================

use crate::transfer::CopyDirection;
use crate::*;
use std::collections::BTreeSet;
use std::time::Duration;
use tenta_cache::device_ledger::{Account, DeviceLedger};
use tenta_cache::kv_extents::KvExtents;
use tenta_cache::kv_table::KvTable;
use tenta_cache::one_budget::{ShortOf, Shortfall};
use tenta_cache::{BlockTable, CacheGeometry};

/// **A device of two arenas that logs every call**: an extent maps while the scripted budget of
/// slots lasts; the copy ring holds `room` submissions until a wait.
#[derive(Default)]
struct Scripted {
    log: Vec<String>,
    /// Slots the budget still gives.
    budget: u32,
    /// `mapped[arena][extent]`.
    mapped: [[bool; 4]; 2],
    room: usize,
    submitted: Vec<usize>,
    completed: usize,
    rows: Vec<(RowTable, usize, Vec<u8>)>,
    /// A region's host bytes ([`HostRegions::host_slice`]).
    host: Vec<u8>,
    /// The copy queue was lost without a certain retirement ([`Failure::DeviceLost`]).
    lost: bool,
}

const BLOCK: u64 = 4096;

impl DeviceErrors for Scripted {
    type Error = String;

    fn pool_refusal(refusal: PoolRefusal) -> String {
        refusal.to_string()
    }

    fn is_ordinary_busy(error: &String) -> bool {
        error.starts_with("busy")
    }

    fn torn(error: String) -> String {
        format!("torn: {error}")
    }
}

impl PoolArena for Scripted {
    fn caps(&self) -> DeviceCaps {
        DeviceCaps {
            extents: true,
            arenas_move: false,
            host_extents: false,
            copy_queue: true,
            unified: false,
            unmap_credit: UnmapCredit::AtUnmap,
            spill_road: None,
            zeroed_at_map: true,
            queue_loss_is_device_loss: false,
            registers_off_thread: false,
        }
    }

    fn geometry(&self) -> Vec<ArenaGeometry> {
        (0..2_u32)
            .map(|layer| ArenaGeometry {
                kind: if layer == 0 {
                    ArenaKind::Key { layer: 0 }
                } else {
                    ArenaKind::Value { layer: 0 }
                },
                base: DeviceAddr(u64::from(layer) << 32),
                block_bytes: BLOCK,
                extent_bytes: 16 * BLOCK,
                extents: 4,
                host_extents: 0,
                scratch_block: None,
            })
            .collect()
    }

    fn account(&self) -> Option<&Account> {
        None
    }

    fn map_extent(&mut self, index: u32) -> Result<MapOutcome, String> {
        self.log.push(format!("map {index}"));
        let mut mapped = false;
        for arena in 0..2 {
            if self.mapped[arena][index as usize] {
                continue;
            }
            if self.budget == 0 {
                return Ok(MapOutcome::NeedsRoom {
                    arena: ArenaId(arena as u32),
                    short: Short::Device,
                });
            }
            self.budget -= 1;
            self.mapped[arena][index as usize] = true;
            mapped = true;
        }
        Ok(if mapped {
            MapOutcome::Mapped
        } else {
            MapOutcome::WasMapped
        })
    }

    fn unmap_extent(&mut self, index: u32) -> Result<bool, String> {
        self.log.push(format!("unmap {index}"));
        let mut any = false;
        for arena in &mut self.mapped {
            if std::mem::take(&mut arena[index as usize]) {
                self.budget += 1;
                any = true;
            }
        }
        Ok(any)
    }

    fn map_host_extent(&mut self, _index: u32) -> Result<bool, String> {
        Err(Self::pool_refusal(PoolRefusal::NeverHolds {
            detail: "no host store".to_owned(),
        }))
    }

    fn retired(&mut self) -> u64 {
        0
    }

    fn free_now(&mut self) -> u64 {
        u64::from(self.budget) * 16 * BLOCK
    }
}

impl Resolve for Scripted {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        vec![(
            DeviceAddr((u64::from(arena.0) << 32) + u64::from(first) * BLOCK),
            u64::from(count) * BLOCK,
        )]
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        match place {
            Loc::Block {
                arena,
                block,
                offset,
            } => Some(DeviceAddr(
                (u64::from(arena.0) << 32) + u64::from(block) * BLOCK + offset,
            )),
            _ => None,
        }
    }
}

impl CopyQueue for Scripted {
    fn copy_bytes_most(&self) -> u64 {
        2 * BLOCK
    }

    fn copies_a_submission(&self) -> usize {
        2
    }

    fn batches_in_flight(&self) -> Option<usize> {
        None
    }

    fn max_batch_bytes(&self, _toward: CopyDirection, _at: BatchAt) -> Option<u64> {
        None
    }

    fn batches_held_on_card(&self) -> usize {
        self.submitted.len() - self.completed
    }

    fn after_compute(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn try_submit(&mut self, copies: &[CopyOp]) -> Result<Submitted, String> {
        if copies.len() > self.copies_a_submission() {
            return Err("too many copies".to_owned());
        }
        if self.submitted.len() - self.completed >= self.room {
            return Ok(Submitted::Full);
        }
        self.submitted.push(copies.len());
        self.log.push(format!("submit {}", copies.len()));
        Ok(Submitted::At(Fence(self.submitted.len() as u64 - 1)))
    }

    fn poll(&mut self, fence: Fence) -> FenceState {
        if fence.0 < self.completed as u64 {
            FenceState::Done
        } else {
            FenceState::Pending
        }
    }

    fn wait(&mut self, fence: Fence, _timeout: Duration) -> Result<(), String> {
        self.completed = self.completed.max(fence.0 as usize + 1);
        self.log.push(format!("wait {}", fence.0));
        Ok(())
    }

    fn stall_is_loss(&self) -> Duration {
        Duration::from_secs(60)
    }

    fn lose(&mut self) -> Failure {
        self.lost = true;
        Failure::DeviceLost
    }

    fn settle_staging(&mut self) -> Result<(), String> {
        self.log.push("settle".to_owned());
        if self.lost {
            return Err("a transfer queue was lost without a certain retirement".to_owned());
        }
        Ok(())
    }
}

impl ComputeOrder for Scripted {
    fn quiesce(&mut self) -> Result<(), String> {
        self.log.push("quiesce".to_owned());
        Ok(())
    }

    fn in_flight(&self) -> InFlight {
        InFlight::default()
    }

    /// Its arenas never move: never asked.
    fn settle_copy_jobs(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn copy_now(&mut self, copies: &[CopyOp]) -> Result<(), String> {
        for copy in copies {
            if self.resolve(copy.src).is_none() || self.resolve(copy.dst).is_none() {
                return Err("a place this device does not resolve".to_owned());
            }
        }
        self.log.push(format!("copy {}", copies.len()));
        Ok(())
    }

    fn send_row(&mut self, table: RowTable, at: usize, bytes: &[u8]) -> Result<(), String> {
        self.rows.push((table, at, bytes.to_vec()));
        Ok(())
    }
}

impl HostRegions for Scripted {
    type Grant = (u64, u64);

    fn registrable(&self) -> Option<u64> {
        None
    }

    fn register(&mut self, grant: (u64, u64)) -> Result<HostRegionId, String> {
        Ok(HostRegionId(grant.0))
    }

    fn device_addr(&self, card: usize, region: HostRegionId, offset: u64) -> Option<DeviceAddr> {
        (card == 0).then_some(DeviceAddr(region.0 + offset))
    }

    fn host_slice(
        &mut self,
        _region: HostRegionId,
        range: std::ops::Range<u64>,
    ) -> Result<&mut [u8], String> {
        let (start, end) = (range.start as usize, range.end as usize);
        self.host
            .get_mut(start..end)
            .ok_or_else(|| "a range past the region".to_owned())
    }

    fn unregister(&mut self, _region: HostRegionId) -> Result<(), String> {
        Ok(())
    }
}

/// The engine half of the scripted device: hooks, holds and records.
#[derive(Default)]
struct Engine {
    settled: usize,
    promises: Vec<(usize, bool)>,
    gave_back: usize,
    recovered: usize,
}

impl DeviceErrors for Engine {
    type Error = String;

    fn pool_refusal(refusal: PoolRefusal) -> String {
        refusal.to_string()
    }

    fn is_ordinary_busy(error: &String) -> bool {
        error.starts_with("busy")
    }

    fn torn(error: String) -> String {
        format!("torn: {error}")
    }
}

impl EngineHooks for Engine {
    fn settle_ahead(&mut self) {
        self.settled += 1;
    }

    fn note_promise(&mut self, seat: usize, promised: bool) {
        self.promises.push((seat, promised));
    }

    fn recover_ring(&mut self) {
        self.recovered += 1;
    }
}

impl MoveHolds for Engine {
    fn holds_seat(&self, seat: usize) -> bool {
        seat == 7
    }

    fn chain_blocks(&self) -> BTreeSet<u32> {
        BTreeSet::from([3])
    }
}

impl RecordDemand for Engine {
    fn record_granule(&self) -> Option<u64> {
        Some(BLOCK)
    }

    fn spare_record_bytes(&self, _granule: u64) -> u64 {
        0
    }

    fn records_still_wanted(&self, _region: Option<usize>, _optional: bool) -> u64 {
        0
    }

    fn seat_record_charges(&self) -> RecordCharges {
        RecordCharges::default()
    }

    fn give_back_spare_records(&mut self) -> Result<(), String> {
        self.gave_back += 1;
        Ok(())
    }
}

/// **The synchronous spill as AMD's `spill_seats_timed` runs it, written over the traits**:
/// quiesce, order with nothing named (a queue lost uncertainly refuses here, through
/// [`CopyQueue::settle_staging`] inside [`Jobs::drain`]), expand, order behind the touched
/// ranges (the staging settled, then the card's jobs drained), copy in chunks, send every row. A run the device does not resolve is the device's
/// fault (a store slot not registered, a place it never resolved), never the caller's claim: the
/// scripted device answers it as its own fault, and the shared refusal a backend classifies it by
/// lands with the spill road's first caller (slice 2b-3).
fn spill_now<D: ComputeOrder + CopyQueue + DeviceErrors<Error = String>>(
    device: &mut D,
    jobs: &mut Jobs,
    moves: &[(u32, u32)],
    arenas: &[ArenaId],
    chunk: usize,
) -> Result<(), String> {
    ComputeOrder::quiesce(device)?;
    jobs.drain(device, Some(&[]))
        .map_err(|error| error.to_string())?;
    let expansion = expand_moves(moves, arenas, device, u64::MAX)
        .map_err(|run| format!("device fault: {run}"))?;
    jobs.drain(device, Some(&expansion.touches))
        .map_err(|error| error.to_string())?;
    for copies in expansion.copies.chunks(chunk.max(1)) {
        device.copy_now(copies)?;
    }
    device.send_row(RowTable::Pool, 0, &[1, 2, 3, 4])
}

/// **The manager's road over a map that needs room** (what 2b-2 writes over AMD): ask the device,
/// give back where [`ExtentRoom`] says so (the device rebuilt after the engine's give-back), and
/// give the extent back whole where the pool is short. `false` for a shortfall.
fn back_extent<D: PoolArena>(
    device: &mut D,
    index: u32,
    give_back: &mut dyn FnMut(&mut D) -> Result<(), D::Error>,
) -> Result<bool, D::Error> {
    let mut room = ExtentRoom::default();
    loop {
        match room.after(device.map_extent(index)?) {
            ExtentStep::Done => return Ok(true),
            ExtentStep::GiveBack => give_back(device)?,
            ExtentStep::Short => {
                device.unmap_extent(index)?;
                return Ok(false);
            }
        }
    }
}

/// **An arena that needs room gets one give-back; needing it again is the shortfall.** The rule
/// AMD's `back_kv_extents` keeps: a give-back an arena, the same arena short again after its
/// give-back refuses the extent, and a later arena gets a give-back of its own.
///
/// **Mutation caught:** a second give-back for one arena, no give-back for a later arena, or a
/// held extent answered as needing room.
#[test]
fn scripted_an_arena_gets_one_give_back_and_then_the_extent_is_short() {
    let needs = |arena| MapOutcome::NeedsRoom {
        arena: ArenaId(arena),
        short: Short::Device,
    };
    let mut room = ExtentRoom::default();
    assert_eq!(room.after(needs(0)), ExtentStep::GiveBack);
    assert_eq!(room.after(needs(1)), ExtentStep::GiveBack);
    assert_eq!(room.after(needs(1)), ExtentStep::Short);
    let mut room = ExtentRoom::default();
    assert_eq!(room.after(needs(0)), ExtentStep::GiveBack);
    assert_eq!(room.after(needs(0)), ExtentStep::Short);
    assert_eq!(room.after(MapOutcome::WasMapped), ExtentStep::Done);
    assert_eq!(
        ExtentRoom::default().after(MapOutcome::Mapped),
        ExtentStep::Done
    );
}

/// **A map short of the budget gets its give-back once and the extent goes back whole**, a map of
/// an extent held maps nothing, and a give-back that frees room lets the map resume at the arena
/// that needed it.
///
/// **Mutation caught:** a give-back run twice for one arena, a short extent left half mapped, a held
/// extent answered `Mapped`, or a resumed map that maps an earlier arena again.
#[test]
fn scripted_a_short_map_makes_room_once_and_gives_the_extent_back() {
    let mut device = Scripted {
        budget: 3,
        ..Scripted::default()
    };
    let mut engine = Engine::default();
    assert_eq!(device.map_extent(0), Ok(MapOutcome::Mapped));
    assert_eq!(device.map_extent(0), Ok(MapOutcome::WasMapped));
    // one slot left: the value arena of extent 1 needs room, gets one give-back, needs it again
    let mut give_back = |_: &mut Scripted| engine.give_back_spare_records();
    assert_eq!(back_extent(&mut device, 1, &mut give_back), Ok(false));
    assert_eq!(engine.gave_back, 1);
    assert_eq!(device.mapped, [[true, false, false, false]; 2]);
    assert_eq!(device.budget, 1);
    assert_eq!(device.log, ["map 0", "map 0", "map 1", "map 1", "unmap 1"]);

    // a give-back that frees a slot: the map resumes at the arena that needed it
    device.log.clear();
    let mut gave = 0;
    let mut give_back = |device: &mut Scripted| {
        gave += 1;
        device.budget += 1;
        Ok(())
    };
    assert_eq!(back_extent(&mut device, 1, &mut give_back), Ok(true));
    assert_eq!(gave, 1);
    assert_eq!(device.mapped, [[true, true, false, false]; 2]);
    assert_eq!(device.log, ["map 1", "map 1"]);
}

/// **A synchronous spill runs in AMD's order, and a job feeds until the ring is full**; every trait
/// is usable as an object.
///
/// **Mutation caught:** the copies ordered before the touched blocks, a row sent before the copies,
/// or a full ring answered as a submission.
#[test]
fn scripted_a_spill_and_a_job_run_in_amds_order() {
    let mut device = Scripted {
        room: 1,
        ..Scripted::default()
    };
    let arenas: Vec<ArenaId> = (0..device.geometry().len() as u32).map(ArenaId).collect();
    let mut jobs = Jobs::default();
    spill_now(
        &mut device,
        &mut jobs,
        &[(4, 100), (5, 101), (9, 103)],
        &arenas,
        3,
    )
    .expect("a spill");
    assert_eq!(
        device.log,
        ["quiesce", "settle", "settle", "copy 3", "copy 1"]
    );
    assert_eq!(device.rows, [(RowTable::Pool, 0, vec![1, 2, 3, 4])]);

    let copies = expand_moves(&[(4, 100), (5, 101)], &arenas, &device, BLOCK)
        .expect("resolved")
        .copies;
    assert_eq!(
        copies.len(),
        4,
        "a run of two blocks cut at one, in two arenas"
    );
    let first = device.try_submit(&copies[..2]).expect("submitted");
    assert_eq!(first, Submitted::At(Fence(0)));
    assert_eq!(device.try_submit(&copies[2..]), Ok(Submitted::Full));
    assert_eq!(device.poll(Fence(0)), FenceState::Pending);
    device
        .wait(Fence(0), Duration::from_secs(1))
        .expect("waited");
    assert_eq!(device.try_submit(&copies[2..]), Ok(Submitted::At(Fence(1))));
    assert!(device.try_submit(&copies).is_err(), "past a submission");

    let arena: &mut dyn PoolArena<Error = String> = &mut device;
    assert!(arena.caps().extents);
    let order: &mut dyn ComputeOrder<Error = String> = &mut Scripted::default();
    assert!(order.in_flight().at_rest());
    let regions: &mut dyn HostRegions<Error = String, Grant = (u64, u64)> = &mut Scripted {
        host: vec![0; 4096],
        ..Scripted::default()
    };
    let region = regions.register((1 << 20, 4096)).expect("registered");
    assert_eq!(
        regions.device_addr(0, region, 8),
        Some(DeviceAddr((1 << 20) + 8))
    );
    assert_eq!(regions.device_addr(1, region, 8), None, "one card");
    regions
        .host_slice(region, 8..12)
        .expect("in the region")
        .copy_from_slice(&[1, 2, 3, 4]);
    assert_eq!(
        regions.host_slice(region, 8..12).expect("in the region"),
        &[1, 2, 3, 4]
    );
    assert!(regions.host_slice(region, 4090..5000).is_err());
}

/// **A queue lost without a certain retirement refuses every block move** (ADR-0032): after
/// [`CopyQueue::lose`] answers [`Failure::DeviceLost`], [`Jobs::drain`] fails at the device's
/// staging, before any job is fed or any copy made, and the spill moves nothing.
///
/// **Mutation caught:** `settle_staging` answering `Ok` after the loss, or a drain that never asks
/// the device.
#[test]
fn scripted_a_queue_lost_uncertainly_refuses_a_block_move() {
    let mut device = Scripted {
        room: 1,
        budget: 8,
        ..Scripted::default()
    };
    assert_eq!(CopyQueue::lose(&mut device), Failure::DeviceLost);
    let mut jobs = Jobs::default();
    let refused = jobs.drain(&mut device, Some(&[])).unwrap_err();
    assert!(
        matches!(refused, JobError::Queue(ref text) if text.contains("without a certain retirement"))
    );
    assert!(
        jobs.order_before(&mut device, None).is_err(),
        "every later ask refuses too"
    );
    let arenas: Vec<ArenaId> = (0..device.geometry().len() as u32).map(ArenaId).collect();
    device.log.clear();
    assert!(spill_now(&mut device, &mut jobs, &[(4, 100)], &arenas, 3).is_err());
    assert_eq!(
        device.log,
        ["quiesce", "settle"],
        "nothing copied, no row sent"
    );
    assert!(device.rows.is_empty());
}

/// **The engine views answer through their traits.**
#[test]
fn scripted_the_engine_views_answer() {
    let mut engine = Engine::default();
    let hooks: &mut dyn EngineHooks = &mut engine;
    hooks.settle_ahead();
    hooks.note_promise(2, true);
    hooks.recover_ring();
    assert_eq!(
        (engine.settled, engine.promises.as_slice(), engine.recovered),
        (1, &[(2, true)][..], 1)
    );
    let holds: &dyn MoveHolds = &engine;
    assert!(holds.holds_seat(7) && !holds.holds_seat(6));
    assert_eq!(holds.chain_blocks(), BTreeSet::from([3]));
}

// ---- 2b-A: a device whose arenas move ----------------------------------------------------------

/// The re-cutting device's extents an arena, blocks an extent and its slack.
const RECUT_EXTENTS: u32 = 8;
const RECUT_EXTENT_BLOCKS: usize = 4;

/// **A device whose every map and unmap re-cuts both arenas** (the Apple GPU's shape,
/// [`DeviceCaps::arenas_move`]): a range is asked once over every arena, all or none, and a growth
/// maps `ahead` extents past what is asked where its budget allows; its compute order settles a job
/// table of its own, whose copies complete at the submission (`done`) or stay pending.
#[derive(Default)]
struct Recut {
    log: Vec<String>,
    /// Extents every arena holds now.
    committed: u32,
    /// The most extents the device can cut.
    budget: u32,
    /// Extents a growth maps past the range asked.
    ahead: u32,
    jobs: Jobs,
    /// A submission completes when it is made (the Apple's memcpy); else it stays pending.
    done: bool,
    submitted: u64,
    /// Every fence polled answers failed.
    fail: bool,
    /// The queue was given up.
    lost: bool,
    /// A loss is without a certain retirement ([`Failure::DeviceLost`]).
    uncertain: bool,
    account: Option<Account>,
    /// The scratch block's index ([`ArenaGeometry::scratch_block`]); its extent is mapped since the cut.
    scratch: Option<u32>,
}

impl DeviceErrors for Recut {
    type Error = String;

    fn pool_refusal(refusal: PoolRefusal) -> String {
        refusal.to_string()
    }

    fn is_ordinary_busy(error: &String) -> bool {
        error.starts_with("busy")
    }

    fn torn(error: String) -> String {
        format!("torn: {error}")
    }
}

impl Recut {
    /// A copy named by a job: what the re-cut must not run under.
    fn job(&mut self, key: u64) {
        let copy = CopyOp {
            dst: Loc::Block {
                arena: ArenaId(0),
                block: 1,
                offset: 0,
            },
            src: Loc::Block {
                arena: ArenaId(1),
                block: 1,
                offset: 0,
            },
            bytes: BLOCK,
        };
        self.jobs
            .add::<String>(
                JobKey::Engine(key),
                Some(CopyDirection::Out),
                vec![copy],
                Vec::new(),
            )
            .expect("a job");
    }
}

impl PoolArena for Recut {
    fn caps(&self) -> DeviceCaps {
        DeviceCaps {
            extents: true,
            arenas_move: true,
            host_extents: false,
            copy_queue: false,
            unified: true,
            unmap_credit: UnmapCredit::AtUnmap,
            spill_road: None,
            zeroed_at_map: true,
            queue_loss_is_device_loss: true,
            registers_off_thread: false,
        }
    }

    fn geometry(&self) -> Vec<ArenaGeometry> {
        (0..2_u32)
            .map(|arena| ArenaGeometry {
                kind: if arena == 0 {
                    ArenaKind::Key { layer: 0 }
                } else {
                    ArenaKind::Value { layer: 0 }
                },
                // an offset into the arena's buffer of the moment
                base: DeviceAddr(0),
                block_bytes: BLOCK,
                extent_bytes: RECUT_EXTENT_BLOCKS as u64 * BLOCK,
                extents: RECUT_EXTENTS,
                host_extents: 0,
                scratch_block: self.scratch,
            })
            .collect()
    }

    fn account(&self) -> Option<&Account> {
        self.account.as_ref()
    }

    fn map_extent(&mut self, index: u32) -> Result<MapOutcome, String> {
        Ok(self.map_extents(index, 1)?.outcome)
    }

    /// One re-cut of both arenas for the whole range, all or none, a growth mapping ahead.
    fn map_extents(&mut self, first: u32, count: u32) -> Result<ExtentsMapped, String> {
        let end = first + count;
        // what the manager promised: no copy pending at a re-cut
        if self.jobs.pending() > 0 {
            self.log.push("re-cut under a copy".to_owned());
        }
        if end <= self.committed {
            self.log.push(format!("held {first}+{count}"));
            return Ok(ExtentsMapped {
                held: count,
                reached: end,
                mapped_to: self.committed,
                outcome: MapOutcome::WasMapped,
            });
        }
        if end > self.budget {
            self.log.push(format!("refused {first}+{count}"));
            return Ok(ExtentsMapped {
                held: 0,
                reached: first,
                mapped_to: first,
                outcome: MapOutcome::NeedsRoom {
                    arena: ArenaId(0),
                    short: Short::Ledger(Shortfall {
                        asked: u64::from(end) * 2 * 4 * BLOCK,
                        free: u64::from(self.budget) * 2 * 4 * BLOCK,
                        why: ShortOf::Room,
                    }),
                },
            });
        }
        self.committed = (end + self.ahead).min(self.budget).min(RECUT_EXTENTS);
        self.log
            .push(format!("cut {first}+{count} to {}", self.committed));
        Ok(ExtentsMapped {
            held: count,
            reached: end,
            mapped_to: self.committed,
            outcome: MapOutcome::Mapped,
        })
    }

    fn unmap_extent(&mut self, index: u32) -> Result<bool, String> {
        if self.jobs.pending() > 0 {
            self.log.push("re-cut under a copy".to_owned());
        }
        if index >= self.committed {
            return Ok(false);
        }
        self.committed = index;
        self.log.push(format!("cut down to {index}"));
        Ok(true)
    }

    fn map_host_extent(&mut self, _index: u32) -> Result<bool, String> {
        Err("no host store".to_owned())
    }

    fn retired(&mut self) -> u64 {
        0
    }

    fn free_now(&mut self) -> u64 {
        u64::from(self.budget - self.committed) * 2 * 4 * BLOCK
    }
}

impl Resolve for Recut {
    fn pieces(&self, _arena: ArenaId, _first: u32, _count: u32) -> Vec<(DeviceAddr, u64)> {
        Vec::new()
    }

    fn resolve(&self, _place: Loc) -> Option<DeviceAddr> {
        None
    }
}

impl CopyQueue for Recut {
    fn copy_bytes_most(&self) -> u64 {
        u64::MAX
    }

    fn copies_a_submission(&self) -> usize {
        16
    }

    fn batches_in_flight(&self) -> Option<usize> {
        None
    }

    fn max_batch_bytes(&self, _toward: CopyDirection, _at: BatchAt) -> Option<u64> {
        None
    }

    fn batches_held_on_card(&self) -> usize {
        usize::from(!self.done && self.jobs.pending() > 0)
    }

    fn after_compute(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn try_submit(&mut self, copies: &[CopyOp]) -> Result<Submitted, String> {
        self.log.push(format!("submit {}", copies.len()));
        self.submitted += 1;
        Ok(if self.done {
            Submitted::Done
        } else {
            Submitted::At(Fence(self.submitted))
        })
    }

    fn poll(&mut self, _fence: Fence) -> FenceState {
        if self.fail {
            FenceState::Failed(Failure::MoveFailed)
        } else {
            FenceState::Pending
        }
    }

    fn wait(&mut self, _fence: Fence, _timeout: Duration) -> Result<(), String> {
        Err("a re-cut never waits a copy out".to_owned())
    }

    fn stall_is_loss(&self) -> Duration {
        Duration::from_secs(60)
    }

    fn lose(&mut self) -> Failure {
        self.log.push("lose".to_owned());
        self.lost = true;
        if self.uncertain {
            Failure::DeviceLost
        } else {
            Failure::MoveFailed
        }
    }

    /// Refused after a loss without a certain retirement, as AMD's is.
    fn settle_staging(&mut self) -> Result<(), String> {
        if self.lost && self.uncertain {
            return Err("a transfer queue was lost without a certain retirement".to_owned());
        }
        Ok(())
    }
}

impl ComputeOrder for Recut {
    fn quiesce(&mut self) -> Result<(), String> {
        self.log.push("quiesce".to_owned());
        Ok(())
    }

    fn in_flight(&self) -> InFlight {
        InFlight::default()
    }

    /// The job table this device keeps, settled by the crate's rule and mapped through the device's
    /// own job-error mapping (the queue's error as itself, the table's by its sentence).
    fn settle_copy_jobs(&mut self) -> Result<(), String> {
        self.log.push("settle".to_owned());
        let mut jobs = std::mem::take(&mut self.jobs);
        let settled = jobs.settle_for_recut(self);
        self.jobs = jobs;
        settled.map_err(|error| match error {
            JobError::Queue(error) => error,
            error => error.to_string(),
        })
    }

    fn copy_now(&mut self, _copies: &[CopyOp]) -> Result<(), String> {
        Ok(())
    }

    fn send_row(&mut self, _table: RowTable, _at: usize, _bytes: &[u8]) -> Result<(), String> {
        Ok(())
    }
}

/// The engine holding a pool over the re-cutting device.
struct RecutHost {
    pool: SeatPool,
    device: Recut,
    gave_back: usize,
}

impl DeviceErrors for RecutHost {
    type Error = String;

    fn pool_refusal(refusal: PoolRefusal) -> String {
        refusal.to_string()
    }

    fn is_ordinary_busy(error: &String) -> bool {
        error.starts_with("busy")
    }

    fn torn(error: String) -> String {
        format!("torn: {error}")
    }
}

impl RecordDemand for RecutHost {
    fn record_granule(&self) -> Option<u64> {
        Some(1)
    }

    fn spare_record_bytes(&self, _granule: u64) -> u64 {
        0
    }

    fn records_still_wanted(&self, _region: Option<usize>, _optional: bool) -> u64 {
        0
    }

    fn seat_record_charges(&self) -> RecordCharges {
        RecordCharges::default()
    }

    fn give_back_spare_records(&mut self) -> Result<(), String> {
        self.gave_back += 1;
        self.device.log.push("give back".to_owned());
        Ok(())
    }
}

impl PoolHost for RecutHost {
    type Arena<'a> = &'a mut Recut;

    fn pool_mut(&mut self) -> &mut SeatPool {
        &mut self.pool
    }

    fn pool_and_arena(&mut self) -> (&mut SeatPool, &mut Recut) {
        (&mut self.pool, &mut self.device)
    }

    fn recut_wait(&mut self) -> Result<(), String> {
        recut_wait(&mut self.device)
    }
}

// the manager drives the device through a borrow, as an engine lends its arenas
impl DeviceErrors for &mut Recut {
    type Error = String;

    fn pool_refusal(refusal: PoolRefusal) -> String {
        refusal.to_string()
    }

    fn is_ordinary_busy(error: &String) -> bool {
        error.starts_with("busy")
    }

    fn torn(error: String) -> String {
        format!("torn: {error}")
    }
}

impl PoolArena for &mut Recut {
    fn caps(&self) -> DeviceCaps {
        (**self).caps()
    }

    fn geometry(&self) -> Vec<ArenaGeometry> {
        (**self).geometry()
    }

    fn account(&self) -> Option<&Account> {
        (**self).account()
    }

    fn map_extent(&mut self, index: u32) -> Result<MapOutcome, String> {
        (**self).map_extent(index)
    }

    fn map_extents(&mut self, first: u32, count: u32) -> Result<ExtentsMapped, String> {
        (**self).map_extents(first, count)
    }

    fn unmap_extent(&mut self, index: u32) -> Result<bool, String> {
        (**self).unmap_extent(index)
    }

    fn map_host_extent(&mut self, index: u32) -> Result<bool, String> {
        (**self).map_host_extent(index)
    }

    fn retired(&mut self) -> u64 {
        0
    }

    fn free_now(&mut self) -> u64 {
        (**self).free_now()
    }
}

/// A pool of eight extents of four blocks (one of slack) over a re-cutting device.
fn recut_host(device: Recut, cap: Option<u64>) -> RecutHost {
    let extents = KvExtents {
        extent_blocks: RECUT_EXTENT_BLOCKS,
        slack_blocks: 1,
        extents: RECUT_EXTENTS as usize,
        pool_blocks: RECUT_EXTENTS as usize * RECUT_EXTENT_BLOCKS - 1,
        backed: 0,
        host_extents: 0,
    };
    let table = BlockTable::pooled(
        CacheGeometry::new(1024, 4, 64, 16).expect("a geometry"),
        extents.pool_blocks,
    )
    .expect("a table");
    let mut table = KvTable::Whole(table);
    table.limit_blocks(0).expect("nothing backed");
    let pool = SeatPool::cut(table, Some(extents), 4, cap, &device.geometry());
    RecutHost {
        pool,
        device,
        gave_back: 0,
    }
}

fn recut_backed(host: &RecutHost) -> usize {
    host.pool.extents.expect("extents").backed
}

/// **A re-cutting device's range is asked once, all or none, and a growth ahead is counted to
/// `mapped_to`**: every map is preceded by the settle and the quiesce; a growth asked two extents
/// that maps four counts four backed and two ahead; a range the device refuses whole keeps
/// nothing, gets its one give-back, is refused again and ends short with the ledger's refusal, no
/// extent unmapped (nothing was kept to give back) and the margin given up; every extent backed and
/// the blocks still more is the extent bound.
///
/// **Mutation caught:** a map with no settle or quiesce before it, `backed` counting `held` alone
/// (the extents mapped ahead lost from the books), an unmap of a refused range, the refusal's
/// figure dropped, or a shortfall keeping the margin.
#[test]
fn scripted_a_recutting_device_maps_a_range_all_or_none_and_ahead() {
    let mut host = recut_host(
        Recut {
            budget: 6,
            ahead: 2,
            done: true,
            ..Recut::default()
        },
        None,
    );
    // seven blocks and the slack: two extents asked, four cut
    assert_eq!(back_kv(&mut host, 7), Ok(Backing::Backed));
    assert_eq!(host.device.log, ["settle", "quiesce", "cut 0+2 to 4"]);
    assert_eq!((recut_backed(&host), host.pool.ahead()), (4, 2));
    assert_eq!(host.pool.table.block_limit(), 4 * RECUT_EXTENT_BLOCKS - 1);
    // a held count maps nothing and asks nothing of the device
    host.device.log.clear();
    assert_eq!(back_kv(&mut host, 15), Ok(Backing::Backed));
    assert!(host.device.log.is_empty());

    // seven extents asked of six: refused whole, once given room, refused again
    assert_eq!(
        back_kv(&mut host, 7 * RECUT_EXTENT_BLOCKS - 1),
        Ok(Backing::Short(Short::Ledger(Shortfall {
            asked: 7 * 2 * 4 * BLOCK,
            free: 6 * 2 * 4 * BLOCK,
            why: ShortOf::Room,
        })))
    );
    assert_eq!(
        host.device.log,
        [
            "settle",
            "quiesce",
            "refused 4+3",
            "give back",
            "settle",
            "quiesce",
            "refused 4+3",
        ]
    );
    assert_eq!(host.gave_back, 1);
    assert_eq!(recut_backed(&host), 4, "nothing kept, nothing given back");
    assert_eq!(host.pool.ahead(), 0, "a shortfall gives the margin up");

    // every extent cut and the blocks asked past the pool: the extent bound
    let mut host = recut_host(
        Recut {
            budget: RECUT_EXTENTS,
            done: true,
            ..Recut::default()
        },
        None,
    );
    assert_eq!(back_kv(&mut host, 100), Ok(Backing::AtExtentBound));
    assert_eq!(recut_backed(&host), RECUT_EXTENTS as usize);
}

/// **A copy job still pending at a re-cut is refused by name as a fault, never waited out, and
/// nothing is cut**; a job whose copies complete at their submission settles in one advance and the
/// map follows; an advance that fails gives the queue up and fails every job, as the table's
/// contract says, and nothing is cut; an uncertain loss is answered as one, and every later re-cut is
/// refused at the device's staging though no job is pending.
///
/// **Mutation caught:** a re-cut made under a pending copy, a pending job waited, the refusal
/// unnamed, a failed advance answered without the queue given up, the loss's kind dropped, or the
/// staging not asked before a re-cut.
#[test]
fn scripted_a_job_left_pending_refuses_a_recut_by_name() {
    let mut host = recut_host(
        Recut {
            budget: 6,
            ..Recut::default()
        },
        None,
    );
    host.device.job(1);
    let refused = back_kv(&mut host, 7).expect_err("refused");
    assert!(
        refused.starts_with("recut_jobs: 1 copy jobs are still pending"),
        "{refused}"
    );
    assert_eq!(host.device.log, ["settle", "submit 1"], "nothing cut");
    assert_eq!(recut_backed(&host), 0);

    let mut host = recut_host(
        Recut {
            budget: 6,
            done: true,
            ..Recut::default()
        },
        None,
    );
    host.device.job(2);
    assert_eq!(back_kv(&mut host, 7), Ok(Backing::Backed));
    assert_eq!(
        host.device.log,
        ["settle", "submit 1", "quiesce", "cut 0+2 to 2"]
    );
    assert_eq!(host.device.jobs.pending(), 0);
    assert_eq!(
        host.device.jobs.get(JobKey::Engine(2)).map(CardJob::state),
        Some(JobState::Done),
        "a finished job stays until it is retired, reading nothing"
    );

    // an advance that fails is the queue's failure: the queue given up, every job failed, nothing cut
    let mut host = recut_host(
        Recut {
            budget: 6,
            ..Recut::default()
        },
        None,
    );
    host.device.job(3);
    let mut jobs = std::mem::take(&mut host.device.jobs);
    jobs.advance_at(&mut host.device, BatchAt::Elsewhere)
        .expect("submitted, in flight");
    host.device.jobs = jobs;
    host.device.fail = true;
    host.device.log.clear();
    assert_eq!(
        back_kv(&mut host, 7),
        Err("a transfer batch failed (MoveFailed)".to_owned())
    );
    assert!(host.device.lost, "the queue was given up");
    assert_eq!(host.device.log, ["settle", "lose"], "nothing cut");
    assert_eq!(
        host.device.jobs.get(JobKey::Engine(3)).map(CardJob::state),
        Some(JobState::Failed)
    );
    assert_eq!(recut_backed(&host), 0);

    // the same failure where the loss is uncertain: the answer says so, and every later re-cut is
    // refused at the staging, though no job is pending any more
    let mut host = recut_host(
        Recut {
            budget: 6,
            uncertain: true,
            ..Recut::default()
        },
        None,
    );
    host.device.job(4);
    let mut jobs = std::mem::take(&mut host.device.jobs);
    jobs.advance_at(&mut host.device, BatchAt::Elsewhere)
        .expect("submitted, in flight");
    host.device.jobs = jobs;
    host.device.fail = true;
    assert_eq!(
        back_kv(&mut host, 7),
        Err("a transfer batch failed (DeviceLost)".to_owned())
    );
    assert_eq!(host.device.jobs.pending(), 0);
    host.device.log.clear();
    assert_eq!(
        back_kv(&mut host, 7),
        Err("a transfer queue was lost without a certain retirement".to_owned())
    );
    assert_eq!(
        host.device.log,
        ["settle"],
        "nothing submitted, nothing cut"
    );
    assert_eq!(recut_backed(&host), 0);
}

/// **The growth's margin is kept above what is held at an ordinary trim, recomputed from the
/// held blocks at every trim, and given back on a room road and by the shared-card rule**: a pool
/// cut for six extents with two ahead holds all eight. While the spills reach 23 blocks a trim
/// keeps all eight (six held, two ahead); once they reach seven it keeps four (two held, two ahead)
/// and once nothing is held three (one for the slack, two ahead), the next trim the same three (no
/// swing). Room for another seat (`give_back_kv_for`) and a cleared margin give it back; an idle
/// pool beside another workspace keeps no extent and no margin. Every give-back is preceded by the
/// settle and the quiesce.
///
/// **Mutation caught:** the floor taken from the last growth's peak (eight kept) rather than the
/// held blocks, the margin kept on a room road or beside another workspace, or an unmap with no
/// settle before it.
#[test]
fn scripted_the_ahead_floor_is_kept_at_a_trim_and_given_back_on_a_room_road() {
    let grown = |account: Option<Account>| {
        let mut host = recut_host(
            Recut {
                budget: RECUT_EXTENTS,
                ahead: 2,
                done: true,
                account,
                ..Recut::default()
            },
            None,
        );
        // 23 blocks and the slack: six extents asked, eight cut
        assert_eq!(back_kv(&mut host, 23), Ok(Backing::Backed));
        assert_eq!((recut_backed(&host), host.pool.ahead()), (8, 2));
        host.device.log.clear();
        host
    };
    let mut host = grown(None);
    let mut compute = Recut {
        done: true,
        ..Recut::default()
    };
    let RecutHost { pool, device, .. } = &mut host;
    // six extents held (the spills reach 23 blocks) and two ahead: nothing goes
    assert_eq!(
        pool.give_back_kv_past(&mut Paired::new(&mut *device, &mut compute), 0, 23, false),
        Ok(0)
    );
    // two held, two ahead: four go, the top first
    assert_eq!(
        pool.give_back_kv_past(&mut Paired::new(&mut *device, &mut compute), 0, 7, false),
        Ok(4)
    );
    assert_eq!(
        device.log,
        [
            "cut down to 7",
            "cut down to 6",
            "cut down to 5",
            "cut down to 4"
        ]
    );
    assert_eq!(compute.log, ["settle", "quiesce"]);
    // nothing held: one extent for the slack, two ahead
    assert_eq!(
        pool.give_back_kv_past(&mut Paired::new(&mut *device, &mut compute), 0, 0, false),
        Ok(1)
    );
    assert_eq!(
        pool.give_back_kv_past(&mut Paired::new(&mut *device, &mut compute), 0, 0, false),
        Ok(0),
        "the next trim keeps the same margin"
    );
    assert_eq!(pool.ahead(), 2, "an ordinary trim keeps the margin");
    // room for another seat: the margin goes with the rest
    assert_eq!(
        pool.give_back_kv_for(
            &mut Paired::new(&mut *device, &mut compute),
            1 << 40,
            0,
            false
        ),
        Ok(2)
    );
    assert_eq!(
        (pool.extents.expect("extents").backed, pool.ahead()),
        (1, 0)
    );

    // a room road of the engine's own (AMD's trim beside another workspace): the margin cleared
    let mut host = grown(None);
    let RecutHost { pool, device, .. } = &mut host;
    pool.clear_ahead();
    assert_eq!(
        pool.give_back_kv_past(&mut Paired::new(&mut *device, &mut compute), 0, 0, false),
        Ok(7)
    );

    // beside another workspace of the card an idle pool keeps nothing, the margin included
    let ledger = DeviceLedger::new();
    let mut host = grown(Some(ledger.account(1 << 30, 1).expect("an account")));
    let _beside = ledger.account(1 << 30, 1).expect("another account");
    let RecutHost { pool, device, .. } = &mut host;
    assert!(pool.shares_one_card(device.account.as_ref(), true));
    assert_eq!(
        pool.give_back_kv_past(&mut Paired::new(&mut *device, &mut compute), 0, 0, true),
        Ok(8)
    );
    assert_eq!(
        (pool.extents.expect("extents").backed, pool.ahead()),
        (0, 0)
    );
}

/// **A budget dry past the records names its shortfall, the cap's where the cap clips it and the
/// budget's where `P` does**: with no extent's charge free past the records nothing is mapped and
/// the answer is the ledger's figure of one extent beside the spare; a pool every extent of which
/// is backed answers the extent bound.
///
/// **Mutation caught:** the dry branch answering `Backed`, a map made in it, `why` always the
/// budget's, or the spare not the free figure.
#[test]
fn scripted_a_dry_budget_names_the_cap_or_the_budget() {
    let charge = 2 * RECUT_EXTENT_BLOCKS as u64 * BLOCK;
    // P below one extent's charge, no cap: the budget
    let ledger = DeviceLedger::new();
    let account = ledger.account(charge - 1, 1).expect("an account");
    let mut host = recut_host(
        Recut {
            budget: RECUT_EXTENTS,
            done: true,
            account: Some(account),
            ..Recut::default()
        },
        None,
    );
    assert_eq!(
        back_kv_past_records(&mut host, 4, true),
        Ok(Backing::Short(Short::Ledger(Shortfall {
            asked: charge,
            free: charge - 1,
            why: ShortOf::Budget,
        })))
    );
    assert!(host.device.log.is_empty(), "nothing mapped");

    // P of many extents, the pool's cap below one: the cap
    let ledger = DeviceLedger::new();
    let account = ledger.account(1 << 30, 1).expect("an account");
    account.cap(charge / 2);
    let mut host = recut_host(
        Recut {
            budget: RECUT_EXTENTS,
            done: true,
            account: Some(account),
            ..Recut::default()
        },
        Some(charge / 2),
    );
    assert_eq!(
        back_kv_past_records(&mut host, 4, true),
        Ok(Backing::Short(Short::Ledger(Shortfall {
            asked: charge,
            free: charge / 2,
            why: ShortOf::Cap,
        })))
    );
    assert!(host.device.log.is_empty(), "nothing mapped");

    // room for one extent: it is backed (the scripted device draws no grant)
    let ledger = DeviceLedger::new();
    let account = ledger.account(charge, 1).expect("an account");
    let mut host = recut_host(
        Recut {
            budget: RECUT_EXTENTS,
            done: true,
            account: Some(account),
            ..Recut::default()
        },
        None,
    );
    assert_eq!(
        back_kv_past_records(&mut host, 2, true),
        Ok(Backing::Backed)
    );
    assert_eq!(recut_backed(&host), 1);
    // a cut at its size answers backed; every extent backed answers the bound
    host.pool.extents = Some(KvExtents {
        backed: RECUT_EXTENTS as usize,
        ..host.pool.extents.expect("extents")
    });
    host.pool
        .table
        .limit_blocks(RECUT_EXTENTS as usize * RECUT_EXTENT_BLOCKS - 1)
        .expect("the whole pool");
    let ledger = DeviceLedger::new();
    host.device.account = Some(ledger.account(1, 1).expect("an account"));
    assert_eq!(
        back_kv_past_records(&mut host, 4, true),
        Ok(Backing::AtExtentBound)
    );
}

/// **A backing past the records prices the scratch block's extent at what it draws** (the 3090's bisect of
/// 2026-11-26: `an_acquire_takes_its_page_from_blocks_a_release_freed_under_live_seats` on its card, where 30
/// MiB free backed nothing of an extent of 32 MiB whose scratch block's 8 MiB were mapped since the cut).
/// Eight extents of 32,768 B over two arenas, the scratch block (4,096 B an arena) in the last: it draws
/// 24,576 B. Seven backed and that much free: the eighth is backed; one byte less: the dry budget is named,
/// its `asked` the extent's draw, and nothing is mapped. From nothing, seven charges back seven extents and
/// seven charges and the draw back all eight; a pool with no scratch block pays a charge for every extent.
///
/// **Mutation caught:** the spare divided by one charge an extent whatever the extent (the eighth not
/// backed beside its draw); the scratch block's extent free (it is asked of a budget one byte short of it).
#[test]
fn scripted_a_backing_past_the_records_prices_the_scratch_extent_at_its_draw() {
    let charge = 2 * RECUT_EXTENT_BLOCKS as u64 * BLOCK;
    let draw = charge - 2 * BLOCK;
    let last_block = RECUT_EXTENTS * RECUT_EXTENT_BLOCKS as u32 - 1;
    let seven_backed = |free: u64| {
        let ledger = DeviceLedger::new();
        let account = ledger.account(free, 1).expect("an account");
        let mut host = recut_host(
            Recut {
                budget: RECUT_EXTENTS,
                committed: RECUT_EXTENTS - 1,
                done: true,
                account: Some(account),
                scratch: Some(last_block),
                ..Recut::default()
            },
            None,
        );
        host.pool.extents = Some(KvExtents {
            backed: RECUT_EXTENTS as usize - 1,
            ..host.pool.extents.expect("extents")
        });
        let held = host.pool.extents.expect("extents").limit(7);
        host.pool
            .table
            .limit_blocks(held)
            .expect("seven extents' blocks");
        host
    };
    let mut host = seven_backed(draw);
    assert_eq!(
        back_kv_past_records(&mut host, 4, true),
        Ok(Backing::Backed)
    );
    assert_eq!(recut_backed(&host), RECUT_EXTENTS as usize);
    assert_eq!(host.device.log, ["settle", "quiesce", "cut 7+1 to 8"]);
    // one byte short of the draw: named, with the draw asked, and nothing mapped
    let mut host = seven_backed(draw - 1);
    assert_eq!(
        back_kv_past_records(&mut host, 4, true),
        Ok(Backing::Short(Short::Ledger(Shortfall {
            asked: draw,
            free: draw - 1,
            why: ShortOf::Budget,
        })))
    );
    assert!(host.device.log.is_empty(), "nothing mapped");

    // from nothing: seven charges back seven, seven charges and the draw all eight
    for (free, backed) in [(7 * charge, 7), (7 * charge + draw, 8)] {
        let ledger = DeviceLedger::new();
        let account = ledger.account(free, 1).expect("an account");
        let mut host = recut_host(
            Recut {
                budget: RECUT_EXTENTS,
                done: true,
                account: Some(account),
                scratch: Some(last_block),
                ..Recut::default()
            },
            None,
        );
        let blocks = host.pool.extents.expect("extents").pool_blocks;
        let answered = back_kv_past_records(&mut host, blocks, true);
        assert_eq!(recut_backed(&host), backed, "{free} B free");
        assert_eq!(
            answered == Ok(Backing::Backed),
            backed == 8,
            "{free} B free"
        );
    }

    // a pool with no scratch block pays a charge for every extent
    let ledger = DeviceLedger::new();
    let account = ledger.account(7 * charge + draw, 1).expect("an account");
    let mut host = recut_host(
        Recut {
            budget: RECUT_EXTENTS,
            done: true,
            account: Some(account),
            ..Recut::default()
        },
        None,
    );
    let blocks = host.pool.extents.expect("extents").pool_blocks;
    assert!(matches!(
        back_kv_past_records(&mut host, blocks, true),
        Ok(Backing::Short(Short::Ledger(Shortfall {
            why: ShortOf::Budget,
            ..
        })))
    ));
    assert_eq!(recut_backed(&host), RECUT_EXTENTS as usize - 1);
}

/// **The device row holds only what is true on every backend**: no spill road with a host store is
/// refused, spill figures exactly where the road is; a device with a road and a pool without a store
/// (`host_extents` false) is admitted, as AMD's and NVIDIA's pools without a store are.
///
/// **Mutation caught:** a road without figures admitted, figures without a road admitted, a host
/// store without a road admitted, or the reverse implication enforced.
#[test]
fn scripted_the_device_row_checks_the_spill_road_against_its_figures() {
    let figures = SpillConstants {
        spill_blocks: 64,
        step_spill_wait: Duration::from_millis(20),
        import_spill_wait: Duration::from_secs(10),
    };
    let constants = |spill| PoolConstants {
        extents: tenta_cache::kv_extents::ExtentConstants {
            extent_bytes: 32 << 20,
            granule: 2 << 20,
            page_bytes: 4096,
            block_positions: 16,
            most_pieces: 16_384,
            extents_in_p: 8,
        },
        spill,
        copies_a_compute_submit: 256,
        prompt_pass: 256,
        store: None,
        log_prefix: "test",
    };
    let caps = |spill_road, host_extents| DeviceCaps {
        spill_road,
        host_extents,
        ..Recut::default().caps()
    };
    let road = Some(SpillRoad::Compute);
    let row =
        DeviceRow::new(caps(road, false), constants(Some(figures))).expect("a road, no store");
    assert_eq!(row.spill(), Some((SpillRoad::Compute, figures)));
    assert!(DeviceRow::new(caps(road, true), constants(Some(figures))).is_ok());
    let none = DeviceRow::new(caps(None, false), constants(None)).expect("nothing spills");
    assert_eq!(none.spill(), None);
    assert_eq!(
        DeviceRow::new(caps(None, true), constants(None)),
        Err(DeviceRowRefusal::HostStoreWithoutSpillRoad)
    );
    assert_eq!(
        DeviceRow::new(caps(road, false), constants(None)),
        Err(DeviceRowRefusal::SpillRoadWithoutFigures(
            SpillRoad::Compute
        ))
    );
    assert_eq!(
        DeviceRow::new(caps(None, false), constants(Some(figures))),
        Err(DeviceRowRefusal::FiguresWithoutSpillRoad)
    );
    // the scripted devices of these tests are rows the constructor admits
    assert!(DeviceRow::new(Scripted::default().caps(), constants(None)).is_ok());
}
