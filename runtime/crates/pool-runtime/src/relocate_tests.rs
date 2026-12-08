// =============================================================================
// File: relocate_tests.rs
// Description: Host tests of the shared pool's cut, relocation and trims over a scripted device (ADR-0069 slice 2b-4b-1): the default cut's call order (the wait before the first copy, one copy call for every move, its copies independent, the wait again, the unmaps from the top), a failure torn after a move and the device's own before one, a chain of moves composed with the same live bytes, overlapping moves refused by name, the scratch block never unmapped, every give-back road one cut with no move, the compaction at rest only, a lost queue refusing before the table moves, import-chain and planned-spill blocks left where they are, and AMD's bounded compaction moved with its function.
// Example: cargo test -p tenta-pool-runtime relocate
// =============================================================================

use crate::*;
use std::collections::{BTreeMap, BTreeSet};
use tenta_cache::device_ledger::{Account, DeviceLedger};
use tenta_cache::kv_extents::KvExtents;
use tenta_cache::kv_table::KvTable;
use tenta_cache::{BlockTable, CacheGeometry};

const EXTENT_BLOCKS: usize = 4;
const EXTENTS: usize = 6;
const BLOCK: u64 = 64;

/// **A device of two arenas that logs every call**, holds a content id a block of each arena (what
/// a copy moves), and fails the call named in `fail`. **One `copy_now` call's copies are
/// independent** (the order `ComputeOrder::copy_now` promises): every source is read before any
/// target is written, so a call whose copies overlapped would read a block another copy of it
/// writes in the old state, as a device running them at once may.
#[derive(Default)]
struct Dev {
    log: Vec<String>,
    arenas_move: bool,
    in_flight: InFlight,
    fail: Option<&'static str>,
    /// The calls of the `fail` kind that still succeed first (zero: the first fails).
    skip: usize,
    /// The calls made of each failing kind so far.
    calls: BTreeMap<&'static str, usize>,
    /// A copy job pending (`BlockMoveOrder::jobs_idle` false).
    jobs_pending: bool,
    /// The copy queue was lost without a certain retirement.
    lost: bool,
    account: Option<Account>,
    /// The device's own room ([`PoolArena::room_now`]).
    room: Option<u64>,
    scratch: Option<u32>,
    /// The bytes an extent holds past its whole blocks (a device whose extents are whole granules).
    extent_tail: u64,
    /// The device refuses, by name, the unmap of an extent holding a byte of the scratch block
    /// (the contract of `PoolArena::unmap_extent`).
    keeps_scratch: bool,
    bytes: BTreeMap<(u32, u32), u64>,
    /// Every cut asked: `(backed, keep, moves)`.
    cuts: Vec<(u32, u32, Vec<BlockMove>)>,
    /// The device's relocation rule (the default's where unset).
    rule: RelocationRule,
}

impl Dev {
    fn refuse(&mut self, call: &'static str) -> Result<(), String> {
        let made = self.calls.entry(call).or_insert(0);
        *made += 1;
        if self.fail == Some(call) && *made > self.skip {
            Err(format!("{call} refused"))
        } else {
            Ok(())
        }
    }
}

impl DeviceErrors for Dev {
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

impl PoolArena for Dev {
    fn caps(&self) -> DeviceCaps {
        DeviceCaps {
            extents: true,
            arenas_move: self.arenas_move,
            host_extents: false,
            copy_queue: false,
            unified: false,
            unmap_credit: UnmapCredit::AtUnmap,
            spill_road: None,
            zeroed_at_map: false,
            queue_loss_is_device_loss: false,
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
                base: DeviceAddr(u64::from(arena) << 32),
                block_bytes: BLOCK,
                extent_bytes: EXTENT_BLOCKS as u64 * BLOCK + self.extent_tail,
                extents: EXTENTS as u32,
                host_extents: 0,
                scratch_block: self.scratch,
            })
            .collect()
    }

    fn account(&self) -> Option<&Account> {
        self.account.as_ref()
    }

    fn room_now(&self) -> Option<u64> {
        self.room
    }

    fn map_extent(&mut self, _index: u32) -> Result<MapOutcome, String> {
        Ok(MapOutcome::WasMapped)
    }

    fn unmap_extent(&mut self, index: u32) -> Result<bool, String> {
        self.refuse("unmap")?;
        if self.keeps_scratch
            && let Some(scratch) = self.scratch
        {
            let extent = EXTENT_BLOCKS as u64 * BLOCK + self.extent_tail;
            let (start, end) = (u64::from(scratch) * BLOCK, (u64::from(scratch) + 1) * BLOCK);
            let (from, to) = (u64::from(index) * extent, (u64::from(index) + 1) * extent);
            if start < to && from < end {
                self.log.push(format!("kept {index}"));
                return Err(format!("extent {index} holds the scratch block"));
            }
        }
        self.log.push(format!("unmap {index}"));
        Ok(true)
    }

    fn map_host_extent(&mut self, _index: u32) -> Result<bool, String> {
        Ok(false)
    }

    fn retired(&mut self) -> u64 {
        self.log.push("retired".to_owned());
        0
    }

    fn free_now(&mut self) -> u64 {
        0
    }
}

impl Resolve for Dev {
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

impl ComputeOrder for Dev {
    fn quiesce(&mut self) -> Result<(), String> {
        self.refuse("quiesce")?;
        self.log.push("quiesce".to_owned());
        Ok(())
    }

    fn in_flight(&self) -> InFlight {
        self.in_flight
    }

    fn settle_copy_jobs(&mut self) -> Result<(), String> {
        self.log.push("settle".to_owned());
        Ok(())
    }

    fn copy_now(&mut self, copies: &[CopyOp]) -> Result<(), String> {
        self.refuse("copy")?;
        let mut line = Vec::new();
        let mut writes = Vec::new();
        for copy in copies {
            let (
                Loc::Block {
                    arena,
                    block: from,
                    offset: 0,
                },
                Loc::Block { block: to, .. },
            ) = (copy.src, copy.dst)
            else {
                return Err("a copy of no block".to_owned());
            };
            assert_eq!(copy.bytes, BLOCK, "one block a copy");
            // read now, written once every copy of the call has read
            let content = self.bytes.get(&(arena.0, from)).copied().unwrap_or(0);
            writes.push(((arena.0, to), content));
            line.push(format!("a{} {from}->{to}", arena.0));
        }
        self.bytes.extend(writes);
        self.log.push(format!("copy {}", line.join(" ")));
        Ok(())
    }

    fn send_row(&mut self, table: RowTable, at: usize, _bytes: &[u8]) -> Result<(), String> {
        self.refuse("row")?;
        self.log.push(format!("row {table:?} {at}"));
        Ok(())
    }
}

impl PoolCut for Dev {
    fn cut_to(&mut self, cut: Cut<'_>) -> Result<CutDone, CutError<String>> {
        self.cuts.push((cut.backed, cut.keep, cut.moves.to_vec()));
        cut_in_place(self, cut)
    }

    fn relocation_rule(&self) -> RelocationRule {
        self.rule
    }
}

impl BlockMoveOrder for Dev {
    fn jobs_idle(&self) -> bool {
        !self.jobs_pending
    }

    fn order_before_block_moves(
        &mut self,
        touched: &[(DeviceAddr, DeviceAddr)],
    ) -> Result<(), String> {
        assert!(touched.is_empty(), "a relocation orders before nothing");
        if self.lost {
            return Err(
                "a transfer queue was lost without a certain retirement: no block moves".to_owned(),
            );
        }
        self.log.push("order".to_owned());
        Ok(())
    }
}

/// The device's copy queue, apart from the device (the manager borrows both).
#[derive(Default)]
struct Order {
    log: Vec<String>,
    jobs_pending: bool,
    lost: bool,
}

impl DeviceErrors for Order {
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

impl BlockMoveOrder for Order {
    fn jobs_idle(&self) -> bool {
        !self.jobs_pending
    }

    fn order_before_block_moves(
        &mut self,
        touched: &[(DeviceAddr, DeviceAddr)],
    ) -> Result<(), String> {
        assert!(touched.is_empty(), "a relocation orders before nothing");
        if self.lost {
            return Err(
                "a transfer queue was lost without a certain retirement: no block moves".to_owned(),
            );
        }
        self.log.push("order".to_owned());
        Ok(())
    }
}

/// **A pool of six extents of four blocks (no slack), `backed` of them backed**, with its table
/// limited to them, over `device`'s arenas.
fn pool(device: &Dev, backed: usize, table: BlockTable) -> SeatPool {
    let extents = KvExtents {
        extent_blocks: EXTENT_BLOCKS,
        slack_blocks: 0,
        extents: EXTENTS,
        pool_blocks: EXTENTS * EXTENT_BLOCKS,
        backed,
        host_extents: 0,
    };
    let mut table = KvTable::Whole(table);
    table.limit_blocks(extents.limit(backed)).expect("a limit");
    SeatPool::cut(table, Some(extents), 4, None, &device.geometry())
}

fn table() -> BlockTable {
    BlockTable::pooled(
        CacheGeometry::new(1024, 4, 64, 16).expect("a geometry"),
        EXTENTS * EXTENT_BLOCKS,
    )
    .expect("a table")
}

/// **Blocks 0-1 (seat 0), 6-8 (seat 2) and 9-10 (seat 3) held, 2-5 free** (seat 1 released): seven
/// blocks in use need two extents, the held range spans three.
fn holey_table() -> BlockTable {
    let mut table = table();
    table.map_through(0, 32).expect("blocks 0 and 1");
    table.map_through(1, 64).expect("blocks 2 to 5");
    table.map_through(2, 48).expect("blocks 6 to 8");
    table.map_through(3, 32).expect("blocks 9 and 10");
    table.release(1).expect("released");
    table
}

/// Each held block's content: its own id, in both arenas.
fn fill(device: &mut Dev, blocks: impl IntoIterator<Item = u32>) {
    for block in blocks {
        for arena in 0..2 {
            device.bytes.insert((arena, block), 1000 + u64::from(block));
        }
    }
}

/// The content the device holds at each of `seat`'s first `blocks` blocks, by the table's row.
fn seat_content(pool: &SeatPool, device: &Dev, seat: usize, blocks: usize) -> Vec<u64> {
    pool.table
        .region_blocks(seat, blocks)
        .expect("the row")
        .iter()
        .map(|block| device.bytes.get(&(0, *block)).copied().unwrap_or(0))
        .collect()
}

/// **The default cut waits before its first copy, copies every move in one call, waits again,
/// unmaps from the top; the rows are sent after it** (the plan's risks 1, 2 and 4; the one-call cut
/// of 2026-11-22). A relocation of the top extent's three blocks then a give-back of it: the queue
/// checked, the wait before the table relocates, the cut's wait before its first copy, **one** copy
/// call (the three moves in move order, each in both arenas in declaration order), the wait again,
/// the extent unmapped, then the three rows and the retirement credited. A device whose arenas move
/// settles its copy jobs before each wait; a relocation that moves nothing and gives nothing asks
/// the wait alone, no cut.
///
/// **Mutation caught:** a wait only before the unmap, **the copies made one call a move (wasted
/// calls, one submit and wait each on AMD)**, the copies reordered arena by arena, the rows sent
/// before the copies, the unmaps bottom-up, or the settle dropped where arenas move. What makes one
/// call correct is the moves' disjointness, pinned by the composition and the overlap refusal
/// (`relocate_a_chain_composes_into_one_move_with_the_same_live_bytes`,
/// `relocate_overlapping_moves_are_refused_by_name`).
#[test]
fn relocate_the_default_cut_waits_copies_every_move_in_one_call_waits_and_unmaps_from_the_top() {
    for arenas_move in [false, true] {
        let mut device = Dev {
            arenas_move,
            ..Dev::default()
        };
        fill(&mut device, [0, 1, 6, 7, 8, 9, 10]);
        let mut pool = pool(&device, 3, holey_table());
        let before = (
            seat_content(&pool, &device, 2, 3),
            seat_content(&pool, &device, 3, 2),
        );
        let mut order = Order::default();
        let answer = pool.give_back_unneeded_extents(
            &mut device,
            &mut order,
            None,
            &BTreeSet::new(),
            (0, false),
        );
        assert_eq!(answer, Ok((3, 1)));
        let wait: &[&str] = if arenas_move {
            &["settle", "quiesce"]
        } else {
            &["quiesce"]
        };
        let mut expected: Vec<String> = Vec::new();
        // the wait before the table relocates, then the cut's own before its first copy
        expected.extend(wait.iter().map(|line| (*line).to_owned()));
        expected.extend(wait.iter().map(|line| (*line).to_owned()));
        // one call: move by move, each move's copies keys (a0) before values (a1)
        expected.push(
            [(10, 2), (9, 3), (8, 4)]
                .iter()
                .fold("copy".to_owned(), |line, (from, to)| {
                    format!("{line} a0 {from}->{to} a1 {from}->{to}")
                }),
        );
        expected.extend(wait.iter().map(|line| (*line).to_owned()));
        expected.push("unmap 2".to_owned());
        let rows: Vec<&String> = device
            .log
            .iter()
            .filter(|line| line.starts_with("row Pool"))
            .collect();
        assert_eq!(rows.len(), 3, "one row a relocation");
        assert_eq!(device.log[..expected.len()], expected[..], "{arenas_move}");
        assert_eq!(device.log.last().map(String::as_str), Some("retired"));
        assert_eq!(order.log, ["order"]);
        assert_eq!(pool.extents.expect("extents").backed, 2);
        // the same bytes, read through the moved rows
        assert_eq!(
            (
                seat_content(&pool, &device, 2, 3),
                seat_content(&pool, &device, 3, 2)
            ),
            before
        );
        assert_eq!(pool.table.held_extent(), 8);
    }
    // nothing to move and nothing to give: the relocation's wait, and no cut
    let mut device = Dev::default();
    let mut pool = pool(&device, 2, table());
    let _ = pool.table.map_and_row(0, 32).expect("two blocks");
    let answer = pool.relocate_and_cut(
        &mut device,
        &mut Order::default(),
        Some(8),
        Give::Past(2),
        &BTreeSet::new(),
        (0, false),
    );
    assert_eq!(answer, Ok((0, 0)));
    // the wait before the table relocates (AMD's, made whatever then moves), and no cut
    assert_eq!(device.log, ["quiesce"]);
    assert!(device.cuts.is_empty());
}

/// **A failure after the table moved is the device's fencing class, one before it the device's own
/// refusal**: a refused copy, a refused wait after the moves, a refused unmap after them and a
/// refused row are each answered through `torn`; a give-back with no move answers a refused wait or
/// unmap as itself, as before the cut.
///
/// **Mutation caught:** a torn failure answered as the device's own, or a give-back's refusal torn.
#[test]
fn relocate_a_cut_failing_after_a_move_is_torn_and_before_one_the_devices() {
    // the wait before the table relocates succeeds; the cut's own first one (skip 1) and its
    // second (skip 2) fail after the moves
    for (fail, skip, error) in [
        ("copy", 0, "torn: copy refused"),
        ("quiesce", 1, "torn: quiesce refused"),
        ("quiesce", 2, "torn: quiesce refused"),
        ("unmap", 0, "torn: unmap refused"),
        ("row", 0, "torn: row refused"),
    ] {
        let mut device = Dev {
            fail: Some(fail),
            skip,
            ..Dev::default()
        };
        let mut pool = pool(&device, 3, holey_table());
        let answer = pool.give_back_unneeded_extents(
            &mut device,
            &mut Order::default(),
            None,
            &BTreeSet::new(),
            (0, false),
        );
        assert_eq!(answer, Err(error.to_owned()), "{fail} {skip}");
    }
    // the cut itself: torn with moves, the device's without
    let mut device = Dev {
        fail: Some("unmap"),
        ..Dev::default()
    };
    let moves = [BlockMove { from: 9, to: 1 }];
    assert_eq!(
        cut_in_place(
            &mut device,
            Cut {
                backed: 3,
                keep: 2,
                moves: &moves
            }
        ),
        Err(CutError::Torn("unmap refused".to_owned()))
    );
    assert_eq!(
        cut_in_place(
            &mut device,
            Cut {
                backed: 3,
                keep: 2,
                moves: &[]
            }
        ),
        Err(CutError::Device("unmap refused".to_owned()))
    );
    for fail in ["quiesce", "unmap"] {
        let mut device = Dev {
            fail: Some(fail),
            ..Dev::default()
        };
        let mut pool = pool(&device, 4, table());
        assert_eq!(
            pool.give_back_kv_past(&mut device, 0, 0, false),
            Err(format!("{fail} refused")),
            "{fail}"
        );
    }
}

/// **A chain of moves is composed into one with the same live bytes** (`A -> t`, `t -> u` is
/// `A -> u`; the plan's risk 3): the composed cut and the moves made one after another leave every
/// block a row names holding the same bytes, and the composed list is disjoint. **This is what makes
/// the one-call cut correct**: the chain left uncomposed in the one call reads a block another copy
/// of the call writes, in its old state, and leaves a live block the wrong bytes.
///
/// **Mutation caught:** a chain kept as two moves (one reads a block another writes in the cut), or
/// composed to the first target.
#[test]
fn relocate_a_chain_composes_into_one_move_with_the_same_live_bytes() {
    let raw = [(12, 8), (11, 3), (8, 5), (5, 1), (10, 6)];
    let composed = compose_moves(&raw).expect("a chain composes");
    assert_eq!(
        composed,
        [
            BlockMove { from: 12, to: 1 },
            BlockMove { from: 11, to: 3 },
            BlockMove { from: 10, to: 6 },
        ]
    );
    let start: BTreeMap<u32, u64> = (0..16)
        .map(|block| (block, 100 + u64::from(block)))
        .collect();
    let mut one_by_one = start.clone();
    for (from, to) in raw {
        let bytes = one_by_one[&from];
        one_by_one.insert(to, bytes);
    }
    let mut device = Dev {
        bytes: start
            .iter()
            .flat_map(|(block, bytes)| [((0, *block), *bytes), ((1, *block), *bytes)])
            .collect(),
        ..Dev::default()
    };
    let done = cut_in_place(
        &mut device,
        Cut {
            backed: 4,
            keep: 4,
            moves: &composed,
        },
    )
    .expect("the cut");
    assert_eq!(
        done,
        CutDone {
            backed: 4,
            given: 0
        }
    );
    // the blocks the table names after the chain: each final target
    for live in [1, 3, 6] {
        assert_eq!(device.bytes[&(0, live)], one_by_one[&live], "block {live}");
        assert_eq!(device.bytes[&(1, live)], one_by_one[&live], "block {live}");
    }
    // three moves, one copy call, a wait before and after, nothing unmapped
    assert_eq!(
        device.log,
        [
            "quiesce",
            "copy a0 12->1 a1 12->1 a0 11->3 a1 11->3 a0 10->6 a1 10->6",
            "quiesce"
        ]
    );
    // the chain uncomposed in the one call: block 1 is given 5's old bytes, not 12's
    let uncomposed: Vec<BlockMove> = raw
        .iter()
        .map(|&(from, to)| BlockMove { from, to })
        .collect();
    let mut device = Dev {
        bytes: start
            .iter()
            .flat_map(|(block, bytes)| [((0, *block), *bytes), ((1, *block), *bytes)])
            .collect(),
        ..Dev::default()
    };
    cut_in_place(
        &mut device,
        Cut {
            backed: 4,
            keep: 4,
            moves: &uncomposed,
        },
    )
    .expect("the cut");
    assert_ne!(
        device.bytes[&(0, 1)],
        one_by_one[&1],
        "an overlap the refusal keeps out"
    );
}

/// **The device's rule decides what a relocation moves** (ADR-0069 A2-4, the coordinator's ruling: a device-stated
/// property): over the holey table with seat 3's two blocks (9, 10) published as a prefix (shared, frozen), a cut to
/// two extents moves only the single-holder block 8 under the default rule (the prefix keeps the third extent, nothing
/// given), and every held block past the boundary under `RenumberBelow`, in order onto the lowest free blocks (8, 9, 10
/// onto 2, 3, 4), the prefix's blocks too, the third extent given back; the cut answers its moves, the rows of both
/// seats are sent after the copies, and every seat reads its own bytes after it.
///
/// **Mutation caught:** the device's rule not read (the default either way), the moves not answered, or a shared
/// block kept by `RenumberBelow`.
#[test]
fn relocate_the_devices_rule_moves_single_holders_or_every_held_block() {
    for (rule, moved, given) in [
        (RelocationRule::LowestFreeBelow, vec![(8, 2)], 0),
        (
            RelocationRule::RenumberBelow,
            vec![(8, 2), (9, 3), (10, 4)],
            1,
        ),
    ] {
        let mut device = Dev {
            rule,
            ..Dev::default()
        };
        fill(&mut device, [0, 1, 6, 7, 8, 9, 10]);
        let mut table = holey_table();
        let handle = table.share(3, 2).expect("seat 3's blocks published");
        assert_eq!(handle, [9, 10]);
        let mut pool = pool(&device, 3, table);
        let before = (
            seat_content(&pool, &device, 2, 3),
            seat_content(&pool, &device, 3, 2),
        );
        let mut order = Order::default();
        let cut = pool
            .relocate_and_cut_moving(
                &mut device,
                &mut order,
                Some(8),
                Give::Past(2),
                &BTreeSet::new(),
                (0, false),
            )
            .expect("the cut");
        let answered: Vec<(u32, u32)> = cut.moves.iter().map(|one| (one.from, one.to)).collect();
        assert_eq!(answered, moved, "{rule:?}");
        assert_eq!((cut.relocated, cut.given), (moved.len(), given), "{rule:?}");
        assert_eq!(
            (
                seat_content(&pool, &device, 2, 3),
                seat_content(&pool, &device, 3, 2),
            ),
            before,
            "{rule:?}: every seat reads its own bytes"
        );
    }
}

/// **Moves that overlap in any other way are refused by name**: a block emptied and filled again in
/// one cut, two moves onto one block, one block moved twice, a move onto itself.
///
/// **Mutation caught:** a check that lets a target be another move's source, or two moves share a
/// block.
#[test]
fn relocate_overlapping_moves_are_refused_by_name() {
    let fault = |detail: &str| {
        Err(PoolRefusal::Fault {
            detail: format!("relocation: {detail}"),
        })
    };
    assert_eq!(
        compose_moves(&[(5, 2), (7, 5)]),
        fault("block 5 is the source of one move and the target of another")
    );
    assert_eq!(
        compose_moves(&[(5, 2), (6, 2)]),
        fault("block 2 is the target of two moves")
    );
    assert_eq!(
        compose_moves(&[(5, 2), (5, 3)]),
        fault("block 5 is the source of two moves")
    );
    assert_eq!(
        compose_moves(&[(5, 2), (2, 5)]),
        fault("block 5 moves onto itself")
    );
    assert_eq!(compose_moves(&[]), Ok(Vec::new()));
}

/// **The scratch block's extent is never unmapped**, whatever the floor, and it keeps only itself: an
/// idle pool with a scratch block in extent 2 gives back every other extent of five, above it and
/// below it (the shared rule protects the scratch block's own extent wherever it sits, the 3090's
/// top extent included, never everything up to it).
///
/// **Mutation caught:** the scratch rule left to the device, applied after the cut, or kept as a floor
/// that holds every extent below it.
#[test]
fn relocate_the_scratch_block_is_never_unmapped() {
    let mut device = Dev {
        scratch: Some(9),
        ..Dev::default()
    };
    let mut pool = pool(&device, 5, table());
    assert_eq!(pool.give_back_kv_past(&mut device, 0, 0, false), Ok(4));
    assert_eq!(
        device.log,
        ["quiesce", "unmap 4", "unmap 3", "unmap 1", "unmap 0"]
    );
    assert_eq!(device.cuts, [(5, 0, Vec::new())]);
    // and beside another workspace of the card, idle, still the scratch block's extent
    let ledger = DeviceLedger::new();
    let mut device = Dev {
        scratch: Some(9),
        account: Some(ledger.account(1 << 30, 1).expect("an account")),
        ..Dev::default()
    };
    let _beside = ledger.account(1 << 30, 1).expect("another account");
    let mut pool = self::pool(&device, 5, table());
    assert_eq!(
        pool.trim_shared_tail(
            &mut device,
            &mut Order::default(),
            &BTreeSet::new(),
            (0, true)
        ),
        Ok(4)
    );
    assert!(!device.log.iter().any(|line| line == "unmap 2"));
}

/// **A give of bytes counts the extents a cut can unmap** ([`SeatPool::give_floor`]): five extents
/// backed, the scratch block in the top one (the 3090's), one extent's bytes asked: the floor is
/// one below the count, so the extent under the scratch block's goes and the give answers the one
/// extent it was asked; two extents' bytes give two. With the scratch block below the extents
/// that go (extent 2 of five, one or two asked), or none stated, the floor is the count's.
///
/// **Mutation caught:** the scratch block's extent counted as one that goes (a give of one extent
/// answers none), or the floor lowered where the scratch block's extent is not among those asked.
#[test]
fn relocate_a_give_of_bytes_counts_the_extents_a_cut_can_unmap() {
    let extent = EXTENT_BLOCKS as u64 * BLOCK * 2;
    let top = (4 * EXTENT_BLOCKS + 1) as u32;
    for (scratch, asked, floor, unmapped) in [
        (Some(top), 1, 3, vec!["unmap 3"]),
        (Some(top), 2, 2, vec!["unmap 3", "unmap 2"]),
        (Some(9), 1, 4, vec!["unmap 4"]),
        (Some(9), 2, 3, vec!["unmap 4", "unmap 3"]),
        (Some(9), 3, 1, vec!["unmap 4", "unmap 3", "unmap 1"]),
        (None, 1, 4, vec!["unmap 4"]),
    ] {
        let mut device = Dev {
            scratch,
            ..Dev::default()
        };
        let mut pool = pool(&device, 5, table());
        assert_eq!(
            pool.give_floor(&device, asked * extent),
            Some(floor),
            "scratch {scratch:?} asked {asked}"
        );
        assert_eq!(
            pool.give_back_kv_for(&mut device, asked * extent, 0, false),
            Ok(asked as usize),
            "scratch {scratch:?} asked {asked}"
        );
        let unmaps: Vec<&str> = device
            .log
            .iter()
            .filter(|line| line.starts_with("unmap"))
            .map(String::as_str)
            .collect();
        assert_eq!(unmaps, unmapped, "scratch {scratch:?} asked {asked}");
    }
}

/// **The scratch block's extents are found by its bytes, never by its index** (`scratch_extents_of`):
/// an extent of whole granules holds its whole blocks and a part of one more, so a block the table
/// counts in extent `n` starts `n` remainders early. Extents of four blocks and half a block (288 B
/// of 64 B blocks), five backed:
///
/// - the scratch block 17 (the index's extent 4) is bytes 1,088 to 1,152: whole in extent 3, which
///   ends at 1,152;
/// - the scratch block 9 (the index's extent 2) is bytes 576 to 640: whole in extent 2, which
///   begins at 576;
/// - the scratch block 13 (the index's extent 3) is bytes 832 to 896, across the edge at 864:
///   extents 2 and 3 both stay.
///
/// The device here refuses by name the unmap of any extent holding a byte of the block, as
/// `PoolArena::unmap_extent` says a device must: the cut never asks it.
///
/// **Mutations caught (2026-11-26):** the extent found by the block's index over the extent's
/// whole blocks (the cut asks the extent the block lies in); the first byte's extent alone
/// protected (a block across an edge loses its upper extent); the floor of a give lowered by one
/// extent at most.
#[test]
fn relocate_the_scratch_blocks_extents_are_its_bytes() {
    let tail = BLOCK / 2;
    for (scratch, kept) in [(17_u32, vec![3_u32]), (9, vec![2]), (13, vec![2, 3])] {
        let mut device = Dev {
            scratch: Some(scratch),
            extent_tail: tail,
            keeps_scratch: true,
            ..Dev::default()
        };
        let mut pool = pool(&device, 5, table());
        let given = pool
            .give_back_kv_past(&mut device, 0, 0, false)
            .expect("a give");
        assert_eq!(given, 5 - kept.len(), "scratch {scratch}");
        assert!(
            !device.log.iter().any(|line| line.starts_with("kept")),
            "scratch {scratch}: the cut asked an extent the device keeps: {:?}",
            device.log
        );
        for extent in 0..5_u32 {
            assert_eq!(
                device.log.contains(&format!("unmap {extent}")),
                !kept.contains(&extent),
                "scratch {scratch} extent {extent}"
            );
        }
    }
    // a give of bytes counts the extents a cut can unmap past BOTH extents of a block across an edge
    let device = Dev {
        scratch: Some(13),
        extent_tail: tail,
        keeps_scratch: true,
        ..Dev::default()
    };
    let pool = pool(&device, 5, table());
    let extent = (EXTENT_BLOCKS as u64 * BLOCK + tail) * 2;
    assert_eq!(pool.give_floor(&device, extent), Some(4), "extent 4 goes");
    assert_eq!(
        pool.give_floor(&device, 2 * extent),
        Some(1),
        "extents 4 and 1 go: 3 and 2 hold the scratch block"
    );
    assert_eq!(
        pool.give_floor(&device, 4 * extent),
        Some(0),
        "all that can"
    );
}

/// **An extent that holds the scratch block draws its charge less the block's granules, and nothing once
/// the pool has backed it** ([`SeatPool::extent_draw`], [`SeatPool::extents_a_spare_backs`],
/// [`SeatPool::more_extents_charge`] and the figures read from them, [`SeatPool::card_free_blocks_beside`]
/// and [`SeatPool::backable_blocks_past`]). Six extents of four 64 B blocks in two arenas, a charge of 512 B:
///
/// - the scratch block 23 lies in the last extent (5): the cut mapped its 64 B in each arena, so the extent
///   draws 384 B; under a granule of 128 B the cut mapped 128 B an arena and it draws 256 B;
/// - the scratch block 13 across the edge of extents 2 and 3 (extents of 288 B, a charge of 576 B): 32 B of
///   it in each, so each draws 512 B;
/// - a pool that had the extent backed and gave the extents around it back draws nothing for it again;
/// - no scratch block: one extent a charge, at most the pool's range.
///
/// **Mutations caught (run 2026-11-26):** the scratch block's extent at a whole charge; at nothing before
/// the pool backed it; counted with an extent below it unpaid; the granule not read; the high mark not
/// read; the charge of more extents priced flat; a cut's count taking the scratch block's extent.
#[test]
fn relocate_the_scratch_blocks_extent_draws_its_charge_less_the_blocks_granules() {
    let charge = EXTENT_BLOCKS as u64 * BLOCK * 2;
    let ledger = DeviceLedger::new();
    let account = ledger.account(1 << 30, 1).expect("an account");
    let last = Dev {
        scratch: Some(23),
        ..Dev::default()
    };
    let draw = charge - 2 * BLOCK;
    for (backed, spare, more) in [
        (5, 0, 0),
        (5, draw - 1, 0),
        (5, draw, 1),
        (4, charge - 1, 0),
        (4, charge, 1),
        (4, charge + draw - 1, 1),
        (4, charge + draw, 2),
        (3, 2 * charge + draw, 3),
        (6, charge, 0),
    ] {
        let pool = pool(&last, backed, table());
        assert_eq!(
            pool.extents_a_spare_backs(Some(&account), spare),
            more,
            "the last extent's scratch: {backed} backed, {spare} B"
        );
    }
    let pool_last = pool(&last, 4, table());
    assert_eq!(pool_last.extent_draw(Some(&account), 4), charge);
    assert_eq!(pool_last.extent_draw(Some(&account), 5), draw);
    assert_eq!(pool_last.more_extents_charge(Some(&account), 1), charge);
    assert_eq!(
        pool_last.more_extents_charge(Some(&account), 2),
        charge + draw
    );
    // the granule is the account's: the block's 64 B are 128 B of whole granules in each arena
    let coarse = DeviceLedger::new()
        .account(1 << 30, 2 * BLOCK)
        .expect("an account");
    assert_eq!(
        pool_last.extent_draw(Some(&coarse), 5),
        charge - 4 * BLOCK,
        "two granules of 128 B are mapped since the cut"
    );
    // a pool that had the extent backed draws nothing for it again
    let mut had = pool(&last, 6, table());
    assert_eq!(
        had.extent_draw(Some(&account), 5),
        draw,
        "extents the cut handed over backed are not known mapped whole"
    );
    had.note_backed();
    had.extents = Some(KvExtents {
        backed: 4,
        ..had.extents.expect("extents")
    });
    assert_eq!(had.extent_draw(Some(&account), 5), 0);
    assert_eq!(had.extents_a_spare_backs(Some(&account), charge), 2);
    assert_eq!(had.more_extents_charge(Some(&account), 2), charge);
    // what a cut gives back leaves the scratch block's extent out, wherever the floor is
    let whole = pool(&last, 6, table());
    for (keep, unmapped) in [(0, 5), (3, 2), (4, 1), (5, 0), (6, 0), (9, 0)] {
        assert_eq!(whole.extents_a_cut_unmaps(keep), unmapped, "keep {keep}");
    }
    assert_eq!(pool(&last, 5, table()).extents_a_cut_unmaps(3), 2);
    // across an edge: extents 2 and 3 each hold half of the block
    let tail = BLOCK / 2;
    let across = Dev {
        scratch: Some(13),
        extent_tail: tail,
        ..Dev::default()
    };
    let wide = (EXTENT_BLOCKS as u64 * BLOCK + tail) * 2;
    let half = wide - BLOCK;
    for (backed, spare, more) in [
        (1, 0, 0),
        (1, wide, 1),
        (1, wide + half - 1, 1),
        (1, wide + half, 2),
        (1, wide + 2 * half, 3),
        (1, 2 * wide + 2 * half, 4),
        (2, half, 1),
        (2, 2 * half, 2),
        (3, half - 1, 0),
        (4, wide, 1),
    ] {
        let pool = pool(&across, backed, table());
        assert_eq!(
            pool.extents_a_spare_backs(Some(&account), spare),
            more,
            "a block across an edge: {backed} backed, {spare} B"
        );
    }
    let pool_across = pool(&across, 1, table());
    assert_eq!(
        pool_across.more_extents_charge(Some(&account), 3),
        wide + 2 * half
    );
    assert_eq!(
        pool_across.more_extents_charge(Some(&account), 4),
        2 * wide + 2 * half
    );
    let whole_across = pool(&across, 6, table());
    for (keep, unmapped) in [(0, 4), (2, 2), (3, 2), (4, 2), (5, 1)] {
        assert_eq!(
            whole_across.extents_a_cut_unmaps(keep),
            unmapped,
            "keep {keep}"
        );
    }
    // no scratch block: one extent a charge, at most the range
    let plain = Dev::default();
    let pool_plain = pool(&plain, 4, table());
    for (spare, more) in [(0, 0), (charge, 1), (5 * charge, 2)] {
        assert_eq!(
            pool_plain.extents_a_spare_backs(Some(&account), spare),
            more
        );
    }
    assert_eq!(
        pool_plain.more_extents_charge(Some(&account), 2),
        2 * charge
    );
    assert_eq!(pool(&plain, 6, table()).extents_a_cut_unmaps(2), 4);
    // the figures read from them: an account with the extent's draw free beside five backed extents
    let ledger = DeviceLedger::new();
    let tight = ledger.account(draw, 1).expect("an account");
    let pool_five = pool(&last, 5, table());
    assert_eq!(
        pool_five.backable_blocks_past(Some(&tight), 0),
        EXTENT_BLOCKS,
        "the last extent is backable for its draw"
    );
    assert_eq!(
        pool_five.card_free_blocks_beside(Some(&tight), 0),
        pool_five.table.free_blocks() + EXTENT_BLOCKS
    );
    assert_eq!(pool_five.backable_blocks_past(Some(&tight), 1), 0);
    let plain_five = pool(&plain, 5, table());
    assert_eq!(plain_five.backable_blocks_past(Some(&tight), 0), 0);
}

/// **A give of bytes reads the lesser of the account's free bytes and the device's own room**
/// ([`PoolArena::room_now`]): three extents' bytes asked of an account with a gibibyte free give
/// the one extent every give gives where the device states no room of its own, or more than the
/// account's; where the device has none left they give the three, and two with one extent's room.
/// An account with nothing free is not helped by a roomy device.
///
/// **Mutation caught:** the device's room not read (a host short of memory under a roomy account
/// gives one extent for three), or read in place of the account's where it is the larger.
#[test]
fn relocate_a_give_of_bytes_reads_the_devices_own_room() {
    let extent = EXTENT_BLOCKS as u64 * BLOCK * 2;
    for (room, given) in [
        (None, 1),
        (Some(u64::MAX), 1),
        (Some(extent), 2),
        (Some(extent / 2), 3),
        (Some(0), 3),
    ] {
        let ledger = DeviceLedger::new();
        let mut device = Dev {
            account: Some(ledger.account(1 << 30, 1).expect("an account")),
            room,
            ..Dev::default()
        };
        let mut pool = pool(&device, 5, table());
        assert_eq!(
            pool.give_floor(&device, 3 * extent),
            Some(5 - given),
            "room {room:?}"
        );
        assert_eq!(
            pool.give_back_kv_for(&mut device, 3 * extent, 0, false),
            Ok(given),
            "room {room:?}"
        );
    }
    // an account with nothing free (none here) is not helped by a roomy device: the lesser is read
    let mut device = Dev {
        room: Some(u64::MAX),
        ..Dev::default()
    };
    let mut pool = pool(&device, 5, table());
    assert_eq!(
        pool.give_back_kv_for(&mut device, 3 * extent, 0, false),
        Ok(3)
    );
}

/// **Every give-back road is one cut with no move**: `give_back_kv_past`, `give_back_kv_for`,
/// `give_back_unneeded_extents` away from rest and a trim of an idle pool beside another workspace
/// each ask the device one `cut_to` naming no move and the keep the rule chose.
///
/// **Mutation caught:** a road that unmaps around the cut, or that names a move it did not make.
#[test]
fn relocate_every_give_back_road_is_one_cut_with_no_move() {
    let mut device = Dev::default();
    let mut pool = pool(&device, 5, table());
    let _ = pool.table.map_and_row(0, 32).expect("two blocks");
    assert_eq!(pool.give_back_kv_past(&mut device, 0, 0, false), Ok(4));
    assert_eq!(pool.extents.expect("extents").backed, 1);

    let mut pool = self::pool(&device, 5, table());
    assert_eq!(
        pool.give_back_kv_for(&mut device, 2 * EXTENT_BLOCKS as u64 * BLOCK * 2, 0, false),
        Ok(2)
    );

    let mut away = Dev {
        in_flight: InFlight {
            chained: 1,
            ..InFlight::default()
        },
        ..Dev::default()
    };
    let mut pool = self::pool(&away, 5, holey_table());
    assert_eq!(
        pool.give_back_unneeded_extents(
            &mut away,
            &mut Order::default(),
            None,
            &BTreeSet::new(),
            (0, false)
        ),
        Ok((0, 2))
    );

    let ledger = DeviceLedger::new();
    let mut shared = Dev {
        account: Some(ledger.account(1 << 30, 1).expect("an account")),
        ..Dev::default()
    };
    let _beside = ledger.account(1 << 30, 1).expect("another account");
    let mut pool = self::pool(&shared, 3, table());
    assert_eq!(
        pool.trim_shared_tail(
            &mut shared,
            &mut Order::default(),
            &BTreeSet::new(),
            (0, true)
        ),
        Ok(3)
    );
    assert_eq!(device.cuts, [(5, 1, Vec::new()), (5, 3, Vec::new())]);
    assert_eq!(away.cuts, [(5, 3, Vec::new())]);
    assert_eq!(shared.cuts, [(3, 0, Vec::new())]);
    // a pool alone on its card trims nothing
    let mut alone = Dev::default();
    let mut pool = self::pool(&alone, 3, table());
    assert_eq!(
        pool.trim_shared_tail(
            &mut alone,
            &mut Order::default(),
            &BTreeSet::new(),
            (0, true)
        ),
        Ok(0)
    );
    assert!(alone.cuts.is_empty());
}

/// **A compaction moves blocks only at rest** (moved from AMD's `kv_budget.rs` with its function,
/// the census of `a_spill_beside_a_chained_pass_moves_nothing_and_answers_zero`'s give-back half):
/// beside a chained pass, a draft run ahead or a verify waiting for its commit nothing moves and only
/// the top extents already empty go back; at rest the blocks past the extents in use move.
///
/// **Mutation caught:** a compaction beside a pending verify, a draft ahead or a chain, or one that
/// gives back an extent a block is held in.
#[test]
fn a_compaction_moves_blocks_only_at_rest() {
    for in_flight in [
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
        InFlight {
            chained: 2,
            ahead: true,
            pending_verify: true,
        },
    ] {
        let mut device = Dev {
            in_flight,
            ..Dev::default()
        };
        let mut pool = pool(&device, 5, holey_table());
        let mut order = Order::default();
        assert_eq!(
            pool.give_back_unneeded_extents(
                &mut device,
                &mut order,
                None,
                &BTreeSet::new(),
                (0, false)
            ),
            Ok((0, 2)),
            "{in_flight:?}"
        );
        assert!(order.log.is_empty(), "the queue is not even asked");
        assert!(!device.log.iter().any(|line| line.starts_with("copy")));
        assert_eq!(device.log, ["quiesce", "unmap 4", "unmap 3", "retired"]);
        assert_eq!(pool.table.held_extent(), 11, "every block where it was");
    }
    let mut device = Dev::default();
    let mut pool = pool(&device, 5, holey_table());
    assert_eq!(
        pool.give_back_unneeded_extents(
            &mut device,
            &mut Order::default(),
            None,
            &BTreeSet::new(),
            (0, false)
        ),
        Ok((3, 3))
    );
}

/// **A queue lost uncertainly refuses before the table moves, and a pending job keeps the blocks
/// where they are** (the plan's risk 6): the refusal is the device's own (not torn), no row, no
/// block and no extent moved; with a job pending nothing is relocated but the empty top extents
/// still go.
///
/// **Mutation caught:** the queue asked after the table's relocation, a lost queue's refusal torn,
/// or a pending job's give-back skipped.
#[test]
fn relocate_a_lost_queue_refuses_before_the_table_moves() {
    let mut device = Dev::default();
    let mut pool = pool(&device, 5, holey_table());
    let rows = (
        pool.table.region_blocks(2, 3).expect("a row"),
        pool.table.region_blocks(3, 2).expect("a row"),
    );
    let mut lost = Order {
        lost: true,
        ..Order::default()
    };
    assert_eq!(
        pool.give_back_unneeded_extents(&mut device, &mut lost, None, &BTreeSet::new(), (0, false)),
        Err("a transfer queue was lost without a certain retirement: no block moves".to_owned())
    );
    assert!(device.log.is_empty() && device.cuts.is_empty());
    assert_eq!(
        (
            pool.table.region_blocks(2, 3).expect("a row"),
            pool.table.region_blocks(3, 2).expect("a row")
        ),
        rows
    );
    assert_eq!(pool.extents.expect("extents").backed, 5);
    // a job pending: nothing moves, the two empty top extents go
    let mut pending = Order {
        jobs_pending: true,
        ..Order::default()
    };
    assert_eq!(
        pool.give_back_unneeded_extents(
            &mut device,
            &mut pending,
            None,
            &BTreeSet::new(),
            (0, false)
        ),
        Ok((0, 2))
    );
    assert!(pending.log.is_empty());
    assert_eq!(device.cuts, [(5, 3, Vec::new())]);
}

/// **An import chain's blocks and a planned spill's stay where they are** (the plan's risk 5): the
/// chain's block 10 and the planned spill's block 9 are skipped, the others move.
///
/// **Mutation caught:** a chain block moved (a later window's copies write it), or a planned spill's
/// block moved under its copy.
#[test]
fn relocate_import_chain_and_planned_spill_blocks_never_move() {
    let device = Dev::default();
    let mut pool = pool(&device, 3, holey_table());
    let chain = BTreeSet::from([10]);
    let relocation = pool.relocate_from(8, &chain).expect("relocated");
    assert_eq!(
        relocation.moves,
        [BlockMove { from: 9, to: 2 }, BlockMove { from: 8, to: 3 }]
    );
    assert_eq!(relocation.relocated, 2);
    assert_eq!(relocation.rows.len(), 2);
    assert!(
        relocation.append_rows.is_empty(),
        "a whole table appends nothing"
    );

    let mut stored = holey_table();
    stored.add_store(4).expect("a store");
    // seat 3's first block (block 9) planned for a spill
    let plans = stored
        .plan_spill_in_order(&[(3, 1)], 1)
        .expect("a planned spill");
    assert_eq!(plans.len(), 1);
    let mut pool = self::pool(&device, 3, stored);
    let relocation = pool.relocate_from(8, &BTreeSet::new()).expect("relocated");
    assert_eq!(
        relocation.moves,
        [BlockMove { from: 10, to: 2 }, BlockMove { from: 8, to: 3 }]
    );
}

/// The extents of a pool of 4-block extents, 3 of them backed, no slack.
fn four_block_extents() -> KvExtents {
    KvExtents {
        extent_blocks: 4,
        slack_blocks: 0,
        extents: 8,
        pool_blocks: 32,
        backed: 3,
        host_extents: 0,
    }
}

/// **One compaction after a spill on the host's word is bounded** (ABI 56 `spill_seat` beside
/// another workspace; moved from AMD's `kv_budget.rs` with its function): it empties the lowest top
/// extents whose held blocks have one holder each, number at most the bound and find as many free
/// blocks below; a shared block keeps every extent at or below it; past the bound it empties none.
/// **Mutation caught:** a compaction that ignores the bound, moves a shared block's extent, or counts
/// the free blocks past the boundary.
#[test]
fn one_compaction_after_a_spill_moves_at_most_its_bound() {
    let extents = four_block_extents();
    // blocks 0..12 backed; held: 0, 1 (extent 0), 5 (extent 1), 9, 10 (extent 2)
    let mut table = vec![0_u32; 12];
    for block in [0, 1, 5, 9, 10] {
        table[block] = 1;
    }
    let holders = |table: &[u32]| {
        let table = table.to_vec();
        move |block: usize| table.get(block).copied().unwrap_or(0)
    };
    // five blocks in use need two extents; the held range spans three
    let (keep, spanned, held) = (extents.extents_for(5), extents.extents_for(11), 11);
    assert_eq!((keep, spanned), (2, 3));
    // two moves empty extent 2 (blocks 9 and 10 down to 2 and 3)
    assert_eq!(
        compaction_boundary(extents, keep..spanned, held, 2, holders(&table)),
        Some(8)
    );
    // a bound of one moves nothing: no extent empties for the ask
    assert_eq!(
        compaction_boundary(extents, keep..spanned, held, 1, holders(&table)),
        None
    );
    // with three blocks in use (one extent) and a bound of three, extents 1 and 2 empty
    let mut sparse = table.clone();
    sparse[0] = 0;
    sparse[1] = 0;
    assert_eq!(
        compaction_boundary(extents, 1..spanned, held, 3, holders(&sparse)),
        Some(4)
    );
    // a shared block in the top extent keeps it and every extent below it
    let mut shared = table;
    shared[10] = 2;
    assert_eq!(
        compaction_boundary(extents, keep..spanned, held, 8, holders(&shared)),
        None
    );
    assert_eq!(spill_compaction_bound(179, 1024), 179);
    assert_eq!(spill_compaction_bound(4096, 1024), 1024);
}

/// **A bounded compaction through the pool moves at most its bound**: with a bound of two the
/// holey pool's three top blocks stay (no extent empties for two moves), and with three they move.
///
/// **Mutation caught:** the bound not handed to the boundary.
#[test]
fn relocate_a_bounded_compaction_moves_at_most_its_bound() {
    for (most, answer) in [(2, (0, 0)), (3, (3, 1))] {
        let mut device = Dev::default();
        let mut pool = pool(&device, 3, holey_table());
        assert_eq!(
            pool.give_back_unneeded_extents(
                &mut device,
                &mut Order::default(),
                Some(most),
                &BTreeSet::new(),
                (0, false)
            ),
            Ok(answer),
            "{most}"
        );
    }
}

/// **A card test's relocation of the top extent is refused away from rest**, with nothing asked.
#[test]
fn relocate_kv_is_refused_in_flight_and_gives_nothing_back() {
    let mut device = Dev {
        in_flight: InFlight {
            pending_verify: true,
            ..InFlight::default()
        },
        ..Dev::default()
    };
    let mut pool = pool(&device, 3, holey_table());
    assert_eq!(
        pool.relocate_kv(&mut device, &mut Order::default(), &BTreeSet::new()),
        Ok(Relocated::InFlight)
    );
    assert!(device.log.is_empty());
    let mut device = Dev::default();
    assert_eq!(
        pool.relocate_kv(&mut device, &mut Order::default(), &BTreeSet::new()),
        Ok(Relocated::Moved(3))
    );
    // the moves alone: wait, copies, wait, no unmap
    assert_eq!(device.cuts.len(), 1);
    assert_eq!((device.cuts[0].0, device.cuts[0].1), (3, 3));
    assert!(!device.log.iter().any(|line| line.starts_with("unmap")));
    assert_eq!(pool.extents.expect("extents").backed, 3);
}

/// **A wait that fails before the relocation leaves the table and its rows as they were and is the
/// device's own** (the review's Medium: AMD waited every plan in flight before its first
/// `table.relocate`): the queue checked, the wait refused, no block, row or extent moved, no cut,
/// and the error not torn, so the card's refusal keeps its class.
///
/// **Mutation caught:** the wait made after `relocate_from` (the table moved, the error torn).
#[test]
fn relocate_a_wait_refused_before_the_relocation_moves_nothing_and_is_the_devices() {
    for arenas_move in [false, true] {
        let mut device = Dev {
            fail: Some("quiesce"),
            arenas_move,
            ..Dev::default()
        };
        let mut pool = pool(&device, 3, holey_table());
        let rows = (
            pool.table.region_blocks(2, 3).expect("a row"),
            pool.table.region_blocks(3, 2).expect("a row"),
        );
        let mut order = Order::default();
        assert_eq!(
            pool.give_back_unneeded_extents(
                &mut device,
                &mut order,
                None,
                &BTreeSet::new(),
                (0, false)
            ),
            Err("quiesce refused".to_owned()),
            "{arenas_move}"
        );
        assert_eq!(order.log, ["order"], "the queue is asked first");
        assert!(device.cuts.is_empty(), "no cut");
        assert!(
            !device.log.iter().any(|line| line.starts_with("copy")
                || line.starts_with("row")
                || line.starts_with("unmap")),
            "{:?}",
            device.log
        );
        assert_eq!(
            (
                pool.table.region_blocks(2, 3).expect("a row"),
                pool.table.region_blocks(3, 2).expect("a row")
            ),
            rows
        );
        assert_eq!(pool.table.held_extent(), 11, "every block where it was");
        assert_eq!(pool.extents.expect("extents").backed, 3);
    }
}

/// **A spill on the host's word is aimed at whole extents** (ADR-0069 amendment of 2026-12-08, the spill word in
/// extents): the ask rounds up to the top extents, the seat's blocks there spill (frozen ones with their handles) and
/// nothing older does, what one row alone maps unfrozen there relocates onto the free blocks below instead (a copy on
/// the card), the seat's own relocatable blocks spill only where those free blocks fall short, and no aim stands where
/// another holder's frozen block lies in those extents. An ask of every held extent empties them all.
///
/// **Mutation caught:** a spill that picks the seat's oldest blocks (the floor ignored), an ask not rounded up to whole
/// extents, the last held extent kept, a relocatable block spilled where free blocks below hold it, or an aim over another seat's frozen block.
#[test]
fn a_spill_on_the_word_aims_at_whole_extents() {
    let device = Dev::default();
    // seat 0 holds blocks 0..12, three extents, all of them published (a handle beside the row)
    let published = || {
        let mut table = table();
        table.add_store(16).expect("a store");
        table.spill_frozen_blocks();
        table.map_through(0, 192).expect("twelve blocks");
        let handle = table.share(0, 12).expect("a handle");
        (table, handle)
    };
    // (an ask of every held extent empties them all: an idle anchor's seat gives its last extent too)
    for (ask, boundary) in [(1, 8), (4, 8), (5, 4), (12, 0)] {
        let (table, _handle) = published();
        let mut pool = pool(&device, 3, table);
        let aim = pool
            .aim_at_whole_extents(&[(0, 12)], ask)
            .expect("read")
            .expect("an aim");
        assert_eq!(
            aim,
            ExtentAim {
                boundary,
                spill: 12 - boundary,
                spill_below: 0,
                relocate: 0
            },
            "{ask}"
        );
        pool.table.spill_from(aim.boundary);
        let spilled = pool
            .table
            .spill_in_order(&[(0, 12)], aim.spill)
            .expect("a spill");
        pool.table.spill_from(0);
        let cards: Vec<u32> = spilled
            .iter()
            .flat_map(|(_, moved)| moved.iter().map(|moved| moved.card))
            .collect();
        assert_eq!(
            cards,
            (boundary as u32..12).collect::<Vec<_>>(),
            "{ask}: the top extents' blocks, not the oldest"
        );
        assert_eq!(
            pool.table.held_extent(),
            boundary,
            "{ask}: the extents emptied"
        );
    }
    // seat 0 holds 0..4, seat 1's 4..8 went back, seat 2 holds 8..12 unfrozen: the compaction gives the top extent
    let mut table = table();
    table.add_store(16).expect("a store");
    table.map_through(0, 64).expect("blocks 0 to 3");
    table.map_through(1, 64).expect("blocks 4 to 7");
    table.map_through(2, 64).expect("blocks 8 to 11");
    table.release(1).expect("released");
    let pool_of = |table: BlockTable| pool(&device, 3, table);
    let roomy = pool_of(table.clone());
    assert_eq!(
        roomy.aim_at_whole_extents(&[(2, 4)], 1),
        Ok(Some(ExtentAim {
            boundary: 8,
            spill: 0,
            spill_below: 0,
            relocate: 4
        })),
        "four free blocks below hold the top extent's four"
    );
    // two of the free blocks taken: two of seat 2's spill, two relocate
    let mut tight = table.clone();
    tight.map_through(3, 32).expect("blocks 4 and 5");
    assert_eq!(
        pool_of(tight).aim_at_whole_extents(&[(2, 4)], 1),
        Ok(Some(ExtentAim {
            boundary: 8,
            spill: 2,
            spill_below: 0,
            relocate: 2
        }))
    );
    // seat 0 asked while seat 2's blocks there are published: no aim, the oldest blocks' road
    let mut held = table;
    let _handle = held.share(2, 4).expect("a handle");
    assert_eq!(pool_of(held).aim_at_whole_extents(&[(0, 4)], 1), Ok(None));
}

/// **A seat that cannot rewind keeps its keep tail on the card under the host's spill word** (the review of `3f8f6feb0`,
/// its High): an idle seat beside another account gives its tail only where the pool's seats rewind, whose next step
/// fills the block it begins inside back; a recurrent seat's state stands inside its tail and no fill brings it back.
/// An aim at whole extents then relocates the tail on the card where the free blocks below hold it, spills the seat's
/// blocks below the tail, and stands no aim where the free blocks below are too few for the tail.
///
/// **Mutation caught:** the tail dropped for a seat that cannot rewind, or for a live seat, or kept where seats rewind;
/// the tail spilled by the aim.
#[test]
fn a_seat_that_cannot_rewind_keeps_its_tail_on_the_card_under_the_spill_word() {
    assert_eq!(
        spill_word_keep(2, true, false, true),
        0,
        "an idle rewinding seat"
    );
    assert_eq!(
        spill_word_keep(2, true, false, false),
        2,
        "an idle seat that cannot rewind"
    );
    assert_eq!(spill_word_keep(2, true, true, true), 2, "a live seat");
    assert_eq!(
        spill_word_keep(2, false, false, true),
        2,
        "its own model's word"
    );
    let device = Dev::default();
    // seat 0 holds 0..4, seat 1's 4..8 went back, seat 2 holds 8..12 unfrozen; its keep tail is its last two blocks
    let mut table = table();
    table.add_store(16).expect("a store");
    table.map_through(0, 64).expect("blocks 0 to 3");
    table.map_through(1, 64).expect("blocks 4 to 7");
    table.map_through(2, 64).expect("blocks 8 to 11");
    table.release(1).expect("released");
    let below_the_tail = [(2, 4 - spill_word_keep(2, true, false, false))];
    assert_eq!(
        pool(&device, 3, table.clone()).aim_at_whole_extents(&below_the_tail, 1),
        Ok(Some(ExtentAim {
            boundary: 8,
            spill: 0,
            spill_below: 0,
            relocate: 4
        })),
        "the whole extent relocates below"
    );
    // two free blocks below: the two below the tail spill, the tail relocates
    let mut tight = table.clone();
    tight.map_through(3, 32).expect("blocks 4 and 5");
    let mut pool_tight = pool(&device, 3, tight);
    let aim = pool_tight
        .aim_at_whole_extents(&below_the_tail, 1)
        .expect("read")
        .expect("an aim");
    assert_eq!(
        aim,
        ExtentAim {
            boundary: 8,
            spill: 2,
            spill_below: 0,
            relocate: 2
        }
    );
    pool_tight.table.spill_from(aim.boundary);
    let spilled = pool_tight
        .table
        .spill_in_order(&below_the_tail, aim.spill)
        .expect("a spill");
    pool_tight.table.spill_from(0);
    let blocks: Vec<usize> = spilled
        .iter()
        .flat_map(|(_, moved)| moved.iter().map(|moved| moved.block))
        .collect();
    assert_eq!(
        blocks,
        [0, 1],
        "the seat's blocks below its tail, never the tail"
    );
    // one free block below: the tail cannot leave the extent, so no aim stands
    let mut tighter = table;
    tighter.map_through(3, 48).expect("blocks 4 to 6");
    assert_eq!(
        pool(&device, 3, tighter).aim_at_whole_extents(&below_the_tail, 1),
        Ok(None)
    );
}

/// **An aim at whole extents spills no more than the store's free slots hold** (the card-0 cell of 2026-12-08: an aim
/// spilled 2,698 blocks into a store with as many free slots left, the store filled before its extents emptied, and
/// nothing was given): seat 0 holds blocks 0 to 11, three extents, with no free block below. Asked two extents over a
/// store of eight slots, the aim empties two; over four slots, the top one alone; over three, none.
///
/// **Mutation caught:** the store's free slots not read (an aim of two extents over four slots).
#[test]
fn an_aim_at_whole_extents_spills_no_more_than_the_store_holds() {
    let device = Dev::default();
    for (slots, aim) in [
        (
            8,
            Some(ExtentAim {
                boundary: 4,
                spill: 8,
                spill_below: 0,
                relocate: 0,
            }),
        ),
        (
            4,
            Some(ExtentAim {
                boundary: 8,
                spill: 4,
                spill_below: 0,
                relocate: 0,
            }),
        ),
        (3, None),
    ] {
        let mut table = table();
        table.add_store(slots).expect("a store");
        table.map_through(0, 192).expect("blocks 0 to 11");
        assert_eq!(
            pool(&device, 3, table).aim_at_whole_extents(&[(0, 12)], 8),
            Ok(aim),
            "{slots} store slots"
        );
    }
}
