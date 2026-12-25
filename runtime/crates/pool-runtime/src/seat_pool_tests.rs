// =============================================================================
// File: seat_pool_tests.rs
// Description: Host tests of the shared seat pool over a scripted device (ADR-0069 step 2b-2): the backing maps extent by extent and gives the spare records back once an arena, a second refusal gives the begun extent back whole, a cap shortfall is short at once, a device mapping a whole range gives back every extent it reached, the give-back keeps the held blocks, the floor, the spills' reach and the scratch block's extent and quiesces before it unmaps from the top, and the pool's readings of the budget follow each arena's own extent.
// Example: cargo test -p tenta-pool-runtime seat_pool
// =============================================================================

use crate::*;
use std::collections::BTreeSet;
use tenta_cache::device_ledger::{Account, DeviceLedger};
use tenta_cache::kv_extents::KvExtents;
use tenta_cache::kv_table::KvTable;
use tenta_cache::one_budget::{ShortOf, Shortfall};
use tenta_cache::{BlockTable, CacheGeometry};

pub(crate) const EXTENT_BLOCKS: usize = 4;
const EXTENTS: usize = 6;

/// **Two arenas of six extents, mapped slot by slot while the scripted budget lasts**; every call
/// logged.
#[derive(Default)]
pub(crate) struct Device {
    pub(crate) log: Vec<String>,
    pub(crate) budget: u32,
    pub(crate) mapped: [[bool; EXTENTS]; 2],
    /// What the ledger says a refusal is short of (`None`: the device's own, as AMD's).
    pub(crate) short: Option<ShortOf>,
    /// Map a whole range arena by arena (NVIDIA's `map_beside`), not extent by extent.
    pub(crate) range: bool,
    /// The scratch block of the arenas (NVIDIA's `pool_blocks`), `None` as on AMD.
    pub(crate) scratch: Option<u32>,
    pub(crate) extent_bytes: [u64; 2],
    pub(crate) account: Option<Account>,
}

/// A ledger's refusal for want of `why`.
fn short(why: ShortOf) -> Short {
    Short::Ledger(Shortfall {
        asked: 8,
        free: 0,
        why,
    })
}

/// The engine that holds the pool and the device, and whose records give room back.
pub(crate) struct Host {
    pub(crate) pool: SeatPool,
    pub(crate) device: Device,
    /// Slots each give-back frees, in order (none past the list).
    frees: Vec<u32>,
    gave_back: usize,
    /// What `records_still_wanted` answers.
    wanted: u64,
    /// What `verify_records_of` answers.
    verify: u64,
    /// The give-back fails (a device refusing its unmap).
    give_back_fails: bool,
}

pub(crate) struct Arena<'a>(pub(crate) &'a mut Device);

impl DeviceErrors for Arena<'_> {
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

impl Arena<'_> {
    fn needs(&self, arena: usize) -> MapOutcome {
        MapOutcome::NeedsRoom {
            arena: ArenaId(arena as u32),
            short: self.0.short.map_or(Short::Device, short),
        }
    }

    /// One slot; `None` where the budget is out.
    fn slot(&mut self, arena: usize, index: u32) -> Option<bool> {
        if self.0.mapped[arena][index as usize] {
            return Some(false);
        }
        if self.0.budget == 0 {
            return None;
        }
        self.0.budget -= 1;
        self.0.mapped[arena][index as usize] = true;
        self.0.log.push(format!("map {arena}:{index}"));
        Some(true)
    }
}

impl PoolArena for Arena<'_> {
    fn caps(&self) -> DeviceCaps {
        DeviceCaps {
            extents: true,
            arenas_move: false,
            host_extents: false,
            copy_queue: false,
            unified: false,
            unmap_credit: UnmapCredit::AtUnmap,
            spill_road: None,
            zeroed_at_map: true,
            queue_loss_is_device_loss: false,
            registers_off_thread: false,
        }
    }

    fn geometry(&self) -> Vec<ArenaGeometry> {
        geometry(self.0.extent_bytes, self.0.scratch)
    }

    fn account(&self) -> Option<&Account> {
        self.0.account.as_ref()
    }

    fn map_extent(&mut self, index: u32) -> Result<MapOutcome, String> {
        let mut mapped = false;
        for arena in 0..2 {
            match self.slot(arena, index) {
                Some(now) => mapped |= now,
                None => return Ok(self.needs(arena)),
            }
        }
        Ok(if mapped {
            MapOutcome::Mapped
        } else {
            MapOutcome::WasMapped
        })
    }

    fn map_extents(&mut self, first: u32, count: u32) -> Result<ExtentsMapped, String> {
        if !self.0.range {
            // the provided default, extent by extent
            let mut held = 0;
            let mut mapped = false;
            while held < count {
                match self.map_extent(first + held)? {
                    MapOutcome::Mapped => mapped = true,
                    MapOutcome::WasMapped => {}
                    refused => {
                        return Ok(ExtentsMapped {
                            held,
                            reached: first + held + 1,
                            mapped_to: first + held,
                            outcome: refused,
                        });
                    }
                }
                held += 1;
            }
            return Ok(ExtentsMapped {
                held,
                reached: first + count,
                mapped_to: first + count,
                outcome: if mapped {
                    MapOutcome::Mapped
                } else {
                    MapOutcome::WasMapped
                },
            });
        }
        // arena by arena over the whole range, as one driver call an arena
        let mut mapped = false;
        for arena in 0..2 {
            for index in first..first + count {
                match self.slot(arena, index) {
                    Some(now) => mapped |= now,
                    None => {
                        let held = (first..first + count)
                            .take_while(|&extent| {
                                self.0.mapped.iter().all(|arena| arena[extent as usize])
                            })
                            .count() as u32;
                        return Ok(ExtentsMapped {
                            held,
                            reached: first + count,
                            mapped_to: first + held,
                            outcome: self.needs(arena),
                        });
                    }
                }
            }
        }
        Ok(ExtentsMapped {
            held: count,
            reached: first + count,
            mapped_to: first + count,
            outcome: if mapped {
                MapOutcome::Mapped
            } else {
                MapOutcome::WasMapped
            },
        })
    }

    fn unmap_extent(&mut self, index: u32) -> Result<bool, String> {
        self.0.log.push(format!("unmap {index}"));
        let mut any = false;
        for arena in &mut self.0.mapped {
            if std::mem::take(&mut arena[index as usize]) {
                self.0.budget += 1;
                any = true;
            }
        }
        Ok(any)
    }

    fn map_host_extent(&mut self, _index: u32) -> Result<bool, String> {
        Err("no store".to_owned())
    }

    fn retired(&mut self) -> u64 {
        0
    }

    fn free_now(&mut self) -> u64 {
        u64::from(self.0.budget)
    }
}

impl Resolve for Arena<'_> {
    fn pieces(&self, _arena: ArenaId, _first: u32, _count: u32) -> Vec<(DeviceAddr, u64)> {
        Vec::new()
    }

    fn resolve(&self, _place: Loc) -> Option<DeviceAddr> {
        None
    }
}

impl ComputeOrder for Arena<'_> {
    fn quiesce(&mut self) -> Result<(), String> {
        self.0.log.push("quiesce".to_owned());
        Ok(())
    }

    fn in_flight(&self) -> InFlight {
        InFlight::default()
    }

    /// Its arenas never move: never asked.
    fn settle_copy_jobs(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn copy_now(&mut self, _copies: &[CopyOp]) -> Result<(), String> {
        Ok(())
    }

    fn send_row(&mut self, _table: RowTable, _at: usize, _bytes: &[u8]) -> Result<(), String> {
        Ok(())
    }
}

impl DeviceErrors for Host {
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

impl RecordDemand for Host {
    fn record_granule(&self) -> Option<u64> {
        Some(1)
    }

    fn spare_record_bytes(&self, _granule: u64) -> u64 {
        0
    }

    fn records_still_wanted(&self, _region: Option<usize>, _optional: bool) -> u64 {
        self.wanted
    }

    fn seat_record_charges(&self) -> RecordCharges {
        RecordCharges::default()
    }

    fn verify_records_of(&self, _seat: usize) -> u64 {
        self.verify
    }

    fn give_back_spare_records(&mut self) -> Result<(), String> {
        if self.give_back_fails {
            return Err("an unmap the device refused".to_owned());
        }
        self.gave_back += 1;
        if !self.frees.is_empty() {
            self.device.budget += self.frees.remove(0);
        }
        self.device.log.push("give back".to_owned());
        Ok(())
    }
}

impl PoolHost for Host {
    type Arena<'a> = Arena<'a>;

    fn pool_mut(&mut self) -> &mut SeatPool {
        &mut self.pool
    }

    fn pool_and_arena(&mut self) -> (&mut SeatPool, Arena<'_>) {
        (&mut self.pool, Arena(&mut self.device))
    }

    /// Its arenas never move: never asked.
    fn recut_wait(&mut self) -> Result<(), String> {
        Ok(())
    }
}

struct NoMoves;

impl MoveHolds for NoMoves {
    fn holds_seat(&self, _seat: usize) -> bool {
        false
    }

    fn chain_blocks(&self) -> BTreeSet<u32> {
        BTreeSet::new()
    }
}

fn geometry(extent_bytes: [u64; 2], scratch: Option<u32>) -> Vec<ArenaGeometry> {
    (0..2)
        .map(|arena| ArenaGeometry {
            kind: if arena == 0 {
                ArenaKind::Key { layer: 0 }
            } else {
                ArenaKind::Value { layer: 0 }
            },
            base: DeviceAddr(0),
            block_bytes: extent_bytes[arena] / EXTENT_BLOCKS as u64,
            extent_bytes: extent_bytes[arena],
            extents: EXTENTS as u32,
            host_extents: 0,
            scratch_block: scratch,
        })
        .collect()
}

/// A pool of six extents of four blocks (one block of slack), nothing backed, over `device`.
pub(crate) fn host(device: Device) -> Host {
    let extents = KvExtents {
        extent_blocks: EXTENT_BLOCKS,
        slack_blocks: 1,
        extents: EXTENTS,
        pool_blocks: EXTENTS * EXTENT_BLOCKS - 1,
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
    let pool = SeatPool::cut(
        table,
        Some(extents),
        4,
        None,
        &geometry(device.extent_bytes, device.scratch),
    );
    Host {
        pool,
        device,
        frees: Vec::new(),
        gave_back: 0,
        wanted: 0,
        verify: 0,
        give_back_fails: false,
    }
}

pub(crate) fn backed(host: &Host) -> usize {
    host.pool.extents.expect("extents").backed
}

/// **The backing maps extent by extent and gives the records back once an arena; an arena short
/// again gives the begun extent back whole**, keeping the extents mapped before it, and the table's
/// limit follows what is backed: AMD's `back_kv_extents`, call for call.
///
/// **Mutation caught:** a second give-back for one arena, no give-back for the next arena, the
/// begun extent left half mapped, the extents before it given back, the rule not started fresh for
/// a new extent, or the limit not written.
#[test]
fn seat_pool_a_backing_gives_back_once_an_arena_and_then_the_begun_extent() {
    // five slots: extents 0 and 1 whole, extent 2's key arena; two give-backs free a slot each
    let mut host = host(Device {
        budget: 5,
        ..Device::default()
    });
    host.frees = vec![1, 1];
    assert_eq!(
        back_kv(&mut host, 4 * EXTENT_BLOCKS),
        Ok(Backing::Short(Short::Device))
    );
    assert_eq!(
        host.device.log,
        [
            "map 0:0",
            "map 1:0",
            "map 0:1",
            "map 1:1",
            "map 0:2",
            // the value arena of extent 2 needs room: one give-back, then it maps
            "give back",
            "map 1:2",
            // extent 3: the key arena needs room, gets its own give-back (a fresh rule)
            "give back",
            "map 0:3",
            // the value arena of extent 3 needs room, gives back, needs it again: extent 3 goes
            "give back",
            "unmap 3",
        ]
    );
    assert_eq!(host.gave_back, 3);
    assert_eq!(backed(&host), 3);
    assert_eq!(host.pool.table.block_limit(), 3 * EXTENT_BLOCKS - 1);
    assert_eq!(
        host.device.mapped[0],
        [true, true, true, false, false, false]
    );
    assert_eq!(
        host.device.mapped[1],
        [true, true, true, false, false, false]
    );

    // with room the backing reaches the blocks asked, and backs nothing more for a held count
    host.device.budget = 2;
    host.device.log.clear();
    assert_eq!(
        back_kv(&mut host, 4 * EXTENT_BLOCKS - 1),
        Ok(Backing::Backed)
    );
    assert_eq!(host.device.log, ["map 0:3", "map 1:3"]);
    assert_eq!(back_kv(&mut host, 2), Ok(Backing::Backed));
    assert_eq!(host.device.log.len(), 2);
    assert_eq!(host.pool.table.block_limit(), 4 * EXTENT_BLOCKS - 1);

    // the same arena short in two extents running: the second extent gets its own give-back
    let mut host = self::host(Device {
        budget: 5,
        ..Device::default()
    });
    host.frees = vec![2, 1];
    assert_eq!(
        back_kv(&mut host, 4 * EXTENT_BLOCKS),
        Ok(Backing::Short(Short::Device))
    );
    assert_eq!(
        host.device.log,
        [
            "map 0:0",
            "map 1:0",
            "map 0:1",
            "map 1:1",
            "map 0:2",
            "give back",
            "map 1:2",
            "map 0:3",
            "give back",
            "map 1:3",
            "give back",
            "unmap 4",
        ]
    );
    assert_eq!(backed(&host), 4);
}

/// **A shortfall of the account's cap is short at once**: no give-back moves a cap (the CPU's
/// objection 1), while a shortfall of `P` or the device's own gets its give-back.
///
/// **Mutation caught:** a cap shortfall answered with a give-back, or a budget shortfall without.
#[test]
fn seat_pool_a_cap_shortfall_is_short_at_once() {
    let mut host = host(Device {
        budget: 1,
        short: Some(ShortOf::Cap),
        ..Device::default()
    });
    host.frees = vec![1];
    assert_eq!(
        back_kv(&mut host, 1),
        Ok(Backing::Short(short(ShortOf::Cap)))
    );
    assert_eq!(host.gave_back, 0);
    assert_eq!(host.device.log, ["map 0:0", "unmap 0"]);
    assert_eq!(backed(&host), 0);

    let mut host = self::host(Device {
        budget: 1,
        short: Some(ShortOf::Budget),
        ..Device::default()
    });
    host.frees = vec![1];
    assert_eq!(back_kv(&mut host, 1), Ok(Backing::Backed));
    assert_eq!(host.gave_back, 1);
    let mut room = ExtentRoom::default();
    assert_eq!(
        room.after(MapOutcome::NeedsRoom {
            arena: ArenaId(0),
            short: short(ShortOf::Cap)
        }),
        ExtentStep::Short
    );
}

/// **A device that maps a whole range arena by arena gives back every extent it reached**: the
/// manager asks once for the range, and a short pool unmaps every extent past the held ones up to
/// what the device reached (the 3090's `map_extents`), never the scratch block's extent.
///
/// **Mutation caught:** only the first unheld extent given back, the held extents given back, or
/// the scratch block's extent unmapped.
#[test]
fn seat_pool_a_range_device_gives_back_every_extent_it_reached() {
    // seven slots: the key arena takes extents 0-3, the value arena 0-2 and is short at 3
    let mut host = host(Device {
        budget: 7,
        range: true,
        ..Device::default()
    });
    assert_eq!(
        back_kv(&mut host, 4 * EXTENT_BLOCKS - 1),
        Ok(Backing::Short(Short::Device))
    );
    assert_eq!(backed(&host), 3);
    assert_eq!(host.gave_back, 1);
    assert_eq!(host.device.log.last().map(String::as_str), Some("unmap 3"));
    assert!(!host.device.mapped[0][3]);

    // a range past the held ones holding the scratch block: its extent stays mapped
    let mut host = self::host(Device {
        budget: 9,
        range: true,
        scratch: Some(5 * EXTENT_BLOCKS as u32),
        // (the scratch block's extents are read off the arenas' own bytes)
        extent_bytes: [32, 32],
        ..Device::default()
    });
    assert_eq!(
        back_kv(&mut host, 6 * EXTENT_BLOCKS - 1),
        Ok(Backing::Short(Short::Device))
    );
    assert_eq!(backed(&host), 3);
    let unmapped: Vec<&str> = host
        .device
        .log
        .iter()
        .map(String::as_str)
        .filter(|line| line.starts_with("unmap"))
        .collect();
    assert_eq!(unmapped, ["unmap 4", "unmap 3"]);
    assert!(host.device.mapped[0][5], "the scratch block's extent stays");

    // extents of whole granules (34 B of 8 B blocks, 2 B over): block 20 is bytes 160 to 168, whole in
    // extent 4 (136 to 170), not in the extent 5 its index names: extent 4 stays, 5 goes; block 21 is
    // bytes 168 to 176, across the edge at 170: extents 4 and 5 both stay
    for (scratch, gone) in [(20_u32, vec!["unmap 5", "unmap 3"]), (21, vec!["unmap 3"])] {
        let mut host = self::host(Device {
            budget: 9,
            range: true,
            scratch: Some(scratch),
            extent_bytes: [34, 34],
            ..Device::default()
        });
        assert_eq!(
            back_kv(&mut host, 6 * EXTENT_BLOCKS - 1),
            Ok(Backing::Short(Short::Device))
        );
        let unmapped: Vec<&str> = host
            .device
            .log
            .iter()
            .map(String::as_str)
            .filter(|line| line.starts_with("unmap"))
            .collect();
        assert_eq!(unmapped, gone, "scratch {scratch}");
    }
}

/// **The give-back keeps the extents the held blocks need, the floor and the spills' reach, quiesces,
/// then unmaps from the top down, the scratch block's own extent kept wherever it sits** (inside the
/// backed extents, the ones below it given back; past them, nothing of it in the way); beside another
/// workspace a pool no block is held in keeps none.
///
/// **Mutation caught:** an unmap before the quiesce, bottom-up unmaps, the spills' reach or the floor
/// ignored, the scratch block's extent given back, everything below it kept, or the shared pool
/// keeping its first extent.
#[test]
fn seat_pool_a_give_back_keeps_what_is_held_and_unmaps_from_the_top() {
    let mut host = host(Device {
        budget: 12,
        ..Device::default()
    });
    assert_eq!(
        back_kv(&mut host, 6 * EXTENT_BLOCKS - 1),
        Ok(Backing::Backed)
    );
    assert_eq!(backed(&host), 6);
    host.device.log.clear();
    let Host { pool, device, .. } = &mut host;
    let mut arena = Arena(device);
    let mut other = Arena(compute_device());
    let given = pool
        .give_back_kv_past(&mut Paired::new(&mut arena, &mut other), 1, 5, false)
        .expect("given back");
    // the spills reach block 5: extents 0 and 1 hold it and its slack
    assert_eq!(given, 4);
    assert_eq!(pool.extents.expect("extents").backed, 2);
    assert_eq!(pool.table.block_limit(), 2 * EXTENT_BLOCKS - 1);
    assert_eq!(arena.0.log, ["unmap 5", "unmap 4", "unmap 3", "unmap 2"]);
    assert_eq!(other.0.log, ["quiesce"]);
    // nothing held and no spill: the floor keeps two extents
    assert_eq!(
        pool.give_back_kv_past(&mut Paired::new(&mut arena, &mut other), 2, 0, false),
        Ok(0)
    );
    // **a refused group word's give-back goes to the floor itself**: the plain give-back keeps the
    // extent an empty pool's slack reads (one of the two goes), the roll-back gives that one too
    assert_eq!(
        pool.give_back_kv_past(&mut Paired::new(&mut arena, &mut other), 0, 0, false),
        Ok(1)
    );
    assert_eq!(pool.extents.expect("extents").backed, 1);
    assert_eq!(
        pool.give_back_to_floor(&mut Paired::new(&mut arena, &mut other), 0, 0),
        Ok(1)
    );
    assert_eq!(pool.extents.expect("extents").backed, 0);
    assert_eq!(pool.table.block_limit(), 0);

    // a scratch block in extent 4 (inside the backed extents) keeps that one extent: every other is given back
    let mut host = self::host(Device {
        budget: 12,
        scratch: Some(4 * EXTENT_BLOCKS as u32 + 1),
        extent_bytes: [32, 32],
        ..Device::default()
    });
    assert_eq!(
        back_kv(&mut host, 6 * EXTENT_BLOCKS - 1),
        Ok(Backing::Backed)
    );
    host.device.log.clear();
    let Host { pool, device, .. } = &mut host;
    let mut arena = Arena(device);
    let mut other = Arena(compute_device());
    assert_eq!(
        pool.give_back_kv_past(&mut Paired::new(&mut arena, &mut other), 0, 0, true),
        Ok(4)
    );
    // the one block of slack keeps extent 0
    assert_eq!(arena.0.log, ["unmap 5", "unmap 3", "unmap 2", "unmap 1"]);
    assert!(arena.0.mapped[0][4], "the scratch block's extent stays");
    assert_eq!(pool.extents.expect("extents").backed, 1);

    // a scratch block in the pool's top extent (NVIDIA's: the block after the card's), backed or past the extents backed:
    // that extent stays and the extents below it go back as if it were not there
    for (backed_extents, given, log) in [
        (6, 3, vec!["unmap 4", "unmap 3", "unmap 2"]),
        (4, 2, vec!["unmap 3", "unmap 2"]),
    ] {
        let mut host = self::host(Device {
            budget: 12,
            scratch: Some(5 * EXTENT_BLOCKS as u32),
            extent_bytes: [32, 32],
            ..Device::default()
        });
        assert_eq!(
            back_kv(&mut host, backed_extents * EXTENT_BLOCKS - 1),
            Ok(Backing::Backed)
        );
        host.device.log.clear();
        let Host { pool, device, .. } = &mut host;
        let mut arena = Arena(device);
        let mut other = Arena(compute_device());
        assert_eq!(
            pool.give_back_kv_past(&mut Paired::new(&mut arena, &mut other), 2, 0, true),
            Ok(given)
        );
        assert_eq!(arena.0.log, log);
        assert_eq!(pool.extents.expect("extents").backed, 2);
    }

    // beside another workspace of the card, an empty pool keeps no extent
    let ledger = DeviceLedger::new();
    let mut host = self::host(Device {
        budget: 12,
        account: Some(ledger.account(1 << 20, 1).expect("an account")),
        ..Device::default()
    });
    let _beside = ledger.account(1 << 20, 1).expect("another account");
    assert_eq!(back_kv(&mut host, 2 * EXTENT_BLOCKS), Ok(Backing::Backed));
    let Host { pool, device, .. } = &mut host;
    let mut arena = Arena(device);
    let mut other = Arena(compute_device());
    assert!(pool.shares_one_card(arena.account(), true));
    assert_eq!(
        pool.give_back_kv_past(&mut Paired::new(&mut arena, &mut other), 0, 0, true),
        Ok(3)
    );
    assert_eq!(pool.extents.expect("extents").backed, 0);
}

/// A device of its own for the compute queue, leaked for the test's length (the arena borrows the
/// host's), so its log holds the quiesces alone.
pub(crate) fn compute_device() -> &'static mut Device {
    Box::leak(Box::default())
}

/// **The pool's readings follow each arena's own extent**: an extent's charge is every arena's
/// extent in whole granules (arenas of different extents, the 3090's per-arena extents), a block's
/// that over the extent's blocks, the bytes of a count of blocks whole extents, and the free blocks
/// a promise sees the backed ones and what the budget backs past the records still wanted.
///
/// **Mutation caught:** one extent size taken for every arena, a charge not rounded to granules, a
/// partial extent charged, or the records not taken from the budget.
#[test]
fn seat_pool_the_readings_follow_each_arenas_extent() {
    let ledger = DeviceLedger::new();
    let account = ledger.account(1 << 20, 100).expect("an account");
    let host = host(Device {
        extent_bytes: [1_000, 250],
        ..Device::default()
    });
    assert_eq!(host.pool.extent_charge(Some(&account)), 1_000 + 300);
    assert_eq!(host.pool.extent_charge(None), 1_250);
    assert_eq!(host.pool.block_charge(Some(&account)), 1_300 / 4);
    assert_eq!(
        host.pool.bytes_for_blocks(5, Some(&account)),
        Some(2 * 1_300)
    );
    // nothing backed: the budget backs three extents past the records still wanted
    let free = budget_free(Some(&account));
    assert_eq!(free, (1 << 20) / 100 * 100, "P in whole granules");
    let records = Host {
        wanted: free - 1_000 - 3 * 1_300 - 1,
        ..self::host(Device::default())
    };
    assert_eq!(
        host.pool
            .card_free_blocks_past(Some(&account), &records, false),
        2 * EXTENT_BLOCKS + EXTENT_BLOCKS - 1
    );
    assert_eq!(host.pool.card_free_blocks_past(None, &records, false), 0);
    assert!(
        host.pool
            .hold_promised_records(Some(&account), &records)
            .is_ok()
    );
    assert_eq!(
        host.pool
            .store_promise_shortfall(0, Some(&account), (17, 4), &records, &NoMoves),
        None,
        "no store, no shortfall"
    );
}

/// **An import never fits exactly when its blocks pass what the budget less the fixed part backs on
/// the card, plus every store slot where the card holds the keep tail** ([`ImportFit`],
/// [`blocks_paid`]), read off the one reach of the pool: a pool of 64-block extents, two blocks of
/// slack, a range of 100 extents (6,398 blocks), extents of 64 MiB. `P` 4 GiB pays 64 extents, a
/// cap of 1 GiB 16; a fixed part of one byte or of one whole extent leaves 15; the range bounds a
/// budget past it; a fixed part past the budget leaves nothing; a store adds its slots only beside a
/// keep tail the card holds; the boundary is exact.
///
/// **Mutation caught:** the fixed part left out, the store counted where the card cannot hold the
/// keep tail, the range's bound dropped, or `>=` for `>`.
#[test]
fn an_import_never_fits_past_the_budget_less_its_fixed_part_and_the_store() {
    let extents = KvExtents {
        extent_blocks: 64,
        slack_blocks: 2,
        extents: 100,
        pool_blocks: 6_398,
        backed: 0,
        host_extents: 0,
    };
    let charge = 64 << 20;
    let p: u64 = 4 << 30;
    let cap: u64 = 1 << 30;
    assert_eq!(blocks_paid(&extents, p, 0, charge), 64 * 64 - 2);
    assert_eq!(blocks_paid(&extents, cap, 0, charge), 16 * 64 - 2);
    assert_eq!(blocks_paid(&extents, cap, 1, charge), 15 * 64 - 2);
    assert_eq!(blocks_paid(&extents, cap, charge, charge), 15 * 64 - 2);
    assert_eq!(blocks_paid(&extents, 1 << 40, 0, charge), 6_398);
    assert_eq!(blocks_paid(&extents, cap, 2 << 30, charge), 0);
    let card = blocks_paid(&extents, cap, charge, charge);
    let fit =
        |image_blocks: usize, card_blocks: usize, store_blocks: usize, keep: usize| ImportFit {
            image_blocks,
            card_blocks,
            store_blocks,
            keep_blocks: keep.min(image_blocks),
            budget: Some(cap),
            fixed: charge,
            block_bytes: charge / 64,
        };
    assert!(!fit(card, card, 0, 0).never());
    assert!(fit(card + 1, card, 0, 0).never());
    assert_eq!(fit(card + 1_000, card, 1_000, 129).can_hold(), card + 1_000);
    assert!(!fit(card + 1_000, card, 1_000, 129).never());
    assert!(fit(card + 1_001, card, 1_000, 129).never());
    assert_eq!(fit(200, 100, 1_000, 129).can_hold(), 100);
    assert!(fit(200, 100, 1_000, 129).never());
    assert!(!fit(100, 100, 1_000, 129).never());
    let over = fit(card + 1_010, card, 1_000, 129);
    assert_eq!(
        over.detail(),
        format!(
            "image_blocks={} can_hold={} budget={cap} fixed={charge} store=1000 card={card} \
             keep=129 block_bytes={} over_bytes={}",
            card + 1_010,
            card + 1_000,
            charge / 64,
            10 * (charge / 64)
        )
    );
    assert!(
        ImportFit {
            budget: None,
            ..over
        }
        .detail()
        .contains("budget=none fixed=")
    );
}

/// **A pool's import figures and its reach read one function** ([`SeatPool::import_fit`],
/// [`SeatPool::reach_blocks`] over [`blocks_paid`]): six extents of four blocks (one of slack),
/// extents charged 1,300 B in granules of 100. With no cap the reach is the whole range (23 blocks),
/// as before; with the cap three extents and 50 B the reach is three extents (11 blocks), and an
/// import with one extent fixed holds two (7): 7 blocks fit and 8 never do. The import's budget is
/// the cap, its fixed part the backend's; a pool with no store counts no store whatever `keep`
/// says; a pool with no account answers its whole pool and no budget.
///
/// **Mutation caught:** the import read from `P_effective` past the cap, the fixed part left out of
/// the import's card, or the reach given a fixed part.
#[test]
fn seat_pool_an_imports_figures_and_the_reach_read_one_function() {
    let ledger = DeviceLedger::new();
    let account = ledger.account(1 << 20, 100).expect("an account");
    let mut host = host(Device {
        extent_bytes: [1_000, 250],
        ..Device::default()
    });
    assert_eq!(host.pool.reach_blocks(Some(&account)), Some(23));
    assert_eq!(host.pool.reach_blocks(None), None);
    host.pool.account_cap = Some(3 * 1_300 + 50);
    assert_eq!(host.pool.reach_blocks(Some(&account)), Some(11));
    let fit = host.pool.import_fit(7, Some(&account), 1_300, Some(17));
    assert_eq!(
        fit,
        ImportFit {
            image_blocks: 7,
            card_blocks: 7,
            store_blocks: 0,
            keep_blocks: 0,
            budget: Some(3 * 1_300 + 50),
            fixed: 1_300,
            block_bytes: 1_300 / 4,
        }
    );
    assert!(!fit.never());
    assert!(
        host.pool
            .import_fit(8, Some(&account), 1_300, Some(17))
            .never()
    );
    let cut = host.pool.import_fit(8, None, 1_300, None);
    assert_eq!((cut.budget, cut.fixed), (None, 0));
    assert_eq!(cut.card_blocks, host.pool.table.pool_blocks());
}

/// **A device error mid-backing leaves the books right** (ADR-0069 2b-A, its review's L3): five
/// slots back extents 0 and 1 and extent 2's key arena, then the give-back the value arena asks for
/// fails; the error is answered, and the pool counts the two extents held and the table hands out
/// their blocks, as a call that ended short there would.
///
/// **Mutation caught:** the error propagated before the extents and the limit are written back.
#[test]
fn seat_pool_a_device_error_mid_backing_keeps_the_extents_it_mapped() {
    let mut host = host(Device {
        budget: 5,
        ..Device::default()
    });
    host.give_back_fails = true;
    assert_eq!(
        back_kv(&mut host, 4 * EXTENT_BLOCKS),
        Err("an unmap the device refused".to_owned())
    );
    assert_eq!(backed(&host), 2);
    assert_eq!(host.pool.table.block_limit(), 2 * EXTENT_BLOCKS - 1);
}

/// **A new seat is promised drafting where the budget holds its verify records, undrafted where only
/// their bytes are short, and refused where it is short without them too**
/// ([`SeatPool::store_promise_drafts`]): a pool of six four-block extents and a host store, nothing
/// backed, seat 0 promised four blocks under a keep tail of two; the records wanted leave the budget
/// one byte short of the first extent, so the keep tail has no room.
///
/// **Mutation caught:** the verify records not taken off, the undrafted answer given where the
/// promise fits drafting, or a promise granted where it is short without them too.
#[test]
fn seat_pool_a_promise_short_by_its_verify_records_is_undrafted() {
    let ledger = DeviceLedger::new();
    let account = ledger.account(1 << 20, 100).expect("an account");
    let extents = KvExtents {
        extent_blocks: EXTENT_BLOCKS,
        slack_blocks: 1,
        extents: EXTENTS,
        pool_blocks: EXTENTS * EXTENT_BLOCKS - 1,
        backed: 0,
        host_extents: 0,
    };
    let mut table = BlockTable::pooled(
        CacheGeometry::new(1024, 4, 64, 16).expect("a geometry"),
        extents.pool_blocks,
    )
    .expect("a table");
    table.add_store(64).expect("a store");
    let mut table = KvTable::Whole(table);
    table.limit_blocks(0).expect("nothing backed");
    table.reserve(0, 64).expect("a promise");
    let pool = SeatPool::cut(table, Some(extents), 4, None, &geometry([1_000, 250], None));
    let charge = pool.extent_charge(Some(&account));
    let free = budget_free(Some(&account));
    let mut records = Host {
        wanted: free - charge + 1,
        verify: 1,
        ..host(Device::default())
    };
    let ask =
        |records: &Host| pool.store_promise_drafts(0, Some(&account), (2, 1), records, &NoMoves);
    assert!(
        pool.store_promise_shortfall(0, Some(&account), (2, 1), &records, &NoMoves)
            .is_some(),
        "short with the verify records"
    );
    assert_eq!(ask(&records), Ok(false), "promised undrafted");
    records.verify = 0;
    assert!(ask(&records).is_err(), "short without them too");
    records.wanted = free - charge;
    assert_eq!(ask(&records), Ok(true), "the budget holds them: drafting");
    // a lone request whose records (its state and the streaming rings priced for its promise) leave less than one
    // extent waits: short, whatever it would leave undrafted (the 3090's lone 8K prompt, 75 MB past its records)
    records.wanted = free - charge + 1;
    records.verify = 0;
    assert_eq!(
        ask(&records).map_err(|(wanted, _)| wanted),
        Err(2),
        "the lone seat's keep tail, never seated"
    );
}

/// **An extent already backed never hides a verify record the budget lacks** (the series review's
/// H1): the seat's keep tail fits the free blocks of an extent an earlier request left mapped, so the
/// keep-tail rule is short of nothing whatever the records want; the records are weighed apart, so
/// a seat whose verify records alone pass the budget's free bytes is promised undrafted, never
/// answered drafting for the ledger's hold to refuse it whole.
/// **Mutation caught:** a draft decision read from the keep tails alone (`Ok(true)` past the budget).
#[test]
fn seat_pool_an_extent_already_backed_never_hides_a_short_verify_record() {
    let ledger = DeviceLedger::new();
    let account = ledger.account(1 << 20, 100).expect("an account");
    let extents = KvExtents {
        extent_blocks: EXTENT_BLOCKS,
        slack_blocks: 1,
        extents: EXTENTS,
        pool_blocks: EXTENTS * EXTENT_BLOCKS - 1,
        backed: 1,
        host_extents: 0,
    };
    let mut table = BlockTable::pooled(
        CacheGeometry::new(1024, 4, 64, 16).expect("a geometry"),
        extents.pool_blocks,
    )
    .expect("a table");
    table.add_store(64).expect("a store");
    let mut table = KvTable::Whole(table);
    table
        .limit_blocks(extents.limit(1))
        .expect("one extent backed");
    table.reserve(0, 64).expect("a promise");
    let pool = SeatPool::cut(table, Some(extents), 4, None, &geometry([1_000, 250], None));
    let free = budget_free(Some(&account));
    let mut records = Host {
        wanted: free + 1,
        verify: 200,
        ..host(Device::default())
    };
    let ask =
        |records: &Host| pool.store_promise_drafts(0, Some(&account), (2, 1), records, &NoMoves);
    assert!(
        pool.store_promise_shortfall(0, Some(&account), (2, 1), &records, &NoMoves)
            .is_none(),
        "the backed extent holds the keep tail"
    );
    assert_eq!(ask(&records), Ok(false), "promised undrafted");
    records.wanted = free / 100 * 100;
    assert_eq!(ask(&records), Ok(true), "the budget holds them: drafting");
    records.wanted = free + 1;
    records.verify = 0;
    assert_eq!(
        ask(&records),
        Ok(true),
        "no verify record: the hold answers"
    );
}

/// **A promise short of its records never answers a want past the pool while the request fits it**
/// (`SeatPool::short_of_records`): over every ask that fits, every gap and every holding of the seat, the
/// want and the holding stay within the limit and the difference of the figures is the gap, at least one
/// block and at most what the pool leaves the seat; the GB10's own figures of 2026-12-25 (29 asked, 122 in
/// the way, a pool of 512) answer 122 and 0. An ask past the pool is answered whole: it never fits.
/// **Mutation caught:** the room added to the gap (518 of 512), or the gap left uncapped.
#[test]
fn seat_pool_a_promise_short_of_records_wants_no_more_than_the_pool() {
    assert_eq!(SeatPool::short_of_records(29, 0, 122, 512), (122, 0));
    assert_eq!(SeatPool::short_of_records(29, 0, 3, 512), (29, 26));
    let limit = 12;
    for held in 0..limit {
        for asked in 0..=limit - held {
            for gap in 0..2 * limit {
                let (wanted, room) = SeatPool::short_of_records(asked, held, gap, limit);
                assert!(wanted + held <= limit, "{asked} {held} {gap}");
                assert_eq!(wanted - room, gap.clamp(1, limit - held));
                assert!(wanted >= asked);
            }
        }
        let (wanted, room) = SeatPool::short_of_records(limit + 1, held, 1, limit);
        assert_eq!(
            (wanted, room),
            (limit + 1, limit),
            "a request past the pool"
        );
    }
}

/// **A promise given back is one the table never refuses, and an idle pool holds what an empty one
/// does, whatever order the requests ended in** ([`SeatPool::gives_back`]): four seats promise the
/// pool's every block, then each gives its promise back whole or in two halves, in every order. Each
/// such word gives back by the rule and is granted by the table; a word one block larger does not give
/// back; and with nothing promised a request of the whole pool is granted.
/// **Mutation caught:** a give-back read as a growth (a backend then weighs it against the budget and
/// may put the promise back), or the promise as it stands read as one.
#[test]
fn seat_pool_a_promise_given_back_is_never_refused_and_leaves_an_empty_pools_room() {
    let block = 16;
    let whole = EXTENTS * EXTENT_BLOCKS - 1;
    let promises = [6, 6, 6, whole - 18];
    let mut orders = Vec::new();
    for a in 0..4 {
        for b in (0..4).filter(|b| *b != a) {
            for c in (0..4).filter(|c| *c != a && *c != b) {
                orders.push([a, b, c, 6 - a - b - c]);
            }
        }
    }
    for halves in [false, true] {
        for order in &orders {
            let mut pool = host(Device::default()).pool;
            pool.table.limit_blocks(whole).expect("every block backed");
            for (seat, blocks) in promises.into_iter().enumerate() {
                assert!(!pool.gives_back(seat, blocks * block), "a promise grows");
                pool.table.reserve(seat, blocks * block).expect("room");
                pool.grant(seat, blocks * block);
            }
            for &seat in order {
                assert!(!pool.gives_back(seat, (promises[seat] + 1) * block));
                assert!(
                    pool.gives_back(seat, promises[seat] * block),
                    "as it stands"
                );
                let steps: &[usize] = if halves { &[2, 0] } else { &[0] };
                for &left in steps {
                    assert!(pool.gives_back(seat, left * block));
                    pool.table.reserve(seat, left * block).expect("given back");
                    pool.grant(seat, left * block);
                }
            }
            pool.table
                .reserve(order[0], whole * block)
                .expect("an empty pool's room");
        }
    }
}
