// =============================================================================
// File: stored_hold_tests.rs
// Description: Host tests of the card bytes a stored block keeps (ADR-0069 amendment of 2026-12-13): the slots the
//              pool holds room for (the store's extent in whole granules, never a promise's room, none in a prompt) and the
//              room road's free card blocks, which a spill raises by its blocks less their card parts.
// Example: cargo test -p tenta-pool-runtime stored_hold
// =============================================================================

use crate::place::{ArenaGeometry, ArenaKind};
use crate::{DeviceAddr, SeatPool, StoredHold};
use tenta_cache::device_ledger::DeviceLedger;
use tenta_cache::kv_extents::KvExtents;
use tenta_cache::kv_table::KvTable;
use tenta_cache::{BlockTable, CacheGeometry};

/// Positions of a block.
const POSITIONS: usize = 16;
/// Card blocks, in extents of [`EXTENT_BLOCKS`].
const CARD: usize = 24;
const EXTENT_BLOCKS: usize = 4;
/// Bytes of a block in each of the two arenas.
const CARD_BLOCK_BYTES: u64 = 64;

/// A table of four regions over [`CARD`] card blocks and `store` store slots.
fn table(store: usize) -> BlockTable {
    let mut table = BlockTable::pooled(
        CacheGeometry::new(1024, 4, 64, POSITIONS).expect("a geometry"),
        CARD,
    )
    .expect("a table");
    table.add_store(store).expect("a store");
    table
}

/// Two arenas (a layer's keys and values) of [`CARD_BLOCK_BYTES`] bytes a block, six extents of [`EXTENT_BLOCKS`].
fn arenas() -> Vec<ArenaGeometry> {
    (0..2_u32)
        .map(|arena| ArenaGeometry {
            kind: if arena == 0 {
                ArenaKind::Key { layer: 0 }
            } else {
                ArenaKind::Value { layer: 0 }
            },
            base: DeviceAddr(u64::from(arena) << 32),
            block_bytes: CARD_BLOCK_BYTES,
            extent_bytes: EXTENT_BLOCKS as u64 * CARD_BLOCK_BYTES,
            extents: (CARD / EXTENT_BLOCKS) as u32,
            host_extents: 0,
            scratch_block: None,
        })
        .collect()
}

/// A pool cut with no extents (the slot figures read the table alone).
fn pool(table: BlockTable) -> SeatPool {
    SeatPool::cut(KvTable::Whole(table), None, 4, None, &arenas())
}

/// **The slots held room for are the store's extent in whole granules, never a promise's room**: a stored block of 16 bytes on the card, mapped 8 slots at a time, beside card blocks of 128
/// bytes, over a card of 24 blocks and a store of 40 slots.
///
/// - nothing held: nothing wanted;
/// - a seat of 20 card blocks spills 5 (the store's extent 5): 8 slots, 128 bytes wanted;
/// - the card and the store promised whole: nothing (the hold takes no block a promise needs);
/// - what the device holds mapped is no longer wanted.
///
/// **Mutations caught:** the extent not read (nothing wanted), the granule not rounded (80 bytes),
/// the promises' room not kept, the backed bytes not taken off.
#[test]
fn stored_hold_holds_the_stores_extent_in_whole_granules() {
    let mut held = table(40);
    held.map_through(0, 20 * POSITIONS).expect("20 blocks");
    let mut pool = pool(held);
    assert_eq!(pool.stored_hold_slots(), 0, "no hold stated");
    pool.hold_for_stored_blocks(StoredHold::of(16, 8, 0, 2 * CARD_BLOCK_BYTES));
    assert_eq!(
        (pool.stored_hold_slots(), pool.stored_hold_wanted()),
        (0, 0),
        "nothing stored"
    );
    let spilled = pool.table.spill_in_order(&[(0, 20)], 5).expect("a spill");
    assert!(!spilled.is_empty(), "the seat spilled");
    assert_eq!(pool.table.store_held(), 5);
    assert_eq!(
        (pool.stored_hold_slots(), pool.stored_hold_wanted()),
        (8, 128)
    );
    pool.table
        .reserve(0, 20 * POSITIONS)
        .expect("seat 0's promise");
    pool.table
        .reserve(1, (CARD + 40 - 20) * POSITIONS)
        .expect("seat 1's promise");
    assert_eq!(
        pool.stored_hold_slots(),
        0,
        "the card and the store promised whole"
    );
    pool.table.reserve(1, 0).expect("seat 1's promise ended");
    pool.note_stored_hold_backed(64);
    assert_eq!(pool.stored_hold_wanted(), 64);
    assert_eq!(pool.with_stored_hold(1_000), 1_064);
}

/// **A spill frees a block's bytes less its card part** (the room road's free card blocks,
/// [`SeatPool::card_free_blocks_beside`]): a pool of six extents of four blocks (512 bytes an extent over its two
/// arenas), two backed and held by one seat, an account with four extents free. Without a hold the free card blocks
/// are the four extents the budget backs; after a spill of four blocks, eight. With a stored block keeping 64 bytes on
/// the card, mapped 8 slots at a time, the four stored blocks want a granule of 512 bytes, one extent: the spill frees
/// its four card blocks and the hold takes one extent's four back.
///
/// **Mutation caught:** the hold not read by the free card blocks (20 after the spill, not 16).
#[test]
fn stored_hold_a_spill_frees_a_blocks_bytes_less_its_card_part() {
    let ledger = DeviceLedger::new();
    let charge = EXTENT_BLOCKS as u64 * CARD_BLOCK_BYTES * 2;
    let account = ledger.account(4 * charge, 1).expect("an account");
    let free_after_a_spill = |hold: Option<StoredHold>| {
        let extents = KvExtents {
            extent_blocks: EXTENT_BLOCKS,
            slack_blocks: 0,
            extents: CARD / EXTENT_BLOCKS,
            pool_blocks: CARD,
            backed: 2,
            host_extents: 0,
        };
        let mut held = table(40);
        held.map_through(0, 8 * POSITIONS)
            .expect("the backed blocks");
        let mut table = KvTable::Whole(held);
        table.limit_blocks(extents.limit(2)).expect("a limit");
        let mut pool = SeatPool::cut(table, Some(extents), 4, None, &arenas());
        if let Some(hold) = hold {
            pool.hold_for_stored_blocks(hold);
        }
        let before = pool.card_free_blocks_beside(Some(&account), 0);
        pool.table
            .spill_in_order(&[(0, 8)], 4)
            .expect("a spill of four");
        assert_eq!(pool.table.store_held(), 4);
        (before, pool.card_free_blocks_beside(Some(&account), 0))
    };
    assert_eq!(
        free_after_a_spill(None),
        (4 * EXTENT_BLOCKS, 4 + 4 * EXTENT_BLOCKS)
    );
    assert_eq!(
        free_after_a_spill(Some(StoredHold::of(
            CARD_BLOCK_BYTES,
            8,
            0,
            2 * CARD_BLOCK_BYTES
        ))),
        (4 * EXTENT_BLOCKS, 4 + 3 * EXTENT_BLOCKS),
        "the four stored blocks keep one extent of the budget"
    );
}

/// **The granules are counted from the origin the device maps from** (the review's High of 2026-12-13): the card's
/// own last granule covers the store's first 3 slots, so a store extent of 3 wants nothing, one of 5 one granule past
/// them (slots up to 11, 128 bytes), and one of 12 two (19 slots, 256 bytes); a hold counted from the store's first
/// slot would want one granule for an extent of 3 and one for 12, where the device maps none and two.
///
/// **Mutation caught:** the covered slots not taken off.
#[test]
fn stored_hold_counts_its_granules_from_the_devices_map_origin() {
    let mut held = table(40);
    held.map_through(0, 20 * POSITIONS).expect("20 blocks");
    let mut pool = pool(held);
    pool.hold_for_stored_blocks(StoredHold::of(16, 8, 3, 2 * CARD_BLOCK_BYTES));
    let spill = |pool: &mut SeatPool, count| {
        pool.table
            .spill_in_order(&[(0, 20)], count)
            .expect("a spill");
    };
    spill(&mut pool, 3);
    assert_eq!(pool.table.store_held(), 3);
    assert_eq!(
        (pool.stored_hold_slots(), pool.stored_hold_wanted()),
        (0, 0),
        "the card's own granule covers the store's first three slots"
    );
    spill(&mut pool, 2);
    assert_eq!(
        (pool.stored_hold_slots(), pool.stored_hold_wanted()),
        (11, 128)
    );
    spill(&mut pool, 7);
    assert_eq!(pool.table.store_held(), 12);
    assert_eq!(
        (pool.stored_hold_slots(), pool.stored_hold_wanted()),
        (19, 256)
    );
}

/// **A map takes no record's bytes** ([`SeatPool::stored_hold_map_slots`]): two granules held (128 bytes each) beside
/// an account of 1,024 free bytes. With 900 bytes of records wanted no granule may map (124 bytes are short of one);
/// with 896, one; with one mapped (backed 128) and every free byte wanted, only that one; with no record wanted,
/// both.
///
/// **Mutations caught:** the records not taken off (two granules), the backed bytes not counted (none once mapped).
#[test]
fn stored_hold_maps_no_more_than_the_budget_leaves_past_the_records() {
    let ledger = DeviceLedger::new();
    let account = ledger.account(1_024, 1).expect("an account");
    let mut held = table(40);
    held.map_through(0, 20 * POSITIONS).expect("20 blocks");
    let mut pool = pool(held);
    pool.hold_for_stored_blocks(StoredHold::of(16, 8, 0, 2 * CARD_BLOCK_BYTES));
    pool.table.spill_in_order(&[(0, 20)], 12).expect("a spill");
    assert_eq!(pool.stored_hold_slots(), 16);
    assert_eq!(
        pool.stored_hold_map_slots(Some(&account), 900),
        0,
        "124 bytes hold no granule"
    );
    assert_eq!(pool.stored_hold_map_slots(Some(&account), 896), 8);
    // a granule mapped: the account's own bytes are not charged here, so its every free byte wanted reads as the
    // mapped granule's 128 bytes charged and nothing past them
    pool.note_stored_hold_backed(128);
    assert_eq!(
        pool.stored_hold_map_slots(Some(&account), 1_024),
        8,
        "what is mapped stays mapped"
    );
    assert_eq!(pool.stored_hold_map_slots(Some(&account), 0), 16);
}
