// =============================================================================
// File: pool_copies_tests.rs
// Description: Host tests of the card's one job table and the disk store's figures (ADR-0069 B3, commit 2): the
//              store's slot math and its refusal by name, the spill rule, the arenas' disjoint address spans, and the
//              card queue's two roads (a body copy done in its call, a block copy only on a pool with a store).
// Example: cargo test -p tenta-backend-apple-gpu --features apple-gpu pool_copies -- --include-ignored
// =============================================================================

use super::*;
use tenta_pool_runtime::HostRegionId;

/// **A store's slots are the tier's bytes over one block of every arena, and a tier of no slot is refused by name**:
/// two arenas of 32 KiB blocks make a 64 KiB slot, so three slots and a byte hold three; less than one slot, or a pool
/// whose arenas hold nothing, is `PrecisionRefused` naming the tier.
///
/// **Mutation.** Divide by one arena's block, or answer zero slots: this fails.
#[test]
fn a_store_holds_the_tier_over_one_block_of_every_arena_and_no_slot_is_refused_by_name() {
    let blocks = [32 << 10, 32 << 10];
    assert_eq!(disk_slots(3 * (64 << 10) + 1, &blocks).expect("slots"), 3);
    assert_eq!(disk_slots(64 << 10, &blocks).expect("one slot"), 1);
    for (bytes, arenas) in [((64 << 10) - 1, &blocks[..]), (1 << 30, &[0_u64, 0][..])] {
        match disk_slots(bytes, arenas) {
            Err(AppleRefusal::PrecisionRefused(why)) => {
                assert!(why.contains("key/value disk tier"), "{why}");
            }
            other => panic!("a tier of no slot answered {other:?}"),
        }
    }
}

/// **The spill rule keeps the blocks the widest step writes and one more**: a 512-row pass over 16-position blocks
/// writes 32 blocks, so 33 are kept, and a spill moves at least as many.
#[test]
fn the_spill_rule_keeps_the_widest_steps_blocks_and_one_more() {
    assert_eq!(
        PoolSpillRule::for_rows(512, 16),
        PoolSpillRule {
            keep: 33,
            quantum: 33
        }
    );
    assert_eq!(PoolSpillRule::for_rows(1, 16).keep, 2);
}

/// **Every arena has its own span, below the disk tier's space**: two arenas' ranges never meet in a job's touches,
/// and an address of the tier is no arena's.
///
/// **Mutation.** Give every arena base zero (as before B3): this fails.
#[test]
fn every_arena_has_its_own_span_below_the_disk_tiers_space() {
    for place in 0..1024 {
        let (base, next) = (arena_base(place), arena_base(place + 1));
        assert!(next - base >= 1 << 40, "a span of 1 TiB an arena");
        assert!(next < DISK_SPACE);
        assert_eq!(arena_of(DeviceAddr(base + 4096)), Some((place, 4096)));
    }
    assert_eq!(arena_of(DeviceAddr(DISK_SPACE | 4096)), None);
}

/// **The card's queue lends two roads as one**: a body copy (a host region and an image's body) is made by the word's
/// maker in the call and answers `Done`; lent no maker (a spill road's call) it waits (`Full`, nothing done); a block
/// copy on a pool with no store is refused by name, and the table's job of body copies runs to its end.
///
/// **Mutation.** Feed a body copy to the block road, or answer an error for a call lent no maker: this fails.
#[test]
fn the_card_queue_makes_body_copies_in_the_call_and_refuses_block_copies_without_a_store() {
    let body = CopyOp {
        src: Loc::Record {
            arena: ArenaId(0),
            slot: 0,
            offset: 0,
        },
        dst: Loc::Region {
            region: HostRegionId(1),
            offset: 0,
        },
        bytes: 64,
    };
    let block = CopyOp {
        src: Loc::Block {
            arena: ArenaId(0),
            block: 3,
            offset: 0,
        },
        dst: Loc::Block {
            arena: ArenaId(0),
            block: 4,
            offset: 0,
        },
        bytes: 64,
    };
    let mut jobs = PoolJobs::default();
    let mut made = 0;
    let answered = jobs.lend_with_body(
        &mut |copies: &[CopyOp]| {
            made += copies.len();
            Ok(())
        },
        |_, queue| (queue.try_submit(&[body]), queue.try_submit(&[block])),
    );
    assert!(
        matches!(answered.0, Ok(Submitted::Done)),
        "{:?}",
        answered.0
    );
    assert!(
        matches!(answered.1, Err(AppleRefusal::NotComputed(_))),
        "{:?}",
        answered.1
    );
    assert_eq!(made, 1);
    let lent = jobs.lend(|_, queue| queue.try_submit(&[body]));
    assert!(matches!(lent, Ok(Submitted::Full)), "{lent:?}");
    // a job of body copies on the table: done at its enqueue, retired
    let mut copies = 0;
    let progress = jobs.lend_with_body(
        &mut |list: &[CopyOp]| {
            copies += list.len();
            Ok(())
        },
        |table, queue| {
            table
                .enqueue(
                    queue,
                    BatchAt::Elsewhere,
                    7,
                    Some(CopyDirection::Out),
                    vec![body, body],
                    Vec::new(),
                )
                .expect("enqueued");
            table.retire(queue, 7)
        },
    );
    assert_eq!(copies, 2);
    assert_eq!(
        progress.map(|progress| progress.state),
        Some(tenta_pool_runtime::JobState::Done)
    );
    assert!(!jobs.has_store());
    assert!(
        !jobs.lend(|_, queue| queue.store_only_behind_the_queue()),
        "no store: the room road's spill is the compute order's"
    );
}

/// **The working set prices the tier's own memory as the crate states it**: for a hybrid shape, the figure is
/// `KvDiskGeometry::resident_bytes(1)` over a key and a value arena a cached layer of the placement's block, with the
/// tier's slots; it grows with the tier's bytes, and a tier that holds no slot is the plan's refusal by name.
///
/// **Mutation.** Price one arena a layer, or a figure of our own for the seals: the equality fails.
#[test]
fn the_tiers_own_memory_is_the_crates_figure_over_the_engines_arenas() {
    use crate::placement::CacheKind;
    let shape = crate::plugin_tests::qwen35_shape(24, 1_024, 3_584, 8, 2, 16);
    let (key, value) = CacheKind::Half.encodings();
    let block = crate::placement::kv_block_bytes(&shape, key, value).expect("a block");
    let layers = block.cache_layers as usize;
    let one_slot = layers as u64 * (block.key_bytes_per_block + block.value_bytes_per_block);
    let held = disk_tier_held_bytes(&shape, CacheKind::Half, 1_000 * one_slot).expect("a tier");
    let geometry = tenta_pool_runtime::KvDiskGeometry {
        first: 0,
        slots: 1_000,
        block_bytes: (0..layers)
            .flat_map(|_| [block.key_bytes_per_block, block.value_bytes_per_block])
            .collect(),
    };
    assert_eq!(Some(held), geometry.resident_bytes(1));
    assert!(
        disk_tier_held_bytes(&shape, CacheKind::Half, 2_000 * one_slot).expect("a tier") > held,
        "more slots, more seals"
    );
    match disk_tier_held_bytes(&shape, CacheKind::Half, one_slot - 1) {
        Err(AppleRefusal::PrecisionRefused(why)) => {
            assert!(why.contains("key/value disk tier"), "by name: {why}");
        }
        other => panic!("a tier of no slot refused, not {other:?}"),
    }
}
