// =============================================================================
// File: slot_arena_device_tests.rs
// Description: A slot arena's slots placed and retired one at a time inside one reserved range, through the real KFD, while other allocations of the card are live (ADR-0067 step 2, the AMD state pool).
// Example: cargo test -p tenta-backend-amd --features amd --lib slot_arena -- --ignored --nocapture
// =============================================================================

//! **What the slot arena promises**: a slot placed at `va() + i x slot_bytes` is addressable by the
//! card at that address and holds what was written; a slot retired gives its bytes back to the
//! card; and neither a placement nor a retirement moves, corrupts or frees another slot or
//! another allocation of the card, whatever order slots come and go in.

use super::qwen::DispatchRunner;
use crate::memory::{MemoryBuffer, MemoryKind, SlotArena, mapping_overhead_bytes};
use std::io;

const MIB: u64 = 1 << 20;

fn pattern(len: usize, mut seed: u32) -> Vec<u8> {
    (0..len)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        })
        .collect()
}

/// **A fresh allocation is placed inside an already reserved range while other allocations are
/// live, and gives it back** (the real KFD): eight slots of 4 MiB reserved; slots 5, 2 and 7 placed
/// in that order with an unrelated allocation placed between them; each filled by the card's copy
/// program from a host pattern and read back through the card at its own address; slot 5 retired
/// (the card's free memory recovers by its bytes and the other slots and the unrelated allocation
/// still read their patterns), placed again, then 0 and 5 in the hole's neighbourhood; the arena
/// drops and drains.
///
/// **Mutation caught:** a placement that ignores the slot's offset (two slots share bytes), a
/// retirement that restores the wrong hole (the next placement there is refused or lands elsewhere)
/// or one that frees a neighbour (its pattern is lost).
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn slots_are_placed_and_retired_one_at_a_time_inside_one_range() {
    let mut runner = DispatchRunner::open().expect("a card");
    let context = runner.context().clone();
    let slot = 4 * MIB;
    let mut arena = SlotArena::reserve(&context, 8, slot).expect("the range");
    assert_eq!(arena.slot_bytes(), slot);
    assert_eq!(arena.mapped(), 0);
    // a reading once two reads 200 ms apart agree: the driver frees after its fences
    let free = |context: &crate::submit::NativeContext| {
        let mut last = 0;
        for _ in 0..50 {
            let now = context
                .device_memory()
                .expect("the card's memory")
                .available();
            if now == last {
                return now;
            }
            last = now;
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        last
    };
    let mut host = MemoryBuffer::allocate(&context, slot, MemoryKind::HostData).expect("host");
    let readback = MemoryBuffer::allocate(&context, slot, MemoryKind::HostData).expect("read");
    let mut copy = |destination: u64, from: u64, length: u64| -> io::Result<()> {
        runner
            .submit(&[crate::kernels::stage::copy_exact(
                destination,
                from,
                length as usize,
            )])
            .map(|_| ())
    };
    let before = free(&context);
    let mut fill = |arena: &mut SlotArena,
                    index: usize,
                    seed: u32,
                    copy: &mut dyn FnMut(u64, u64, u64) -> io::Result<()>| {
        host.write(0, &pattern(slot as usize, seed))
            .expect("pattern");
        arena.zero(index).expect("zeroed");
        copy(arena.slot_va(index), host.va(), slot).expect("filled");
    };
    let check = |arena: &SlotArena,
                 index: usize,
                 seed: u32,
                 copy: &mut dyn FnMut(u64, u64, u64) -> io::Result<()>| {
        copy(readback.va(), arena.slot_va(index), slot).expect("read through the card");
        let mut got = vec![0_u8; slot as usize];
        readback.read(0, &mut got).expect("read");
        assert!(got == pattern(slot as usize, seed), "slot {index} changed");
    };
    assert!(arena.map(&context, 5).expect("slot 5"));
    assert!(!arena.map(&context, 5).expect("slot 5 again"));
    fill(&mut arena, 5, 5, &mut copy);
    let bystander =
        MemoryBuffer::allocate(&context, 8 * MIB, MemoryKind::DeviceData).expect("a bystander");
    assert!(arena.map(&context, 2).expect("slot 2"));
    fill(&mut arena, 2, 2, &mut copy);
    assert!(arena.map(&context, 7).expect("slot 7"));
    fill(&mut arena, 7, 7, &mut copy);
    assert_eq!(arena.mapped(), 3);
    let held = free(&context);
    assert!(
        before.saturating_sub(held) >= 3 * slot + 8 * MIB,
        "the card took {} of three slots and a bystander",
        before.saturating_sub(held)
    );
    for (index, seed) in [(5, 5), (2, 2), (7, 7)] {
        check(&arena, index, seed, &mut copy);
    }
    // retire the middle one: its bytes come back, the others stay
    assert!(arena.unmap(&context, 5).expect("slot 5 given back"));
    assert_eq!(arena.trim(&context), 0, "nothing left waiting for a drain");
    assert!(!arena.is_mapped(5));
    assert!(
        free(&context) + mapping_overhead_bytes(slot) >= held + slot,
        "the card kept slot 5: {} before, {} after",
        held,
        free(&context)
    );
    check(&arena, 2, 2, &mut copy);
    check(&arena, 7, 7, &mut copy);
    // the hole takes a new piece at its own address, then its neighbours
    assert!(arena.map(&context, 5).expect("slot 5 placed again"));
    fill(&mut arena, 5, 55, &mut copy);
    assert!(arena.map(&context, 4).expect("slot 4"));
    fill(&mut arena, 4, 4, &mut copy);
    assert!(arena.map(&context, 6).expect("slot 6"));
    fill(&mut arena, 6, 6, &mut copy);
    for (index, seed) in [(5, 55), (4, 4), (6, 6), (2, 2), (7, 7)] {
        check(&arena, index, seed, &mut copy);
    }
    // a bystander placed after the churn is untouched, and every slot goes in any order
    for index in [2, 7, 4, 6, 5] {
        assert!(arena.unmap(&context, index).expect("given back"));
    }
    assert_eq!(arena.trim(&context), 0);
    assert_eq!(arena.mapped(), 0);
    assert!(
        free(&context) + mapping_overhead_bytes(8 * MIB) >= before.saturating_sub(8 * MIB),
        "every slot is back (the bystander's 8 MiB stays): {} before, {} after",
        before,
        free(&context)
    );
    println!(
        "slot-arena residual_after_all_slots_given_back={}",
        (before.saturating_sub(8 * MIB)).saturating_sub(free(&context))
    );
    drop(bystander);
    drop(arena);
    let _ = context.retention().retire_parked();
    println!(
        "slot-arena slots=8 slot_bytes={slot} taken={} recovered={}",
        before.saturating_sub(held),
        free(&context)
    );
}

/// **What the card's two readings fall by for what is mapped** (the page-table cost of a mapping,
/// measured so it can be charged by formula and not by margin): slots of 32 MiB mapped in sizes of
/// 64 MiB, 512 MiB, 2 GiB and 8 GiB, each reading taken once it has settled (the driver frees a
/// buffer object after its fences, so a reading right after a free lags), before the map, after the
/// map and after every slot is given back. `kfd` is the driver's per-process allowance and `card`
/// the device's total less everything in use (page tables included). Prints
/// `slot-arena-cost mapped=.. kfd_fell=.. card_fell=.. card_residual=.. card_left=..`.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_card_charges_what_a_mapping_costs_beyond_its_bytes() {
    let runner = DispatchRunner::open().expect("a card");
    let context = runner.context().clone();
    let slot = 32 * MIB;
    let mut arena = SlotArena::reserve(&context, 256, slot).expect("the range");
    // both readings, once two reads 200 ms apart agree (at most 10 s)
    let read = |context: &crate::submit::NativeContext| -> (u64, u64) {
        let mut last = (0, 0);
        for _ in 0..50 {
            let memory = context.device_memory().expect("the card's memory");
            let now = (memory.kfd_available, memory.card_free.expect("sysfs"));
            if now == last {
                return now;
            }
            last = now;
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        last
    };
    let start = read(&context);
    for mapped_bytes in [64 * MIB, 512 * MIB, 2048 * MIB, 8192 * MIB] {
        let count = (mapped_bytes / slot) as usize;
        let before = read(&context);
        for index in 0..count {
            arena.map(&context, index).expect("mapped");
        }
        let after = read(&context);
        for index in 0..count {
            assert!(arena.unmap(&context, index).expect("given back"));
        }
        assert_eq!(arena.trim(&context), 0);
        let gone = read(&context);
        let card_fell = before.1 as i128 - after.1 as i128;
        assert!(
            card_fell - mapped_bytes as i128 <= i128::from(mapping_overhead_bytes(mapped_bytes)),
            "{mapped_bytes} bytes mapped cost {} more than their own bytes, past the formula",
            card_fell - mapped_bytes as i128
        );
        assert!(
            before.1 as i128 - gone.1 as i128 <= i128::from(mapping_overhead_bytes(mapped_bytes)),
            "the card kept memory after every slot was given back"
        );
        println!(
            "slot-arena-cost mapped={mapped_bytes} kfd_fell={} card_fell={card_fell} card_residual={} card_left={}",
            before.0 as i128 - after.0 as i128,
            card_fell - mapped_bytes as i128,
            before.1 as i128 - gone.1 as i128
        );
    }
    println!("slot-arena-cost start={start:?} end={:?}", read(&context));
}

/// **Two arenas draw on one budget** (`OneBudget(P)`): a ledger of six slots shared by two arenas;
/// the seventh map, in whichever arena, is refused as the pool's `OutOfMemory` with nothing placed;
/// a slot given back in one arena lets the other map; the ledger's mapped bytes follow every map and
/// every retirement, and never pass `P`.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn two_arenas_draw_on_one_budget_and_never_pass_it() {
    use crate::memory::PoolLedger;
    let runner = DispatchRunner::open().expect("a card");
    let context = runner.context().clone();
    let slot = 4 * MIB;
    let ledger = PoolLedger::alone(6 * slot, 2 * MIB);
    let mapped = || ledger.own_mapped();
    let mut first = SlotArena::reserve_under(&context, 8, slot, ledger.clone()).expect("first");
    let mut second = SlotArena::reserve_under(&context, 8, slot, ledger.clone()).expect("second");
    for index in 0..4 {
        assert!(first.map(&context, index).expect("first maps"));
    }
    assert!(second.map(&context, 0).expect("second maps"));
    assert!(second.map(&context, 1).expect("second maps"));
    assert_eq!(mapped(), 6 * slot);
    for (arena, index) in [(&mut first, 4), (&mut second, 2)] {
        let error = arena.map(&context, index).expect_err("past P");
        assert_eq!(error.kind(), io::ErrorKind::OutOfMemory, "{error}");
        assert!(!arena.is_mapped(index));
    }
    assert_eq!(mapped(), 6 * slot, "a refusal takes nothing");
    assert!(first.unmap(&context, 1).expect("given back"));
    assert_eq!(first.trim(&context), 0);
    assert_eq!(mapped(), 5 * slot);
    assert!(
        second
            .map(&context, 2)
            .expect("takes the room first gave back")
    );
    assert_eq!(mapped(), 6 * slot);
    drop(first);
    drop(second);
    let _ = context.retention().retire_parked();
    assert_eq!(mapped(), 0, "both arenas gave everything back");
}
