// =============================================================================
// File: split_arena_device_tests.rs
// Description: A split arena's host piece on the card (memory plan of 2026-11-14, defect 7): the host piece is registered user
//              pages the card reads and writes at its address, at the link's rate.
// Example: cargo test -p tenta-backend-amd --features amd --lib split_arena -- --ignored --nocapture
// =============================================================================

use super::qwen::DispatchRunner;
use crate::memory::SplitArena;

/// A small deterministic generator.
fn bytes(len: usize, mut seed: u32) -> Vec<u8> {
    (0..len)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        })
        .collect()
}

/// **A split arena's host piece is registered user pages the card reads at the link's rate** (memory
/// plan of 2026-11-14, defect 7): a 512 MiB card piece and a 1 GiB host piece; 64 MiB written
/// through the arena's host side are read by the card's copy program from the host piece's address
/// byte for byte; 64 MiB the card writes into the host piece are read through the arena byte for
/// byte; and the card's read of the whole host piece is timed (it read `HostData` at about
/// 4.6 GB/s). Printed: the rates.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_split_arenas_host_piece_is_read_by_the_card_at_the_links_rate() {
    const MIB: u64 = 1 << 20;
    let mut runner = DispatchRunner::open().expect("a card");
    let context = runner.context().clone();
    let (card, host) = (512 * MIB, 1024 * MIB);
    let mut arena = SplitArena::allocate(&context, card + host, card).expect("the arena");
    let length = 64 * MIB;
    let pattern = bytes(length as usize, 0x1357_9bdf);
    arena
        .write(card + 4 * MIB, &pattern)
        .expect("host side written");
    let staging = runner.allocate_device(length).expect("card memory");
    let other = bytes(length as usize, 0x2468_ace0);
    let mut source = runner.allocate_device(length).expect("card memory");
    source.write(0, &other).expect("pattern");
    let big = runner.allocate_device(host).expect("card memory");
    let mut copy = |destination: u64, from: u64, bytes: u64| {
        runner
            .submit(&[crate::kernels::stage::copy_exact(
                destination,
                from,
                bytes as usize,
            )])
            .expect("a copy")
    };
    copy(staging.va(), arena.va() + card + 4 * MIB, length);
    let mut seen = vec![0_u8; length as usize];
    staging.read(0, &mut seen).expect("staging read");
    assert!(
        seen == pattern,
        "the card read other bytes than the host side wrote"
    );
    // the card writes into the host piece, the host reads it through the arena
    copy(arena.va() + card + 128 * MIB, source.va(), length);
    let mut back = vec![0_u8; length as usize];
    arena
        .read(card + 128 * MIB, &mut back)
        .expect("host side read");
    assert!(
        back == other,
        "the host side read other bytes than the card wrote"
    );
    // the rate of the card reading the whole host piece
    let best = (0..3)
        .map(|_| copy(big.va(), arena.va() + card, host))
        .min()
        .expect("a time");
    println!(
        "split-arena host piece read bytes={host} seconds={:.5} rate_gb_s={:.1}",
        best.as_secs_f64(),
        host as f64 / best.as_secs_f64() / 1e9
    );
    drop(arena);
    let _ = context.retention().retire_parked();
}
