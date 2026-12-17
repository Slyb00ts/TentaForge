// =============================================================================
// File: sync_probe.rs
// Description: The persistent-kernel road's stage 0 probe: a one-way flag ping-pong between two cards' uncached words, or a barrier over every resident workgroup of a grid, timed by the real-time clock. A diagnostic's program. Source of record is sync_probe_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_sync_probe()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8000300f4200000f80000c7bf75008dbe8100febe8002007e8102027e810094be800196be088006bf3900a2bf09880dbf1d00a2bf09800dbf0500a2bf1402047e068006ee00000c01000000000000c1bf040005ee03000c00000000000000c0bf03052a7e15140abff9ffa2bf09800dbf0500a1bf1402047e068006ee00000c01000000000000c1bf14c006bf0200a1bf834d96be0000c7bf1481148014080bbfe4ffa2bf1a00a0bf0c0098be7c000bee00000800000000000000c1bf04400dee0000880000000000040005ee03000800000000000000c0bf03052a7e15180abff9ffa2bf7cc00aee000008000000000014c006bf0200a1bf834d96be0000c7bf180c18801481148014080bbfe7ffa2bf0d8006bf0a00a1bf834d98be0000c7bf1602087e17020a7e18020c7e19020e7e0a4007ee00000c02000000000000c1bf0000b0bf";

pub(super) fn program() -> Vec<u8> {
    PROGRAM_HEX
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| (hex_nibble(pair[0]) << 4) | hex_nibble(pair[1]))
        .collect()
}

fn hex_nibble(value: u8) -> u8 {
    match value {
        b'0'..=b'9' => value - b'0',
        b'a'..=b'f' => value - b'a' + 10,
        _ => unreachable!("closed program contains only lowercase hexadecimal digits"),
    }
}
