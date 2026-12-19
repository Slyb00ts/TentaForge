// =============================================================================
// File: prefetch_lines.rs
// Description: The load-only prefetch of a byte range: one dword of every 64-byte sector read and dropped, so the range stands in the card's caches. Source of record is prefetch_lines_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_prefetch_lines()
// =============================================================================

const PROGRAM_HEX: &str = "002100f4000000f8800100f4080000f80000c7bf750089be09ff0a9600010000068187800a00024a8002044a0704042686040430c002064a0706062686060630ff02084a800000000708082686080830ff020a4ac0000000070a0a26860a0a30040005ee0600000002000000040005ee0700000003000000040005ee0800000004000000040005ee09000000050000000000c0bf0000b0bf";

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
