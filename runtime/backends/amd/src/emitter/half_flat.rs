// =============================================================================
// File: half_flat.rs
// Description: Closed gfx1201 single-token activation conversion; source of record is half_flat_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_half_flat()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8000200f4100000f80000c7bf010046d675100104830204300804987c7e6a7e8b1e00a5bf820406308104083006c005ee0a0000000300000006c005ee0e000000031000000000c0bf0a15247e0c15267e0b15287e0d152a7e0e152c7e10152e7e0f15307e1115327e1a0011d7122702021b0011d7142b02021c0011d7162f02021d0011d718330202044007ee0000000d040000000000c0bf0000c1bf0000b0bf";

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
