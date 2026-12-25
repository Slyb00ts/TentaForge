// =============================================================================
// File: prefill_half.rs
// Description: Closed gfx1201 prefill activation conversion to the half-precision tile; source of record is prefill_half_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_prefill_half()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8000200f4100000f8400200f4140000f8800200f4180000f8000300f41c0000f807fc89bf810c0d840dc10d807502507e0c5052320d5054362b002cd7095402029f000236850004328f02063684020832050046d629090d0405002cd7080a020284040c30060b0a4a83080c30060b0a4a820a0a3089560c30060b0a4a07002cd70a52020289041030080f0e4a84021030080f0e4a8c561030080f0e4a80008bbe06c005ee0a0000000500000006c005ee0e00000005100000f70389bf0a15247e0c15267e0b15287e0d152a7e0e152c7e10152e7e0f15307e1115327e1a0011d7122702021b0011d7142b02021c0011d7162f02021d0011d718330202044007ee0000000d07000000ff0a0a4a00020000ff0e0e4a00100000feff88bf0b810b80feff88bf0b090abfddffa2bff70389bf0000b0bf";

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
