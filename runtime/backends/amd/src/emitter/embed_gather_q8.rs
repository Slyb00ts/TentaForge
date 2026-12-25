// =============================================================================
// File: embed_gather_q8.rs
// Description: The embedding lookup over a resident Q8_0 table. Source of record is embed_gather_q8_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_embed_gather_q8()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8002200f4100000f8000300f4200000f80000c7bf75008dbe0d820e840e02027e080005ee02000000010000000cff0f96002200000c8a10840d101196820006301106064a850008328108083090000a4a0000c0bf85040c32feff88bf06002cd70f0c02029f040e36ff0e0e1610010000060f0c4a0609104a060b124a800092be068004ee0a00000008000000060004ee0b000000090000000000c0bf0000c1bf0a17147eff16164a80ffffff0b0b167e0a171410048006ee0000000503000000ff10104a00220000ff12124a00220000ff06064a0004000012811280120c0abfe7ffa2bf0000c0bf0000c1bf0000b0bf";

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
