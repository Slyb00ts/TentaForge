// =============================================================================
// File: embed_gather_q6.rs
// Description: The embedding lookup over a resident Q6_K table. Source of record is embed_gather_q6_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_embed_gather_q6()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8002200f4100000f8000300f4200000f80000c7bf75008dbe0d820e840e02027e080005ee02000000010000000cff0f96401a00000c8a10840d101196820006301106064a87000832ff000a367f000000850a0c329f0a0e3686081030080f104a810c1236851212300813104a810c143282141430850816300b0f164aff16164a80000000810c183083081a30840e1c320d1d1a4a0d191a4aff1a1a4ac00000000000c0bf85041c32feff88bf0e002cd70f1c02029f041e36ff1e1e16d20000000e1f1c4a800092be0e11204a060004ee11000000100000000e17204a060004ee12000000100000000e1b204a064004ee1300000010000000068004ee140000000ed000000000c0bf0000c1bf0a2322328f2222360c25243283242436110056d612094504ff22224ae0ffffff110b227e130b267e1417287e1427281014232810048006ee0000000a03000000ff1c1c4a401a0000ff06064a0004000012811280120c0abfd8ffa2bf0000c0bf0000c1bf0000b0bf";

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
