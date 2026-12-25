// =============================================================================
// File: embed_gather_bf16.rs
// Description: The embedding lookup over a resident BF16 table (TF-P02-095). Source of record is embed_gather_bf16_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_embed_gather_bf16()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8002200f4100000f8000300f4200000f80000c7bf75008dbe0d820e840e02027e080005ee02000000010000000cff0f96004000000c8a10840d101196820006301106064a83000832810808368808083084000a32840a0a30040b084a84000a3681000c36810c0c30050d0a38060010d600030502050d0a38810a0a30040b084a0000c0bf85040c32feff88bf06002cd70f0c02029f040e36ff0e0e1600020000060f0c4a0609104a800092be068004ee0a000000080000000000c0bf0000c1bf90141430048006ee0000000503000000ff10104a00400000ff06064a0004000012811280120c0abff0ffa2bf0000c0bf0000c1bf0000b0bf";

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
