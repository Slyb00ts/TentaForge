// =============================================================================
// File: gemma4_interleave.rs
// Description: Gemma 4's copy of a Q4_0 plane into the interleaved layout, assembled; source of record is gemma4_interleave_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_gemma4_interleave()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8002200f4100000f80000c7bf75008abe0a080b960b008cbe81008ebe098006bf0600a2bf0a850c850c080c960c850c840a9f0d8b0c0d0c80a0008ebe0003027e0802987c6a208fbe4100a5bf0b02044aff040416900000000e0206160c06064aff0606169000000006c005ee040000000200000006c005ee080000000210000006c005ee0c0000000220000006c005ee100000000230000006c005ee140000000240000006c005ee180000000250000006c005ee1c0000000260000006c005ee200000000270000006c005ee24000000028000000000c0bf044007ee0000000203000000044007ee0000000403100000044007ee0000000603200000044007ee0000000803300000044007ee0000000a03400000044007ee0000000c03500000044007ee0000000e03600000044007ee0000001003700000044007ee00000012038000000f00febec002024abcffa0bf0000b0bf";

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
