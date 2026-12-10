// =============================================================================
// File: w4a8_tile_x.rs
// Description: Closed gfx1201 wave32 program of the W4A8 int8 expert product (ADR-0050 amendment of 2026-11-12, definition version 1, TF-P02-138 F3a): the matrix-unit products' operand layout (each pair's Q8B32 codes and scales gathered into tiles of 64 pairs). Source of record is w4a8_tile_x_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_w4a8_tile_x()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8006300f4200000f80000c7bf758814841400024a1102987c6a2095be4300a5bf02002dd70121000203002cd7021f00020107064c0f06967c040001d58002a9010209044a040001d5801ea8010309064c82040830040005ee05000000040000000000c0bf06002cd7051d0002060046d6030b190406c005ee080000000600000006c005ee0c0000000610000007002cd7051f000207070e4a820e0e30080005ee10000000070000008604223211002cd7111f00021107224a8f042436130010d6020909020000c0bf140046d611094904140046d614054d04822828300c8006ee0000000814000000150046d6110b4904862a2a30150046d6130955040ac006ee00000004150000000ac006ee00000005150004000ac006ee00000006150800000ac006ee00000007150804000000b0bf";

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
