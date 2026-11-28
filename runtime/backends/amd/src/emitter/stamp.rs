// =============================================================================
// File: stamp.rs
// Description: The diagnostic real-time stamp (TF-P02-095 S16). Source of record is stamp_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_stamp()
// =============================================================================

const PROGRAM_HEX: &str = "002100f4000000f8800100f4080000f8834d88be0000c7bf068306840602007e0802027e0902047e04c006ee00008000000000000000c0bf0000c1bf0000b0bf";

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
