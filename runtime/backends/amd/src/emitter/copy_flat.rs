// =============================================================================
// File: copy_flat.rs
// Description: x; source of record is copy_flat_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_copy_flat()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8000200f4100000f80000c7bf750089be09ff0a96000200000a00024a8002044a84040630ff02084a0001000084080a306a0049d4021100026a208cbe06c005ee06000000030000000c00febe6a0049d4041100026a208dbe06c005ee0a000000050000000d00febe0100c0bf6a0049d4021100026a208cbe044007ee00000003030000000c00febe0000c0bf0000c1bf6a0049d4041100026a208dbe044007ee00000005050000000d00febe0000c0bf0000c1bf0000b0bf";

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
