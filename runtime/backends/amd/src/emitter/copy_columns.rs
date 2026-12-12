// =============================================================================
// File: copy_columns.rs
// Description: A window of columns of every row copied compact: a workgroup a row, a thread a sixteen-byte quad. Source of record is copy_columns_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_copy_columns()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8004200f4100000f8002300f4200000f80000c7bf750090be10090e96100b09bf0200a1bf100b90800c0184be100a0f960800987c6a2091be0d00a5bf840002300e02044a0f02064a06c005ee04000000020000000000c0bf0000c1bf044007ee00000002030000000000c0bf0000c1bf0000b0bf";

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
