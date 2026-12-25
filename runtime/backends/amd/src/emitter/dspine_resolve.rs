// =============================================================================
// File: dspine_resolve.rs
// Description: Closed gfx1201 DSpine candidate resolve (each row's sixteen chosen candidates as the head's rows); source of record is dspine_resolve_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_dspine_resolve()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f80000c7bf75008cbe9000987c6a208dbe0c840e840e00024a82020230060005ee02000000010000000000c0bf0c0a0f96feff88bf0f04064a82060630080005ee040000000300000084040a3205002cd7051700020000c0bf0509084a048006ee00000002010000000000c0bf0000c1bf0000b0bf";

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
