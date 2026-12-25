// =============================================================================
// File: row_mean.rs
// Description: Closed gfx1201 column-wise mean of a run of rows; source of record is row_mean_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_row_mean()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f80000c7bf75880c840c00024a0802987c6a208dbe1600a5bf8002047e8202063008820e8480008fbe060005ee04000000030000000000c0bf0000c1bf020904060e06064a0f810f80feff88bf0f090abff5ffa2bf0a04041082020630048006ee00000001030000000000c0bf0000c1bffeff88bf0d00febe0000b0bf";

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
