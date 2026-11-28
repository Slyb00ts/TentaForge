// =============================================================================
// File: wmma_probe_iu4.rs
// Description: Closed gfx1201 single-wave four-bit WMMA probe; source of record is asm/wmma_probe_iu4_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_wmma_probe_iu4()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f80000c7bf00032c7e832c2830064005ee0800000014000000084005ee0a000000140000008002007e8002027e8002047e8002067e8002087e80020a7e80020c7e80020e7e0000c0bf00404acc0815027c852c2a30044007ee0000000015000000044007ee00000002151000000000c1bf0000b0bf";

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
        _ => unreachable!("closed WMMA probe program contains only lowercase hexadecimal digits"),
    }
}
