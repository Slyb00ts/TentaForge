// =============================================================================
// File: nano_sample_send.rs
// Description: Publication of the Nano draws to the selection page, generated from nano_sample_send_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_nano_sample_send()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8004300f4200000f8750090be108511841100024a0000c7bf10800dbf0d0c12980f0e139810810dbf131212981200febe0d00a5bf84020c3004c005ee0200000006000000820202300000c0bf068006ee0000000101000000084007ee00000001060000000000c1bf0000b0bf";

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
