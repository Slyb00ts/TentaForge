// =============================================================================
// File: wmma_probe_f16.rs
// Description: Closed gfx1201 half-precision matrix layout probe; source of record is wmma_probe_f16_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_wmma_probe_f16()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f807fc89bf00032c7e842c283006c005ee080000001400000008c005ee0c000000140000008002007e8002027e8002047e8002067e8002087e80020a7e80020c7e80020e7ef70389bf004040cc0819021c852c2a30044007ee0000000015000000044007ee0000000215100000f70389bf0000b0bf";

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
