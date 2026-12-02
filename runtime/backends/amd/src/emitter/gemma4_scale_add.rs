// =============================================================================
// File: gemma4_scale_add.rs
// Description: Gemma 4's scaled sum (ADR-0016 amendment of 2026-12-02, slice 5), assembled from kernel-forge's gemma4 module.
// Example: Emitter::gfx1201().emit_gemma4_scale_add()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8000300f4200000f80000c7bf75880d840d00024a0a02987c6a208ebe1000a5bf82020430060005ee03000000020000000c8006bf0500a2bf080005ee04000000020000000000c0bf030906060000c0bf0b060610048006ee00008001020000000000b0bf";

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
