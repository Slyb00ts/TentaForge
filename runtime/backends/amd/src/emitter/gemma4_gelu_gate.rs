// =============================================================================
// File: gemma4_gelu_gate.rs
// Description: Gemma 4's GELU-tanh gate (ADR-0016 amendment of 2026-12-02, slice 5), assembled from kernel-forge's gemma4 module.
// Example: Emitter::gfx1201().emit_gemma4_gelu_gate()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8004200f4100000f8800300f4200000f80000c7bf75880c840c00024a0a02987c6a208dbe3200a5bf82020430810b0f840f818f800b02283214002cd7141d00020f022a36142b284a82282830060005ee0300000002000000080005ee04000000140000000000c0bf03070a1005070a10ff0a0a101327373d030b0a06ff0a0a102a424c3fff0a0e103baa38c0074b0e7ef20e12060b7cfcd609130e040b55187eff16163a000000800d0013d60b19ca030d1918560d6afcd603130e040d191c100f0013d60b1d36040f191c560b1d1a560b0037d60d193a040a0027d60b130e040a090610048006ee00008001020000000000b0bf";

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
