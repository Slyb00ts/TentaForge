// =============================================================================
// File: gemma4_rotary.rs
// Description: Gemma 4's rotary from the host's angle tables (ADR-0016 amendment of 2026-12-02, slice 5), assembled from kernel-forge's gemma4 module.
// Example: Emitter::gfx1201().emit_gemma4_rotary()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8004200f4100000f80000c7bf75880c840c00024a0802987c6a208dbe2e00a5bf0902043281090e840e818e800e0206360a060832810a0f840f81908010060a36098111800a81128011040c3012080e30060055d6060f1604820c0c300f821384130c0e4a12041030080b104a821010301310124a040005ee0a00000006000000040005ee0b00000007000000060005ee0c00000008000000060005ee0d000000090000000000c0bf0a191c100b1b1e100e1f1c080b1920100a1b221010232006048006ee0000000706000000048006ee00000008070000000000b0bf";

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
