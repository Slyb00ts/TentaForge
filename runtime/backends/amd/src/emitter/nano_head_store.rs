// =============================================================================
// File: nano_head_store.rs
// Description: Nano drafter's key and value halves machine code generated from nano_head_store_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_nano_head_store()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8002200f4100000f89f000036850002308400043075850e840000c7bf080e088009800982044300f4080000f875ff2e9600040000042e04800580058275ff2e9600040000062e06800780078204c005ee080000000100000004c005ee0c0000000110000006c005ee100000000100000006c005ee14000000011000000000c7bf0eff0e96000200000c0e0c800d800d820000c0bf0815307e0915307f0a15327e0b15327f0c15347e0d15347f0e15367e0f15367f1015387e1115387f12153a7e13153a7f14153c7e15153c7f16153e7e17153e7f0c4007ee0000000c020000000c4007ee0000000e020000100000b0bf";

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
