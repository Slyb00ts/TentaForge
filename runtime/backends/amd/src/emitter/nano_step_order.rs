// =============================================================================
// File: nano_int16_q8.rs
// Description: Nano Q8_0 by Q16B32 product machine code generated from nano_int16_q8_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_nano_int16_q8()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8002200f4100000f8ff000036ff0300000000c7bf75a02e96042e04800580058275ff2e9600200000062e068007800782822200f4080000f808800c950000c7bf8000024a08020632820606300a0005ee0400000003000000ff00044a0004000008040632820606300a0005ee05000000030000000000c0bf8200003004002cd7090802020c0202360403084a068006ee000000020000000005002cd7090a02020c04043605050a4a068006ee00008002000010000000b0bf";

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
