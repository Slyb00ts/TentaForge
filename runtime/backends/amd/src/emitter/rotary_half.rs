// =============================================================================
// File: rotary_half.rs
// Description: x; source of record is rotary_half_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_rotary_half()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8000300f4200000f80000c7bf010046d675100104820204300c02063286060630bf0208360407064a82060630060005ee0500000002000000080005ee06000000030000000a0005ee07000000030000000000c0bf0517107e900a12320917127e080d1410090f16100a171408080f1810090d1a100c1b18060a15147e0c15187eff141436ffff0000901818300a191438048006ee00000005020000000000c0bf0000c1bf0000b0bf";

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
