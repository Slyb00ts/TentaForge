// =============================================================================
// File: rotary_batched.rs
// Description: Closed gfx1201 batched rotary embedding; source of record is rotary_batched_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_rotary_batched()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8000300f4200000f807fc89bf010046d675100104830204300c02063286060630bf0218360c07064a82060630064005ee0400000002000000080005ee06000000030000000a0005ee0700000003000000f70389bf040d1010050f141008151008040f1210050d16100917120604c006ee0000000402000000f70389bf0000b0bf";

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
