// =============================================================================
// File: dspine_message.rs
// Description: Closed gfx1201 DSpine bridge gated predecessor message; source of record is dspine_message_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_dspine_message()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f80000c7bf75008cbe0c0a0d960d820d840d830e960a8c14960e148f800a8210840a8311840c0b128b82000230800093be13821584feff88bf1502044a0d04064a8002087e128006bf1b00a2bf0e040a4a060005ee06000000050000000f040e4a100e0e4a060005ee08000000070000000f04124a1112124a060005ee0a00000009000000080005ee0b000000020000000000c0bf0000c1bf06110c0606170c06ff0c0c103baab8bf064b0c7ef20c0c0606550c7e06150810048006ee000000020300000013ff138000010000130a0abfd7ffa2bf0000c0bf0000c1bf0000b0bf";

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
