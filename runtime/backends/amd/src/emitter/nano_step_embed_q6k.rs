// =============================================================================
// File: nano_int16_q8.rs
// Description: Nano Q8_0 by Q16B32 product machine code generated from nano_int16_q8_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_nano_int16_q8()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8ff000036ff00000075ff8c96565555150c8c0d96750d8d800c820e840000c7bfc20300f40000001c0cff1096003000000d8a118410111080820002301002024a0dff1196d20000000000c7bf0f0a92960f0a1396feff88bf131113801280128206130680071207829f000436850006328206083281060a36850a0a30050046d6040d150405050a4a060004ee0600000005000000070046d6040b0904060004ee070000000780000084001032064004ee0800000008c000008002127e068004ee0900000009d000000a0010d6030305028214143083061636811616300000c0bf0a0d0c328f0c0c360b0f0e32830e0e36060056d607091904a00c0c4e060b0c7e080b107e0917127e09111210090d0c10088006ee00000003010000000000b0bf";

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
