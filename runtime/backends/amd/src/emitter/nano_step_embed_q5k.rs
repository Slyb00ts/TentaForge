// =============================================================================
// File: nano_int16_q8.rs
// Description: Nano Q8_0 by Q16B32 product machine code generated from nano_int16_q8_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_nano_int16_q8()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8ff000036ff00000075ff8c96565555150c8c0d96750d8d800c820e840000c7bfc20300f40000001c0cff1096003000000d8a118410111080820002301002024a0dff1196b00000000000c7bf0f0a92960f0a1396feff88bf131113801280128206130680071207829f0004368500063281060832040046d6040b0904060004ee060000000430000081060a36820a0a308306183680021a7e060004ee0e0000000c040000060005ee0d0000000d000000060004ee0f0000000c080000060004ee100000000c0c0000060004ee11000000021000000000c0bf050d0c328f0c0c360323223281222236060056d611091904bf1c2436bf1e26368f202836861c1c32140056d60e09510484202a32861e1e32150056d60f0955048406987c1425240215272602120d247e130d267e060d0c7e0d17107e8d17127e08251010080d10100927121008130c08088006ee00000003010000000000b0bf";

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
