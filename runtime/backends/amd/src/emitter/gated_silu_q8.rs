// =============================================================================
// File: gated_silu_q8.rs
// Description: Closed gfx1201 gated SiLU that quantizes its own result to Q8_1; source of record is asm/gated_silu_q8_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_gated_silu_q8()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8004200f4100000f8002300f4200000f8010046d6751001040103207e8202023007fc89bf060005ee02000c0001000000080005ee03000c0001000000f70389bf0a02087e02090810044b087e0b020a7e040b08060455087e0207041002090410048006ee00000c01010000000c8011bf5300a1bfff040c36ffffff7f030080bffa0c0c2c061101fffa0c0c2c061201fffa0c0c2c061401fffa0c0c2c061801ff030080bf0e0060d7061f0102060016d5061d0002030080bf0f0060d7063f0102fff188bf0f020c7eff020e7e0000fe42097cfcd6070f1a040955147eff12123a000000800b0013d60915ca030b1514560b6afcd6060f1a040b1518100d0013d609192e040d15185609191656fdff88bf090037d60b153204080027d6090f1a04f2020e7e0a7cfcd608111e040a55167eff14143a000000800c0013d60a17ca030c1716560c6afcd607111e040c171a100e0013d60a1b32040e171a560a1b1856fdff88bf0a0037d60c173604090027d60a111e0480103a7cfdff88bf80121202021314100a47147e0a11147e852016329f201836a4161a160d191c4a0c0006ee000000050e0400008018947c6a2090be0c8006ee000000040d0000001000febef70389bf0000b0bf";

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
        _ => unreachable!(
            "closed gated SiLU Q8_1 program contains only lowercase hexadecimal digits"
        ),
    }
}
