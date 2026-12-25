// =============================================================================
// File: q8_quantize.rs
// Description: Closed experimental gfx1201 wave32 program for Vulkan-compatible F32 to Q8_1 conversion.
// Example: Emitter::gfx1201().emit_q8_quantize()
// =============================================================================

const ACCEPTED_PROGRAM_HEX: &str = "006100f4000000f807fc89bf7502147e9f001636851402300117024a82020430060005ee0300000002000000f70389bfff060836ffffff7ffa08082c041101fffa08082c041201fffa08082c041401fffa08082c041801ff0c0060d7041f0102040016d5041900020d0060d7043f0102fff188bf0d02087eff020a7e0000fe42077cfcd6050b12040755107eff0e0e3a00000080090013d60711ca0309111056096afcd6040b1204091118100d0013d6071926040d11185607191256fdff88bf070037d609113204060027d6070b1204f2020a7e087cfcd6060d16040855127eff10103a000000800c0013d60813ca030c1312560c6afcd6050d16040c131a100e0013d6081b32040e131a56081b1856fdff88bf080037d60c133604070027d6080d1604800c3a7cfdff88bf800e0e02030f1e100f471e7e0f111e7e08002cd7a41402028410124a0917124a040006ee00008007090000008016947c6a208ebe048006ee0000000308000000f70389bf0e00febe0000b0bf";

pub(super) fn program() -> Vec<u8> {
    ACCEPTED_PROGRAM_HEX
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
        _ => unreachable!("closed Q8_1 program contains only lowercase hexadecimal digits"),
    }
}
