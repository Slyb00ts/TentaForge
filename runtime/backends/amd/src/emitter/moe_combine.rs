// =============================================================================
// File: moe_combine.rs
// Description: The weighted combine of a row's eight expert outputs in ascending expert order, added into its residual (ADR-0066). Source of record is moe_combine_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_moe_combine()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8004300f4200000f80000c7bf750090be100f1185810f128412c112801012138b138813841300024a1186148414a014800a1416800b8017820b6a00f4000000f8118514840c1418800d8019820c6c00f4000000f80000c7bf300e1a961a02064a82060630080005ee0a00000003000000310e1a96feff88bf1a02064a82060630080005ee0b00000003000000320e1a96feff88bf1a02064a82060630080005ee0c00000003000000330e1a96feff88bf1a02064a82060630080005ee0d00000003000000340e1a96feff88bf1a02064a82060630080005ee0e00000003000000350e1a96feff88bf1a02064a82060630080005ee0f00000003000000360e1a96feff88bf1a02064a82060630080005ee1000000003000000370e1a96feff88bf1a02064a82060630080005ee1100000003000000110e1a96feff88bf1a02064a82060630060005ee04000000030000000000c0bf8002047e281414100215040629161610021704062a181810021904062b1a1a10021b04062c1c1c10021d04062d1e1e10021f04062e202010022104062f2222100223040604050806048006ee00000002030000000000b0bf";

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
