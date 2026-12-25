// =============================================================================
// File: embed_gather.rs
// Description: x; source of record is embed_gather_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_embed_gather()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8000300f4200000f8400300f4240000f807fc89bf7502027e82020430080005ee03000000020000000c880f8404002cd70f0202020009084a8208083085000c329f000e36810c1032851010300711104a9010104a830c24368324263086262e4a8426324af70389bf05002cd70d06020280008ebe06c005ee0a00000005000000080b1c4a060004ee0f0000000e000000f70389bf0a17207e901422321117227e140010d60b271a02150010d60c271a02160010d60d271202180010d60b2f0a02160056d6180959041a0010d60d3312021b0010d60c2f0a021a0056d61b096904840c967cfdff88bf142d280215352a02140d287e150d2a7e10292810112b2a10810c3836841e3a328f1e3c368038947cfdff88bf1d3d1e020f0d1e7e0f0013d6141f5684048006ee0000800704000000ff0a0a4a90000000ff08084a00040000feff88bf0e810e80feff88bf0e0c0abfc8ffa2bff70389bf0000b0bf";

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
