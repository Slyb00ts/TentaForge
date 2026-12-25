// =============================================================================
// File: muse_glimmer_gate.rs
// Description: Muse Glimmer 1.5 30B's gates (ADR-0016 amendment of 2026-12-19, kind 18): the attention output's sigmoid gate and the feed-forward's SiLU gate. Source of record is muse_glimmer_gate_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_muse_glimmer_gate()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8004300f4200000f8000400f4300000f80000c7bf750091be108006bf0100a2bf75109196110f129675129280128812841200024a110c1396feff88bf1302044a82040430110d1396feff88bf1302064a82060630110e1396feff88bf1302084a82080830060005ee0500000002000000080005ee06000000030000000000c0bfff0a0e103baab8bf074b0e7ef20e1006f2020e7e0a7cfcd608111e040a55167eff14143a000000800c0013d60a17ca030c1716560c6afcd607111e040c171a100e0013d60a1b32040e171a560a1b18560a0037d60c173604090027d60a111e040b8106bf0200a2bf06130a100200a0bf05130a10050d0a10048006ee00008002040000000000b0bf";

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
