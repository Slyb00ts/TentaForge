// =============================================================================
// File: fp8_probe.rs
// Description: Closed gfx1201 eight-bit float convert probe; source of record is fp8_probe_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_fp8_probe()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8000200f4100000f807fc89bf9f0002360885098580008abe830204308202063008820b840b06104a064005ee040000000200000080020c7e80020e7ef70389bf060069d7040b020207006ad7040b0202048006ee0000000303000000048006ee0000800308000000f70389bfff04044a00010000ff06064a80000000ff10104a800000000a810a80feff88bf0a090abfe5ffa2bf0000b0bf";

pub(super) fn program() -> Vec<u8> {
    PROGRAM_HEX
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| (hex_nibble(pair[0]) << 4) | hex_nibble(pair[1]))
        .collect()
}

const fn hex_nibble(byte: u8) -> u8 {
    match byte {
        b'0'..=b'9' => byte - b'0',
        b'a'..=b'f' => byte - b'a' + 10,
        _ => 0,
    }
}
