// =============================================================================
// File: fp4_probe.rs
// Description: Closed gfx1201 four-bit float unpack probe; source of record is fp4_probe_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_fp4_probe()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8000200f4100000f807fc89bf9f0002360885098580008abe8202043085020630060005ee0400000002000000f70389bf80008bbe0303127e8f080a36880a0c368c0c0c30810a0e32830e0e36810a10368e0e144a8a1414300a0056d608132904061514388b1016300b002cd78716020206171638800e947cfdff88bf0a1714020a17147e048006ee0000000509000000840808328412124a0b810b800b880abfe5ffa2bff70389bfff04044a80000000ff06064a000400000a810a800a090abfd7ffa2bf0000b0bf";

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
