// =============================================================================
// File: tr_probe.rs
// Description: Closed gfx1201 transposed-load layout probe; source of record is tr_probe_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_tr_probe()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8000200f4100000f807fc89bf9f0002368402043283040430870206360305044a02002cd7080402008302063281060636830606300305044a8104043006c015ee040000000200000084021030f70389bf044007ee0000000208000000f70389bf0000b0bf";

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
