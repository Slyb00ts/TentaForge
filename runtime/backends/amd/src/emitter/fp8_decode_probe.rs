// =============================================================================
// File: fp8_decode_probe.rs
// Description: Closed gfx1201 probe of v_cvt_pk_f32_fp8 in both op_sel positions; source of record is asm/fp8_decode_probe_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_fp8_decode_probe()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f80000c7bf83000230064005ee0200000001000000850014300000c0bf02dd087e0608eed502010102044007ee000000020a00000003dd087e0608eed503010102044007ee000000020a1000000000c1bf0000b0bf";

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
