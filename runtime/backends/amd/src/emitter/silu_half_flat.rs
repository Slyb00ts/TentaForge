// =============================================================================
// File: silu_half_flat.rs
// Description: Closed gfx1201 single-token gated activation; source of record is silu_half_flat_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_silu_half_flat()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8000300f4200000f80000c7bf010046d675100104830204300c04987c7e6a7e8b5c00a5bf820406308104083006c005ee0a0000000300000006c005ee0e0000000310000008c005ee1e0000000300000008c005ee22000000031000000000c0bf120008d50a150002130008d50b150002140008d50c150002150008d50d150002160008d50e150002170008d50f150002180008d510150002190008d511150002124b247e134b267e144b287e154b2a7e164b2c7e174b2e7e184b307e194b327e0b2424060b2626060b2828060b2a2a060b2c2c060b2e2e060b3030060b3232061255247e1355267e1455287e15552a7e16552c7e17552e7e1855307e1955327e0a3d14100b3f16100c4118100d431a100e451c100f471e1010492010114b22100a2514100b2716100c2918100d2b1a100e2d1c100f2f1e1010312010113322100a15247e0c15267e0b15287e0d152a7e0e152c7e10152e7e0f15307e1115327e1a0011d7122702021b0011d7142b02021c0011d7162f02021d0011d718330202044007ee0000000d040000000000c0bf0000c1bf0000b0bf";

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
