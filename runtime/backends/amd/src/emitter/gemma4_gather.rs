// =============================================================================
// File: gemma4_gather.rs
// Description: Gemma 4's Q6_K table rows gathered by token (ADR-0016 amendment of 2026-12-02, slice 5), assembled from kernel-forge's gemma4 module.
// Example: Emitter::gfx1201().emit_gemma4_gather()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8002500f4200000f80000c7bf75820c84440300f4000000180bff0e96d20000000000c7bf0d150f850f0e0f960f150f848115168416c116810d16168b16ff1696d20000000f160f80ff151784d2000000750b1096108a1084870004329f000636040010d6000b090281080a36850a0a30050046d6020d150405070a4a060046d6020b0d04ff0c0c4a8000000084060e32070046d602071d04070046d604031d04ff0e0e4ac0000000810810328210103081081230820014301014144a800091be0d140abf0d00a2bfff02267e0000c07f048006ee000080090a000000ff14144a00040000feff88bf11811180feff88bf110b0abff6ffa2bf0000b0bffeff88bf11171296feff88bf120f1280feff88bf120a164a120c184a120e1a4a12021c7e060004ee0f0000000b000000060004ee100000000c000000064004ee110000000d000000068004ee120000000ed000000000c0bf081f1e328f1e1e3609212032832020360f0056d610093d04a01e1e4e0f0b1e7e110b227e1217247e12232610131f26100a262610048006ee000080090a000000ff14144a0004000011811180feff88bf110b0abfd4ffa2bf0000b0bf";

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
