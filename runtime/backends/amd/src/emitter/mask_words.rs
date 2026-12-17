// =============================================================================
// File: mask_words.rs
// Description: Closed gfx1201 drafter head mask (the words a draft never proposes, and a model's suppressed words, set to negative infinity where the logit is not a NaN); source of record is f32_mask_words_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_f32_mask_words()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8002200f4100000f80000c7bf75090a960003027eff020a7e000080ff0802987c7e6a7e8b1600a5bf82020430060005ee03000000020000000000c0bf0000c1bf0906987c6a208dbe0a06084a82080830040005ee06000000040000000000c0bf060d2e7c7e6a7e8b048006ee00008002040000000d00febea002024ae7ffa0bf0000c0bf0000c1bf0000b0bf";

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
