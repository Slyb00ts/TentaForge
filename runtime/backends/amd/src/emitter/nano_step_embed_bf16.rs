// =============================================================================
// File: nano_step_embed_bf16.rs
// Description: Nano token embeddings from BF16 rows, machine code generated from nano_step_embed_bf16_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_nano_step_embed_bf16()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8ff000036ff00000075ff8c96565555150c8c0d96750d8d800c820e840000c7bfc20300f40000001c0cff1096003000000d8a118410111080820002301002024a0dff1196000200000000c7bf0f0a92960f0a1396feff88bf1311138012801282061306800712078281000830068004ee06000000040000000000c0bf900c0c30088006ee00000003010000000000b0bf";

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
