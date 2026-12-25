// =============================================================================
// File: chain_ids.rs
// Description: A chained greedy step's prologue (ABI 44 group 41): each row's token id from the previous pass's pick word of its seat, and the pass's own selection page armed on the card. Source of record is chain_ids_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_chain_ids()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8004300f4200000f80000c7bf820002300c81908010000426820404300d00987c6a2091be060005ee03000000020000000000c0bfc1069a7c7e6a7e8b82060830080005ee05000000040000000000c0bf0f0a987c050001d5800aaa01048006ee0000800201000000feff88bf1100febe0e00987c6a2091bec1020c7e0a8006ee000000030100000084000e30ff0e0e4a0c0800000a8006ee0000000307000000feff88bf1100febe0000c0bf0000c1bf0000b0bf";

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
