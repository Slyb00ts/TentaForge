// =============================================================================
// File: graph_embedding.rs
// Description: The tensor-graph program for the embedding lookup (Gather-11 on axis 0, int64 indices; TF-P02-082, profile version 7), assembled; source of record is graph_embedding_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_graph_embedding()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8004300f4200000f80000c7bf758810841000024a0a02987c6a2091be2a00a5bf8102043002002dd7021900020d04043203002cd7021700020107064c83040830084005ee04000000040000000000c0bf120044d4800a0202066a00d7041d0002800a0e40040001d5040d4a00050001d5050f4a0012004ad4800a02020e08987c126a128b06002cd70417000206070c4afeff88bf060001d5800c4a00820c0c30060005ee07000000060000000000c0bf070001d5800e4a0082020230048006ee00008003010000000000b0bf";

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
