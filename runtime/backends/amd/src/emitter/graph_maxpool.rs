// =============================================================================
// File: graph_maxpool.rs
// Description: The tensor-graph program for MaxPool-11 by compare-and-select (TF-P02-080 S6), assembled; source of record is graph_maxpool_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_graph_maxpool()
// =============================================================================

const PROGRAM_HEX: &str = "008100f4000000f8004500f4400000f80000c7bf758818841800024a0802987c6a2099be5a00a5bf8102043002002dd7021b00000e04043203002cd7021900000107064c8104083004002dd7041f00001008083205002cd704170000020b0a4c06002cd705270000150c0c4e07002cd703290000160e0e4e090a1a9608002cd704350000ff02127e000080ff178007bf0100a1bf8002127e80009bbe1b0c144a0914987c6a209cbe1b00a5bf0b002cd70a1500000b11164a80009dbe1d0e184a0a18987c6a209ebe0f00a5bf0b191a4a821a1a30060005ee0e0000000d0000000000c0bf0000c1bf178007bf0500a2bf0e13287c091d12020e1d307c091d12020100a0bf091d12061e00febe1d811d801d120abfe9ffa2bf1c00febe1b811b801b110abfddffa2bf178007bf1400a1bf17021e7e107cfcd60f1f26041055227eff20203a00000080120013d61023ca0312232256126afcd6091f260412232610140013d610274a041423265610272456100037d612234e04090027d6101f260482020230048006ee00008004010000000000b0bf";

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
