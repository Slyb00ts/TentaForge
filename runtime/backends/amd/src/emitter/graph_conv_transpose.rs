// =============================================================================
// File: graph_conv_transpose.rs
// Description: The tensor-graph program for ConvTranspose-11 (kernel equal to stride) (TF-P02-080, profile version 3), assembled; source of record is graph_conv_transpose_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_graph_conv_transpose()
// =============================================================================

const PROGRAM_HEX: &str = "008100f4000000f8008500f4400000f80000c7bf758824842400024a0c02987c6a20a5be8100a5bf8102043002002dd7022700021404043203002cd7022b00020107064c8104083004002dd7042d00021708083205002cd704310002020b0a4c81080c3006002dd7063300021a0c0c3207002cd706370002040f0e4c810a103008002dd7083900021d10103209002cd7083d00020513124c810614300a002dd70a3f0002201414320b002cd70a4300020317164c0c002cd7062300020d002cd7082500020c1b184a0c15184a821818300d002cd7073d00020d131a4a0d002cd70d4300020d171a4a821a1a300f8226841082278480021c7e0e00a8be28840abf2c00a2bf060005ee0f0000000c000000080005ee100000000d0000002618184a271a1a4a060005ee110000000c000000080005ee120000000d0000002618184a271a1a4a060005ee130000000c000000080005ee140000000d0000002618184a271a1a4a060005ee150000000c000000080005ee160000000d0000002618184a271a1a4a0000c0bf0000c1bf0f211e100e1f1c06112522100e231c06132926100e271c06152d2a100e2b1c062884a880d2ffa0bf288006bf0e00a2bf060005ee0f0000000c000000080005ee100000000d0000000000c0bf0000c1bf0f211e100e1f1c062618184a271a1a4a2881a880f0ffa0bf0d81298b298006bf0700a2bf820e1e300a0005ee100000000f0000000000c0bf0000c1bf0e211c0682020230048006ee00000007010000000000b0bf";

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
