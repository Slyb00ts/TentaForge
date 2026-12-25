// =============================================================================
// File: graph_conv_patches.rs
// Description: The tensor-graph program for the patch matrix of a group-one Conv-11, read by the tiled product (the YOLOX lowering of TF-P02-080), assembled; source of record is graph_conv_patches_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_graph_conv_patches()
// =============================================================================

const PROGRAM_HEX: &str = "008100f4000000f8008500f4400000f8002900f4800000f8003900f4880000f80000c7bf75812684261da696261e2685261c27967527a780268128842820a89628212885281f29962629a98028812a842a23aa962a242a850d0e2f962a0c2d962d292d802d2f309630823084063006800780078218193596121331962d313096303530963082308404300480058005823582378427883b843b00024a3502987c6a20e2be3100a5bf8102043002002dd7023500021b04043203002cd7023300020107064c04002cd7022900021608084e05002cd7032b0002170a0a4e820236308000ddbe5d646696feff88bf66082c4a5f004cd40d2c020217002cd7161d00028000debe5e656796feff88bf670a304a0e30987c6a5f618b8002347e6120e0be0500a5bf1731324a82323230060005ee1a000000190000006000febe0000c0bf048006ee0000000d1b00000004370480058005825e815e805e130abfe9ffa2bf5d815d805d120abfdeffa2bf0000b0bf";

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
