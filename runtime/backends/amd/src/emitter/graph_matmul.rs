// =============================================================================
// File: graph_matmul.rs
// Description: The tensor-graph program for MatMul-9 (TF-P02-080, profile version 4), assembled; source of record is graph_matmul_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_graph_matmul()
// =============================================================================

const PROGRAM_HEX: &str = "008100f4000000f8006500f4400000f80000c7bf75881c841c00024a0a02987c6a209dbe6a00a5bf8102043002002dd7021900020d04043203002cd7021700020107064c8104083004002dd7041f00021008083205002cd7041d0002020b0a4c81080c3006002dd706250002130c0c3207002cd706230002040f0e4c08002cd7062b00020b002cd7072d00020817104a0b002cd7052900020817104a8210103009002cd7062f00020b002cd7073100020917124a0907124a821212300b8219848002147e14009abe1a840abf2b00a2bf060005ee0b00000008000000060005ee0c00000008040000060005ee0d00000008080000060005ee0e000000080c00000903287efeff88bf19282a4a192a2c4a192c2e4a080005ee0f00000014000000080005ee1000000015000000080005ee1100000016000000080005ee1200000017000000192e124a0000c0bf0000c1bf0b1f26100a2714060c2126100a2714060d2326100a2714060e2526100a2714069010104a1a849a80d3ffa0bf1a8006bf0f00a2bf060005ee0b00000008000000080005ee0f000000090000000000c0bf0000c1bf0b1f26100a2714068410104afeff88bf1912124a1a819a80efffa0bf82020230048006ee00000005010000000000b0bf";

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
