// =============================================================================
// File: graph_resize_linear.rs
// Description: The tensor-graph program for the linear Resize-11 (profile version 8; ADR-0045 amendment of 2026-12-01), assembled; source of record is graph_resize_linear_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_graph_resize_linear()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8006300f4200000f80000c7bf758814841400024a0a02987c6a2095be5000a5bf8102043002002dd7021900020d04043203002cd7021700020107064c8104083004002dd7041f00021008083205002cd7041d0002020b0a4c04002cd704230002840a0a30840606301206064a080005ee0600000005000000080005ee0700000005040000080005ee0800000005080000080005ee09000000050c0000080005ee0a00000003000000080005ee0b00000003040000080005ee0c00000003080000080005ee0d000000030c00000000c0bf06090c4a07090e4a06151c4a821c1c30060005ee0e0000000e00000006171e4a821e1e30060005ee0f0000000f0000000715204a82202030060005ee10000000100000000717224a82222230060005ee11000000110000000000c0bf0e191c100f1b1e100e1f1c0610192010111b2210102320060e111c10101320100e211c0682020230048006ee00000007010000000000b0bf";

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
