// =============================================================================
// File: graph_row_pick.rs
// Description: The tensor-graph program for ArgMax-11 and ReduceMax-11 over the last axis (TF-P02-104, profile version 7 amendment of 2026-11-04), assembled; source of record is graph_row_pick_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_graph_row_pick()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8004200f4100000f80000c7bf850002320105187e75830d840c0d0c800c0809bf5600a2bf9f0002360c090e960e820e84060e108007801182ff02067e000080ffc102047e800094be1402084a0908987c6a2095be82080830100005ee05000000040000000000c0bf0000c1bf82080c320507287c1a004ad4c10402021b0016d4050702021a1b1a8bfeff88bf1a6a1a8cfeff88bf030001d5030b6a00020001d5020d6a00feff88bf1500febe14a01480feff88bf14090abfe3ffa2bf160060d703010102170060d702010102810098be190060d7033100021c0060d702310002fff188bf1a0014d4192c00021b0012d4192c00021a8007bf81801d981b8007bf81801e981c170abf81801f981e1f1e8b1d1e1d8c1d8007bf191616981c17179818811880feff88bf18a00abfe8ffa2bf0a8006bf0700a2bf0c820e840e020e7e1602107e048006ee00000004070000000a00a0bf0c830e840e020e7e1702107e8002127e048006ee0000000407000000048006ee00008004070400000000b0bf";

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
