// =============================================================================
// File: graph_add.rs
// Description: The tensor-graph program for Add-7 with broadcast and the F2 gather (TF-P02-080 S6), assembled; source of record is graph_add_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_graph_add()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8004300f4200000f80000c7bf758810841000024a0c02987c6a2091be7b00a5bf0103047e0f02067e8002087e0e8006bf3a00a2bf058a00f4000000f8058e00f4400000f8059200f4800000f8059600f4c00000f80000c7bf0e819280128312840e0093be1200fdbe284198be2a419abe2c419cbe2e419ebe81040a30feff88bf05002dd7053300021a0a0a3206002cd705310002020d0c4c0503047e1b800dbf0400a2bf07002cd706390002030f064a0800a0bf1c0c0e4a820e0e300a0005ee07000000070000000000c0bf0000c1bf030f064a1b810dbf0400a2bf07002cd7063b0002040f084a0800a0bf1d0c0e4a820e0e300a0005ee07000000070000000000c0bf0000c1bf040f084a1288928013819380138007bfd2ffa2bf82060630060005ee080000000300000082080830080005ee09000000040000000000c0bf0000c1bf0d810dbf0a00a2bf0d830dbf0a00a2bf0d840dbf1500a2bf0d850dbf0800a2bf0d860dbf0a00a2bf081310062200a0bf081310102000a0bf081310081e00a0bf091114108010287c081510021a00a0bf0813247c080001d58002a901040006ee00000004010000001700a0bf0a7cfcd6091322040a55167eff14143a000000800c0013d60a17ca030c1716560c6afcd6081322040c171a100e0013d60a1b32040e171a560a1b18560a0037d60c173604080027d60a13220482020230048006ee00000004010000000000b0bf";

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
