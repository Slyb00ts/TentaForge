// =============================================================================
// File: graph_where.rs
// Description: The tensor-graph program for Where-16 (TF-P02-082, profile version 6), assembled; source of record is graph_where_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_graph_where()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8004300f4200000f8002800f4300000f80000c7bf758810841000024a0c02987c6a2091be6100a5bf0103047e0f02067e8002087e8002127e0e8006bf4800a2bf058a00f4000000f8058e00f4400000f8059200f4800000f8059600f4c00000f80000c7bf0e819280128312840e0093be1200fdbe284198be2a419abe2c419cbe2e419ebe81040a30feff88bf05002dd7053300021a0a0a3206002cd705310002020d0c4c0503047e1b800dbf0400a2bf07002cd706390002030f064a0800a0bf1c0c0e4a820e0e300a0005ee07000000070000000000c0bf0000c1bf030f064a1b810dbf0400a2bf07002cd7063b0002040f084a0800a0bf1d0c0e4a820e0e300a0005ee07000000070000000000c0bf0000c1bf040f084a1b820dbf0400a2bf07002cd7063d0002090f124a0800a0bf1e0c0e4a820e0e300a0005ee07000000070000000000c0bf0000c1bf090f124a1288928013819380138007bfc4ffa2bf060004ee080000000300000082080830080005ee0a0000000400000082121230200005ee0b000000090000000000c0bf0000c1bf80109a7c0b15100282020230048006ee00000004010000000000b0bf";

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
