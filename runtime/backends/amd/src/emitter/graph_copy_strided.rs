// =============================================================================
// File: graph_copy_strided.rs
// Description: The tensor-graph program for the strided copy and the F3 port copy (TF-P02-080 S6), assembled; source of record is graph_copy_strided_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_graph_copy_strided()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8004300f4200000f80000c7bf758810841000024a0c02987c6a2091be8000a5bf0103047e0f02067e8002087e0e8006bf3a00a2bf058a00f4000000f8058e00f4400000f8059200f4800000f8059600f4c00000f80000c7bf0e819280128312840e0093be1200fdbe284198be2a419abe2c419cbe2e419ebe81040a30feff88bf05002dd7053300021a0a0a3206002cd705310002020d0c4c0503047e1b800dbf0400a2bf07002cd706390002030f064a0800a0bf1c0c0e4a820e0e300a0005ee07000000070000000000c0bf0000c1bf030f064a1b810dbf0400a2bf07002cd7063b0002040f084a0800a0bf1d0c0e4a820e0e300a0005ee07000000070000000000c0bf0000c1bf040f084a1288928013819380138007bfd2ffa2bf82060630060005ee08000000030000000000c0bf0000c1bf0d800dbf2c00a1bfff10143a00000080ff02167e00008043ff14227c000080430a171402ff02167e000080c3ff14287c000080c3fdff88bf0a171402ff14163600f0ffff0a171808ff161a1000a0b83fff181c1096b2a339ff181c5600a0b83fff161c5696b2a3390d471e7e0d1f1a080d1d1a060d4b207e010080bf0f111e7e10001cd7101f0202f22022061155247e010080bf0a0013d61125ca23080013d60a254a048002147eff20247c0000807ffdff88bf081510020d870dbf0400a1bf0802147e80089a7cfdff88bf081510020d820dbf0100a1bf0403027e82020230048006ee00000004010000000000b0bf";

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
