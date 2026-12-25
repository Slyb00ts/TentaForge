// =============================================================================
// File: gemma4_soft_cap.rs
// Description: Gemma 4's final logit soft-cap of a sampled row (ABI 71, ADR-0016 amendment of 2026-12-02 decision 8), assembled; source of record is gemma4_soft_cap_gfx1201_v2.s, written by kernel-forge's graph_transcend module.
// Example: Emitter::gfx1201().emit_gemma4_soft_cap()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f80000c7bf75880c840c00024a0602987c6a208dbe8900a5bf82020430040005ee03000000020000000000c0bf07020a7e1e7cfcd6050b0e041e553e7eff3c3c3a00000080200013d61e3fca03203f3e56206afcd6030b0e04203f4210220013d61e438204223f42561e4340561e0037d6203f8604060027d61e0b0e04ff0c0e36ffffff7f070f1010ff02127e690f163b09111210ff121206a2a808bc09111210ff1212069752b23c09111210ff1212063c045dbd09111210ff1212067488083e09111210ff121206abaaaabe071114100a13141007151406ff0e267c0000203f6a208ebe3a00a5bf070f1606ff1618103baab83fff1818060000404bff18180a0000404bff181a100072313f0b1b1c08ff181a108ebebf350e1b1c080e1d1e10ff02207ef51bb63a101d2010ff2020067e05093c101d2010ff202006f5aa2a3d101d2010ff2020066faa2a3e101d2010f02020060f211e100e1f1e06f21e1e060c11207eff20204a7f000000972020300f211e10f21e1e06f402227e1e7cfcd60f1f46041e553e7eff3c3c3a00000080200013d61e3fca03203f3e56206afcd6111f4604203f4210220013d61e438204223f42561e434056fdff88bf1e0037d6203f8604120027d61e1f4604f22424080e00febeff0e287c0000203ffdff88bf12152602ff0e287c00008039fdff88bf130f2602f202287eff0e267c00001841fdff88bf13292602ff0c2a3600000080132b263807262610ff062c36ffffff7fff2c987c0000807ffdff88bf03270602048006ee00008001020000000000b0bf";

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
