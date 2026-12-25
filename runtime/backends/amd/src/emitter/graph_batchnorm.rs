// =============================================================================
// File: graph_batchnorm.rs
// Description: The tensor-graph program for BatchNormalization-9 (inference) (TF-P02-080, profile version 3), assembled; source of record is graph_batchnorm_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_graph_batchnorm()
// =============================================================================

const PROGRAM_HEX: &str = "008100f4000000f8004500f4400000f80000c7bf758818841800024a1002987c6a2099be5600a5bf8102043002002dd702230002120404328104063003002dd7032900021506063203002cd7032700020207044c8202083082040a30060005ee06000000040000000c0005ee07000000050000000e0005ee0800000005000000080005ee09000000050000000a0005ee0a000000050000000000c0bf060f0c0816101006ff10287c0000800f6a009abeff1016100000804f081710020867167e010080bfc116184a0e0013d60c17222481161a4a0f0013d60d172224801c2c7cfdff88bf0b191602801e227cfdff88bf0b1b1602ff161810000080371a00eabefeff88bf0b191602ff02187e600200000819fc7cfdff88bf0b1110020b7cfcd608111a040b55187eff16163a000000800d0013d60b19ca030d1918560d6afcd606111a040d191c100f0013d60b1d36040f191c560b1d1a56fdff88bf0b0037d60d193a04060027d60b111a0406130c1006150c06048006ee00000003040000000000b0bf";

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
