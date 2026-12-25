// =============================================================================
// File: mx_activation_fp8_maximum.rs
// Description: The first half of the lossy W4A8 prototype's activation quantization: each token's largest magnitude over a part of its tiles (TF-P02-095 S14, default off). Source of record is mx_activation_fp8_maximum_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_mx_activation_fp8_maximum()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8800200f4180000f8c00500f41c0000f80000c7bf9f0002368500043202051a7e75008ebe0e020e7e170c0a7e05570a7e010080bfff0a0a10fcff7f3f070d0c7e060b0a1005430a7e050f0a7e06002cd7170a0202070d0c4c6a004ed4062f000217020e7e800e0e02060f0c4c81020e7e800e0e02050f0a4a0505307e0605327e0a840b84180b0c960b020e7e170c0a7e05570a7e010080bfff0a0a10fcff7f3f070d0c7e060b0a1005430a7e050f0a7e06002cd7170a0202070d0c4c6a004ed4062f000217020e7efdff88bf800e0e02060f0c4c81020e7e800e0e02050f0a4a0505167e190b0f96feff88bf0c0f0c80840206308302083080020a7e0d008ebefeff88bf0e0b09bf2800a2bf0c0e0f80feff88bf0f890f84feff88bf0f060c4a04c005ee08000000060000000000c0bf0000c1bf0817187e90101a320d171a7e050166d70c0b0202050166d70d0b02020917187e90121a320d171a7e050166d70c0b0202050166d70d0b02020a17187e90141a320d171a7e050166d70c0b0202050166d70d0b02020b17187e90161a320d171a7e050166d70c0b0202050166d70d0b02020e880e80d5ffa0bf82000c30000034d8060500000000c6bfc14e80beffff94bf0d8006bf3b00a1bf82020c3080020a7e0000d8d8060000070000c6bf050066d7070b02028000d8d8060000070000c6bf050066d7070b02020001d8d8060000070000c6bf050066d7070b02028001d8d8060000070000c6bf050066d7070b02020002d8d8060000070000c6bf050066d7070b02028002d8d8060000070000c6bf050066d7070b02020003d8d8060000070000c6bf050066d7070b02028003d8d8060000070000c6bf050066d7070b0202ff009cbe10325476ff009dbe98badcfe07005cd605397400050066d7070b02029002987c6a2090be7586118482020c30110c0c4a068006ee00008002060000001000febe0000c0bf0000c1bf0000b0bf";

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
