// =============================================================================
// File: rms_rows_sigmoid.rs
// Description: The rows RMS normalization whose gate is the logistic alone (Qwen4-35B-A3B's recurrence output gate). Source of record is rms_rows_sigmoid_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_rms_rows_sigmoid()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8002300f4200000f8004600f4280000f8802800f4400000f80000c7bf85000e320705787e0a873d853d813e85883e3f853c3e40853d81c1803c41418b3f750e960e400e800e0a0f960e181c96191c1c80188006bf0f1c1c989f001036418542844210024a820202308002047e1c02084a8208083006c005ee10000000040000000000c0bf10210456112304561225045613270456fa040406021101fffa040406021201fffa040406021401fffa040406021801ff120060d7021f010212020c7e020d0406120060d7023f0102820e1230fff188bf1202147e8010947c6a2091be000034d8090a00001100febe0000c6bfc14e80beffff94bf403e4384feff88bf43824384feff88bf4302167e8002187e0000d8d80b00000d0000c6bf0c1b18063e8006bf0400a2bf0400d8d80b00000d0000c6bf0c1b18060d1818100c1818060c67187e0c551c7e228010bf808121980f02304a8230303006c005ee1000000004000000f202287ef2022a7ef2022c7ef2022e7e088010bf0400a2bf82021e3008c005ee140000000f0000000000c0bf0000c1bf0e212010142120100e232210152322100e252410162524100e27261017272610218006bf1c00a2bf22c005ee20000000040000000000c0bfff4048103baab8bfff424a103baab8bfff444c103baab8bfff464e103baab8bf244b487e254b4a7e264b4c7e274b4e7ef2484806f24a4a06f24c4c06f24e4e062455487e25554a7e26554c7e27554e7e24212010252322102625241027272610044007ee00000008180000000000c0bf0000c1bf0000b0bf";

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
