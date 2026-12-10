// =============================================================================
// File: rotary_batched_heads.rs
// Description: The batched rotary over tokens of any number of heads of 128, the token found by a division (ADR-0049 S24-7b: three key heads of a dense tensor-parallel group's card). Source of record is rotary_batched_heads_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_rotary_batched_heads()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8000300f4200000f80000c7bf010046d6751001048302043086021a320d031e7e0c0c067e0357067e010080bfff060610fcff7f3f0f0d1c7e0e0706100343067e030f067e0e002cd70c0602020f1d1c4c6a004ed40e1900020c021e7e801e1e020e1f1c4c81021e7e801e1e02031f064a86060630bf0218360c07064a82060630064005ee0400000002000000080005ee06000000030000000a0005ee07000000030000000000c0bf040d1010050f141008151008040f1210050d16100917120604c006ee00000004020000000000c0bf0000c1bf0000b0bf";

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
