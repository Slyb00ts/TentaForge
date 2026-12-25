// =============================================================================
// File: kv_append_batched_384.rs
// Description: The batched cache append over a row of 384 elements: one card's three key heads of a dense tensor-parallel group (ADR-0049 S24-7b). Source of record is kv_append_batched_384_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_kv_append_batched_384()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8000300f4200000f8400300f4240000f8002400f4280000f8004f00f4300000f80000c7bf750094be3f8006bf1700a2bf813e60846081e0807560618b753e1485613f0abf0100a2bf0000b0bf618761843c613c803d803d821e9000f4000000f81e9400f4400000f80000c6bf0000c7bf08400880094109820a420a800b430b8210441080114511820c460c80010046d6140e010482020430080005ee03000000020000000a0005ee040000000200000014ff8e96abaaaaaa0e810e850eff1596800100000c0e0e800e840f850f820f84880400f40000001e0e8f138b13ff1396800100000000c6bf0000c7bf12ff129600180000121312800d121280feff88bf15020a4e120a0a4a810a0a300000c0bf0000c1bf0315067e0415087e044006ee0000800105000000064006ee00000002050000000000c0bf0000c1bf0000b0bf";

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
