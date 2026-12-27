// =============================================================================
// File: nano_head_kept.rs
// Description: Nano drafter's kept row machine code generated from nano_head_kept_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_nano_head_kept()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8004300f4200000f8002400f4300000f8758612848100acbe8100adbe0000c7bf028500f4000000240000c7bf14821384036900f4000000260000c7bf81150abf81802e98241806bf81802f982c2e2c8b2c2f2c8b2d2c2d8082150abf81802e98251906bf81802f982c2e2c8b2c2f2c8b2d2c2d8083150abf81802e98261a06bf81802f982c2e2c8b2c2f2c8b2d2c2d8084150abf81802e98271b06bf81802f982c2e2c8b2c2f2c8b2d2c2d8085150abf81802e98281c06bf81802f982c2e2c8b2c2f2c8b2d2c2d8086150abf81802e98291d06bf81802f982c2e2c8b2c2f2c8b2d2c2d8087150abf81802e982a1e06bf81802f982c2e2c8b2c2f2c8b2d2c2d80142d2e802e81ae80172d2f802f81af802f852f84046d00f40000005e162d3080308130803085318531843184309f328b3290b289313231803031b28075823384758512848100febe0000c7bf3302007e1202027e3002047e3102067e3202087e2e020a7e3402107e3502127e3602147e3702167e3802187e39021a7e3a021c7e3b021e7e0a8006ee00000001000000000c8006ee00008001000000000e8006ee0000000200000000108006ee0000800200000000084007ee0000000401000000084007ee00000006011000000000b0bf";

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
