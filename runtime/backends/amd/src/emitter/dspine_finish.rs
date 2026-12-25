// =============================================================================
// File: dspine_finish.rs
// Description: Closed gfx1201 DSpine bridge write into the residual; source of record is dspine_finish_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_dspine_finish()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f80000c7bf75008cbe0c0b0d8b0d8006bf2300a2bf0c820e84c40300f40000001c0000c7bf0c0a109610821084840002301002024a800091befeff88bf11821284feff88bf1202044a04c005ee040000000200000006c005ee08000000020000000000c0bf0000c1bf0f1008560f120a560f140c560f160e56044007ee000000020200000011ff118000040000feff88bf110a0abfe8ffa2bf0000c0bf0000c1bf0000b0bf";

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
