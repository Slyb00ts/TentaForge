// =============================================================================
// File: exchange_flags.rs
// Description: The tensor group's in-kernel handoff: one lane raises this card's count on every peer and waits until every peer has raised its own into this card's uncached flags, bounded by the real-time clock. Source of record is exchange_flags_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_exchange_flags()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8002200f4100000f80000c7bf08800dbf2f00a1bf0405118c118006bf2c00a2bf7c000bee00000c00000000000000c1bf7e0090be8100febe8002007e040005ee01000c0000140000040005ee02000c00001800000000c0bf0105247e0205267e13811580158615841502067e0602087e800094be141209bf1300a2bf141306bf0f00a2bf1483158415ff1580400800001502027e044005ee01000c00010000000000c0bf01052c7e02052e7e1604168017051782168006ee00000c020300000014811480ebffa0bf0000c1bf1000febe08810dbf5e00a1bf0405118c118006bf5b00a2bf7e0090be8100febe8002007e040005ee01000c0000080000040005ee02000c0000140000040005ee03000c00001800000000c0bf0105227e118007bf4700a2bf0205247e0305267e834d96be0000c7bf1609168017801782800094be141209bf3e00a2bf141306bf2c00a2bf14811180118611841102087e800095be040005ee01000c00040000000000c0bf0105227e11069180118003bf2000a2bf1581158015bf118b118007bf1400a2bf1483118411ff1180400800001102027e044005ee01000c00010000000000c0bf0105307e0205327e1804188019051982180005ee01000c00000800000000c0bf0105227e118007bf820091be0a00a2bf834d98be0000c7bf1618988017199982810091be0400a2bf010083bfd8ffa0bf14811480ceffa0bf0602027e1402047e048006ee00008c00000c0000048006ee00000c01001000000000c1bf1102027e048006ee00008c00000800000000c1bf7cc00aee00000c00000000001000febe0000b0bf";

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
