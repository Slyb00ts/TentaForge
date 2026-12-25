// =============================================================================
// File: exchange_flags.rs
// Description: The tensor group's in-kernel handoff: one lane raises this card's count on every peer and waits until every peer has raised its own into this card's uncached flags, bounded by the real-time clock. Source of record is exchange_flags_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_exchange_flags()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8002200f4100000f80000c7bf08800dbf3200a1bf0405118c118006bf2f00a2bf7c000bee00000c00000000000000c1bf7e0090be8100febe8002007e040005ee01000c0000140000040005ee02000c00001800000000c0bf0105247e0205267e13811580158615841502067e0602087e800094befeff88bf141209bf1500a2bf141306bf1100a2bf14831584feff88bf15ff158040080000feff88bf1502027e044005ee01000c00010000000000c0bf01052c7e02052e7e1604168017051782168006ee00000c020300000014811480e8ffa0bf0000c1bf1000febe08810dbf6700a1bf0405118c118006bf6400a2bf7e0090be8100febe8002007e040005ee01000c0000080000040005ee02000c0000140000040005ee03000c00001800000000c0bf0105227e118007bf5000a2bf0205247e0305267e834d96be0000c7bf1609168017801782800094befeff88bf141209bf4600a2bf141306bf3300a2bf14811180feff88bf11861184feff88bf1102087e800095be040005ee01000c00040000000000c0bf0105227e11069180feff88bf118003bf2400a2bf15811580feff88bf15bf118bfeff88bf118007bf1600a2bf14831184feff88bf11ff118040080000feff88bf1102027e044005ee01000c00010000000000c0bf0105307e0205327e1804188019051982180005ee01000c00000800000000c0bf0105227e118007bf820091be0a00a2bf834d98be0000c7bf1618988017199982810091be0400a2bf010083bfd3ffa0bf14811480c6ffa0bf0602027e1402047e048006ee00008c00000c0000048006ee00000c01001000000000c1bffeff88bf1102027e048006ee00008c00000800000000c1bf7cc00aee00000c00000000001000febe0000b0bf";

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
