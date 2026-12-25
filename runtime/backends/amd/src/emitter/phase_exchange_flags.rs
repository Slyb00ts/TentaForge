// =============================================================================
// File: phase_exchange_flags.rs
// Description: `ExchangeFlags` as a body the persistent program calls: never launched. Source of record is phase_exchange_flags_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_phase_exchange_flags()
// =============================================================================

const PROGRAM_HEX: &str = "0c0092bf004100f4000000f8003400f4100000f80000c7bf50800dbf3500a1bf0405028cfeff88bf028006bf3100a2bf7c000bee00000c00000000000000c1bf7e00cfbe8100febe8002007e040005ee01000c0000140000040005ee02000c00001800000000c0bf0105a47e02059c7e4e810880feff88bf08860884feff88bf0802067e0602087e800083befeff88bf035209bf1500a2bf034e06bf1100a2bf03830884feff88bf08ff088040080000feff88bf0802027e044005ee01000c00010000000000c0bf0105947e0205967e4a044a804b054b824a8006ee00000c020300000003810380e8ffa0bf0000c1bf4f00febe50810dbf6800a1bf0405028cfeff88bf028006bf6400a2bf7e00cfbe8100febe8002007e040005ee01000c0000080000040005ee02000c0000140000040005ee03000c00001800000000c0bf0105047e028007bf5000a2bf0205a47e03059c7e834dcabe0000c7bf4a514a804b804b82800083befeff88bf035209bf4600a2bf034e06bf3300a2bf03810280feff88bf02860284feff88bf0202087e800088be040005ee01000c00040000000000c0bf0105047e02068280feff88bf028003bf2400a2bf08810880feff88bf08bf028bfeff88bf028007bf1600a2bf03830284feff88bf02ff028040080000feff88bf0202027e044005ee01000c00010000000000c0bf0105987e02059a7e4c044c804d054d824c0005ee01000c00000800000000c0bf0105047e028007bf820082be0a00a2bf834dccbe0000c7bf4a4ccc804b4dcd82810082be0400a2bf010083bfd3ffa0bf03810380c6ffa0bf0602027e0302047e048006ee00008c00000c0000048006ee00000c01001000000000c1bffeff88bf0202027e048006ee00008c00000800000000c1bf7cc00aee00000c00000000004f00febefff188bf664880be";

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
