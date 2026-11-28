// =============================================================================
// File: dflash_conv.rs
// Description: Closed gfx1201 DFlash drafter two-tap convolution with per-token deltas; source of record is dflash_conv_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_dflash_conv()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8004300f4200000f8002400f4300000f80000c7bf75009cbe1c0c1296128212840c821484121493801c0f158b1c0d1696168216840e82178480009abe0003027e820204301204064a060005ee040000000300000080020a7e158006bf0400a2bf13040c4a060005ee050000000600000083020e30084005ee080000000700000010021432821414301614144a0a0005ee0b0000000a0000001714184a0a0005ee0d0000000c0000000000c0bf081b10060917120609091c10080b1c56048006ee0000000703000000ff02024a000100001a811a801a110abfd9ffa2bf0000c1bf0000b0bf";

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
