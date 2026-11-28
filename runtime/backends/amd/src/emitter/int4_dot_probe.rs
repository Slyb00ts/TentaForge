// =============================================================================
// File: int4_dot_probe.rs
// Description: Closed gfx1201 INT4 key dot product probe; source of record is int4_dot_probe_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_int4_dot_probe()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8002200f4100000f8800200f4180000f80000c7bf83000230840004308100063281060630ff06064a0002000082000830064005ee080000000100000008c005ee0c00000002000000068004ee1700000003000000ff022c7e010101010000c0bfff10103a88888888ff12123a88888888ff1020360f0f0f0f84102232ff2222360f0f0f0fff1224360f0f0f0f84122632ff2626360f0f0f0f8002287e144016cc0c21523c144016cc0d23523c144016cc0e25523c144016cc0f27523c80022a7e154016cc0c2d563c154016cc0d2d563c154016cc0e2d563c154016cc0f2d563c832a2a30142b284c140b327e1717307e193132100a323210048006ee0000800c040000000000c1bf0000b0bf";

pub(super) fn program() -> Vec<u8> {
    PROGRAM_HEX
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| (hex_nibble(pair[0]) << 4) | hex_nibble(pair[1]))
        .collect()
}

const fn hex_nibble(byte: u8) -> u8 {
    match byte {
        b'0'..=b'9' => byte - b'0',
        b'a'..=b'f' => byte - b'a' + 10,
        _ => 0,
    }
}
