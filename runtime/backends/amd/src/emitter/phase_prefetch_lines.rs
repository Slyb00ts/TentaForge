// =============================================================================
// File: phase_prefetch_lines.rs
// Description: `PrefetchLines` as a body the persistent program calls beside a tensor group's flag wait: never launched. Source of record is phase_prefetch_lines_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_phase_prefetch_lines()
// =============================================================================

const PROGRAM_HEX: &str = "0c0092bf803200f4000000f8001300f4080000f80000c7bf5c00cdbe4dff0396000100004c818280feff88bf0300024a8002044a0204042686040430c002064a0206062686060630ff02084a800000000208082686080830ff020a4ac0000000020a0a26860a0a304a0005ee06000000020000004a0005ee07000000030000004a0005ee08000000040000004a0005ee09000000050000000000c0bf664880be";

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
