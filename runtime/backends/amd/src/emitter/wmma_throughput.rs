// =============================================================================
// File: wmma_throughput.rs
// Description: Closed gfx1201 INT8 WMMA issue-rate probe; source of record is asm/wmma_throughput_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_wmma_throughput()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f807fc89bf0003507e9f50523683522830064005ee0800000014000000084005ee0a000000140000008002607e8002627e8002647e8002667e8002687e80026a7e80026c7e80026e7e8002707e8002727e8002747e8002767e8002787e80027a7e80027c7e80027e7e8002807e8002827e8002847e8002867e8002887e80028a7e80028c7e80028e7e8002907e8002927e8002947e8002967e8002987e80029a7e80029c7e80029e7ef70389bf80008cbe304044cc0815c25c384044cc0815e25c404044cc0815025d484044cc0815225d0c810c800c0a0abff5ffa2bf3071604a3181624a3291644a84522a308050947c6a208dbe044007ee0000001815000000f70389bf0d00febe0000b0bf";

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
        _ => unreachable!(
            "closed WMMA throughput program contains only lowercase hexadecimal digits"
        ),
    }
}
