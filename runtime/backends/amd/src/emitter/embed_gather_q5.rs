// =============================================================================
// File: embed_gather_q5.rs
// Description: The embedding lookup over a resident Q5_K table. Source of record is embed_gather_q5_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_embed_gather_q5()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8002200f4100000f8000300f4200000f80000c7bf75008dbe0d820e840e02027e080005ee02000000010000000cff0f96001600000c8a10840d101196820006301106064a850008329f000e3682080a3281080c32850c0c30060f0c4ab00c0c4a8108103682101030900e124a8408144a8808164a830818368418184a0000c0bf85041c32feff88bf0e002cd70f1c02029f041e36ff1e1e16b00000000e1f1c4a800092be0e0d1a4a060004ee100000000d0000000e131a4a060004ee110000000d0000000e151a4a060004ee120000000d0000000e171a4a060004ee130000000d0000000e191a4a060004ee140000000d000000068004ee150000000e000000068004ee160000000e0200000000c0bf0000c1bf082120328f2020360423223281222236100056d611094104bf242e36bf26303686283232843232308f263436193532388426343286243632843636301a373438192f324c19002cd70533020217332e4a1a31344c1a002cd7053502021835304a170d2e7e180d307e100d207e15172a7e16172c7e152f2a1015212a1016312c10152d2a08048006ee0000800a03000000ff1c1c4a00160000ff06064a0004000012811280120c0abfb9ffa2bf0000c0bf0000c1bf0000b0bf";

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
