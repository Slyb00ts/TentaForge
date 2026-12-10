// =============================================================================
// File: rotary_pairs_table.rs
// Description: Closed gfx1201 rotary over adjacent pairs at per-pair frequencies read from a table; source of record is rotary_pairs_table_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_rotary_pairs_table()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8004300f4200000f8004f00f4300000f80000c7bf750090be3f8006bf1300a2bf813e60846081e0807560618b753e1085613f0abf0100a2bf0000b0bf618761843c613c803d803d821e9000f4000000f81e9400f4400000f80000c6bf0000c7bf044004800541058209420980078111856a0049d4002300026a2092be3b00a5bf1002287e080c067e0357067e010080bfff060610fcff7f3f140d2a7e150706100343067e030f067e15002cd708060202142b2a4c6a004ed4151100020802287e8028280215292a4c8102287e802828020329064a0906064a030d087e83000a300e4005ee06000000050000000000c0bf0000c1bf040d1010140013d6040d22840841127e09291206090013d6040f26040941127e096b147e096d167e010080bf10061396810018301318184a82181830044005ee0e0000000c0000000000c0bf0e1720100f152210102320080e1524100f1726101227220604c006ee000000080c0000000000c0bf0000c1bf1200febe0000b0bf";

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
