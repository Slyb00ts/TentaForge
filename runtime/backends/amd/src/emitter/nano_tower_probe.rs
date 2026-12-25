// =============================================================================
// File: nano_tower_probe.rs
// Description: NemoChonk Nano tower probe of the instructions the wave interpreter is held to machine code generated from nano_tower_probe_gfx1201_v1.s.
// Example: NanoTowerKernel::Probe.build(Emitter::gfx1201())
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8758508840800024aff02041650000000ff020616600000000000c7bf04c005ee080000000200000004c005ee0c0000000210000004c005ee100000000220000004c005ee140000000230000004c005ee180000000240000004c015ee1c000000020000000000c0bf104040cc0819421c200020cc1be5010a210020cc1be5690c220820cc1be5690c1a03467e230021cc18e501021a03487e240022cc19e5010225072ed618336a0426062ed618336a04185d4e7eff345036ffffff7f285d507e15007ed418ff010203020000290001d58002550015007ed419ff010203020000fff188bf2a0001d5800255008102567e8036947c0100a3bf8202567e064007ee0000000803000000064007ee0000000a03100000064007ee0000000e03200000064007ee0000001003300000064007ee0000001203400000064007ee00000014035000000000b0bf";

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
