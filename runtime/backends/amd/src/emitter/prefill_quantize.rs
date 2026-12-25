// =============================================================================
// File: prefill_quantize.rs
// Description: Closed gfx1201 batched prefill activation quantizer; source of record is asm/prefill_quantize_gfx1201_v1.s.
// Example: Emitter::gfx1201().emit_prefill_quantize()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f807fc89bf010046d67510010482020430060005ee0300000002000000850208329f020a36b0081616f70389bfff060c36ffffff7f030080bffa0c0c2c061101fffa0c0c2c061201fffa0c0c2c061401fffa0c0c2c061801ff030080bf0e0060d7061f0102060016d5061d0002030080bf0f0060d7063f0102fff188bf0f020c7eff020e7e0000fe42097cfcd6070f1a040955147eff12123a000000800c0013d60915ca030c1514560c6afcd6060f1a040c151a100e0013d6091b32040e151a56091b1856fdff88bf090037d60c153604080027d6090f1a04f2020e7e0a7cfcd608111e040a55187eff14143a000000800d0013d60a19ca030d1918560d6afcd607111e040d191c100f0013d60a1d36040f191c560a1d1a56fdff88bf0a0037d60d193a04090027d60a111e0480103a7cfdff88bf80121202031314100a47147e0a11147e0b0b184a040006ee000000050c1000000a0b1a7e030080bffa1a1a060d1101fffa1a1a060d1201fffa1a1a060d1401fffa1a1a060d1801ff030080bf100060d70d1f0102110060d70d3f010210021c7e11021e7e8002207e800a947c6a2092be048006ee000000040b000000048006ee000000070b040000048006ee000080070b080000048006ee000000080b0c00001200febef70389bf0000b0bf";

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
            "closed prefill quantize program contains only lowercase hexadecimal digits"
        ),
    }
}
