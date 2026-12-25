// =============================================================================
// File: w4a8_silu.rs
// Description: Closed gfx1201 wave32 program of the W4A8 int8 expert product (ADR-0050 amendment of 2026-11-12, definition version 1, TF-P02-138 F3a): the SiLU of an array, the gate-and-up program's SiLU text held to the definition by the census, bit-equal to tenta-w4a8's definition. Source of record is w4a8_silu_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_w4a8_silu()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8000200f4100000f80000c7bf758809840900024a0802987c6a208abe4700a5bf82020430060005ee03000000020000000000c0bfff0090be5d72313fff0091beb4ed753eff0092be338e643dff0093bebcbc133cff0094be64baf43aff060a103baab8bf05490c7e050d0e08080013d6140e4e00080013d6080f4a00080013d6080f4600080013d6080f4200080013d6080fca0306110c7e09001cd7080d0202ff0a267c00000043090001d509ffa9010000807fff0a287c000000c2fdff88bf090001d50901a901f21214060b7cfcd60a150e040b55187eff16163a000000800d0013d60b19ca030d1918560d6afcd603150e040d191c100f0013d60b1d36040f191c560b1d1a56fdff88bf0b0037d60d193a04040027d60b150e040409307cfdff88bf040001d504ffa9010000c07f048006ee00000002020000000000b0bf";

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
