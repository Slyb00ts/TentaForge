// =============================================================================
// File: mlx_affine_gather.rs
// Description: The embedding gather over an MLX affine resident table (TF-P02-079, ADR-0016 amendment of 2026-10-07); source of record is mlx_affine_gather_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_mlx_affine_gather()
// =============================================================================

const PROGRAM_HEX: &str = "006100f4000000f8000300f4200000f80000c7bf75008dbe0d820e840e02027e080005ee0200000001000000a00c0f850b841084feff88bf0f101080108511840a1118960a8913840d131396820006301306064a8300083281080a3681080c3287000e36830a1030080d104a83101030080f104a08002cd70b1002020f8314841410104a85101232821212309f1014360b14164aa016927c8402187e801818020919184a810b1584feff88bf15c115810c85168016001a32831a1a300000c0bf85041c320e002cd7181c02029f041e360f002cd7101e02020e1f1c4a0e13204a0e19224a0e1b244a800097be060005ee1300000010000000060005ee1400000011000000064005ee15000000120000000000c0bf0000c1bf170016d614272a04feff88bf152e2e36170d2e7e170013d6152f5a04048006ee0000800b030000001120204a1122224a1124244aff06064a0002000017811780feff88bf170a0abfe2ffa2bf0000c0bf0000c1bf0000b0bf";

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
