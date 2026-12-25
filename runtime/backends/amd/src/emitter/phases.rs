// =============================================================================
// File: phases.rs
// Description: The persistent program (TF-P02-140 stage 1, `kernel-forge`'s `phases`): one grid of resident workgroups walks a phase table, each phase a launched program's body called in place over that program's workgroups, a grid barrier where the launched plan waited. Source of record is phases_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_phases()
// =============================================================================

const PROGRAM_HEX: &str = "803600f4000000f8001a00f4080000f8801800f40c0000f87500debe0003707f000182be0202727f0302747f0005be7e5f865f850000c7bf8000e0be5ac064805b806582606809bfa600a2bf323300f4080000f80000c7bf4c00e3be4d00e1be61810dbf4b00a1bfc100febe0000c0bf0000c1bf0000c6bf0000c7bf7c000bee00000800000000000000c1bfc14e80beffff94bfb805987e4c8007bf3400a2bf8100febe8002027e8102047e5a400dee03001801010000000000c0bf0305987e6281cd804c4d4c914c624c808000cebe5a0005ee03000800010000000000c0bf03059a7e4d4ccd804d8004bf1f00a1bf4e814e804ebf4f8b4f8007bff4ffa2bfb9050c7eba050e7e832100f4100000f80000c7bf060005ee03000c00010000000000c0bf03059e7e4f8007bf0f00a2bf4eff0abf00000001e5ffa2bf600082befeff88bf0202067e068006ee00008c01010400000000c1bf8102067e068006ee00008c01010000000000c1bfc100febec14e80beffff94bf7cc00aee0000080000000000002004f4000000000000c0bf0000c7bf61904d8561800dbf0600a2bf5f625c965c5e5c80628369845fff5d96000c00000300a0bf5e00dcbe6200e9be8000ddbe5c4ddc806981cc805c4c5c8b5c6309bf3f00a2bfc100febe60ff4c96c000000068904d964c4d4c804cc04c805a4c00805b80018261820dbf0800a1bfb905007eba05027e61884c854cff4c8bff0000004c834c84004c008001800182b23500f4000000f861800dbf0800a2bfbf70013661830dbf1300a1bfc100febeb805987e4c850dbf2000a2bf0e00a0bfb803007e61ff4c93040004004c8006bf0900a2bfb8059a7e4d864d854d4c0abf0500a2bf8000febe0000c7bffff188bf5649e6be1100a0bfc100febe0000c7bffff188bf5649e6be61830dbf0b00a1bf8100febeb905007eba05027e802000f4100000f88002027e8102047e0000c7bf02400dee00000801010800005c695c80bfffa0bf60816080649064806580658258ffa0bf0000b0bf";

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
