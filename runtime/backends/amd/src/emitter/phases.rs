// =============================================================================
// File: phases.rs
// Description: The persistent program (TF-P02-140 stage 1, `kernel-forge`'s `phases`): one grid of resident workgroups walks a phase table, each phase a launched program's body called in place over that program's workgroups, a grid barrier where the launched plan waited. Source of record is phases_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_phases()
// =============================================================================

const PROGRAM_HEX: &str = "803600f4000000f8001a00f4080000f8801800f40c0000f87500debe0003707f0002727f0102747f0005be7e5f865f850000c7bf8000e0be5ac064805b806582606809bfa200a2bfb22000f4080000f80000c7bf0200e3be0300e1be61810dbf4900a1bfc100febe0000c0bf0000c1bf0000c6bf0000c7bf7c000bee00000800000000000000c1bfc14e80beffff94bfb805047e028007bf3200a2bf8100febe8002027e8102047e5a400dee03001801010000000000c0bf0305047e628183800203029102620280800084be5a0005ee03000800010000000000c0bf0305067e03028380038004bf1d00a1bf0481048004bf058b058007bff4ffa2bfb9050c7eba050e7e832100f4100000f80000c7bf060005ee03000c00010000000000c0bf03050a7e058007bf0d00a2bf04ff0abf00000001e5ffa2bf6002067e068006ee00008c01010400000000c1bf8102067e068006ee00008c01010000000000c1bfc100febec14e80beffff94bf7cc00aee0000080000000000002004f4000000000000c0bf0000c7bf6190038561800dbf0600a2bf5f625c965c5e5c80628369845fff5d96000c00000300a0bf5e00dcbe6200e9be8000ddbe5c03dc80698182805c025c8b5c6309bf3d00a2bfc100febe60ff0296c0000000689003960203028002c002805a0200805b80018261820dbf0800a1bfb905007eba05027e6188028502ff028bff000000028302840002008001800182b23500f4000000f861800dbf0800a2bfbf70013661830dbf1200a1bfc100febeb805047e02850dbf1e00a2bf0d00a0bfb803007e61ff029304000400028006bf0800a2bfb805067e0386038503020abf0400a2bf8000febe0000c7bf5649e6be1000a0bfc100febe0000c7bf5649e6be61830dbf0b00a1bf8100febeb905007eba05027e802000f4100000f88002027e8102047e0000c7bf02400dee00000801010800005c695c80c1ffa0bf6081608064906480658065825cffa0bf0000b0bf";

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
