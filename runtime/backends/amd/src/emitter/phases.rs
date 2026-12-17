// =============================================================================
// File: phases.rs
// Description: The persistent program (TF-P02-140 stage 1, `kernel-forge`'s `phases`): one grid of resident workgroups walks a phase table, each phase a launched program's body called in place over that program's workgroups, a grid barrier where the launched plan waited. Source of record is phases_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_phases()
// =============================================================================

const PROGRAM_HEX: &str = "803600f4000000f8001a00f4080000f8801800f40c0000f87500debe0003707f0002727f0102747f0005be7e5f865f850000c7bf8000e0be5ac064805b806582606809bf6400a2bfb22000f4080000f80000c7bf0200e3be0300e1be61810dbf2b00a1bfc100febe0000c0bf0000c1bf0000c6bf0000c7bf7c000bee00000800000000000000c1bfc14e80beffff94bfb805047e028007bf1400a2bf8100febe8002027e8102047e5a400dee03001801010000000000c0bf0305047e6281838002030291026202805a0005ee03000800010000000000c0bf0305067e03028380038004bff8ffa2bfc100febec14e80beffff94bf7cc00aee0000080000000000002004f4000000000000c0bf0000c7bf6190038561800dbf0600a2bf5f625c965c5e5c80628369845fff5d96000c00000300a0bf5e00dcbe6200e9be8000ddbe5c03dc80698182805c025c8b5c6309bf1d00a2bf60ff0296c0000000689003960203028002c002805a0200805b80018261820dbf0800a1bfb905007eba05027e6188028502ff028bff000000028302840002008001800182b23500f4000000f861800dbf0200a2bfbf7001360100a0bfb803007ec100febe0000c7bf5649e6be5c695c80e1ffa0bf6081608064906480658065829affa0bf0000b0bf";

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
