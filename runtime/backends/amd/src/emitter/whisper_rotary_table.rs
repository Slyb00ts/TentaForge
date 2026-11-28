// =============================================================================
// File: whisper_rotary_table.rs
// Description: The program for the vision tower's rotary by a per-row cosine and sine table on half-precision heads padded to 80 (ADR-0065), assembled; source of record is whisper_rotary_table_gfx1201_v1.s, written by kernel-forge.
// Example: Emitter::gfx1201().emit_whisper_rotary_table()
// =============================================================================

const PROGRAM_HEX: &str = "004100f4000000f8004200f4100000f80000c7bf75009cbe1c02087e090c047e0257047e010080bfff040410fcff7f3f040d067e030504100243047e020f047e03002cd7090402000407064c6a004ed4031300000902087e800808020309064c8102087e800808020209044a0205187e03051a7e0c0809bf3d00a2bf0c0a0e960dff0f96500000000e0f0e800e810e84040e0480058005820cff0e9620010000060e0680078007829200987c6a2090be2f00a5bf8200023083000a30040005ee0600000001000000040005ee0700000001480000064005ee0800000005000000064005ee0a000000059000000000c0bf0617187e900c0c3206171a7e07171c7e900e0e3207171e7e0e152010100013d60c1142840c152410120013d60e114a041015207e1215247e0f172210110013d60d1346840d172610130013d60f134e041115227e1315267e060011d710230200070011d712270200048006ee0000000301000000048006ee00008003014800000000b0bf";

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
