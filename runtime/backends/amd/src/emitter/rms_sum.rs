// =============================================================================
// File: rms_sum.rs
// Description: Closed gfx1201 fused RMS and Q8_1 quantization that reads the row once, keeps it in registers through a single-barrier DPP reduction and divides for eight blocks at a time; source of record is asm/rms_q8_fused_gfx1201_v7.s.
// Example: Emitter::gfx1201().emit_rms_sum()
// =============================================================================

const ACCEPTED_PROGRAM_HEX: &str = "006100f4000000f8002300f4200000f8002500f4280000f807fc89bf82000230060005ee2400000001000000060005ee2500000001000800060005ee2600000001001000060005ee2700000001001800060005ee2800000001002000060005ee2900000001002800060005ee2a00000001003000060005ee2b00000001003800080005ee1c00000001000000080005ee1d00000001000800080005ee1e00000001001000080005ee1f00000001001800080005ee2000000001002000080005ee2100000001002800080005ee2200000001003000080005ee2300000001003800f72389bf24490610030013d6254b0e04030013d6264d0e04030013d6274f0e04030013d628510e04030013d629530e04030013d62a550e04030013d62b570e04fa060606031101fffa060606031201fffa060606031401fffa060606031801ff0e0060d7031f01020e02187e0319060685001a329f001c36821a1e309f1c947c6a2092be000034d80f0300001200febe07fc89bfc14e80beffff94bf8f1c2036822020300000d8d81000001107fc89bffa222206111101fffa222206111201fffa222206111401fffa222206111801ff0f0060d7111f0102fff188bf0f02247e8002047e8000947c6a2092be0a8006ee00000009020000001200febe0c240a100d0a0a06055d0a7ef70389bf240b481024394810048006ee0000001201000000250b4a10253b4a10048006ee0000801201000800260b4c10263d4c10048006ee0000001301001000270b4e10273f4e10048006ee0000801301001800280b501028415010048006ee0000001401002000290b521029435210048006ee00008014010028002a0b54102a455410048006ee00000015010030002b0b56102b475610048006ee0000801501003800850014329f00163611002cd7a41402028422244a1217244af202267eff480836ffffff7ffa08082c041101fffa08082c041201fffa08082c041401fffa08082c041801ff160060d7041f0102040016d5042d0002170060d7043f0102fff188bf130061d717000102ff4a0836ffffff7ffa08082c041101fffa08082c041201fffa08082c041401fffa08082c041801ff160060d7041f0102fff188bf040016d5042d0002170060d7043f0102fff188bf130061d717020102ff4c0836ffffff7ffa08082c041101fffa08082c041201fffa08082c041401fffa08082c041801ff160060d7041f0102fff188bf040016d5042d0002170060d7043f0102fff188bf130061d717040102ff4e0836ffffff7ffa08082c041101fffa08082c041201fffa08082c041401fffa08082c041801ff160060d7041f0102fff188bf040016d5042d0002170060d7043f0102fff188bf130061d717060102ff500836ffffff7ffa08082c041101fffa08082c041201fffa08082c041401fffa08082c041801ff160060d7041f0102fff188bf040016d5042d0002170060d7043f0102fff188bf130061d717080102ff520836ffffff7ffa08082c041101fffa08082c041201fffa08082c041401fffa08082c041801ff160060d7041f0102fff188bf040016d5042d0002170060d7043f0102fff188bf130061d7170a0102ff540836ffffff7ffa08082c041101fffa08082c041201fffa08082c041401fffa08082c041801ff160060d7041f0102fff188bf040016d5042d0002170060d7043f0102fff188bf130061d7170c0102ff560836ffffff7ffa08082c041101fffa08082c041201fffa08082c041401fffa08082c041801ff160060d7041f0102fff188bf040016d5042d0002170060d7043f0102fff188bf130061d7170e0102ff020a7e0000fe42087cfcd6050b4e040855127eff10103a000000800c0013d60813ca030c1312560c6afcd6130b4e040c131a100e0013d6081b32040e131a56081b1856fdff88bf080037d60c133604060027d6080b4e04f2020a7e087cfcd6060d16040855127eff10103a000000800c0013d60813ca030c1312560c6afcd6050d16040c131a100e0013d6081b32040e131a56081b1856fdff88bf080037d60c133604070027d6080d1604800c3a7cfdff88bf800e0e02160060d707010102fff188bf16481e100f471e7e0f111e7e140006ee0000800712000000160060d707030102fff188bf164a1e100f471e7e0f111e7e140006ee0000800712400200160060d707050102fff188bf164c1e100f471e7e0f111e7e140006ee0000800712800400160060d707070102fff188bf164e1e100f471e7e0f111e7e140006ee0000800712c00600160060d707090102fff188bf16501e100f471e7e0f111e7e140006ee0000800712000900160060d7070b0102fff188bf16521e100f471e7e0f111e7e140006ee0000800712400b00160060d7070d0102fff188bf16541e100f471e7e0f111e7e140006ee0000800712800d00160060d7070f0102fff188bf16561e100f471e7e0f111e7e140006ee0000800712c00f008016947c6a2098be160060d706010102fff188bf1602187e148006ee0000000611000000160060d706030102fff188bf1602187e148006ee0000000611400200160060d706050102fff188bf1602187e148006ee0000000611800400160060d706070102fff188bf1602187e148006ee0000000611c00600160060d706090102fff188bf1602187e148006ee0000000611000900160060d7060b0102fff188bf1602187e148006ee0000000611400b00160060d7060d0102fff188bf1602187e148006ee0000000611800d00160060d7060f0102fff188bf1602187e148006ee0000000611c00f001800febef70389bf0000b0bf";

pub(super) fn program() -> Vec<u8> {
    ACCEPTED_PROGRAM_HEX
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
        _ => unreachable!("closed RMS/Q8_1 program contains only lowercase hexadecimal digits"),
    }
}

#[cfg(test)]
mod tests {
    /// The source of record this module's bytes are assembled from. `kernel-forge --check` proves
    /// the two agree; these tests read the source for the three properties that agreement does not
    /// express.
    const SOURCE: &str = include_str!("../../asm/rms_q8_fused_gfx1201_v7.s");

    /// Instructions only, with anything after `//` dropped. Every property below is a count of
    /// instructions naming a pointer, and a note written beside an instruction can name the other
    /// pointer — the file's own prose names both. Stripping the note is what keeps a count of
    /// instructions from becoming a count of mentions.
    fn instructions() -> Vec<&'static str> {
        SOURCE
            .lines()
            .map(|line| line.split("//").next().unwrap_or("").trim())
            .filter(|line| !line.is_empty())
            .collect()
    }

    /// **The whole of the first saving is this count.** v5 loaded the row three times from two
    /// pointers — once to square it, once to scale it, and once more after a barrier so the
    /// quantizer could see what the scaling had just stored. All three addresses were `4 * tid`,
    /// so the last two loaded values the thread was still holding. Eight loads from the row and
    /// eight from the weight is one pass over each; a ninth from either is the round trip growing
    /// back.
    #[test]
    fn the_row_and_the_weight_are_each_read_once() {
        let row = instructions()
            .iter()
            .filter(|line| line.starts_with("global_load_dword") && line.contains("s[6:7]"))
            .count();
        let weight = instructions()
            .iter()
            .filter(|line| line.starts_with("global_load_dword") && line.contains("s[8:9]"))
            .count();
        assert_eq!(
            row, 8,
            "the hidden row is read once, eight elements to a thread"
        );
        assert_eq!(
            weight, 8,
            "the normalization weight is read once, eight elements to a thread"
        );
        assert!(
            !instructions()
                .iter()
                .any(|line| line.starts_with("global_load") && line.contains("s[4:5]")),
            "nothing reads back the normed row this kernel has just written"
        );
    }

    /// The reduction across the sixteen waves needs one barrier. The second one v5 carried existed
    /// only to order the read-back that is gone, and a barrier in a one-workgroup dispatch is a
    /// full drain of every store in flight.
    #[test]
    fn one_barrier_orders_the_workgroup_reduction() {
        let signals = instructions()
            .iter()
            .filter(|line| line.starts_with("s_barrier_signal"))
            .count();
        let waits = instructions()
            .iter()
            .filter(|line| line.starts_with("s_barrier_wait"))
            .count();
        assert_eq!(signals, 1, "one barrier signals the reduction");
        assert_eq!(waits, 1, "one barrier waits for the reduction");
    }

    /// **The whole of the second saving is this count.** The Q8_1 scale is two exact IEEE divisions
    /// per block, and a thread owns eight blocks. v5 ran the pair once per block, over one value,
    /// with thirty-one of the wave's lanes computing the same answer; this version places the eight
    /// blocks' magnitudes in eight lanes and runs the pair once. Sixteen expansions is the old
    /// shape returning.
    #[test]
    fn the_eight_blocks_are_divided_in_one_pass() {
        let divisions = instructions()
            .iter()
            .filter(|line| line.starts_with("div_f32 "))
            .count();
        let placed = instructions()
            .iter()
            .filter(|line| line.starts_with("v_writelane_b32 v19,"))
            .count();
        assert_eq!(divisions, 2, "one division pair covers all eight blocks");
        assert_eq!(
            placed, 8,
            "each block's magnitude is placed in its own lane"
        );
    }
}
