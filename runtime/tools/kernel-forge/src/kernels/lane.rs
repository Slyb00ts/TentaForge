// =============================================================================
// File: lane.rs
// Description: A test-only interpreter of one gfx1201 work-item over the scalar and vector integer subset the decode stages of these kernels use, so their bit layouts are checked on the CPU against the registry decode.
// Example: let mut lane = Lane::new(memory); lane.run(&source, Mode::Strict, &mut |_, _| {});
// =============================================================================

//! **What this is, and what it is not** (TF-P02-079 review, coverage).
//!
//! The kernels this tool writes are proved on the card. Their *bit layouts* — which byte of a
//! block a lane reads, which bit it shifts, which scale it takes — are the part a reviewer's
//! mutation could change consistently in the generator and the committed source, and only a GPU
//! run would notice. This interpreter executes the emitted text for one work-item, instruction by
//! instruction, over the small integer and single-precision subset those decode stages use, so a
//! test can hold the layout to the CPU registry decode.
//!
//! It is not a model of the hardware: it has no waves, no shared memory, no matrix instructions
//! and no timing. [`Mode::Strict`] refuses any instruction it does not model, so a kernel it runs
//! whole is run whole; [`Mode::Partial`] skips them, for a test that reads only the registers a
//! decode stage writes and says so.

use std::collections::HashMap;

/// How the interpreter treats an instruction outside its subset.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Refuse it: the program is run whole or not at all.
    Strict,
    /// Skip it, and skip every branch: one straight pass over the text.
    Partial,
    /// Skip it as [`Self::Partial`] does, but follow every branch on `scc`, which this lane
    /// computes from scalar operands alone: the uniform control flow a whole wave takes — the step
    /// loop, a group-dependent epilogue — run as the wave runs it.
    Uniform,
}

/// One work-item: its scalar and vector registers, and a flat byte memory.
pub struct Lane {
    pub s: [u32; 128],
    pub v: [u32; 256],
    pub ttmp9: u32,
    scc: bool,
    pub memory: Vec<u8>,
    /// In [`Mode::Partial`], where every load from the weight pointer `s[6:7]` reads: this
    /// address plus the load's own offset, whatever the vector register says. Other vector loads
    /// are skipped. Lets a test place one lane's bytes without running the address arithmetic.
    pub pinned_weights: Option<u64>,
    /// In [`Mode::Partial`], where a four-word load from `s[6:7]` — a K-quant row header —
    /// reads, in place of [`Self::pinned_weights`].
    pub pinned_headers: Option<u64>,
}

fn number(text: &str) -> Option<u32> {
    let text = text.trim();
    if let Some(hex) = text.strip_prefix("0x") {
        return u32::from_str_radix(hex, 16).ok();
    }
    if let Some(negative) = text.strip_prefix('-') {
        return negative.parse::<i64>().ok().map(|value| (-value) as u32);
    }
    text.parse::<u32>().ok()
}

/// **A value rounded once to half precision**, to nearest with ties to even, as the hardware's
/// conversions and fused half-precision operations round: normal, subnormal, infinity and NaN.
pub fn f64_to_f16(value: f64) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1_u64 << 52) - 1);
    if exponent == 0x7ff {
        return sign | if fraction == 0 { 0x7c00 } else { 0x7e00 };
    }
    if exponent == 0 {
        // a double subnormal is far below the smallest half subnormal
        return sign;
    }
    let significand = fraction | (1_u64 << 52);
    let unbiased = exponent - 1023;
    // keep 11 significant bits for a normal half, fewer for a subnormal one
    let shift = if unbiased >= -14 {
        42
    } else {
        (28 - unbiased) as u32
    };
    if shift >= 64 {
        return sign;
    }
    let mut kept = significand >> shift;
    let rest = significand & ((1_u64 << shift) - 1);
    let half = 1_u64 << (shift - 1);
    if rest > half || (rest == half && kept & 1 == 1) {
        kept += 1;
    }
    if unbiased < -14 {
        // a subnormal half; a carry into 0x400 is the smallest normal, which these bits already are
        return sign | kept as u16;
    }
    let mut biased = unbiased + 15;
    if kept == 1 << 11 {
        kept >>= 1;
        biased += 1;
    }
    if biased >= 31 {
        return sign | 0x7c00;
    }
    sign | ((biased as u16) << 10) | (kept as u16 & 0x3ff)
}

/// A half-precision bit pattern as single precision.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    let word = match (exponent, mantissa) {
        (0, 0) => sign,
        (0, _) => {
            // subnormal: renormalize
            let mut exponent = 127 - 15 + 1;
            let mut mantissa = mantissa;
            while mantissa & 0x400 == 0 {
                mantissa <<= 1;
                exponent -= 1;
            }
            sign | (exponent << 23) | ((mantissa & 0x3ff) << 13)
        }
        (0x1f, _) => sign | 0x7f80_0000 | (mantissa << 13),
        _ => sign | ((exponent + 127 - 15) << 23) | (mantissa << 13),
    };
    f32::from_bits(word)
}

impl Lane {
    pub fn new(memory: Vec<u8>) -> Self {
        Self {
            s: [0; 128],
            v: [0; 256],
            ttmp9: 0,
            scc: false,
            memory,
            pinned_weights: None,
            pinned_headers: None,
        }
    }

    fn scalar(&self, operand: &str) -> u32 {
        let operand = operand.trim();
        if operand == "ttmp9" {
            return self.ttmp9;
        }
        if let Some(index) = operand
            .strip_prefix('s')
            .and_then(|rest| rest.parse::<usize>().ok())
        {
            return self.s[index];
        }
        number(operand).unwrap_or_else(|| panic!("an operand this lane cannot read: {operand}"))
    }

    fn read(&self, operand: &str) -> u32 {
        let operand = operand.trim();
        if let Some(index) = operand
            .strip_prefix('v')
            .and_then(|rest| rest.parse::<usize>().ok())
        {
            return self.v[index];
        }
        self.scalar(operand)
    }

    fn pair(&self, operand: &str) -> u64 {
        let (low, _) = range(operand);
        u64::from(self.s[low]) | (u64::from(self.s[low + 1]) << 32)
    }

    fn load(&self, address: u64, bytes: usize) -> u64 {
        let at = usize::try_from(address).expect("an address inside the lane's memory");
        let mut word = 0_u64;
        for (index, byte) in self.memory[at..at + bytes].iter().enumerate() {
            word |= u64::from(*byte) << (8 * index);
        }
        word
    }

    /// Runs `source` from its first instruction. `observe` sees every instruction before it runs,
    /// with the lane as it stands, so a test can capture a register the instruction is about to
    /// change.
    pub fn run(&mut self, source: &str, mode: Mode, observe: &mut dyn FnMut(&str, &Lane)) {
        let lines: Vec<&str> = source
            .lines()
            .map(|line| line.split("//").next().unwrap_or("").trim())
            .filter(|line| !line.is_empty() && !line.starts_with('.') || line.starts_with(".L"))
            .collect();
        let labels: HashMap<&str, usize> = lines
            .iter()
            .enumerate()
            .filter_map(|(index, line)| line.strip_suffix(':').map(|label| (label, index)))
            .collect();
        let mut pc = 0usize;
        let mut steps = 0usize;
        while pc < lines.len() {
            steps += 1;
            assert!(steps < 10_000_000, "a program that does not end");
            let line = lines[pc];
            pc += 1;
            if line.ends_with(':') {
                continue;
            }
            observe(line, self);
            let (op, rest) = line.split_once(' ').unwrap_or((line, ""));
            // `op_sel_hi:[a,b,c]`: which half of each source the high result reads.
            let (rest, op_sel_hi) = match rest.split_once(" op_sel_hi:[") {
                Some((head, tail)) => {
                    let bits: Vec<bool> = tail
                        .trim_end_matches(']')
                        .split(',')
                        .map(|bit| bit.trim() == "1")
                        .collect();
                    (head, bits)
                }
                None => (rest, vec![true, true, true]),
            };
            // `op_sel:[a,b,c]`: which half of each source the low result reads.
            let (rest, op_sel) = match rest.split_once(" op_sel:[") {
                Some((head, tail)) => {
                    let bits: Vec<bool> = tail
                        .trim_end_matches(']')
                        .split(',')
                        .map(|bit| bit.trim() == "1")
                        .collect();
                    (head, bits)
                }
                None => (rest, vec![false, false, false]),
            };
            let low_of = |index: usize| op_sel.get(index).copied().unwrap_or(false);
            let high_of = |index: usize| op_sel_hi.get(index).copied().unwrap_or(true);
            let operands: Vec<&str> = split_operands(rest);
            let offset = operands
                .iter()
                .find_map(|operand| operand.strip_prefix("offset:"))
                .map_or(0_i64, |text| {
                    i64::from(number(text).expect("an offset") as i32)
                });
            // A partial pass skips an instruction it could not read an operand of — `exec_lo`,
            // `vcc_lo`, a modifier — rather than guessing what it holds.
            if mode != Mode::Strict && !operands.iter().all(|operand| readable(operand)) {
                continue;
            }
            match op {
                "s_endpgm" => return,
                op if op.starts_with("s_wait") || op == "s_nop" => {}
                "s_load_dwordx8" | "s_load_dwordx4" | "s_load_dwordx2" | "s_load_dword" => {
                    let (low, high) = if operands[0].starts_with("s[") {
                        range(operands[0])
                    } else {
                        let index = index_of(operands[0]);
                        (index, index)
                    };
                    let base = self.pair(operands[1]) + u64::from(number(operands[2]).unwrap());
                    for (index, register) in (low..=high).enumerate() {
                        self.s[register] = self.load(base + 4 * index as u64, 4) as u32;
                    }
                }
                "s_mov_b32" => self.s[index_of(operands[0])] = self.scalar(operands[1]),
                "s_lshl_b32" => {
                    self.s[index_of(operands[0])] =
                        self.scalar(operands[1]) << (self.scalar(operands[2]) & 31);
                }
                "s_lshr_b32" => {
                    self.s[index_of(operands[0])] =
                        self.scalar(operands[1]) >> (self.scalar(operands[2]) & 31);
                }
                "s_and_b32" => {
                    self.s[index_of(operands[0])] =
                        self.scalar(operands[1]) & self.scalar(operands[2]);
                }
                "s_mul_i32" => {
                    self.s[index_of(operands[0])] = self
                        .scalar(operands[1])
                        .wrapping_mul(self.scalar(operands[2]));
                }
                // The carry out of an unsigned add, the overflow of a signed one, into `scc`.
                "s_add_u32" => {
                    let wide =
                        u64::from(self.scalar(operands[1])) + u64::from(self.scalar(operands[2]));
                    self.s[index_of(operands[0])] = wide as u32;
                    self.scc = wide >> 32 != 0;
                }
                "s_add_i32" => {
                    let (sum, overflow) = (self.scalar(operands[1]) as i32)
                        .overflowing_add(self.scalar(operands[2]) as i32);
                    self.s[index_of(operands[0])] = sum as u32;
                    self.scc = overflow;
                }
                "s_addc_u32" => {
                    let wide = u64::from(self.scalar(operands[1]))
                        + u64::from(self.scalar(operands[2]))
                        + u64::from(self.scc);
                    self.s[index_of(operands[0])] = wide as u32;
                    self.scc = wide >> 32 != 0;
                }
                "s_cmp_lt_u32" => self.scc = self.scalar(operands[0]) < self.scalar(operands[1]),
                "s_cmp_eq_u32" => self.scc = self.scalar(operands[0]) == self.scalar(operands[1]),
                "s_cbranch_scc1" if mode != Mode::Partial => {
                    if self.scc {
                        pc = labels[operands[0]];
                    }
                }
                "s_cbranch_scc0" if mode != Mode::Partial => {
                    if !self.scc {
                        pc = labels[operands[0]];
                    }
                }
                "s_branch" if mode != Mode::Partial => pc = labels[operands[0]],
                "v_mov_b32" => self.v[index_of(operands[0])] = self.read(operands[1]),
                "v_lshrrev_b32" => {
                    self.v[index_of(operands[0])] =
                        self.read(operands[2]) >> (self.read(operands[1]) & 31);
                }
                "v_lshlrev_b32" => {
                    self.v[index_of(operands[0])] =
                        self.read(operands[2]) << (self.read(operands[1]) & 31);
                }
                "v_and_b32" => {
                    self.v[index_of(operands[0])] = self.read(operands[1]) & self.read(operands[2]);
                }
                "v_add_u32" => {
                    self.v[index_of(operands[0])] =
                        self.read(operands[1]).wrapping_add(self.read(operands[2]));
                }
                "v_mul_lo_u32" => {
                    self.v[index_of(operands[0])] =
                        self.read(operands[1]).wrapping_mul(self.read(operands[2]));
                }
                "v_mul_u32_u24" => {
                    self.v[index_of(operands[0])] = (self.read(operands[1]) & 0x00ff_ffff)
                        .wrapping_mul(self.read(operands[2]) & 0x00ff_ffff);
                }
                "v_lshl_or_b32" => {
                    self.v[index_of(operands[0])] = (self.read(operands[1])
                        << (self.read(operands[2]) & 31))
                        | self.read(operands[3]);
                }
                "v_and_or_b32" => {
                    self.v[index_of(operands[0])] =
                        (self.read(operands[1]) & self.read(operands[2])) | self.read(operands[3]);
                }
                "v_xor_b32" => {
                    self.v[index_of(operands[0])] = self.read(operands[1]) ^ self.read(operands[2]);
                }
                "v_or_b32" => {
                    self.v[index_of(operands[0])] = self.read(operands[1]) | self.read(operands[2]);
                }
                // `{src0, src1} >> shift`, the low word: a field that straddles two words.
                "v_alignbit_b32" => {
                    let wide = (u64::from(self.read(operands[1])) << 32)
                        | u64::from(self.read(operands[2]));
                    self.v[index_of(operands[0])] = (wide >> (self.read(operands[3]) & 31)) as u32;
                }
                // Each result byte is the byte its selector names in `{src0, src1}`, src1 the low
                // word; selector 12 is zero and 13 and above all ones (the subset these kernels use).
                "v_perm_b32" => {
                    let wide = (u64::from(self.read(operands[1])) << 32)
                        | u64::from(self.read(operands[2]));
                    let selector = self.read(operands[3]);
                    let mut word = 0_u32;
                    for byte in 0..4 {
                        let pick = (selector >> (8 * byte)) & 0xff;
                        let value = match pick {
                            0..=7 => (wide >> (8 * pick)) as u8,
                            12 => 0,
                            13..=0xff => 0xff,
                            _ => panic!("a byte selector this lane does not model: {pick}"),
                        };
                        word |= u32::from(value) << (8 * byte);
                    }
                    self.v[index_of(operands[0])] = word;
                }
                "v_bfe_u32" => {
                    let (offset, width) =
                        (self.read(operands[2]) & 31, self.read(operands[3]) & 31);
                    let mask = if width == 0 { 0 } else { (1_u32 << width) - 1 };
                    self.v[index_of(operands[0])] = (self.read(operands[1]) >> offset) & mask;
                }
                "v_cvt_f32_u32" => {
                    self.v[index_of(operands[0])] = (self.read(operands[1]) as f32).to_bits();
                }
                "v_cvt_f16_f32" => {
                    self.v[index_of(operands[0])] = u32::from(f64_to_f16(f64::from(
                        f32::from_bits(self.read(operands[1])),
                    )));
                }
                "v_pk_add_f16" | "v_pk_mul_f16" => {
                    let (a, b) = (self.read(operands[1]), self.read(operands[2]));
                    let half = |word: u32, high: bool| {
                        f64::from(f16_to_f32((word >> if high { 16 } else { 0 }) as u16))
                    };
                    let apply = |x: f64, y: f64| if op == "v_pk_add_f16" { x + y } else { x * y };
                    let low = f64_to_f16(apply(half(a, low_of(0)), half(b, low_of(1))));
                    let high = f64_to_f16(apply(half(a, high_of(0)), half(b, high_of(1))));
                    self.v[index_of(operands[0])] = u32::from(low) | (u32::from(high) << 16);
                }
                "v_pk_fma_f16" => {
                    let sources = [
                        self.read(operands[1]),
                        self.read(operands[2]),
                        self.read(operands[3]),
                    ];
                    let half = |word: u32, high: bool| {
                        f64::from(f16_to_f32((word >> if high { 16 } else { 0 }) as u16))
                    };
                    let fused = |high: [bool; 3]| {
                        f64_to_f16(
                            half(sources[0], high[0]) * half(sources[1], high[1])
                                + half(sources[2], high[2]),
                        )
                    };
                    let low = fused([low_of(0), low_of(1), low_of(2)]);
                    let high = fused([high_of(0), high_of(1), high_of(2)]);
                    self.v[index_of(operands[0])] = u32::from(low) | (u32::from(high) << 16);
                }
                "v_cvt_f32_i32" => {
                    self.v[index_of(operands[0])] =
                        (self.read(operands[1]) as i32 as f32).to_bits();
                }
                "v_cvt_f32_f16" => {
                    self.v[index_of(operands[0])] =
                        f16_to_f32(self.read(operands[1]) as u16).to_bits();
                }
                "v_sub_u32" => {
                    self.v[index_of(operands[0])] =
                        self.read(operands[1]).wrapping_sub(self.read(operands[2]));
                }
                "v_sub_f32" => {
                    self.v[index_of(operands[0])] = (f32::from_bits(self.read(operands[1]))
                        - f32::from_bits(self.read(operands[2])))
                    .to_bits();
                }
                "v_mul_f32" => {
                    self.v[index_of(operands[0])] = (f32::from_bits(self.read(operands[1]))
                        * f32::from_bits(self.read(operands[2])))
                    .to_bits();
                }
                "global_load_ubyte"
                | "global_load_sbyte"
                | "global_load_u16"
                | "global_load_dword"
                | "global_load_dwordx2"
                | "global_load_dwordx4" => {
                    let address = match (mode, self.pinned_weights) {
                        (Mode::Partial, Some(_))
                            if operands[2] == "s[6:7]"
                                && op == "global_load_dwordx4"
                                && self.pinned_headers.is_some() =>
                        {
                            (self.pinned_headers.unwrap_or(0) as i64 + offset) as u64
                        }
                        (Mode::Partial, Some(pinned)) if operands[2] == "s[6:7]" => {
                            (pinned as i64 + offset) as u64
                        }
                        (Mode::Partial, Some(_)) => continue,
                        _ => {
                            (self.pair(operands[2]) as i64
                                + i64::from(self.read(operands[1]))
                                + offset) as u64
                        }
                    };
                    let (low, high) = if operands[0].starts_with("v[") {
                        range(operands[0])
                    } else {
                        let index = index_of(operands[0]);
                        (index, index)
                    };
                    for (index, register) in (low..=high).enumerate() {
                        let at = address + 4 * index as u64;
                        self.v[register] = match op {
                            "global_load_ubyte" => self.load(at, 1) as u32,
                            "global_load_sbyte" => self.load(at, 1) as u8 as i8 as i32 as u32,
                            "global_load_u16" => self.load(at, 2) as u32,
                            _ => self.load(at, 4) as u32,
                        };
                    }
                }
                "global_store_dword" => {
                    let address = (self.pair(operands[2]) as i64
                        + i64::from(self.read(operands[0]))
                        + offset) as usize;
                    let word = self.read(operands[1]).to_le_bytes();
                    self.memory[address..address + 4].copy_from_slice(&word);
                }
                _ => {
                    assert!(
                        mode != Mode::Strict,
                        "an instruction this interpreter does not model: {line}"
                    );
                }
            }
        }
    }
}

fn readable(operand: &str) -> bool {
    let operand = operand.trim();
    // a branch target: a label of the program itself
    operand.starts_with(".L")
        || operand == "ttmp9"
        || operand.starts_with("offset:")
        || number(operand).is_some()
        || ((operand.starts_with("v[") || operand.starts_with("s[")) && operand.ends_with(']'))
        || operand
            .strip_prefix(['v', 's'])
            .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|byte| byte.is_ascii_digit()))
}

fn split_operands(rest: &str) -> Vec<&str> {
    rest.split(',')
        .flat_map(|operand| operand.split_whitespace())
        .collect()
}

fn index_of(operand: &str) -> usize {
    operand
        .trim()
        .trim_start_matches(['v', 's'])
        .parse()
        .unwrap_or_else(|_| panic!("not one register: {operand}"))
}

fn range(operand: &str) -> (usize, usize) {
    let inner = operand
        .trim()
        .trim_start_matches(['v', 's'])
        .trim_start_matches('[')
        .trim_end_matches(']');
    let (low, high) = inner.split_once(':').expect("a register range");
    (low.parse().unwrap(), high.parse().unwrap())
}

#[cfg(test)]
mod tests {
    use super::{f16_to_f32, f64_to_f16};

    /// The rounding the interpreter's half-precision operations use, against values whose half is
    /// known: exact halves, a tie to even each way, a subnormal, the overflow edge.
    #[test]
    fn values_round_once_to_half_precision_to_nearest_even() {
        for bits in [
            0x3c00_u16, 0xbc00, 0x6400, 0x0001, 0x03ff, 0x0400, 0x7bff, 0x3555,
        ] {
            assert_eq!(f64_to_f16(f64::from(f16_to_f32(bits))), bits, "{bits:#06x}");
        }
        // 1 + 2^-11 is a tie between 1 and 1 + 2^-10: to even, 1
        assert_eq!(f64_to_f16(1.0 + 2.0_f64.powi(-11)), 0x3c00);
        // 1 + 3·2^-11 is a tie between 1 + 2^-10 and 1 + 2^-9: to even, the second
        assert_eq!(f64_to_f16(1.0 + 3.0 * 2.0_f64.powi(-11)), 0x3c02);
        assert_eq!(f64_to_f16(65_504.0), 0x7bff);
        assert_eq!(f64_to_f16(65_520.0), 0x7c00);
        assert_eq!(f64_to_f16(-2.0_f64.powi(-24)), 0x8001);
    }
}
