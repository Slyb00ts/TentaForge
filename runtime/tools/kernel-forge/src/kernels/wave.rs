// =============================================================================
// File: wave.rs
// Description: A test-only interpreter of whole gfx1201 workgroups of wave32 waves, over the subset the per-head and per-row programs use — exec masks, DPP row shifts, lane reads and the cross-row permutation, LDS and the workgroup barrier — so a program that moves values between lanes can be run on the CPU against the programs it replaces.
// Example: let mut grid = Grid::new(memory); grid.dispatch(&source, 256, 12, 0);
// =============================================================================

//! **What this is, and what it is not** (TF-P02-079 speed review, M-1).
//!
//! [`super::lane`] runs one work-item; a program that sums a row across the lanes of a wave, reads
//! a lane back into a scalar, or exchanges the two halves of a wave cannot be run that way. This
//! runs every wave of every workgroup of a dispatch, instruction by instruction, with a shared
//! scalar file per wave, a vector file per lane, the exec mask and `vcc`, the LDS of a workgroup,
//! and a barrier that holds each wave until every wave of its workgroup reaches it.
//!
//! It is not the hardware: the transcendental instructions (`v_exp_f32`, `v_log_f32`,
//! `v_sin_f32`, `v_cos_f32`, `v_rcp_f32`, `v_sqrt_f32`) are the host's `f64` functions rounded to
//! `f32`, not the hardware's approximations, and there is no timing. Two programs run here agree
//! bit for bit when they compute the same values in the same order with the same instructions —
//! which is the property a fused program claims of the programs it replaces, and the property a
//! wrong lane index, a wrong row shift or a wrong pair breaks. Every instruction outside the subset
//! is refused, so a program it runs is run whole.

use std::collections::{HashMap, VecDeque};

const LANES: usize = 32;
/// What a register holds between a load and the wait for it: no number, and no address inside the memory.
const LATE: u32 = 0xffe1_7a7e;

/// One wave: the scalar file, a vector file per lane, the masks and where it stands.
struct Wave {
    s: [u32; 128],
    v: Vec<[u32; 256]>,
    exec: u32,
    vcc: u32,
    scc: bool,
    pc: usize,
    done: bool,
    at_barrier: bool,
    /// Loads that were not waited for, the oldest first: the lane, the register and the word of each.
    late: VecDeque<Vec<(usize, usize, u32)>>,
}

impl Wave {
    /// A load whose words are there once it was waited for.
    fn loads(&mut self, words: Vec<(usize, usize, u32)>) {
        for (lane, register, _) in &words {
            self.v[*lane][*register] = LATE;
        }
        self.late.push_back(words);
    }

    /// The wait that leaves the last `count` loads on their way.
    fn land(&mut self, count: usize) {
        while self.late.len() > count {
            for (lane, register, word) in self.late.pop_front().into_iter().flatten() {
                self.v[lane][register] = word;
            }
        }
    }
}

/// The memory every workgroup of every dispatch reads and writes, byte addressed from zero.
pub struct Grid {
    pub memory: Vec<u8>,
    /// The word every vector register but `v0` holds when a wave starts: zero, or what a test
    /// says an earlier wave left there (the hardware does not clear a wave's registers).
    pub stale: u32,
}

fn number(text: &str) -> Option<u32> {
    let text = text.trim();
    if let Some(hex) = text.strip_prefix("0x") {
        return u32::from_str_radix(hex, 16).ok();
    }
    if let Some(negative) = text.strip_prefix('-') {
        if negative.contains('.') {
            return negative.parse::<f32>().ok().map(|value| (-value).to_bits());
        }
        return negative.parse::<i64>().ok().map(|value| (-value) as u32);
    }
    if text.contains('.') {
        return text.parse::<f32>().ok().map(f32::to_bits);
    }
    text.parse::<u32>().ok()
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

/// The registers an operand names: one, or a range.
fn registers(operand: &str) -> (usize, usize) {
    if operand.contains('[') {
        range(operand)
    } else {
        let index = index_of(operand);
        (index, index)
    }
}

fn f(word: u32) -> f32 {
    f32::from_bits(word)
}

/// `f64` to `f32` once, the rounding each transcendental here answers with.
fn once(value: f64) -> u32 {
    (value as f32).to_bits()
}

/// The flags of the three sources in a selection's list, `1,0,1]`; one that is not written is not set.
pub(crate) fn selected(list: &str) -> [bool; 3] {
    let mut flags = list
        .trim_end_matches(']')
        .split(',')
        .map(|flag| flag == "1");
    std::array::from_fn(|_| flags.next() == Some(true))
}

/// A NaN made quiet, as an IEEE operation answers a NaN operand.
fn quiet(word: u32) -> u32 {
    word | 0x0040_0000
}

/// **`v_max_num_f32`/`v_min_num_f32`**: IEEE 754-2019 maximumNumber/minimumNumber — a NaN operand is
/// passed over (two NaNs answer one), and `-0` is below `+0`.
pub(crate) fn number_extreme(a: u32, b: u32, maximum: bool) -> u32 {
    match (f(a).is_nan(), f(b).is_nan()) {
        (true, true) => quiet(a),
        (true, false) => b,
        (false, true) => a,
        (false, false) => ordered_extreme(a, b, maximum),
    }
}

/// **`v_maximum_f32`/`v_minimum_f32`**: IEEE 754-2019 maximum/minimum — a NaN operand answers NaN,
/// and `-0` is below `+0`.
pub(crate) fn propagating_extreme(a: u32, b: u32, maximum: bool) -> u32 {
    if f(a).is_nan() {
        quiet(a)
    } else if f(b).is_nan() {
        quiet(b)
    } else {
        ordered_extreme(a, b, maximum)
    }
}

/// The larger (or smaller) of two numbers, `-0` below `+0`.
fn ordered_extreme(a: u32, b: u32, maximum: bool) -> u32 {
    let below = |x: u32, y: u32| f(x) < f(y) || (f(x) == f(y) && x == 0x8000_0000 && y == 0);
    match (maximum, below(a, b)) {
        (true, true) | (false, false) => b,
        _ => a,
    }
}

/// **`v_med3_num_f32`**: the median by the number forms, `max_num(min_num(a, b), min_num(max_num(a,
/// b), c))`: for numbers, the median; a NaN operand is passed over.
pub(crate) fn number_median(a: u32, b: u32, c: u32) -> u32 {
    number_extreme(
        number_extreme(a, b, false),
        number_extreme(number_extreme(a, b, true), c, false),
        true,
    )
}

/// **`v_cvt_pk_rtz_f16_f32`'s narrowing of one value**: toward zero, a NaN a quiet half NaN, a value
/// past the largest half the largest half (toward zero never reaches infinity from a finite value).
pub(crate) fn f32_to_f16_toward_zero(word: u32) -> u16 {
    let sign = ((word >> 16) & 0x8000) as u16;
    let exponent = ((word >> 23) & 0xff) as i32;
    let mantissa = word & 0x7f_ffff;
    if exponent == 0xff {
        return sign | if mantissa == 0 { 0x7c00 } else { 0x7e00 };
    }
    if exponent == 0 {
        // a single-precision subnormal is far below the least half
        return sign;
    }
    let unbiased = exponent - 127;
    if unbiased > 15 {
        return sign | 0x7bff;
    }
    if unbiased >= -14 {
        return sign | (((unbiased + 15) as u16) << 10) | (mantissa >> 13) as u16;
    }
    // a half subnormal: whole units of 2^-24, the significand times 2^(unbiased + 1)
    let shift = -(unbiased + 1);
    let units = if shift >= 32 {
        0
    } else {
        (0x80_0000 | mantissa) >> shift
    };
    sign | units as u16
}

/// **An `f32` as an OCP E4M3 code**, rounded to the nearest code, ties to the even one: the
/// conversion `v_cvt_pk_fp8_f32` makes of a value inside `±448`, a NaN the NaN code `0x7f` with its
/// sign, and a magnitude past the largest code's rounding bound the NaN code as well.
pub(crate) fn f32_to_e4m3(word: u32) -> u8 {
    let value = f32::from_bits(word);
    let sign = ((word >> 31) as u8) << 7;
    if value.is_nan() {
        return sign | 0x7f;
    }
    let magnitude = f64::from(value.abs());
    let decode = |code: u8| -> f64 {
        let (exponent, mantissa) = (i32::from(code >> 3), f64::from(code & 7));
        if exponent == 0 {
            mantissa / 8.0 * 2f64.powi(-6)
        } else {
            (1.0 + mantissa / 8.0) * 2f64.powi(exponent - 7)
        }
    };
    if magnitude >= 464.0 {
        return sign | 0x7f;
    }
    let mut best = 0_u8;
    for code in 1..=0x7e_u8 {
        let (here, held) = (
            (decode(code) - magnitude).abs(),
            (decode(best) - magnitude).abs(),
        );
        if here < held || (here == held && code % 2 == 0) {
            best = code;
        }
    }
    sign | best
}

/// **An OCP E4M3 code as a number** (sign, four exponent bits biased by 7, three mantissa bits;
/// subnormals `m · 2^-9`; `S.1111.111` NaN, no infinity), `None` for the NaN codes.
pub(crate) fn e4m3_value(code: u8) -> Option<f64> {
    let (exponent, mantissa) = (i32::from((code >> 3) & 0x0f), f64::from(code & 7));
    if exponent == 0x0f && code & 7 == 7 {
        return None;
    }
    let magnitude = if exponent == 0 {
        mantissa * 2f64.powi(-9)
    } else {
        (8.0 + mantissa) * 2f64.powi(exponent - 10)
    };
    Some(if code & 0x80 == 0 {
        magnitude
    } else {
        -magnitude
    })
}

/// **One element of `v_wmma_f32_16x16x16_fp8_fp8`**: `C` plus the sixteen products of the two
/// rows of codes, the exact sum rounded once to `f32`, nearest even (every product of two E4M3
/// numbers is a multiple of `2^-18` below `2^18`, so the sixteen sum exactly in `f64`; the sum
/// with `C` is rounded to odd in `f64` and then to nearest even in `f32`, which is the single
/// rounding of the exact value). A NaN code or a NaN `C` answers NaN; an infinite `C` answers
/// itself. **A model, not the hardware's sum**: the gfx1201 unit answers it wherever the sum is exact
/// in every order (products of a few binades, small integers, cancellations), and over a wide range
/// of magnitudes rounds its own way (window a49-fp8k), so a program run here is held to its data
/// movement and its epilogue bit for bit, and to the unit's sums only where those are exact.
pub(crate) fn fp8_wmma_element(left: &[u8; 16], right: &[u8; 16], c: u32) -> u32 {
    let mut sum = 0.0_f64;
    for (l, r) in left.iter().zip(right) {
        match (e4m3_value(*l), e4m3_value(*r)) {
            (Some(x), Some(y)) => sum += x * y,
            _ => return 0x7fc0_0000,
        }
    }
    let c = f64::from(f32::from_bits(c));
    if c.is_nan() {
        return 0x7fc0_0000;
    }
    if c.is_infinite() {
        return (c as f32).to_bits();
    }
    let total = c + sum;
    let error = (c - (total - (total - c))) + (sum - (total - c));
    let mut odd = total;
    if error != 0.0 && odd.to_bits() & 1 == 0 {
        // the neighbour of `total` on the side of the error, whose last bit is odd
        let toward = if (error > 0.0) == (total > 0.0) {
            1
        } else {
            -1_i64
        };
        odd = f64::from_bits((total.to_bits() as i64 + toward) as u64);
    }
    (odd as f32).to_bits()
}

impl Wave {
    fn scalar(&self, operand: &str, workgroup: u32) -> u32 {
        let operand = operand.trim();
        match operand {
            "ttmp9" => workgroup,
            "null" => 0,
            "exec_lo" => self.exec,
            "vcc_lo" => self.vcc,
            _ => match operand
                .strip_prefix('s')
                .and_then(|rest| rest.parse::<usize>().ok())
            {
                Some(index) => self.s[index],
                None => number(operand)
                    .unwrap_or_else(|| panic!("an operand this wave cannot read: {operand}")),
            },
        }
    }

    fn read(&self, operand: &str, lane: usize, workgroup: u32) -> u32 {
        let operand = operand.trim();
        // A VOP3 absolute-value modifier clears its sign bit.
        if let Some(inner) = operand
            .strip_prefix('|')
            .and_then(|rest| rest.strip_suffix('|'))
        {
            return self.read(inner, lane, workgroup) & 0x7fff_ffff;
        }
        // A VOP3 negation modifier on a vector source flips its sign bit.
        if let Some(negated) = operand.strip_prefix("-v") {
            return self.read(&format!("v{negated}"), lane, workgroup) ^ 0x8000_0000;
        }
        match operand
            .strip_prefix('v')
            .and_then(|rest| rest.parse::<usize>().ok())
        {
            Some(index) => self.v[lane][index],
            None => self.scalar(operand, workgroup),
        }
    }

    /// A sixty-four bit operand of one lane: a vector or scalar register pair.
    fn read_wide(&self, operand: &str, lane: usize) -> u64 {
        let (low, _) = range(operand);
        if operand.trim().starts_with('v') {
            u64::from(self.v[lane][low]) | (u64::from(self.v[lane][low + 1]) << 32)
        } else {
            u64::from(self.s[low]) | (u64::from(self.s[low + 1]) << 32)
        }
    }

    fn pair(&self, operand: &str) -> u64 {
        let (low, _) = range(operand);
        u64::from(self.s[low]) | (u64::from(self.s[low + 1]) << 32)
    }

    fn set_scalar(&mut self, operand: &str, value: u32) {
        match operand.trim() {
            "exec_lo" => self.exec = value,
            "vcc_lo" => self.vcc = value,
            other => self.s[index_of(other)] = value,
        }
    }

    fn active(&self, lane: usize) -> bool {
        self.exec >> lane & 1 == 1
    }
}

fn load(memory: &[u8], address: u64, bytes: usize) -> u32 {
    let at = usize::try_from(address).expect("an address inside the grid's memory");
    let mut word = 0_u32;
    for (index, byte) in memory[at..at + bytes].iter().enumerate() {
        word |= u32::from(*byte) << (8 * index);
    }
    word
}

fn load_word(memory: &[u8], address: u64) -> u32 {
    load(memory, address, 4)
}

fn store(memory: &mut [u8], address: u64, word: u32) {
    let at = usize::try_from(address).expect("an address inside the grid's memory");
    memory[at..at + 4].copy_from_slice(&word.to_le_bytes());
}

impl Grid {
    pub fn new(memory: Vec<u8>) -> Self {
        Self { memory, stale: 0 }
    }

    /// Runs `source` over `workgroups` workgroups of `threads` threads, with its kernel arguments
    /// at `kernarg` in the grid's memory. Workgroups run one after another; inside one, every wave
    /// runs until it ends or reaches the barrier, and the barrier releases when all have.
    pub fn dispatch(&mut self, source: &str, threads: usize, workgroups: u32, kernarg: u64) {
        assert_eq!(threads % LANES, 0, "a workgroup of whole waves");
        // A dual-issued pair `X :: Y` runs as its two operations in order (the programs pair only
        // operations that read nothing the other writes), each named without its `dual_`.
        let split: Vec<String> = source
            .lines()
            .map(|line| line.split("//").next().unwrap_or("").trim())
            .filter(|line| !line.is_empty() && (!line.starts_with('.') || line.starts_with(".L")))
            .flat_map(|line| {
                line.split(" :: ")
                    .map(|part| part.trim().replacen("v_dual_", "v_", 1))
                    .collect::<Vec<_>>()
            })
            .collect();
        let lines: Vec<&str> = split.iter().map(String::as_str).collect();
        let labels: HashMap<&str, usize> = lines
            .iter()
            .enumerate()
            .filter_map(|(index, line)| line.strip_suffix(':').map(|label| (label, index)))
            .collect();
        for workgroup in 0..workgroups {
            let mut lds = vec![0u8; 65_536];
            let mut waves: Vec<Wave> = (0..threads / LANES)
                .map(|wave| {
                    let mut state = Wave {
                        s: [0; 128],
                        v: vec![[self.stale; 256]; LANES],
                        exec: u32::MAX,
                        vcc: 0,
                        scc: false,
                        pc: 0,
                        done: false,
                        at_barrier: false,
                        late: VecDeque::new(),
                    };
                    state.s[0] = kernarg as u32;
                    state.s[1] = (kernarg >> 32) as u32;
                    for (lane, file) in state.v.iter_mut().enumerate() {
                        file[0] = (wave * LANES + lane) as u32;
                    }
                    state
                })
                .collect();
            loop {
                for wave in waves.iter_mut().filter(|wave| !wave.done) {
                    wave.at_barrier = false;
                    self.run(wave, &lines, &labels, workgroup, &mut lds);
                }
                if waves.iter().all(|wave| wave.done) {
                    break;
                }
                assert!(
                    waves.iter().all(|wave| wave.done || wave.at_barrier),
                    "a wave stopped neither at the barrier nor at the end"
                );
            }
        }
    }

    fn run(
        &mut self,
        wave: &mut Wave,
        lines: &[&str],
        labels: &HashMap<&str, usize>,
        workgroup: u32,
        lds: &mut [u8],
    ) {
        let mut steps = 0usize;
        while wave.pc < lines.len() {
            steps += 1;
            assert!(steps < 10_000_000, "a program that does not end");
            let line = lines[wave.pc];
            wave.pc += 1;
            if line.ends_with(':') {
                continue;
            }
            let (op, rest) = line.split_once(' ').unwrap_or((line, ""));
            // A DPP row shift on the first source: `row_shr:n bound_ctrl:0`.
            let (rest, row_shift) = match rest.split_once(" row_shr:") {
                Some((head, tail)) => (
                    head,
                    Some(
                        tail.split_whitespace()
                            .next()
                            .and_then(|n| n.parse::<usize>().ok())
                            .expect("a row shift"),
                    ),
                ),
                None => (rest, None),
            };
            // The other DPP lane maps on the first source (`quad_perm:[a,b,c,d]`, `row_half_mirror`,
            // `row_mirror`; the row and bank masks are whole), and a VOP3 `op_sel` on the result.
            let mut lane_map: Option<[usize; LANES]> = None;
            let mut high_half = false;
            let mut signed_bytes = (false, false);
            // of the mixed operations: the half a source is read from, and whether it is a half at all
            let (mut upper, mut is_half) = ([false; 3], [false; 3]);
            let rest = {
                let mut kept = String::new();
                for word in rest.split(' ') {
                    if let Some(perm) = word.strip_prefix("quad_perm:[") {
                        let picks: Vec<usize> = perm
                            .trim_end_matches(']')
                            .split(',')
                            .map(|n| n.parse().expect("a quad permutation"))
                            .collect();
                        lane_map = Some(std::array::from_fn(|lane| {
                            lane - lane % 4 + picks[lane % 4]
                        }));
                    } else if word == "row_half_mirror" {
                        lane_map = Some(std::array::from_fn(|lane| lane - lane % 8 + 7 - lane % 8));
                    } else if word == "row_mirror" {
                        lane_map = Some(std::array::from_fn(|lane| {
                            lane - lane % 16 + 15 - lane % 16
                        }));
                    } else if let Some(mask) = word.strip_prefix("row_xmask:") {
                        let mask: usize = mask.parse().expect("a lane mask");
                        lane_map = Some(std::array::from_fn(|lane| lane ^ mask));
                    } else if word.starts_with("row_mask:") || word.starts_with("bank_mask:") {
                    } else if let Some(select) = word.strip_prefix("op_sel:[") {
                        upper = selected(select);
                        high_half = upper[2];
                    } else if let Some(select) = word.strip_prefix("op_sel_hi:[") {
                        is_half = selected(select);
                    } else if let Some(signs) = word.strip_prefix("neg_lo:[") {
                        // `v_dot4_i32_iu8`'s signedness: the first two flags make its first and
                        // second sources signed bytes.
                        let flags: Vec<&str> = signs.trim_end_matches(']').split(',').collect();
                        signed_bytes = (flags.first() == Some(&"1"), flags.get(1) == Some(&"1"));
                    } else {
                        kept.push_str(word);
                        kept.push(' ');
                    }
                }
                kept
            };
            let rest = rest.trim_end();
            // the encoding suffix says nothing this model needs
            let op = op.strip_suffix("_e32").unwrap_or(op);
            let op = op.strip_suffix("_e64").unwrap_or(op);
            let op = op.strip_suffix("_dpp").unwrap_or(op);
            let operands: Vec<&str> = rest.split(',').flat_map(str::split_whitespace).collect();
            let offset = operands
                .iter()
                .find_map(|operand| operand.strip_prefix("offset:"))
                .map_or(0_i64, |text| {
                    i64::from(number(text).expect("an offset") as i32)
                });
            let operands: Vec<&str> = operands
                .into_iter()
                .filter(|operand| !operand.starts_with("offset:"))
                .collect();
            let wg = workgroup;
            match op {
                "s_endpgm" => {
                    wave.done = true;
                    return;
                }
                "s_wait_loadcnt" => wave.land(number(operands[0]).expect("a count") as usize),
                // A cache invalidation changes nothing in a model whose memory has no cache.
                op if op.starts_with("s_wait")
                    || op == "s_nop"
                    || op == "s_barrier_signal"
                    || op == "global_inv" => {}
                "s_barrier_wait" => {
                    wave.at_barrier = true;
                    return;
                }
                "s_load_dwordx16" | "s_load_dwordx8" | "s_load_dwordx4" | "s_load_dwordx2"
                | "s_load_dword" => {
                    let (low, high) = registers(operands[0]);
                    let base = wave.pair(operands[1]) + u64::from(wave.scalar(operands[2], wg));
                    for (index, register) in (low..=high).enumerate() {
                        wave.s[register] = load(&self.memory, base + 4 * index as u64, 4);
                    }
                }
                "s_mov_b32" => {
                    let value = wave.scalar(operands[1], wg);
                    wave.set_scalar(operands[0], value);
                }
                "s_lshl_b32" | "s_lshr_b32" | "s_and_b32" | "s_mul_i32" | "s_sub_u32"
                | "s_add_u32" | "s_add_i32" | "s_addc_u32" => {
                    let (a, b) = (wave.scalar(operands[1], wg), wave.scalar(operands[2], wg));
                    let (value, carry) = match op {
                        "s_lshl_b32" => (a << (b & 31), wave.scc),
                        "s_lshr_b32" => (a >> (b & 31), wave.scc),
                        "s_and_b32" => (a & b, a & b != 0),
                        "s_mul_i32" => (a.wrapping_mul(b), wave.scc),
                        "s_sub_u32" => (a.wrapping_sub(b), b > a),
                        "s_addc_u32" => {
                            let wide = u64::from(a) + u64::from(b) + u64::from(wave.scc);
                            (wide as u32, wide >> 32 != 0)
                        }
                        _ => {
                            let wide = u64::from(a) + u64::from(b);
                            (wide as u32, wide >> 32 != 0)
                        }
                    };
                    wave.set_scalar(operands[0], value);
                    wave.scc = carry;
                }
                "s_or_b32" | "s_xor_b32" | "s_and_not1_b32" | "s_min_u32" | "s_max_u32"
                | "s_mul_hi_u32" | "s_subb_u32" => {
                    let (a, b) = (wave.scalar(operands[1], wg), wave.scalar(operands[2], wg));
                    let (value, flag) = match op {
                        "s_or_b32" => (a | b, a | b != 0),
                        "s_xor_b32" => (a ^ b, a ^ b != 0),
                        "s_and_not1_b32" => (a & !b, a & !b != 0),
                        "s_min_u32" => (a.min(b), a < b),
                        "s_max_u32" => (a.max(b), a > b),
                        "s_mul_hi_u32" => (((u64::from(a) * u64::from(b)) >> 32) as u32, wave.scc),
                        _ => {
                            let wide = i64::from(a) - i64::from(b) - i64::from(wave.scc);
                            (wide as u32, wide < 0)
                        }
                    };
                    wave.set_scalar(operands[0], value);
                    wave.scc = flag;
                }
                "s_not_b32" => {
                    let value = !wave.scalar(operands[1], wg);
                    wave.set_scalar(operands[0], value);
                    wave.scc = value != 0;
                }
                "s_mov_b64" => {
                    let (low, _) = range(operands[0]);
                    let value = wave.pair(operands[1]);
                    wave.s[low] = value as u32;
                    wave.s[low + 1] = (value >> 32) as u32;
                }
                "s_lshr_b64" | "s_xor_b64" => {
                    let (low, _) = range(operands[0]);
                    let a = wave.pair(operands[1]);
                    let value = if op == "s_lshr_b64" {
                        a >> (wave.scalar(operands[2], wg) & 63)
                    } else {
                        a ^ wave.pair(operands[2])
                    };
                    wave.s[low] = value as u32;
                    wave.s[low + 1] = (value >> 32) as u32;
                    wave.scc = value != 0;
                }
                "v_writelane_b32" => {
                    let lane = wave.scalar(operands[2], wg) as usize;
                    let value = wave.scalar(operands[1], wg);
                    wave.v[lane][index_of(operands[0])] = value;
                }
                "v_add_co_u32" | "v_sub_co_u32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" => {
                    // VOP3b/VOP2 with a carry: `dst, carry-out, a, b[, carry-in]`; an inactive
                    // lane's carry-out bit is zero.
                    let destination = index_of(operands[0]);
                    let carry_in = if operands.len() > 4 {
                        wave.scalar(operands[4], wg)
                    } else {
                        0
                    };
                    let mut carry_out = 0_u32;
                    let mut written = Vec::with_capacity(LANES);
                    let exec = wave.exec;
                    for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
                        let (a, b) = (
                            i64::from(wave.read(operands[2], lane, wg)),
                            i64::from(wave.read(operands[3], lane, wg)),
                        );
                        let c = i64::from(carry_in >> lane & 1);
                        let wide = if op.starts_with("v_add") {
                            a + b + c
                        } else {
                            a - b - c
                        };
                        let carried = if op.starts_with("v_add") {
                            wide >> 32 != 0
                        } else {
                            wide < 0
                        };
                        carry_out |= u32::from(carried) << lane;
                        written.push((lane, wide as u32));
                    }
                    for (lane, value) in written {
                        wave.v[lane][destination] = value;
                    }
                    wave.set_scalar(operands[1], carry_out);
                }
                // **`v_wmma_i32_16x16x16_iu8`** in the gfx1201 layout the card was probed to have
                // (`evidence/TF-P01-016/wmma-prefill-foundation.md`): lane `l` byte `b` of the first
                // operand is `A[l % 16][8 (l / 16) + b]`, of the second `B[8 (l / 16) + b][l % 16]`,
                // and accumulator register `r` of lane `l` is `D[8 (l / 16) + r][l % 16]`; the
                // products' bytes are signed or unsigned by `neg_lo`, the sums exact (wrapping).
                "v_wmma_i32_16x16x16_iu8" => {
                    let (d, _) = registers(operands[0]);
                    let (a, _) = registers(operands[1]);
                    let (b, _) = registers(operands[2]);
                    let (c, _) = registers(operands[3]);
                    let byte = |word: u32, at: usize, signed: bool| -> i32 {
                        let value = (word >> (8 * (at % 4))) & 0xff;
                        if signed {
                            i32::from(value as u8 as i8)
                        } else {
                            value as i32
                        }
                    };
                    let element = |lane: usize, base: usize, at: usize, signed: bool| -> i32 {
                        byte(wave.v[lane][base + at / 4], at, signed)
                    };
                    let mut result = [[0_u32; 8]; LANES];
                    for (lane, out) in result.iter_mut().enumerate() {
                        let column = lane % 16;
                        for (r, word) in out.iter_mut().enumerate() {
                            let row = 8 * (lane / 16) + r;
                            let mut sum = wave.v[lane][c + r] as i32;
                            for k in 0..16 {
                                let left = element(row + 16 * (k / 8), a, k % 8, signed_bytes.0);
                                let right =
                                    element(column + 16 * (k / 8), b, k % 8, signed_bytes.1);
                                sum = sum.wrapping_add(left.wrapping_mul(right));
                            }
                            *word = sum as u32;
                        }
                    }
                    for (lane, out) in result.iter().enumerate() {
                        for (r, word) in out.iter().enumerate() {
                            wave.v[lane][d + r] = *word;
                        }
                    }
                }
                // **`v_wmma_f32_16x16x16_f16`** in the same operand layout, sixteen bits an element, so an operand has four
                // registers a lane. **A model, not the card's sum**: every sum is exact here and rounded once. The card adds four
                // products at a time and cuts what lies far below the largest, so it answers this where a sum is exact in
                // every order and lies within `2^-22` of the magnitudes added elsewhere (`nano_tower::instructions`).
                "v_wmma_f32_16x16x16_f16" => {
                    let [d, a, b, c] = [0, 1, 2, 3].map(|at: usize| registers(operands[at]).0);
                    let element = |lane: usize, base: usize, at: usize| -> f64 {
                        let word = wave.v[lane][base + at / 2] >> (16 * (at % 2));
                        f64::from(super::lane::f16_to_f32(word as u16))
                    };
                    let result: Vec<[u32; 8]> = (0..LANES)
                        .map(|lane| {
                            std::array::from_fn(|r| {
                                let row = 8 * (lane / 16) + r;
                                let products = (0..16).map(|k| {
                                    let far = 16 * (k / 8);
                                    element(row + far, a, k % 8)
                                        * element(lane % 16 + far, b, k % 8)
                                });
                                once(f64::from(f(wave.v[lane][c + r])) + products.sum::<f64>())
                            })
                        })
                        .collect();
                    for (lane, out) in result.iter().enumerate() {
                        wave.v[lane][d..d + 8].copy_from_slice(out);
                    }
                }
                // **A transposing load**: of every eight lanes, lane `i` answers half `i` of each lane's sixteen bytes.
                "global_load_tr_b128" => {
                    let (low, _) = registers(operands[0]);
                    let given: Vec<[u32; 8]> = (0..LANES)
                        .map(|lane| {
                            let address = (wave.pair(operands[2]) as i64
                                + i64::from(wave.read(operands[1], lane, wg))
                                + offset) as u64;
                            std::array::from_fn(|i| load(&self.memory, address + 2 * i as u64, 2))
                        })
                        .collect();
                    let words = (0..4 * LANES).map(|at| {
                        let (lane, r) = (at / 4, at % 4);
                        let half = |at: usize| given[lane - lane % 8 + at][lane % 8];
                        (lane, low + r, half(2 * r) | (half(2 * r + 1) << 16))
                    });
                    wave.loads(words.collect());
                }
                // **`v_wmma_f32_16x16x16_fp8_fp8`** in the same operand layout (lane `l` byte `b` of
                // the first operand is `A[l % 16][8 (l / 16) + b]`, of the second
                // `B[8 (l / 16) + b][l % 16]`, accumulator register `r` of lane `l` is
                // `D[8 (l / 16) + r][l % 16]`), every byte an OCP E4M3 code; each `D` is
                // [`fp8_wmma_element`] of its sixteen products and its `C`.
                "v_wmma_f32_16x16x16_fp8_fp8" => {
                    let (d, _) = registers(operands[0]);
                    let (a, _) = registers(operands[1]);
                    let (b, _) = registers(operands[2]);
                    let (c, _) = registers(operands[3]);
                    let code = |lane: usize, base: usize, at: usize| -> u8 {
                        (wave.v[lane][base + at / 4] >> (8 * (at % 4))) as u8
                    };
                    let mut result = [[0_u32; 8]; LANES];
                    for (lane, out) in result.iter_mut().enumerate() {
                        let column = lane % 16;
                        for (r, word) in out.iter_mut().enumerate() {
                            let row = 8 * (lane / 16) + r;
                            let mut left = [0_u8; 16];
                            let mut right = [0_u8; 16];
                            for k in 0..16 {
                                left[k] = code(row + 16 * (k / 8), a, k % 8);
                                right[k] = code(column + 16 * (k / 8), b, k % 8);
                            }
                            *word = fp8_wmma_element(&left, &right, wave.v[lane][c + r]);
                        }
                    }
                    for (lane, out) in result.iter().enumerate() {
                        for (r, word) in out.iter().enumerate() {
                            wave.v[lane][d + r] = *word;
                        }
                    }
                }
                op if op.starts_with("v_cmp_") && op.ends_with("_u64") => {
                    let mut mask = 0_u32;
                    let exec = wave.exec;
                    for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
                        let (a, b) = (
                            wave.read_wide(operands[1], lane),
                            wave.read_wide(operands[2], lane),
                        );
                        let holds = match op {
                            "v_cmp_lt_u64" => a < b,
                            "v_cmp_le_u64" => a <= b,
                            "v_cmp_gt_u64" => a > b,
                            "v_cmp_eq_u64" => a == b,
                            other => panic!("a comparison this wave does not model: {other}"),
                        };
                        mask |= u32::from(holds) << lane;
                    }
                    wave.set_scalar(operands[0], mask);
                }
                op if op.starts_with("ds_load_b") || op.starts_with("ds_store_b") => {
                    let words = match op
                        .trim_start_matches("ds_load_b")
                        .trim_start_matches("ds_store_b")
                    {
                        "32" => 1,
                        "64" => 2,
                        "96" => 3,
                        "128" => 4,
                        other => panic!("a local width this wave does not model: {other}"),
                    };
                    let exec = wave.exec;
                    let load = op.starts_with("ds_load");
                    for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
                        let (data, address) = if load {
                            (operands[0], operands[1])
                        } else {
                            (operands[1], operands[0])
                        };
                        let address = (i64::from(wave.read(address, lane, wg)) + offset) as u64;
                        let (low, _) = registers(data);
                        for word in 0..words {
                            let at = address + 4 * word as u64;
                            if load {
                                wave.v[lane][low + word] = load_word(lds, at);
                            } else {
                                store(lds, at, wave.v[lane][low + word]);
                            }
                        }
                    }
                }
                "ds_add_u32" | "ds_min_u32" | "ds_max_u32" | "ds_or_b32" | "ds_add_u64" => {
                    let exec = wave.exec;
                    for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
                        let address = (i64::from(wave.read(operands[0], lane, wg)) + offset) as u64;
                        if op == "ds_add_u64" {
                            let held = u64::from(load_word(lds, address))
                                | (u64::from(load_word(lds, address + 4)) << 32);
                            let value = held.wrapping_add(wave.read_wide(operands[1], lane));
                            store(lds, address, value as u32);
                            store(lds, address + 4, (value >> 32) as u32);
                        } else {
                            let held = load_word(lds, address);
                            let data = wave.read(operands[1], lane, wg);
                            let value = match op {
                                "ds_add_u32" => held.wrapping_add(data),
                                "ds_min_u32" => held.min(data),
                                "ds_max_u32" => held.max(data),
                                _ => held | data,
                            };
                            store(lds, address, value);
                        }
                    }
                }
                "s_bfe_u32" => {
                    let value = wave.scalar(operands[1], wg);
                    let field = wave.scalar(operands[2], wg);
                    let (offset, width) = (field & 31, (field >> 16) & 0x7f);
                    let mask = if width >= 32 {
                        u32::MAX
                    } else {
                        (1_u32 << width) - 1
                    };
                    let extracted = (value >> offset) & mask;
                    wave.set_scalar(operands[0], extracted);
                    wave.scc = extracted != 0;
                }
                "s_cmp_eq_u32" => {
                    wave.scc = wave.scalar(operands[0], wg) == wave.scalar(operands[1], wg);
                }
                "s_cmp_lt_u32" => {
                    wave.scc = wave.scalar(operands[0], wg) < wave.scalar(operands[1], wg);
                }
                "s_cmp_ge_u32" => {
                    wave.scc = wave.scalar(operands[0], wg) >= wave.scalar(operands[1], wg);
                }
                "s_cmp_gt_u32" => {
                    wave.scc = wave.scalar(operands[0], wg) > wave.scalar(operands[1], wg);
                }
                "s_cmp_le_u32" => {
                    wave.scc = wave.scalar(operands[0], wg) <= wave.scalar(operands[1], wg);
                }
                "s_bitcmp1_b32" => {
                    wave.scc = wave.scalar(operands[0], wg) >> (wave.scalar(operands[1], wg) & 31)
                        & 1
                        == 1;
                }
                "s_bitset0_b32" => {
                    let bit = wave.scalar(operands[1], wg) & 31;
                    let value = wave.scalar(operands[0], wg) & !(1 << bit);
                    wave.set_scalar(operands[0], value);
                }
                "s_cmp_lg_u32" => {
                    wave.scc = wave.scalar(operands[0], wg) != wave.scalar(operands[1], wg);
                }
                "s_cmp_lg_u64" => {
                    wave.scc = wave.pair(operands[0]) != u64::from(wave.scalar(operands[1], wg));
                }
                "s_cmp_eq_u64" => {
                    wave.scc = wave.pair(operands[0]) == u64::from(wave.scalar(operands[1], wg));
                }
                "s_cselect_b32" => {
                    let value = if wave.scc {
                        wave.scalar(operands[1], wg)
                    } else {
                        wave.scalar(operands[2], wg)
                    };
                    wave.set_scalar(operands[0], value);
                }
                "s_cbranch_scc1" => {
                    if wave.scc {
                        wave.pc = labels[operands[0]];
                    }
                }
                "s_cbranch_scc0" => {
                    if !wave.scc {
                        wave.pc = labels[operands[0]];
                    }
                }
                "s_cbranch_vccz" => {
                    if wave.vcc == 0 {
                        wave.pc = labels[operands[0]];
                    }
                }
                "s_cbranch_execz" => {
                    if wave.exec == 0 {
                        wave.pc = labels[operands[0]];
                    }
                }
                "s_branch" => wave.pc = labels[operands[0]],
                "s_and_saveexec_b32" => {
                    let previous = wave.exec;
                    wave.set_scalar(operands[0], previous);
                    wave.exec = previous & wave.scalar(operands[1], wg);
                    wave.scc = wave.exec != 0;
                }
                "v_readlane_b32" => {
                    let lane = wave.scalar(operands[2], wg) as usize;
                    let value = wave.v[lane][index_of(operands[1])];
                    wave.set_scalar(operands[0], value);
                }
                "v_readfirstlane_b32" => {
                    let lane = (0..LANES).find(|lane| wave.active(*lane)).unwrap_or(0);
                    let value = wave.read(operands[1], lane, wg);
                    wave.set_scalar(operands[0], value);
                }
                op if op.starts_with("v_cmp_") => {
                    let mut mask = 0_u32;
                    let exec = wave.exec;
                    for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
                        let (a, b) = (
                            wave.read(operands[1], lane, wg),
                            wave.read(operands[2], lane, wg),
                        );
                        let holds = match op {
                            // the classes asked for here: a NaN of either kind, and plus infinity
                            "v_cmp_class_f32" if b == 0x203 => {
                                f(a).is_nan() || f(a) == f32::INFINITY
                            }
                            "v_cmp_lt_u32" => a < b,
                            "v_cmp_gt_u32" => a > b,
                            "v_cmp_ge_u32" => a >= b,
                            "v_cmp_eq_u32" => a == b,
                            "v_cmp_u_f32" => f(a).is_nan() || f(b).is_nan(),
                            "v_cmp_gt_f32" => f(a) > f(b),
                            "v_cmp_lt_f32" => f(a) < f(b),
                            "v_cmp_le_f32" => f(a) <= f(b),
                            "v_cmp_ge_f32" => f(a) >= f(b),
                            "v_cmp_eq_f32" => f(a) == f(b),
                            "v_cmp_le_u32" => a <= b,
                            "v_cmp_ne_u32" => a != b,
                            // unordered: true for a NaN operand
                            "v_cmp_neq_f32" => f(a) != f(b),
                            other => panic!("a comparison this wave does not model: {other}"),
                        };
                        mask |= u32::from(holds) << lane;
                    }
                    wave.set_scalar(operands[0], mask);
                }
                "v_permlanex16_b32" => {
                    let (low, high) = (wave.scalar(operands[2], wg), wave.scalar(operands[3], wg));
                    let source = index_of(operands[1]);
                    let before: Vec<u32> = (0..LANES).map(|lane| wave.v[lane][source]).collect();
                    let destination = index_of(operands[0]);
                    let exec = wave.exec;
                    for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
                        let position = lane % 16;
                        let select = if position < 8 {
                            low >> (4 * position) & 15
                        } else {
                            high >> (4 * (position - 8)) & 15
                        } as usize;
                        let other_row = if lane < 16 { 16 } else { 0 };
                        wave.v[lane][destination] = before[other_row + select];
                    }
                }
                "global_load_dword" | "global_load_dwordx2" | "global_load_dwordx4" => {
                    let (low, high) = registers(operands[0]);
                    let exec = wave.exec;
                    let mut words = Vec::new();
                    for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
                        let address = (wave.pair(operands[2]) as i64
                            + i64::from(wave.read(operands[1], lane, wg))
                            + offset) as u64;
                        words.extend((low..=high).enumerate().map(|(index, register)| {
                            let word = load(&self.memory, address + 4 * index as u64, 4);
                            (lane, register, word)
                        }));
                    }
                    wave.loads(words);
                }
                "global_store_dword" | "global_store_dwordx2" | "global_store_dwordx4" => {
                    let (low, high) = registers(operands[1]);
                    let exec = wave.exec;
                    for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
                        let address = (wave.pair(operands[2]) as i64
                            + i64::from(wave.read(operands[0], lane, wg))
                            + offset) as u64;
                        for (index, register) in (low..=high).enumerate() {
                            store(
                                &mut self.memory,
                                address + 4 * index as u64,
                                wave.v[lane][register],
                            );
                        }
                    }
                }
                "global_load_u8" => {
                    let destination = index_of(operands[0]);
                    let exec = wave.exec;
                    let mut words = Vec::new();
                    for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
                        let address = (wave.pair(operands[2]) as i64
                            + i64::from(wave.read(operands[1], lane, wg))
                            + offset) as u64;
                        words.push((lane, destination, load(&self.memory, address, 1)));
                    }
                    wave.loads(words);
                }
                "global_store_byte" | "global_store_b8" => {
                    let exec = wave.exec;
                    for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
                        let address = (wave.pair(operands[2]) as i64
                            + i64::from(wave.read(operands[0], lane, wg))
                            + offset) as u64;
                        let at = usize::try_from(address).expect("an address inside the memory");
                        self.memory[at] = wave.read(operands[1], lane, wg) as u8;
                    }
                }
                "global_load_u16" => {
                    let destination = index_of(operands[0]);
                    let exec = wave.exec;
                    let mut words = Vec::new();
                    for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
                        let address = (wave.pair(operands[2]) as i64
                            + i64::from(wave.read(operands[1], lane, wg))
                            + offset) as u64;
                        words.push((lane, destination, load(&self.memory, address, 2)));
                    }
                    wave.loads(words);
                }
                "global_store_short" => {
                    let exec = wave.exec;
                    for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
                        let address = (wave.pair(operands[2]) as i64
                            + i64::from(wave.read(operands[0], lane, wg))
                            + offset) as u64;
                        let at = usize::try_from(address).expect("an address inside the memory");
                        let half = wave.read(operands[1], lane, wg) as u16;
                        self.memory[at..at + 2].copy_from_slice(&half.to_le_bytes());
                    }
                }
                op if op.starts_with("v_") => {
                    // A vector operation lane by lane, every source read before any lane writes.
                    let destination = index_of(operands[0]);
                    let mut written = Vec::with_capacity(LANES);
                    let exec = wave.exec;
                    for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
                        let source = |index: usize| wave.read(operands[index], lane, wg);
                        let first = match row_shift {
                            // Bound control: a lane whose source is outside its row reads zero.
                            Some(shift) if lane % 16 < shift => 0,
                            Some(shift) => wave.read(operands[1], lane - shift, wg),
                            None => match lane_map {
                                Some(map) => wave.read(operands[1], map[lane], wg),
                                None => source(1),
                            },
                        };
                        let value = match op {
                            "v_mov_b32" => first,
                            "v_lshlrev_b32" => source(2) << (first & 31),
                            "v_lshrrev_b32" => source(2) >> (first & 31),
                            "v_and_b32" => first & source(2),
                            "v_xor_b32" => first ^ source(2),
                            "v_add_u32" | "v_add_nc_u32" => first.wrapping_add(source(2)),
                            "v_ashrrev_i32" => ((source(2) as i32) >> (first & 31)) as u32,
                            "v_floor_f32" => f(first).floor().to_bits(),
                            "v_cvt_i32_f32" => f(first) as i32 as u32,
                            "v_ldexp_f32" => {
                                let scaled = f64::from(f(first)) * 2f64.powi(source(2) as i32);
                                (scaled as f32).to_bits()
                            }
                            "v_mul_hi_u32" => {
                                ((u64::from(first) * u64::from(source(2))) >> 32) as u32
                            }
                            "v_add3_u32" => first.wrapping_add(source(2)).wrapping_add(source(3)),
                            "v_bfe_u32" => {
                                let width = source(3) & 31;
                                (first >> (source(2) & 31)) & ((1_u32 << width) - 1)
                            }
                            "v_perm_b32" => {
                                let bytes = (u64::from(first) << 32) | u64::from(source(2));
                                let selector = source(3);
                                (0..4).fold(0_u32, |word, at| {
                                    let pick = (selector >> (8 * at)) & 0xff;
                                    let byte = match pick {
                                        0..=7 => ((bytes >> (8 * pick)) & 0xff) as u32,
                                        // the sign of the byte's odd neighbour, repeated
                                        8..=11 => {
                                            let bit = 16 * (pick - 8) + 15;
                                            if (bytes >> bit) & 1 == 1 { 0xff } else { 0 }
                                        }
                                        12 => 0,
                                        _ => 0xff,
                                    };
                                    word | (byte << (8 * at))
                                })
                            }
                            "v_lshl_add_u32" => (first << (source(2) & 31)).wrapping_add(source(3)),
                            "v_sub_u32" => first.wrapping_sub(source(2)),
                            "v_mul_lo_u32" => first.wrapping_mul(source(2)),
                            "v_cndmask_b32" | "v_cndmask_b32_e64" => {
                                if wave.scalar(operands[3], wg) >> lane & 1 == 1 {
                                    source(2)
                                } else {
                                    first
                                }
                            }
                            "v_cvt_f32_u32" => (first as f32).to_bits(),
                            "v_cvt_f32_i32" => (first as i32 as f32).to_bits(),
                            "v_max_u32" => first.max(source(2)),
                            "v_min_u32" => first.min(source(2)),
                            "v_lshl_or_b32" => (first << (source(2) & 31)) | source(3),
                            "v_and_or_b32" => (first & source(2)) | source(3),
                            "v_mul_u32_u24" => {
                                (first & 0xff_ffff).wrapping_mul(source(2) & 0xff_ffff)
                            }
                            // A four-byte dot product into a 32-bit accumulator, each source's
                            // bytes signed or unsigned by `neg_lo`; exact (wrapping as the card).
                            "v_dot4_i32_iu8" => {
                                let byte = |word: u32, at: u32, signed: bool| -> i32 {
                                    let value = (word >> (8 * at)) & 0xff;
                                    if signed {
                                        i32::from(value as u8 as i8)
                                    } else {
                                        value as i32
                                    }
                                };
                                let second = source(2);
                                (0..4).fold(source(3) as i32, |sum, at| {
                                    sum.wrapping_add(
                                        byte(first, at, signed_bytes.0).wrapping_mul(byte(
                                            second,
                                            at,
                                            signed_bytes.1,
                                        )),
                                    )
                                }) as u32
                            }
                            // **The IEEE division idiom, modelled by its result**: the scale and
                            // the fused step leave their first operand, and the fixup answers the
                            // correctly rounded quotient of its third operand by its second. The
                            // idiom is the card's to prove; this keeps the program's dataflow.
                            "v_div_scale_f32" => source(2),
                            "v_div_fmas_f32" => {
                                f(first).mul_add(f(source(2)), f(source(3))).to_bits()
                            }
                            "v_div_fixup_f32" => (f(source(3)) / f(source(2))).to_bits(),
                            "v_cvt_u32_f32" => f(first).max(0.0) as u32,
                            "v_trunc_f32" => f(first).trunc().to_bits(),
                            "v_fract_f32" => (f(first) - f(first).floor()).to_bits(),
                            "v_add_f32" => (f(first) + f(source(2))).to_bits(),
                            "v_sub_f32" => (f(first) - f(source(2))).to_bits(),
                            "v_subrev_f32" => (f(source(2)) - f(first)).to_bits(),
                            "v_mul_f32" => (f(first) * f(source(2))).to_bits(),
                            "v_fmac_f32" => f(first)
                                .mul_add(f(source(2)), f(wave.v[lane][destination]))
                                .to_bits(),
                            "v_fma_f32" => f(first).mul_add(f(source(2)), f(source(3))).to_bits(),
                            "v_alignbit_b32" => {
                                (((u64::from(first) << 32) | u64::from(source(2)))
                                    >> (source(3) & 31)) as u32
                            }
                            "v_rcp_f32" | "v_rcp_iflag_f32" => once(1.0 / f64::from(f(first))),
                            "v_sqrt_f32" => once(f64::from(f(first)).sqrt()),
                            "v_exp_f32" => once(f64::from(f(first)).exp2()),
                            "v_log_f32" => once(f64::from(f(first)).log2()),
                            "v_sin_f32" => {
                                once((f64::from(f(first)) * std::f64::consts::TAU).sin())
                            }
                            "v_cos_f32" => {
                                once((f64::from(f(first)) * std::f64::consts::TAU).cos())
                            }
                            "v_cvt_f16_f32" => {
                                u32::from(super::lane::f64_to_f16(f64::from(f(first))))
                            }
                            "v_pack_b32_f16" => (first & 0xffff) | (source(2) << 16),
                            "v_cvt_f32_f16" => super::lane::f16_to_f32(first as u16).to_bits(),
                            // the IEEE maximum: a NaN operand yields the other
                            "v_max_f32" => number_extreme(first, source(2), true),
                            "v_cvt_pk_rtz_f16_f32" => {
                                u32::from(f32_to_f16_toward_zero(first))
                                    | (u32::from(f32_to_f16_toward_zero(source(2))) << 16)
                            }
                            "v_or_b32" => first | source(2),
                            "v_sub_nc_u32" => first.wrapping_sub(source(2)),
                            "v_subrev_nc_u32" => source(2).wrapping_sub(first),
                            "v_max_i32" => (first as i32).max(source(2) as i32) as u32,
                            "v_rndne_f32" => f(first).round_ties_even().to_bits(),
                            "v_max_num_f32" => number_extreme(first, source(2), true),
                            "v_min_num_f32" => number_extreme(first, source(2), false),
                            "v_maximum_f32" => propagating_extreme(first, source(2), true),
                            "v_minimum_f32" => propagating_extreme(first, source(2), false),
                            "v_maximum3_f32" => {
                                let two = propagating_extreme(first, source(2), true);
                                propagating_extreme(two, source(3), true)
                            }
                            // the card answers this one or a neighbour of it, and takes what is below the normal
                            // numbers as zero
                            "v_rsq_f32" => {
                                let normal = first & 0x7f80_0000 != 0;
                                let taken = if normal { first } else { first & 0x8000_0000 };
                                once(1.0 / f64::from(f(taken)).sqrt())
                            }
                            "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
                                let [a, b, c] = [0, 1, 2].map(|at: usize| {
                                    let word = source(at + 1);
                                    if is_half[at] {
                                        // a sign or a magnitude is the half's own, which the read above does not know
                                        assert!(
                                            operands[at + 1].starts_with('v'),
                                            "a modifier on a half: {line}"
                                        );
                                        let word = word >> if upper[at] { 16 } else { 0 };
                                        super::lane::f16_to_f32(word as u16)
                                    } else {
                                        f(word)
                                    }
                                });
                                let sum = f64::from(a) * f64::from(b) + f64::from(c);
                                let held = wave.v[lane][destination];
                                let half = || u32::from(super::lane::f64_to_f16(sum));
                                match op {
                                    "v_fma_mix_f32" => once(sum),
                                    "v_fma_mixlo_f16" => (held & 0xffff_0000) | half(),
                                    _ => (held & 0xffff) | (half() << 16),
                                }
                            }
                            "v_med3_num_f32" => number_median(first, source(2), source(3)),
                            // two E4M3 codes into the low half, or the high one under op_sel
                            "v_cvt_pk_fp8_f32" => {
                                let pair = u32::from(f32_to_e4m3(first))
                                    | (u32::from(f32_to_e4m3(source(2))) << 8);
                                let held = wave.v[lane][destination];
                                if high_half {
                                    (held & 0xffff) | (pair << 16)
                                } else {
                                    (held & 0xffff_0000) | pair
                                }
                            }
                            other => panic!("an instruction this wave does not model: {other}"),
                        };
                        written.push((lane, value));
                    }
                    for (lane, value) in written {
                        wave.v[lane][destination] = value;
                    }
                }
                other => panic!("an instruction this wave does not model: {other} ({line})"),
            }
        }
        wave.done = true;
    }
}

#[cfg(test)]
mod tests {
    use super::Grid;

    /// The interpreter's cross-lane instructions, on values whose answer is known: a row shift
    /// sums sixteen lanes into lane fifteen, and the cross-row permutation swaps the halves.
    #[test]
    fn row_shifts_sum_a_row_and_the_permutation_swaps_its_halves() {
        let source = "\
            s_load_dwordx2 s[2:3], s[0:1], 0x0
            v_cvt_f32_u32 v2, v0
            v_add_f32 v2, v2, v2 row_shr:1 bound_ctrl:0
            v_add_f32 v2, v2, v2 row_shr:2 bound_ctrl:0
            v_add_f32 v2, v2, v2 row_shr:4 bound_ctrl:0
            v_add_f32 v2, v2, v2 row_shr:8 bound_ctrl:0
            s_mov_b32 s28, 0x76543210
            s_mov_b32 s29, 0xfedcba98
            v_permlanex16_b32 v3, v0, s28, s29
            v_lshlrev_b32 v4, 3, v0
            global_store_dwordx2 v4, v[2:3], s[2:3]
            s_endpgm";
        let mut memory = vec![0u8; 4096];
        memory[0..8].copy_from_slice(&1024_u64.to_le_bytes());
        let mut grid = Grid::new(memory);
        grid.dispatch(source, 32, 1, 0);
        let word = |lane: usize, index: usize| {
            let at = 1024 + lane * 8 + index * 4;
            u32::from_le_bytes(grid.memory[at..at + 4].try_into().unwrap())
        };
        // lane 15 holds 0 + 1 + ... + 15; lane 31 holds 16 + ... + 31
        assert_eq!(f32::from_bits(word(15, 0)), 120.0);
        assert_eq!(f32::from_bits(word(31, 0)), 376.0);
        assert_eq!(word(3, 1), 19, "lane 3 reads lane 19");
        assert_eq!(word(19, 1), 3, "lane 19 reads lane 3");
    }

    /// Writes `value` little-endian at `at`, as the host's argument builders write each field.
    fn put(memory: &mut [u8], at: usize, value: u64) {
        memory[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }

    fn pseudo_random(seed: u64, index: usize) -> f32 {
        let mut value = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(index as u64)
            .wrapping_mul(1_442_695_040_888_963_407);
        value ^= value >> 33;
        ((value % 2_003) as f32 - 1_001.0) / 512.0
    }

    /// **`RotaryImrope` is `RotaryPartial` at each pair's own stream's position, bit for bit, on the
    /// CPU** (ADR-0065 slice S4a-2). Six rows of three heads of 256 turned over 64, as the Qwen 3.8
    /// full-attention layers turn them: a text row (three equal ids), the rows of a 3-wide image
    /// run, and a text row after it. Each row is then turned alone by `RotaryPartial` from each of
    /// its three ids, and every pair of the IMROPE answer must be the pair of the turn of its
    /// stream — `t` for `j % 3 == 0`, `row` for 1, `column` for 2 under the sections 11, 11, 10 —
    /// and every element past the rotated width untouched. A row of three equal ids is therefore
    /// `RotaryPartial`'s row whole.
    ///
    /// **Mutation caught:** a stream read from the wrong slot of the row's ids, the sections'
    /// bound off by one pair, a row's ids read from another row, or the first position added.
    #[test]
    fn the_imrope_rotary_is_the_partial_rotary_at_each_pairs_stream() {
        use crate::kernels::small;
        const HEAD: usize = 256;
        const ROTATED: usize = 64;
        const HEADS: usize = 3;
        let ids: [[u32; 3]; 6] = [
            [7, 7, 7],
            [10, 10, 10],
            [10, 10, 11],
            [10, 10, 12],
            [10, 11, 10],
            [4_000, 4_000, 4_000],
        ];
        let rows = ids.len();
        let values = rows * HEADS * HEAD;
        let (table, turned, alone) = (1_024_usize, 4_096, 65_536);
        let mut memory = vec![0u8; 131_072];
        for index in 0..values {
            let at = turned + 4 * index;
            memory[at..at + 4].copy_from_slice(&pseudo_random(19, index).to_le_bytes());
        }
        for (row, row_ids) in ids.iter().enumerate() {
            for (k, id) in row_ids.iter().enumerate() {
                let at = table + 16 * row + 4 * k;
                memory[at..at + 4].copy_from_slice(&id.to_le_bytes());
            }
        }
        let original = memory[turned..turned + 4 * values].to_vec();
        let base = 10_000_000.0_f32;
        let inverse = 1.0 / ROTATED as f32;
        // `rotary_imrope_arguments`: the rotary's block at a first position of 99 (unread), then
        // the table and the three sections
        for (at, value) in [
            (0, turned as u64),
            (8, HEAD as u64),
            (12, ROTATED as u64),
            (16, HEADS as u64),
            (20, 99),
            (32, u64::from(base.to_bits())),
            (36, u64::from(inverse.to_bits())),
            (0x40, table as u64),
            (0x48, 11),
            (0x4c, 11),
            (0x50, 10),
        ] {
            put(&mut memory, at, value);
        }
        let mut grid = Grid::new(memory);
        grid.dispatch(&small::rotary_imrope(), 256, (rows * HEADS) as u32, 0);
        let word = |memory: &[u8], at: usize| {
            u32::from_le_bytes(memory[at..at + 4].try_into().expect("a word"))
        };
        let row_bytes = HEADS * HEAD * 4;
        let mut checked = 0;
        for (row, row_ids) in ids.iter().enumerate() {
            for (k, position) in row_ids.iter().enumerate() {
                // the row alone, turned by the partial rotary at this stream's position
                let mut memory = grid.memory.clone();
                let from = turned + row * row_bytes;
                memory[alone..alone + row_bytes]
                    .copy_from_slice(&original[row * row_bytes..(row + 1) * row_bytes]);
                for (at, value) in [
                    (512, alone as u64),
                    (520, HEAD as u64),
                    (524, ROTATED as u64),
                    (528, HEADS as u64),
                    (532, u64::from(*position)),
                    (544, u64::from(base.to_bits())),
                    (548, u64::from(inverse.to_bits())),
                ] {
                    put(&mut memory, at, value);
                }
                let mut partial = Grid::new(memory);
                partial.dispatch(&small::rotary_partial(), 256, HEADS as u32, 512);
                for head in 0..HEADS {
                    for pair in (0..ROTATED / 2).filter(|pair| pair % 3 == k) {
                        for element in [pair, pair + ROTATED / 2] {
                            let offset = 4 * (head * HEAD + element);
                            assert_eq!(
                                word(&grid.memory, from + offset),
                                word(&partial.memory, alone + offset),
                                "row {row} head {head} pair {pair} element {element}"
                            );
                            checked += 1;
                        }
                    }
                }
            }
            for head in 0..HEADS {
                for element in ROTATED..HEAD {
                    let offset = 4 * (head * HEAD + element);
                    assert_eq!(
                        word(&grid.memory, turned + row * row_bytes + offset),
                        word(&original, row * row_bytes + offset),
                        "row {row} element {element} is past the rotated width"
                    );
                }
            }
        }
        assert_eq!(checked, rows * HEADS * ROTATED);
    }

    /// **`HeadNormRotary` against `RmsRow` then `RotaryPartial`, bit for bit, on the CPU**
    /// (TF-P02-079 speed review, M-1). Five rows of four heads of 128 from position 37: the
    /// generated sources of the three programs, their arguments laid out as the host's
    /// `norm_arguments`, `rotary_arguments` and `head_norm_rotary_arguments` lay them, run whole
    /// by the wave interpreter. Every value of the fused output must equal the two-step output.
    ///
    /// **Mutation caught:** a wrong pair index in the fused program (`l & 15` to `l & 31`), a
    /// wrong partner lane, a lost row shift, the norm's scale before the weight, or the halves'
    /// formulas swapped.
    #[test]
    fn the_fused_head_program_is_the_norm_then_the_rotary_bit_for_bit() {
        use crate::kernels::{norm_row, small};
        const HEAD: usize = 128;
        let (rows, heads, first) = (5_usize, 4_usize, 37_u64);
        let values = rows * heads * HEAD;
        let (source, weights, separate, fused) = (4_096_usize, 20_480, 24_576, 40_960);
        let mut memory = vec![0u8; 65_536];
        for index in 0..values {
            let at = source + 4 * index;
            memory[at..at + 4].copy_from_slice(&pseudo_random(7, index).to_le_bytes());
        }
        for index in 0..HEAD {
            let at = weights + 4 * index;
            let weight = 1.0 + pseudo_random(11, index) / 4.0;
            memory[at..at + 4].copy_from_slice(&weight.to_le_bytes());
        }
        let (epsilon, inverse, base) = (1e-6_f32, 1.0 / HEAD as f32, 3_500_000.0_f32);
        // `norm_arguments`: output, input, weight, width, epsilon, 1/width, source stride.
        for (at, value) in [
            (0, separate as u64),
            (8, source as u64),
            (16, weights as u64),
            (24, HEAD as u64),
            (32, u64::from(epsilon.to_bits())),
            (36, u64::from(inverse.to_bits())),
            (40, HEAD as u64),
        ] {
            put(&mut memory, at, value);
        }
        // `rotary_arguments`: values, head width, rotated width, heads, first, base, 1/rotated.
        for (at, value) in [
            (256, separate as u64),
            (264, HEAD as u64),
            (268, HEAD as u64),
            (272, heads as u64),
            (276, first),
            (288, u64::from(base.to_bits())),
            (292, u64::from(inverse.to_bits())),
        ] {
            put(&mut memory, at, value);
        }
        // `head_norm_rotary_arguments`.
        for (at, value) in [
            (512, fused as u64),
            (520, source as u64),
            (528, weights as u64),
            (536, heads as u64),
            (540, first),
            (544, u64::from(epsilon.to_bits())),
            (548, u64::from(inverse.to_bits())),
            (552, u64::from(base.to_bits())),
            (556, u64::from(inverse.to_bits())),
        ] {
            put(&mut memory, at, value);
        }
        let workgroups = (rows * heads) as u32;
        let mut grid = Grid::new(memory);
        grid.dispatch(
            &norm_row::write(norm_row::Shape::RootMeanSquare),
            256,
            workgroups,
            0,
        );
        grid.dispatch(&small::rotary_partial(), 256, workgroups, 256);
        grid.dispatch(&small::head_norm_rotary(), 32, workgroups, 512);
        let word = |at: usize| u32::from_le_bytes(grid.memory[at..at + 4].try_into().unwrap());
        let mut differing = 0;
        for index in 0..values {
            let (two_step, one) = (word(separate + 4 * index), word(fused + 4 * index));
            assert!(
                f32::from_bits(one).is_finite(),
                "value {index} is not finite"
            );
            differing += usize::from(two_step != one);
        }
        assert_eq!(differing, 0, "{differing} of {values} values differ");
        // And the rotary did turn something: the two-step output is not the norm alone.
        assert_ne!(
            word(separate + 4 * HEAD * heads),
            word(source + 4 * HEAD * heads)
        );
    }

    /// **`HeadNormRotaryRows` is `HeadNormRotary` at each row's own position, bit for bit**
    /// (TF-P02-104 S4): six rows of four heads, the rows at positions read from a table (two seats'
    /// blocks far apart), each against `HeadNormRotary` run over that row alone from its position.
    #[test]
    fn the_rows_head_program_turns_each_row_at_its_own_position() {
        use crate::kernels::small;
        const HEAD: usize = 128;
        let (rows, heads) = (6_usize, 4_usize);
        let positions: [u32; 6] = [37, 38, 39, 8_192, 8_193, 12_000];
        let values = rows * heads * HEAD;
        let (source, weights, table, batched, single) =
            (4_096_usize, 20_480, 21_504, 24_576, 40_960);
        let mut memory = vec![0u8; 65_536];
        for index in 0..values {
            let at = source + 4 * index;
            memory[at..at + 4].copy_from_slice(&pseudo_random(5, index).to_le_bytes());
        }
        for index in 0..HEAD {
            let at = weights + 4 * index;
            let weight = 1.0 + pseudo_random(13, index) / 4.0;
            memory[at..at + 4].copy_from_slice(&weight.to_le_bytes());
        }
        for (row, position) in positions.iter().enumerate() {
            let at = table + 4 * row;
            memory[at..at + 4].copy_from_slice(&position.to_le_bytes());
        }
        let (epsilon, inverse, base) = (1e-6_f32, 1.0 / HEAD as f32, 10_000_000.0_f32);
        let arguments = |memory: &mut Vec<u8>, at: usize, out: usize, input: usize, first: u64| {
            for (offset, value) in [
                (0, out as u64),
                (8, input as u64),
                (16, weights as u64),
                (24, heads as u64),
                (28, first),
                (32, u64::from(epsilon.to_bits())),
                (36, u64::from(inverse.to_bits())),
                (40, u64::from(base.to_bits())),
                (44, u64::from(inverse.to_bits())),
                (48, table as u64),
            ] {
                put(memory, at + offset, value);
            }
        };
        arguments(&mut memory, 512, batched, source, 0);
        let mut grid = Grid::new(memory);
        grid.dispatch(
            &small::head_norm_rotary_rows(),
            32,
            (rows * heads) as u32,
            512,
        );
        for (row, position) in positions.iter().enumerate() {
            let offset = row * heads * HEAD * 4;
            let mut memory = std::mem::take(&mut grid.memory);
            arguments(
                &mut memory,
                1024,
                single + offset,
                source + offset,
                u64::from(*position),
            );
            grid = Grid::new(memory);
            grid.dispatch(&small::head_norm_rotary(), 32, heads as u32, 1024);
        }
        let word = |at: usize| u32::from_le_bytes(grid.memory[at..at + 4].try_into().unwrap());
        let differing = (0..values)
            .filter(|index| word(batched + 4 * index) != word(single + 4 * index))
            .count();
        assert_eq!(differing, 0, "{differing} of {values} values differ");
        assert_ne!(word(batched), word(source));
    }

    /// **The normalization that takes an exchange's two partials in itself** answers what the
    /// addition and the normalization did apart, bit for bit, and writes the summed stream back:
    /// four rows of 1,300 columns (a width that is not a whole pass of the workgroup), the first
    /// three folded and the fourth not, because the row count it is handed is three.
    ///
    /// **Mutation caught:** the residual added to the partials in another order, the stream not
    /// written back, a row past the count folded, or the second pass reading the row before the
    /// write.
    #[test]
    fn the_norm_that_takes_the_partials_is_the_addition_and_the_norm() {
        use crate::kernels::norm_row;
        const WIDTH: usize = 1_300;
        const ROWS: usize = 4;
        let bytes = ROWS * WIDTH * 4;
        let (stream, partial, received, weights, folded, plain, flat) = (
            4_096_usize,
            4_096 + bytes,
            4_096 + 2 * bytes,
            4_096 + 3 * bytes,
            4_096 + 3 * bytes + 8_192,
            4_096 + 4 * bytes + 8_192,
            4_096 + 5 * bytes + 8_192,
        );
        let size = flat + bytes + 4_096;
        let (epsilon, inverse) = (1e-6_f32, 1.0 / WIDTH as f32);
        let mut memory = vec![0u8; size];
        for index in 0..ROWS * WIDTH {
            for (base, seed) in [(stream, 3), (partial, 5), (received, 9)] {
                let at = base + 4 * index;
                memory[at..at + 4].copy_from_slice(&pseudo_random(seed, index).to_le_bytes());
            }
        }
        for index in 0..WIDTH {
            let at = weights + 4 * index;
            memory[at..at + 4]
                .copy_from_slice(&(1.0 + pseudo_random(11, index) / 4.0).to_le_bytes());
        }
        let norm = |output: usize, input: usize| {
            vec![
                (0, output as u64),
                (8, input as u64),
                (16, weights as u64),
                (24, WIDTH as u64),
                (32, u64::from(epsilon.to_bits())),
                (36, u64::from(inverse.to_bits())),
            ]
        };
        // the fold: the arguments of a plain norm and the two partials and the rows they cover
        let mut memory_fold = memory.clone();
        for (at, value) in norm(folded, stream).into_iter().chain([
            (80, partial as u64),
            (88, received as u64),
            (96, 3),
        ]) {
            put(&mut memory_fold, at, value);
        }
        let mut grid = Grid::new(memory_fold);
        grid.dispatch(
            &norm_row::write(norm_row::Shape::RootMeanSquare),
            256,
            ROWS as u32,
            0,
        );
        // the two it replaces: the sum on the host in the elementwise pass's order, the norm after
        let mut memory_apart = memory;
        for index in 0..3 * WIDTH {
            let word = |base: usize| f32::from_bits(read_word(&memory_apart, base + 4 * index));
            let sum = word(stream) + (word(partial) + word(received));
            memory_apart[flat + 4 * index..flat + 4 * index + 4]
                .copy_from_slice(&sum.to_le_bytes());
        }
        // the fourth row is not folded: it is normalized as it stands
        for index in 3 * WIDTH..ROWS * WIDTH {
            let word = read_word(&memory_apart, stream + 4 * index);
            memory_apart[flat + 4 * index..flat + 4 * index + 4]
                .copy_from_slice(&word.to_le_bytes());
        }
        for (at, value) in norm(plain, flat) {
            put(&mut memory_apart, at, value);
        }
        let mut apart = Grid::new(memory_apart);
        apart.dispatch(
            &norm_row::write(norm_row::Shape::RootMeanSquare),
            256,
            ROWS as u32,
            0,
        );
        for index in 0..ROWS * WIDTH {
            assert_eq!(
                read_word(&grid.memory, folded + 4 * index),
                read_word(&apart.memory, plain + 4 * index),
                "normalized value {index} differs"
            );
            // the stream holds the sum, and the unfolded row is left as it was
            assert_eq!(
                read_word(&grid.memory, stream + 4 * index),
                read_word(&apart.memory, flat + 4 * index),
                "stream value {index} differs"
            );
        }
    }

    /// **The BF16 exchange's rounding, restated** (TF-P02-104): ties to even, every NaN `0x7fc0`.
    fn bf16_bits(value: f32) -> u16 {
        if value.is_nan() {
            return 0x7fc0;
        }
        let bits = value.to_bits();
        (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }

    /// A value of a full mantissa, `|x|` in `[2^-8, 2^8)`, every seventh an exact tie of the BF16
    /// rounding (both parities of the bit above it) and every eleventh one step past a tie.
    fn full(seed: u64, index: usize) -> f32 {
        let mut value = seed
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(index as u64)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value ^= value >> 31;
        let bits = (value as u32 & 0x807f_ffff) | ((119 + (value >> 40) as u32 % 16) << 23);
        let bits = match index % 77 {
            at if at % 7 == 0 => (bits & 0xffff_0000) | 0x8000,
            at if at % 11 == 0 => (bits & 0xffff_0000) | 0x8001,
            _ => bits,
        };
        f32::from_bits(bits)
    }

    /// **The normalization that folds the BF16 exchange's sum** (TF-P02-104, `EXCHANGE_FORMS`)
    /// writes `residual + (a + b)` into the stream, each partial read in the form its bits name, and
    /// normalizes it, bit for bit what the sum restated on the host and the plain normalization after
    /// it answer: four rows of 1,300 columns, the first three folded, for every pairing of forms a
    /// rank tree's root meets (the pair's `ROUNDED, STORED` on its first card and `STORED, ROUNDED`
    /// on its second among them).
    ///
    /// **Mutation caught:** an own partial not rounded, a stored value read at the `f32` offset or
    /// its halves swapped, the two form fields swapped, a tie rounded away from even, or the bit not
    /// read (stored BF16 values taken for `f32` rows).
    #[test]
    fn the_norm_that_takes_the_bf16_partials_is_the_definition_and_the_norm() {
        use crate::kernels::norm_row;
        use crate::kernels::small::{
            OPERAND_B_SHIFT as SHIFT, OPERAND_ROUNDED as ROUNDED, OPERAND_STORED as STORED,
        };
        const WIDTH: usize = 1_300;
        const ROWS: usize = 4;
        let bytes = ROWS * WIDTH * 4;
        let (stream, partial, received, weights, folded, plain, flat) = (
            4_096_usize,
            4_096 + bytes,
            4_096 + 2 * bytes,
            4_096 + 3 * bytes,
            4_096 + 3 * bytes + 8_192,
            4_096 + 4 * bytes + 8_192,
            4_096 + 5 * bytes + 8_192,
        );
        let (partial_stored, received_stored) = (flat + bytes + 4_096, flat + 2 * bytes + 4_096);
        let size = flat + 3 * bytes + 8_192;
        let (epsilon, inverse) = (1e-6_f32, 1.0 / WIDTH as f32);
        let mut memory = vec![0u8; size];
        for index in 0..ROWS * WIDTH {
            for (base, stored, seed) in
                [(partial, partial_stored, 5), (received, received_stored, 9)]
            {
                let at = base + 4 * index;
                memory[at..at + 4].copy_from_slice(&full(seed, index).to_le_bytes());
                let at = stored + 2 * index;
                memory[at..at + 2].copy_from_slice(&bf16_bits(full(seed, index)).to_le_bytes());
            }
            let at = stream + 4 * index;
            memory[at..at + 4].copy_from_slice(&full(3, index).to_le_bytes());
        }
        for index in 0..WIDTH {
            let at = weights + 4 * index;
            memory[at..at + 4]
                .copy_from_slice(&(1.0 + pseudo_random(11, index) / 4.0).to_le_bytes());
        }
        let norm = |output: usize, input: usize| {
            vec![
                (0, output as u64),
                (8, input as u64),
                (16, weights as u64),
                (24, WIDTH as u64),
                (32, u64::from(epsilon.to_bits())),
                (36, u64::from(inverse.to_bits())),
            ]
        };
        let form = |form: u32, x: f32| match form {
            0 => x,
            _ => f32::from_bits(u32::from(bf16_bits(x)) << 16),
        };
        for (a_form, b_form) in [
            (ROUNDED, STORED),
            (STORED, ROUNDED),
            (STORED, STORED),
            (0, STORED),
            (STORED, 0),
            (ROUNDED, 0),
            (0, 0),
        ] {
            let mut memory_fold = memory.clone();
            let sources = (
                if a_form == STORED {
                    partial_stored
                } else {
                    partial
                },
                if b_form == STORED {
                    received_stored
                } else {
                    received
                },
            );
            let word = norm_row::EXCHANGE_FORMS | a_form | (b_form << SHIFT);
            for (at, value) in norm(folded, stream).into_iter().chain([
                (80, sources.0 as u64),
                (88, sources.1 as u64),
                (96, 3 | (u64::from(word) << 32)),
            ]) {
                put(&mut memory_fold, at, value);
            }
            let mut grid = Grid::new(memory_fold);
            grid.dispatch(
                &norm_row::write(norm_row::Shape::RootMeanSquare),
                256,
                ROWS as u32,
                0,
            );
            let mut memory_apart = memory.clone();
            for index in 0..ROWS * WIDTH {
                let value = if index < 3 * WIDTH {
                    full(3, index) + (form(a_form, full(5, index)) + form(b_form, full(9, index)))
                } else {
                    full(3, index)
                };
                memory_apart[flat + 4 * index..flat + 4 * index + 4]
                    .copy_from_slice(&value.to_le_bytes());
            }
            for (at, value) in norm(plain, flat) {
                put(&mut memory_apart, at, value);
            }
            let mut apart = Grid::new(memory_apart);
            apart.dispatch(
                &norm_row::write(norm_row::Shape::RootMeanSquare),
                256,
                ROWS as u32,
                0,
            );
            for index in 0..ROWS * WIDTH {
                assert_eq!(
                    read_word(&grid.memory, folded + 4 * index),
                    read_word(&apart.memory, plain + 4 * index),
                    "forms {a_form},{b_form}: normalized value {index} differs"
                );
                assert_eq!(
                    read_word(&grid.memory, stream + 4 * index),
                    read_word(&apart.memory, flat + 4 * index),
                    "forms {a_form},{b_form}: stream value {index} differs"
                );
            }
        }
    }

    /// **The elementwise pass's BF16 operand forms are the definition** (TF-P02-104, the exchange of
    /// every group size): operations 4 (`a + b`) and 7 (`c + (a + b)`) read each operand as its form
    /// in the exchange word says — an `f32` value, an `f32` value rounded to BF16, or a BF16 value two
    /// bytes at the element's index — for every pairing a rank tree's adds meet, and operation 10
    /// writes `bf16(a)` two bytes a value; over 1,000 elements (a width that is not a whole
    /// workgroup) holding ties, values past them, infinities, NaNs and both zeros. The pair's sum is
    /// operation 7 with `a` rounded and `b` stored.
    ///
    /// **Mutation caught:** an operand read in another form than its bits name (the two fields
    /// swapped), the own value not rounded, a BF16 value read at the `f32` offset, the residual added
    /// first, a NaN kept with its payload, or the pack written at the `f32` offset.
    #[test]
    fn the_elementwise_bf16_operand_forms_are_the_definition() {
        use crate::kernels::small::{
            self, OPERAND_B_SHIFT as SHIFT, OPERAND_ROUNDED as ROUNDED, OPERAND_STORED as STORED,
        };
        const COUNT: usize = 1_000;
        let (a, a_stored, b, b_stored, c, out) =
            (4_096_usize, 12_288, 16_384, 24_576, 28_672, 36_864);
        let value = |seed: u64, index: usize| match index {
            0 => f32::MAX,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => f32::NAN,
            4 => f32::from_bits(0xffc1_2345),
            5 => -0.0,
            6 => f32::from_bits(0x7f7f_8000),
            _ => full(seed, index),
        };
        let a_value = |index: usize| value(21, index);
        let b_value = |index: usize| value(23, COUNT - 1 - index);
        let mut memory = vec![0u8; 45_056];
        for index in 0..COUNT {
            memory[a + 4 * index..a + 4 * index + 4].copy_from_slice(&a_value(index).to_le_bytes());
            memory[a_stored + 2 * index..a_stored + 2 * index + 2]
                .copy_from_slice(&bf16_bits(a_value(index)).to_le_bytes());
            memory[b + 4 * index..b + 4 * index + 4].copy_from_slice(&b_value(index).to_le_bytes());
            memory[b_stored + 2 * index..b_stored + 2 * index + 2]
                .copy_from_slice(&bf16_bits(b_value(index)).to_le_bytes());
            memory[c + 4 * index..c + 4 * index + 4]
                .copy_from_slice(&full(25, index).to_le_bytes());
        }
        let arguments = |memory: &mut [u8], sources: (usize, usize), operation: u64, forms: u32| {
            for (at, word) in [
                (0, out as u64),
                (8, sources.0 as u64),
                (16, sources.1 as u64),
                (24, COUNT as u64 | (operation << 32)),
                (32, c as u64),
                (40, 256 | (256 << 32)),
                (48, 256 | (256 << 32)),
                (56, 256),
                (64, u64::from(forms)),
                (72, 0),
            ] {
                put(memory, at, word);
            }
        };
        let form = |form: u32, x: f32| match form {
            0 => x,
            _ => f32::from_bits(u32::from(bf16_bits(x)) << 16),
        };
        let mut grid = Grid::new(memory);
        for operation in [4_u64, 7] {
            for (a_form, b_form) in [
                (ROUNDED, STORED),
                (STORED, ROUNDED),
                (STORED, STORED),
                (0, STORED),
                (STORED, 0),
                (ROUNDED, 0),
                (0, ROUNDED),
                (0, 0),
            ] {
                let sources = (
                    if a_form == STORED { a_stored } else { a },
                    if b_form == STORED { b_stored } else { b },
                );
                arguments(
                    &mut grid.memory,
                    sources,
                    operation,
                    a_form | (b_form << SHIFT),
                );
                grid.dispatch(&small::elementwise(), 256, COUNT.div_ceil(256) as u32, 0);
                for index in 0..COUNT {
                    let sum = form(a_form, a_value(index)) + form(b_form, b_value(index));
                    let want = if operation == 7 {
                        full(25, index) + sum
                    } else {
                        sum
                    };
                    let got = f32::from_bits(read_word(&grid.memory, out + 4 * index));
                    assert!(
                        got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                        "op {operation} forms {a_form},{b_form} element {index}: {got:?} against \
                         {want:?}"
                    );
                    // a BF16 operand is a canonical NaN: the sum's NaN is that one
                    if (a_form != 0 && a_value(index).is_nan()) && b_form != 0 && operation == 4 {
                        assert_eq!(got.to_bits(), 0x7fc0_0000, "canonical NaN {index}");
                    }
                }
            }
        }
        arguments(&mut grid.memory, (a, a), 10, 0);
        grid.dispatch(&small::elementwise(), 256, COUNT.div_ceil(256) as u32, 0);
        for index in 0..COUNT {
            let half = u16::from_le_bytes([
                grid.memory[out + 2 * index],
                grid.memory[out + 2 * index + 1],
            ]);
            assert_eq!(half, bf16_bits(a_value(index)), "pack {index}");
        }
    }

    /// **The mirrors' packing is the definition** (TF-P02-104, `exchange_bf16::pack_eight`, the
    /// instructions every mirrored MXFP4 product's BF16 mirror runs): 64 lanes of eight values,
    /// ties of both parities, values past them, the largest finite values, infinities, NaNs and both
    /// zeros among them, packed in order into four words a lane, value `2k` in the low half of word
    /// `k`.
    ///
    /// **Mutation caught:** two values of a word swapped, a value truncated instead of rounded, a
    /// tie rounded away from even, or a NaN kept with its payload.
    #[test]
    fn the_mirrors_packing_is_the_definition() {
        use crate::asm::Source;
        use crate::kernels::exchange_bf16;
        const LANES: usize = 64;
        let mut out = Source::new("pack.s", "the mirrors' packing, alone");
        out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
        out.line("s_waitcnt lgkmcnt(0)");
        out.line("v_lshlrev_b32 v1, 5, v0");
        out.line("global_load_dwordx4 v[12:15], v1, s[4:5]");
        out.line("global_load_dwordx4 v[16:19], v1, s[4:5] offset:16");
        out.line("s_waitcnt vmcnt(0)");
        exchange_bf16::pack_eight(&mut out, 12, 70, 71);
        out.line("v_lshrrev_b32 v1, 1, v1");
        out.line("global_store_dwordx4 v1, v[12:15], s[6:7]");
        out.line("s_endpgm");
        let source = out.finish();
        let (input, output) = (1_024_usize, 1_024 + 32 * LANES);
        let value = |index: usize| match index {
            0 => f32::MAX,
            1 => -f32::MAX,
            2 => f32::INFINITY,
            3 => f32::NAN,
            4 => f32::from_bits(0xff80_0001),
            5 => -0.0,
            6 => f32::from_bits(0x3f80_8000),
            7 => f32::from_bits(0x3f81_8000),
            _ => full(31, index),
        };
        let mut memory = vec![0u8; output + 16 * LANES + 1_024];
        put(&mut memory, 0, input as u64);
        put(&mut memory, 8, output as u64);
        for index in 0..8 * LANES {
            memory[input + 4 * index..input + 4 * index + 4]
                .copy_from_slice(&value(index).to_le_bytes());
        }
        let mut grid = Grid::new(memory);
        grid.dispatch(&source, 64, 1, 0);
        for index in 0..8 * LANES {
            let at = output + 2 * index;
            let half = u16::from_le_bytes([grid.memory[at], grid.memory[at + 1]]);
            assert_eq!(half, bf16_bits(value(index)), "value {index}");
        }
    }

    fn read_word(memory: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(memory[at..at + 4].try_into().expect("four bytes"))
    }

    /// **`RowMean` on the CPU, bit for bit against the host's sum in row order** (TF-P02-079
    /// Nemotron): five rows of 300 columns, two workgroups, the second partly past the width.
    ///
    /// **Mutation caught:** a wrong row stride, a sum in another order, the scale before the sum,
    /// or a column past the width stored.
    #[test]
    fn the_row_mean_is_the_host_sum_in_row_order() {
        use crate::kernels::small;
        let (rows, width) = (5_usize, 300_usize);
        let (source, out) = (4_096_usize, 16_384_usize);
        let mut memory = vec![0u8; 20_480];
        for index in 0..rows * width {
            let at = source + 4 * index;
            memory[at..at + 4].copy_from_slice(&pseudo_random(0x4f1, index).to_le_bytes());
        }
        let inverse = 1.0_f32 / rows as f32;
        // `row_mean_arguments`: output, rows, width, row count, one over the rows.
        for (at, value) in [
            (0, out as u64),
            (8, source as u64),
            (16, width as u64),
            (20, rows as u64),
            (24, u64::from(inverse.to_bits())),
        ] {
            put(&mut memory, at, value);
        }
        // a sentinel past the width, which the program must not store over
        put(&mut memory, out + 4 * width, 0xdead_beef);
        let mut grid = Grid::new(memory);
        grid.dispatch(&small::row_mean(), 256, 2, 0);
        for column in 0..width {
            let mut sum = 0.0_f32;
            for row in 0..rows {
                sum += f32::from_bits(read_word(&grid.memory, source + 4 * (row * width + column)));
            }
            assert_eq!(
                read_word(&grid.memory, out + 4 * column),
                (inverse * sum).to_bits(),
                "column {column}"
            );
        }
        assert_eq!(read_word(&grid.memory, out + 4 * width), 0xdead_beef);
    }

    /// **`KvAppendBatched512` on the CPU**: thirty-two staging rows of 512 from position 16,
    /// through a block table that sends block one to block three and block two to block zero.
    /// Every half the program writes is the source rounded once to half precision, at the
    /// position the table names; nothing else of the cache moves.
    ///
    /// **Mutation caught:** the 1024-wide row's shifts left in (a workgroup writing a quarter of a
    /// position), the block looked up by the wrong position, or the element offset within a
    /// position.
    #[test]
    fn the_512_append_writes_each_position_where_the_block_table_puts_it() {
        use crate::kernels::{lane::f64_to_f16, small};
        const ROW: usize = 512;
        let (rows, first) = (32_usize, 16_usize);
        let (keys, values, key_source, value_source, table) =
            (65_536_usize, 131_072, 196_608, 262_144, 327_680);
        let mut memory = vec![0u8; 335_872];
        for index in 0..rows * ROW {
            let (k, v) = (pseudo_random(0x4d1, index), pseudo_random(0x4d2, index));
            memory[key_source + 4 * index..key_source + 4 * index + 4]
                .copy_from_slice(&k.to_le_bytes());
            memory[value_source + 4 * index..value_source + 4 * index + 4]
                .copy_from_slice(&v.to_le_bytes());
        }
        let blocks = [2_u32, 3, 0, 1];
        for (index, block) in blocks.iter().enumerate() {
            memory[table + 4 * index..table + 4 * index + 4].copy_from_slice(&block.to_le_bytes());
        }
        // `kv_append_arguments`: keys, values, key source, value source, first, layer, block row.
        for (at, value) in [
            (0, keys as u64),
            (8, values as u64),
            (16, key_source as u64),
            (24, value_source as u64),
            (32, first as u64),
            (36, 0),
            (40, table as u64),
        ] {
            put(&mut memory, at, value);
        }
        let before = memory.clone();
        let mut grid = Grid::new(memory);
        grid.dispatch(
            &small::kv_append_batched_512(),
            256,
            (rows * ROW / 256) as u32,
            0,
        );
        let half = |memory: &[u8], at: usize| u16::from_le_bytes([memory[at], memory[at + 1]]);
        let mut written = std::collections::HashSet::new();
        for row in 0..rows {
            let position = first + row;
            let block = blocks[position / 16] as usize;
            let slot = block * 16 + position % 16;
            for element in 0..ROW {
                let index = row * ROW + element;
                for (cache, seed) in [(keys, 0x4d1), (values, 0x4d2)] {
                    let at = cache + 2 * (slot * ROW + element);
                    let want = f64_to_f16(f64::from(pseudo_random(seed, index)));
                    assert_eq!(half(&grid.memory, at), want, "row {row} element {element}");
                    written.insert(at);
                }
            }
        }
        for cache in [keys, values] {
            for at in (cache..cache + 2 * 64 * ROW).step_by(2) {
                if !written.contains(&at) {
                    assert_eq!(half(&grid.memory, at), half(&before, at), "byte {at} moved");
                }
            }
        }
    }

    /// **`RotaryPairsTable` on the CPU, at short and very long positions**: three rows of two
    /// heads of sixty-four, from position 41 and from 131,000, at Nemotron's Llama-3 rates in turns
    /// a position, each held as a high and a low `f32` part. The interpreter's sine and cosine are
    /// the host's of the turn the program forms, so each pair `(2i, 2i + 1)` must be the exact
    /// turn of that pair by `position · rate` (in `f64`) within what the program's compensated turn
    /// leaves (TF-P02-079 Nemotron review L-3): 2e-6 at both positions. A single `f32` product of
    /// position and radians a position missed by 3.9e-2 at 131,000 on the card.
    ///
    /// **Mutation caught:** halves paired in place of neighbours, the rate read from the wrong
    /// slot, the low part or the product's error dropped (the long position fails), or the
    /// position taken from the head and not the row.
    #[test]
    fn the_table_rotary_turns_adjacent_pairs_at_the_table_frequency() {
        use crate::kernels::small;
        const HEAD: usize = 64;
        // Nemotron's rates: base 5e5 over a head of 64, the high band kept, the low divided by 32
        // and the band between interpolated, as `LlamaShape::inverse_frequencies` gives them, in
        // turns a position.
        let rates: Vec<f64> = (0..HEAD / 2)
            .map(|pair| {
                let frequency = 500_000_f64.powf(-2.0 * pair as f64 / HEAD as f64);
                let wavelength = 2.0 * std::f64::consts::PI / frequency;
                let scaled = if wavelength < 2_048.0 {
                    frequency
                } else if wavelength > 8_192.0 {
                    frequency / 32.0
                } else {
                    let smooth = (8_192.0 / wavelength - 1.0) / 3.0;
                    (1.0 - smooth) * frequency / 32.0 + smooth * frequency
                };
                scaled / std::f64::consts::TAU
            })
            .collect();
        for first in [41_u64, 131_000] {
            let (rows, heads) = (3_usize, 2_usize);
            let (values, table) = (4_096_usize, 12_288_usize);
            let mut memory = vec![0u8; 16_384];
            let source: Vec<f32> = (0..rows * heads * HEAD)
                .map(|index| pseudo_random(0x4e1, index))
                .collect();
            for (index, value) in source.iter().enumerate() {
                memory[values + 4 * index..values + 4 * index + 4]
                    .copy_from_slice(&value.to_le_bytes());
            }
            for (pair, rate) in rates.iter().enumerate() {
                let high = *rate as f32;
                let low = (rate - f64::from(high)) as f32;
                memory[table + 8 * pair..table + 8 * pair + 4].copy_from_slice(&high.to_le_bytes());
                memory[table + 8 * pair + 4..table + 8 * pair + 8]
                    .copy_from_slice(&low.to_le_bytes());
            }
            // `rotary_pairs_table_arguments`: values, head width, rotated width, heads, first,
            // table.
            for (at, value) in [
                (0, values as u64),
                (8, HEAD as u64),
                (12, HEAD as u64),
                (16, heads as u64),
                (20, first),
                (40, table as u64),
            ] {
                put(&mut memory, at, value);
            }
            let mut grid = Grid::new(memory);
            grid.dispatch(&small::rotary_pairs_table(), 32, (rows * heads) as u32, 0);
            let mut worst = 0.0_f64;
            for head in 0..rows * heads {
                let position = (first + (head / heads) as u64) as f64;
                for (pair, rate) in rates.iter().enumerate() {
                    let turns = (position * rate).fract();
                    let (sin, cos) = (turns * std::f64::consts::TAU).sin_cos();
                    let at = head * HEAD + 2 * pair;
                    let (a, b) = (f64::from(source[at]), f64::from(source[at + 1]));
                    for (offset, want) in [(0, a * cos - b * sin), (1, a * sin + b * cos)] {
                        let got =
                            f32::from_bits(read_word(&grid.memory, values + 4 * (at + offset)));
                        worst = worst.max((f64::from(got) - want).abs());
                    }
                }
            }
            assert!(
                worst < 2.0e-6,
                "from position {first} the pairs depart by {worst}"
            );
        }
    }
}
