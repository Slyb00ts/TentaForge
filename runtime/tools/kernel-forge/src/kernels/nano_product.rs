// =============================================================================
// File: nano_product.rs
// Description: One wave per matrix row for Nano direct-product controls.
// Example: kernel-forge nano-product backends/amd/asm/nano_product_gfx1201_v1.s
// =============================================================================
use crate::asm::{LoadQueue, Source};

/// Blocks of 32 values a wave keeps in flight for F32, BF16, Q8_0 and MXFP4.
const RING: usize = 8;
/// First registers of the inputs, the stored codes and the scales of a ring.
const INPUT: usize = 16;
const CODE: usize = 24;
const SCALE: usize = 32;
/// First registers of a K block's header or scales, code pairs and multipliers.
const HEAD: usize = 30;
const PAIR: usize = 35;
const FACTOR: usize = 39;

pub fn write() -> String {
    let mut out = Source::new(
        "nano_product_gfx1201_v1.s",
        "Nano matrix vector product over unmodified F32, BF16, Q8_0, MXFP4, K and IQ blocks.",
    );
    out.comment("weights, input, output, block count, GGUF type, indexed lane table");
    out.comment("type bit 31 stores (16 * tanh(max(sum, 0) / 16))^2 instead of the row sum");
    for op in [
        "s_load_dwordx8 s[4:11], s[0:1], 0x0",
        "s_mov_b32 s12, ttmp9",
        "s_lshl_b32 s13, s12, 2",
        "v_mov_b32 v1, s13",
        "v_lshlrev_b32 v2, 2, v0",
        "v_mov_b32 v3, 0",
        "v_and_b32 v4, 15, v0",
        "v_lshrrev_b32 v5, 4, v0",
        "v_lshlrev_b32 v5, 2, v5",
        "s_mov_b32 s16, 0x76543210",
        "s_mov_b32 s17, 0xfedcba98",
        "s_waitcnt lgkmcnt(0)",
        "s_cmp_eq_u32 s10, 0",
        "s_cbranch_scc1 .Ldone",
        "s_lshr_b32 s24, s11, 31",
        "s_and_b32 s11, s11, 0x7fffffff",
    ] {
        out.line(op);
    }
    for (code, stride) in [(0, 128), (8, 34), (30, 64), (39, 17)] {
        enter(&mut out, code, stride);
        ring(&mut out, code, stride);
        out.label(&format!(".Lnext{code}"));
    }
    for (code, stride) in [(12, 144), (13, 176), (14, 210)] {
        enter(&mut out, code, stride);
        k_blocks(&mut out, code, stride);
        out.label(&format!(".Lnext{code}"));
    }
    indexed(&mut out);
    out.label(".Lreduce");
    out.line("v_permlanex16_b32 v9, v3, s16, s17");
    out.line("v_add_f32 v3, v3, v9");
    for mask in [8, 4, 2, 1] {
        out.line(&format!(
            "v_add_f32_dpp v3, v3, v3 row_xmask:{mask} row_mask:0xf bank_mask:0xf"
        ));
    }
    out.line("s_mov_b32 exec_lo, 1");
    out.line("s_cmp_eq_u32 s24, 0");
    out.line("s_cbranch_scc1 .Lstore");
    activation(&mut out, 3, 4);
    out.label(".Lstore");
    out.line("global_store_dword v1, v3, s[8:9]");
    out.line("s_wait_storecnt 0x0");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

// Skip another format, or move the weight base to this workgroup's row. The
// loads name a lane in the vector offset and a block in the immediate.
fn enter(out: &mut Source, code: u32, stride: usize) {
    out.line(&format!("s_cmp_eq_u32 s11, {code}"));
    out.line(&format!("s_cbranch_scc0 .Lnext{code}"));
    out.line(&format!("s_mul_i32 s14, s10, {stride}"));
    ops(
        out,
        "s_mul_i32 s14, s14, s12
s_add_u32 s4, s4, s14
s_addc_u32 s5, s5, 0
v_mov_b32 v6, 0",
    );
}

fn advance(out: &mut Source, weights: usize, inputs: usize) {
    out.line(&format!("s_add_u32 s4, s4, {weights}"));
    out.line("s_addc_u32 s5, s5, 0");
    out.line(&format!("s_add_u32 s6, s6, {inputs}"));
    out.line("s_addc_u32 s7, s7, 0");
}

pub(super) fn load(out: &mut Source, kind: &str, to: usize, lane: usize, base: &str, at: usize) {
    let to = match kind {
        "dwordx4" => format!("v[{to}:{}]", to + 3),
        "dwordx2" => format!("v[{to}:{}]", to + 1),
        _ => format!("v{to}"),
    };
    let offset = if at == 0 {
        String::new()
    } else {
        format!(" offset:{at}")
    };
    out.line(&format!("global_load_{kind} {to}, v{lane}, {base}{offset}"));
}

fn input(out: &mut Source, queue: &mut LoadQueue, column: usize, turn: &str) {
    load(out, "dword", INPUT + column, 2, "s[6:7]", column * 128);
    queue.issue(&format!("{turn}{column}"), 1);
}

// A slot holds one block. Its registers are loaded again as soon as its product
// is summed, so the wave always has blocks on their way. The last blocks of a
// row that is no whole number of rings go one at a time.
fn ring(out: &mut Source, code: u32, stride: usize) {
    if code == 30 {
        out.line("v_lshlrev_b32 v13, 1, v0");
    }
    if code == 39 {
        // v5 becomes the shift that moves this lane's digit to bit 8.
        ops(
            out,
            "v_sub_u32 v5, 8, v5
v_mov_b32 v11, 0x00400000
v_mov_b32 v12, 0x80000000
s_mov_b32 s26, 0x07000700
s_mov_b32 s27, 0x46444240
s_mov_b32 s28, 0x3e3c3800
s_mov_b32 s29, 0x80008000",
        );
    }
    out.line(&format!("s_lshr_b32 s15, s10, {}", RING.trailing_zeros()));
    out.line(&format!("s_and_b32 s10, s10, {}", RING - 1));
    out.line("s_cmp_eq_u32 s15, 0");
    out.line(&format!("s_cbranch_scc1 .Lrest{code}"));
    let mut queue = LoadQueue::default();
    for slot in 0..RING {
        fetch(out, &mut queue, (code, stride), slot, "");
    }
    out.label(&format!(".Lring{code}"));
    out.line("s_sub_u32 s15, s15, 1");
    out.line("s_cmp_eq_u32 s15, 0");
    out.line(&format!("s_cbranch_scc1 .Ldrain{code}"));
    advance(out, RING * stride, RING * 128);
    let mut last = queue.clone();
    revolve(out, &mut queue, (code, stride), true);
    queue.next_step();
    assert_eq!(queue, last, "a turn must leave the loads it found");
    out.line(&format!("s_branch .Lring{code}"));
    out.label(&format!(".Ldrain{code}"));
    revolve(out, &mut last, (code, stride), false);
    advance(out, RING * stride, RING * 128);
    out.label(&format!(".Lrest{code}"));
    out.line("s_cmp_eq_u32 s10, 0");
    out.line("s_cbranch_scc1 .Lreduce");
    fetch(out, &mut last, (code, stride), 0, "");
    last.wait(out, "0");
    sum(out, code, 0, 1);
    advance(out, stride, 128);
    out.line("s_sub_u32 s10, s10, 1");
    out.line(&format!("s_branch .Lrest{code}"));
}

fn revolve(out: &mut Source, queue: &mut LoadQueue, format: (u32, usize), again: bool) {
    // MXFP4 decodes two blocks at once.
    let count = if format.0 == 39 { 2 } else { 1 };
    for group in 0..RING / count {
        let first = group * count;
        queue.wait(out, &format!("{}", first + count - 1));
        sum(out, format.0, first, count);
        if again {
            for slot in first..first + count {
                fetch(out, queue, format, slot, "next ");
            }
        }
    }
}

fn fetch(
    out: &mut Source,
    queue: &mut LoadQueue,
    (code, stride): (u32, usize),
    slot: usize,
    turn: &str,
) {
    let at = slot * stride;
    // The kind and lane register of the codes, then of the scale and its bytes.
    let (kind, lane, scale, skip) = match code {
        0 => ("dword", 2, "", 0),
        30 => ("ushort", 13, "", 0),
        8 => ("sbyte", 0, "ushort", 2),
        39 => ("ubyte", 4, "ubyte", 1),
        _ => unreachable!(),
    };
    if skip != 0 {
        load(out, scale, SCALE + slot, 6, "s[4:5]", at);
    }
    load(out, kind, CODE + slot, lane, "s[4:5]", at + skip);
    load(out, "dword", INPUT + slot, 2, "s[6:7]", slot * 128);
    queue.issue(&format!("{turn}{slot}"), if skip == 0 { 2 } else { 3 });
}

// Add the products of `count` slots in block order.
fn sum(out: &mut Source, code: u32, first: usize, count: usize) {
    let (codes, scale, input) = (CODE + first, SCALE + first, INPUT + first);
    match code {
        0 => out.line(&format!("v_fmac_f32 v3, v{codes}, v{input}")),
        30 => {
            out.line(&format!("v_lshlrev_b32 v7, 16, v{codes}"));
            out.line(&format!("v_fmac_f32 v3, v7, v{input}"));
        }
        8 => {
            out.line(&format!("v_cvt_f32_f16 v7, v{scale}"));
            out.line(&format!("v_cvt_f32_i32 v8, v{codes}"));
            out.line("v_mul_f32 v8, v7, v8");
            out.line(&format!("v_fmac_f32 v3, v8, v{input}"));
        }
        39 => mxfp4(out, first, count),
        _ => unreachable!(),
    }
}

// A digit's low three bits choose the high byte of an FP16 magnitude, whose low
// byte is always zero. v8 holds the values of one or two blocks. E8M0 bytes 0
// and 255 also need the top fraction bit, for 2^-127 and for NaN.
fn mxfp4(out: &mut Source, first: usize, count: usize) {
    let low = CODE + first;
    if count == 2 {
        out.line(&format!("v_lshl_or_b32 v7, v{}, 16, v{low}", low + 1));
        out.line("v_lshlrev_b32 v7, v5, v7");
    } else {
        out.line(&format!("v_lshlrev_b32 v7, v5, v{low}"));
    }
    ops(
        out,
        "v_and_or_b32 v8, v7, s26, 0x000c000c
v_perm_b32 v8, s27, s28, v8
v_lshlrev_b32 v7, 4, v7
v_and_or_b32 v8, v7, s29, v8",
    );
    for half in 0..count {
        let slot = first + half;
        out.line(&format!("v_lshlrev_b32 v9, 23, v{}", SCALE + slot));
        out.line("v_cmp_class_f32 vcc_lo, v9, 0x240");
        out.line("v_cndmask_b32 v10, v6, v11, vcc_lo");
        out.line("v_or_b32 v9, v9, v10");
        widen(out, 9, 8, half, 9, 12);
        out.line(&format!("v_fmac_f32 v3, v9, v{}", INPUT + slot));
    }
}

// One FP16 half times an FP32 factor, plus an FP32 term, rounded once to FP32.
// A term of -0.0 leaves the product as it is, with the sign of a zero.
pub(super) fn widen(
    out: &mut Source,
    to: usize,
    pair: usize,
    half: usize,
    factor: usize,
    term: usize,
) {
    out.line(&format!(
        "v_fma_mix_f32 v{to}, v{pair}, v{factor}, v{term} op_sel:[{half},0,0] op_sel_hi:[1,0,0]"
    ));
}

// Blocks of 256 values in eight steps of 32. The stored registers are free once
// a block is decoded, so the next block loads while this one is summed.
fn k_blocks(out: &mut Source, code: u32, stride: usize) {
    out.line("s_mov_b32 s26, 0x000f000f");
    out.line("s_mov_b32 s27, 0x00f000f0");
    let constants = if code == 14 {
        // s28 and s29 take the FP16 bias and 32 away, s32 the bias and 128.
        // v45 and v46 pick the multipliers of this lane's half of a step.
        "s_mov_b32 s28, 0xe420e420
s_mov_b32 s29, 0xd600d600
s_mov_b32 s30, 0x00300030
s_mov_b32 s31, 0x03000300
s_mov_b32 s32, 0xe480e480
v_mov_b32 v44, 0x80000000
v_lshrrev_b32 v7, 4, v0
v_mul_u32_u24 v7, 0x00010001, v7
v_add_u32 v45, 0x0c020c00, v7
v_add_u32 v46, 0x0c060c04, v7"
    } else {
        "s_mov_b32 s28, 0xe400e400
s_mov_b32 s29, 0xd400d400
s_mov_b32 s30, 0x00100010
s_mov_b32 s31, 0x01000100"
    };
    ops(out, constants);
    let mut queue = LoadQueue::default();
    k_fetch(out, &mut queue, code, "");
    for column in 0..8 {
        input(out, &mut queue, column, "");
    }
    out.label(&format!(".Lblock{code}"));
    out.line("s_sub_u32 s10, s10, 1");
    out.line("s_cmp_eq_u32 s10, 0");
    out.line(&format!("s_cbranch_scc1 .Llast{code}"));
    advance(out, stride, 1024);
    let mut last = queue.clone();
    k_block(out, &mut queue, code, true);
    queue.next_step();
    assert_eq!(queue, last, "a block must leave the loads it found");
    out.line(&format!("s_branch .Lblock{code}"));
    out.label(&format!(".Llast{code}"));
    k_block(out, &mut last, code, false);
    out.line("s_branch .Lreduce");
}

fn k_fetch(out: &mut Source, queue: &mut LoadQueue, code: u32, turn: &str) {
    // Lane bytes in the order k_block names them, then the shared bytes.
    let bytes: &[usize] = match code {
        12 => &[16, 48, 80, 112],
        13 => &[48, 80, 112, 144, 16],
        14 => &[0, 32, 64, 96, 128, 160],
        _ => unreachable!(),
    };
    for (i, &at) in bytes.iter().enumerate() {
        load(out, "ubyte", CODE + i, 0, "s[4:5]", at);
    }
    if code == 14 {
        load(out, "dwordx4", HEAD, 6, "s[4:5]", 192);
        load(out, "ushort", HEAD + 4, 6, "s[4:5]", 208);
        queue.issue(&format!("{turn}block"), bytes.len() + 2);
    } else {
        load(out, "dwordx4", HEAD, 6, "s[4:5]", 0);
        queue.issue(&format!("{turn}block"), bytes.len() + 1);
    }
}

fn k_block(out: &mut Source, queue: &mut LoadQueue, code: u32, again: bool) {
    queue.wait(out, "block");
    if code == 14 {
        six_bits(out);
    } else {
        scale_and_minimum(out, code == 13);
    }
    if again {
        k_fetch(out, queue, code, "next ");
    }
    for step in 0..8 {
        if code == 14 {
            // The block scale times the multiplier, then times the code.
            widen(out, 10, FACTOR + step / 2, step % 2, 43, 44);
            widen(out, 10, PAIR + step / 2, step % 2, 10, 44);
        } else {
            // The code times its scale, less the minimum, rounded once.
            let (group, byte) = (step / 4, step % 4);
            for (to, at) in [(11, FACTOR), (12, FACTOR + 2)] {
                out.line(&format!("v_cvt_f32_ubyte{byte} v{to}, v{}", at + group));
            }
            out.line("v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12");
            widen(out, 10, PAIR + 2 * group + step % 2, byte / 2, 11, 12);
        }
        queue.wait(out, &format!("{step}"));
        out.line(&format!("v_fmac_f32 v3, v10, v{}", INPUT + step));
        if again {
            input(out, queue, step, "next ");
        }
    }
}

// Two digits of v7 and their upper bits as an FP16 fraction. The low digits sit
// under the exponent of 1024. The high digits stay in place under that of 64.
fn pair(out: &mut Source, to: usize, high: usize, upper: Option<usize>) {
    let one = ["0x64006400", "0x54005400"][high];
    if let Some(upper) = upper {
        out.line(&format!("v_and_or_b32 v9, v{upper}, s{}, {one}", 30 + high));
        out.line(&format!("v_and_or_b32 v{to}, v7, s{}, v9", 26 + high));
    } else {
        out.line(&format!("v_and_or_b32 v{to}, v7, s{}, {one}", 26 + high));
    }
    out.line(&format!("v_pk_add_f16 v{to}, v{to}, s{}", 28 + high));
}

fn six_bits(out: &mut Source) {
    for half in 0..2 {
        let (bytes, scales) = (CODE + 2 * half, HEAD + 2 * half);
        out.line(&format!("v_lshl_or_b32 v7, v{}, 16, v{bytes}", bytes + 1));
        // Copies of the upper bits at bits 4 and 18 serve all four codes.
        out.line(&format!(
            "v_mul_u32_u24 v8, 0x00040010, v{}",
            CODE + 4 + half
        ));
        for high in 0..2 {
            pair(out, PAIR + 2 * half + high, high, Some(8));
        }
        for (i, pick) in [45, 46].into_iter().enumerate() {
            let to = FACTOR + 2 * half + i;
            out.line(&format!(
                "v_perm_b32 v{to}, v{}, v{scales}, v{pick}",
                scales + 1
            ));
            out.line(&format!("v_xor_b32 v{to}, 0x64806480, v{to}"));
            out.line(&format!("v_pk_add_f16 v{to}, v{to}, s32"));
        }
    }
    out.line(&format!("v_cvt_f32_f16 v43, v{}", HEAD + 4));
}

fn scale_and_minimum(out: &mut Source, five: bool) {
    if five {
        // The upper bits of steps 4 and 6 are in place, the others move left.
        out.line(&format!("v_mul_u32_u24 v8, 0x00004001, v{}", CODE + 4));
    }
    for half in 0..2 {
        let bytes = CODE + 2 * half;
        out.line(&format!("v_lshl_or_b32 v7, v{}, 16, v{bytes}", bytes + 1));
        for high in 0..2 {
            let shift = [[4, 7], [0, 3]][half][high];
            let upper = if five && shift != 0 {
                out.line(&format!("v_lshlrev_b32 v9, {shift}, v8"));
                Some(9)
            } else if five {
                Some(8)
            } else {
                None
            };
            pair(out, PAIR + 2 * half + high, high, upper);
        }
    }
    // Six-bit multipliers of steps 0 to 7 as bytes, then those of the minimum.
    // The FP16 minimum is negated once.
    ops(
        out,
        "v_cvt_f32_f16 v43, v30
v_lshrrev_b32 v44, 16, v30
v_cvt_f32_f16 v44, v44
v_xor_b32 v44, 0x80000000, v44
v_lshrrev_b32 v7, 2, v31
v_lshrrev_b32 v8, 2, v32
v_and_b32 v7, 0x30303030, v7
v_and_b32 v8, 0x30303030, v8
v_lshrrev_b32 v9, 4, v33
v_and_b32 v39, 0x3f3f3f3f, v31
v_and_or_b32 v40, v33, 0x0f0f0f0f, v7
v_and_b32 v41, 0x3f3f3f3f, v32
v_and_or_b32 v42, v9, 0x0f0f0f0f, v8",
    );
}

// The feed-forward activation of the row sums in v{sum}, a sum in each active lane. The series
// serves tanh below 0.25 and the exponential the rest. A NaN stays a NaN. v{free} to v{free + 7}
// are overwritten.
pub(super) fn activation(out: &mut Source, sum: usize, free: usize) {
    let [zero, x, square, series, power, above, below, ratio] =
        std::array::from_fn(|i| format!("v{}", free + i));
    ops(
        out,
        &format!(
            "v_mov_b32 {zero}, 0
v_maximum_f32 v{sum}, v{sum}, {zero}
v_mul_f32 {x}, 0x3d800000, v{sum}
v_mul_f32 {power}, 0xc038aa3b, {x}
v_exp_f32 {power}, {power}
v_mul_f32 {square}, {x}, {x}
v_mov_b32 {series}, 0x3cb327a4
v_fma_f32 {series}, {series}, {square}, 0xbd5d0dd1
v_sub_f32 {above}, 1.0, {power}
v_add_f32 {below}, 1.0, {power}
v_rcp_f32 {below}, {below}
v_fma_f32 {series}, {series}, {square}, 0x3e088889
v_fma_f32 {series}, {series}, {square}, 0xbeaaaaab
v_fma_f32 {series}, {series}, {square}, 1.0
v_mul_f32 {series}, {series}, {x}
v_mul_f32 {ratio}, {above}, {below}
v_cmp_gt_f32 vcc_lo, 0x3e800000, {x}
v_cndmask_b32 v{sum}, {ratio}, {series}, vcc_lo
v_mul_f32 v{sum}, 0x41800000, v{sum}
v_mul_f32 v{sum}, v{sum}, v{sum}"
        ),
    );
}

// Unpack one signed or unsigned parameter from two bit runs. Each run
// spans at most two bytes. Clamp the second byte to the last block byte
// even when the final field occupies only part of the last byte.
fn field(out: &mut Source, src: u32, dst: u32) {
    for half in [0, 16] {
        out.line(&format!("v_bfe_u32 v16, v{src}, {}, 8", half + 3));
        out.line("v_add_u32 v17, 1, v16");
        out.line("v_min_u32 v17, s19, v17");
        out.line("v_add_u32 v16, v14, v16");
        out.line("v_add_u32 v17, v14, v17");
        out.line("global_load_ubyte v18, v16, s[4:5]");
        out.line("global_load_ubyte v19, v17, s[4:5]");
        out.line(&format!("v_bfe_u32 v20, v{src}, {half}, 3"));
        out.line(&format!("v_bfe_u32 v21, v{src}, {}, 4", half + 11));
        out.line("s_waitcnt vmcnt(0)");
        out.line("v_lshlrev_b32 v19, 8, v19");
        out.line("v_or_b32 v18, v18, v19");
        out.line("v_bfe_u32 v18, v18, v20, v21");
        if half == 0 {
            out.line(&format!("v_mov_b32 v{dst}, v18"));
            out.line("v_mov_b32 v22, v21");
        } else {
            out.line("v_lshlrev_b32 v18, v22, v18");
            out.line(&format!("v_or_b32 v{dst}, v{dst}, v18"));
        }
    }
}

fn indexed(out: &mut Source) {
    for (code, stride) in [
        (16, 66),
        (17, 74),
        (18, 98),
        (19, 50),
        (21, 110),
        (22, 82),
        (23, 136),
    ] {
        out.line(&format!("s_cmp_eq_u32 s11, {code}"));
        out.line(&format!("s_cbranch_scc0 .Lskip{code}"));
        out.line(&format!("s_mov_b32 s18, {stride}"));
        out.line("s_branch .Lindexed");
        out.label(&format!(".Lskip{code}"));
    }
    out.line("s_branch .Ldone");
    out.label(".Lindexed");
    ops(
        out,
        "s_load_dwordx2 s[20:21], s[0:1], 0x20
s_sub_u32 s19, s18, 1
s_mul_i32 s14, s10, s18
s_mul_i32 s14, s14, s12
v_mov_b32 v14, s14
s_waitcnt lgkmcnt(0)",
    );
    out.label(".Lkblock");
    ops(
        out,
        "s_mov_b32 s15, 8
v_lshlrev_b32 v15, 4, v0
global_load_ushort v11, v14, s[4:5]
s_waitcnt vmcnt(0)
v_cvt_f32_f16_e32 v11, v11",
    );
    out.label(".Lsub");
    ops(
        out,
        "global_load_dwordx4 v[4:7], v15, s[20:21]
global_load_dword v13, v2, s[6:7]
s_waitcnt vmcnt(0)",
    );
    field(out, 4, 8);
    field(out, 5, 9);
    field(out, 6, 10);
    ops(
        out,
        "s_cmp_lg_u32 s11, 23
s_cbranch_scc1 .Lgrid
v_add_u32 v8, 4224, v8
global_load_sbyte v8, v8, s[20:21]
v_add_u32 v9, -32, v9
s_waitcnt vmcnt(0)
v_cvt_f32_i32 v9, v9
v_cvt_f32_i32 v8, v8
v_mul_f32 v9, v11, v9
v_mul_f32 v8, v9, v8
s_branch .Lacc",
    );
    out.label(".Lgrid");
    ops(
        out,
        "s_cmp_eq_u32 s11, 18
s_cselect_b32 s22, 2, 3
s_cmp_eq_u32 s11, 21
s_cselect_b32 s22, 2, s22
v_lshlrev_b32 v8, s22, v8
v_and_b32 v16, 255, v7
v_add_u32 v8, v16, v8
v_add_u32 v8, 4224, v8
global_load_ubyte v8, v8, s[20:21]
v_add_u32 v9, v9, v9
v_add_u32 v9, 1, v9
v_cvt_f32_i32 v9, v9
v_mul_f32 v9, v11, v9
s_cmp_gt_u32 s11, 18
s_cbranch_scc1 .Lliteral
v_add_u32 v10, 4096, v10
global_load_ubyte v10, v10, s[20:21]
v_lshrrev_b32 v7, 8, v7
s_waitcnt vmcnt(0)
v_bfe_u32 v10, v10, v7, 1",
    );
    out.label(".Lliteral");
    ops(
        out,
        "s_waitcnt vmcnt(0)
v_lshlrev_b32 v10, 31, v10
s_cmp_lg_u32 s11, 19
s_cbranch_scc1 .Lsign
v_bfe_i32 v8, v8, 0, 8
v_cvt_f32_i32 v8, v8
v_or_b32 v10, 0x3e000000, v10
v_add_f32 v8, v8, v10
s_branch .Lapply",
    );
    out.label(".Lsign");
    ops(
        out,
        "s_cmp_eq_u32 s11, 18
s_mov_b32 s23, 0x3e000000
s_cselect_b32 s23, 0x3e800000, s23
s_cmp_eq_u32 s11, 21
s_cselect_b32 s23, 0x3f800000, s23
v_or_b32 v10, s23, v10
v_cvt_f32_i32 v8, v8
v_mul_f32 v8, v8, v10",
    );
    out.label(".Lapply");
    out.line("v_mul_f32 v8, v9, v8");
    out.label(".Lacc");
    ops(
        out,
        "v_fma_f32 v3, v8, v13, v3
v_add_u32 v2, 128, v2
v_add_u32 v15, 512, v15
s_sub_u32 s15, s15, 1
s_cmp_lg_u32 s15, 0
s_cbranch_scc1 .Lsub
v_add_u32 v14, s18, v14
s_sub_u32 s10, s10, 1
s_cmp_lg_u32 s10, 0
s_cbranch_scc1 .Lkblock",
    );
}

pub(super) fn ops(out: &mut Source, body: &str) {
    for op in body.lines() {
        out.line(op);
    }
}
