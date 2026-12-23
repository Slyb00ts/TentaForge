// =============================================================================
// File: nano_product.rs
// Description: One vector against the unmodified matrix rows of the Nano targets.
// Example: nano_product(Target::Sm121a, 39)?
// =============================================================================
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Physical GGUF block width in bytes, consumed by a warp per iteration.
fn step(ggml: u32) -> Option<u32> {
    match ggml {
        0 => Some(128),
        8 => Some(34),
        30 => Some(64),
        39 => Some(17),
        12 => Some(144),
        13 => Some(176),
        14 => Some(210),
        16 => Some(66),
        17 => Some(74),
        18 => Some(98),
        19 => Some(50),
        21 => Some(110),
        22 => Some(82),
        23 => Some(136),
        _ => None,
    }
}

/// A single contiguous matrix, possibly one already-selected expert.
/// The activation and destination each carry a single FP32 vector.
pub fn product_grid(ggml: u32, width: u32, rows: u32, bytes: u64) -> Option<LaunchConfig> {
    let group = if (12..=23).contains(&ggml) { 256 } else { 32 };
    let stride = (width / group).checked_mul(step(ggml)?)?;
    if width == 0
        || !width.is_multiple_of(group)
        || rows == 0
        || rows > i32::MAX as u32
        || u64::from(stride) * u64::from(rows) != bytes
    {
        return None;
    }
    Some(LaunchConfig {
        grid: [rows, 1, 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The 32-value blocks one pass of a direct product reads before it adds.
/// Their loads do not depend on each other, so they wait on memory once.
const AHEAD: u32 = 8;

// The lane's column of a direct block, relative to the block's start.
fn column(k: &mut KernelBuilder, ggml: u32, w: Reg, lane: Reg) -> Reg {
    let at = k.reg(RegClass::B64);
    if ggml == 39 {
        let low = k.reg(RegClass::B32);
        k.line(format!("and.b32 {low}, {lane}, 15;"));
        k.line(format!("mad.wide.u32 {at}, {low}, 1, {w};"));
    } else {
        let size = match ggml {
            0 => 4,
            30 => 2,
            _ => 1,
        };
        k.line(format!("mad.wide.u32 {at}, {lane}, {size}, {w};"));
    }
    at
}

// The storage reads of one direct block, apart from its arithmetic. The
// block starts at a byte offset of both addresses. A type with a single
// field repeats it.
fn direct_load(k: &mut KernelBuilder, ggml: u32, w: Reg, at: Reg, offset: u32) -> [Reg; 2] {
    match ggml {
        0 => {
            let value = k.reg(RegClass::F32);
            k.line(format!("ld.global.f32 {value}, [{at}+{offset}];"));
            [value; 2]
        }
        30 => {
            let bits = k.reg(RegClass::B32);
            k.line(format!("ld.global.u16 {bits}, [{at}+{offset}];"));
            [bits; 2]
        }
        8 => {
            let scale = k.reg(RegClass::B16);
            let code = k.reg(RegClass::B32);
            k.line(format!("ld.global.b16 {scale}, [{w}+{offset}];"));
            k.line(format!("ld.global.s8 {code}, [{at}+{}];", offset + 2));
            [scale, code]
        }
        _ => {
            let scale = k.reg(RegClass::B32);
            let code = k.reg(RegClass::B32);
            k.line(format!("ld.global.u8 {scale}, [{w}+{offset}];"));
            k.line(format!("ld.global.u8 {code}, [{at}+{}];", offset + 1));
            [scale, code]
        }
    }
}

// The FP32 weight of one direct load.
fn direct_weight(k: &mut KernelBuilder, ggml: u32, lane: Reg, raw: [Reg; 2]) -> Reg {
    if ggml == 0 {
        return raw[0];
    }
    let weight = k.reg(RegClass::F32);
    match ggml {
        30 => {
            k.line(format!("shl.b32 {}, {}, 16;", raw[0], raw[0]));
            k.line(format!("mov.b32 {weight}, {};", raw[0]));
        }
        8 => {
            let scale = k.reg(RegClass::F32);
            k.line(format!("cvt.f32.f16 {scale}, {};", raw[0]));
            k.line(format!("cvt.rn.f32.s32 {weight}, {};", raw[1]));
            k.line(format!("mul.rn.f32 {weight}, {weight}, {scale};"));
        }
        _ => mx(k, raw, lane, weight),
    }
    weight
}

// The two half-warps each load one block's sixteen adjacent byte pairs.
// Skip the second scale at byte 34. Lane j then consumes byte j from
// both blocks, preserving the original per-lane accumulation order.
fn q8_pairs(k: &mut KernelBuilder, [w, x, lane, sum]: [Reg; 4]) {
    let addr = k.reg(RegClass::B64);
    let [delta, low, high, shift] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("shr.u32 {delta}, {lane}, 4;"));
    k.line(format!("add.u32 {delta}, {delta}, {lane};"));
    k.line(format!("mad.wide.u32 {addr}, {delta}, 2, {w};"));
    k.line(format!("shr.u32 {low}, {lane}, 1;"));
    k.line(format!("add.u32 {high}, {low}, 16;"));
    k.line(format!("and.b32 {shift}, {lane}, 1;"));
    k.line(format!("shl.b32 {shift}, {shift}, 3;"));
    let codes: [Reg; AHEAD as usize / 2] = std::array::from_fn(|i| {
        let pair = k.reg(RegClass::B32);
        k.line(format!("ld.global.u16 {pair}, [{addr}+{}];", 2 + 68 * i));
        pair
    });
    // One warp load reads all eight binary16 scales. Each group of eight lanes
    // issues the same addresses. A shuffle broadcasts the original bits in turn.
    const _: () = assert!(AHEAD.is_power_of_two() && AHEAD <= 32);
    let index = k.reg(RegClass::B32);
    let at = k.reg(RegClass::B64);
    let scales = k.reg(RegClass::B32);
    k.line(format!("and.b32 {index}, {lane}, {};", AHEAD - 1));
    k.line(format!("mad.wide.u32 {at}, {index}, 34, {w};"));
    k.line(format!("ld.global.u16 {scales}, [{at}];"));
    let inputs: [Reg; AHEAD as usize] = std::array::from_fn(|i| {
        let a = k.reg(RegClass::F32);
        k.line(format!("ld.global.f32 {a}, [{x}+{}];", 128 * i));
        a
    });
    for (i, a) in inputs.into_iter().enumerate() {
        let raw = k.reg(RegClass::B32);
        let scale = k.reg(RegClass::B16);
        k.line(format!(
            "shfl.sync.idx.b32 {raw}, {scales}, {i}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("cvt.u16.u32 {scale}, {raw};"));
        let code = k.reg(RegClass::B32);
        let source = if i % 2 == 0 { low } else { high };
        k.line(format!(
            "shfl.sync.idx.b32 {code}, {}, {source}, 0x1f, 0xffffffff;",
            codes[i / 2]
        ));
        k.line(format!("bfe.s32 {code}, {code}, {shift}, 8;"));
        let b = direct_weight(k, 8, lane, [scale, code]);
        k.line(format!("fma.rn.f32 {sum}, {a}, {b}, {sum};"));
    }
}

// Read a run of direct blocks, then add them in block order.
fn direct_blocks(
    k: &mut KernelBuilder,
    ggml: u32,
    bytes: u32,
    [w, x, lane, sum]: [Reg; 4],
    count: u32,
) {
    let at = column(k, ggml, w, lane);
    let mut loads = Vec::new();
    for i in 0..count {
        let a = k.reg(RegClass::F32);
        k.line(format!("ld.global.f32 {a}, [{x}+{}];", 128 * i));
        loads.push((a, direct_load(k, ggml, w, at, bytes * i)));
    }
    for (a, raw) in loads {
        let b = direct_weight(k, ggml, lane, raw);
        k.line(format!("fma.rn.f32 {sum}, {a}, {b}, {sum};"));
    }
}

/// Apply the E8M0 scale to the signed E2M1 value. Codes 0..15 in
/// each block read the low nibbles, 16..31 the same bytes' high nibbles.
fn mx(k: &mut KernelBuilder, [e, code]: [Reg; 2], lane: Reg, weight: Reg) {
    let [shift, tmp] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let p = k.reg(RegClass::Pred);
    let scale = k.reg(RegClass::F32);
    k.line(format!("and.b32 {shift}, {lane}, 16;"));
    k.line(format!("shr.u32 {shift}, {shift}, 2;"));
    k.line(format!("shr.u32 {code}, {code}, {shift};"));
    k.line(format!("and.b32 {shift}, {code}, 7;"));
    k.line(format!("shl.b32 {shift}, {shift}, 2;"));
    k.line(format!("mov.b32 {tmp}, 0xc8643210;"));
    k.line(format!("shr.u32 {tmp}, {tmp}, {shift};"));
    k.line(format!("and.b32 {tmp}, {tmp}, 15;"));
    k.line(format!("cvt.rn.f32.u32 {weight}, {tmp};"));
    k.line(format!("mul.rn.f32 {weight}, {weight}, 0f3f000000;"));
    k.line(format!("and.b32 {code}, {code}, 8;"));
    k.line(format!("setp.ne.u32 {p}, {code}, 0;"));
    k.line(format!("@{p} neg.f32 {weight}, {weight};"));
    k.line(format!("shl.b32 {tmp}, {e}, 23;"));
    k.line(format!("setp.eq.u32 {p}, {e}, 0;"));
    k.line(format!("@{p} mov.b32 {tmp}, 0x00400000;"));
    k.line(format!("setp.eq.u32 {p}, {e}, 255;"));
    k.line(format!("@{p} mov.b32 {tmp}, 0x7fc00000;"));
    k.line(format!("mov.b32 {scale}, {tmp};"));
    k.line(format!("mul.rn.f32 {weight}, {weight}, {scale};"));
}

// The scale and the minimum of group `g`, six bits each. The last four groups keep their top two bits
// above the first four groups' fields and their low four in the last word.
fn six_bits(k: &mut KernelBuilder, words: [Reg; 3], g: usize, tmp: Reg, fields: [Reg; 2]) {
    let shift = g % 4 * 8;
    for (i, r) in fields.iter().enumerate() {
        if g < 4 {
            k.line(format!("bfe.u32 {r}, {}, {shift}, 6;", words[i]));
        } else {
            k.line(format!("bfe.u32 {tmp}, {}, {}, 2;", words[i], shift + 6));
            k.line(format!("bfe.u32 {r}, {}, {}, 4;", words[2], shift + i * 4));
            k.line(format!("mad.lo.u32 {r}, {tmp}, 16, {r};"));
        }
    }
}

// Q4_K stores a lane's eight codes in the nibbles of four bytes. Every field sits at a fixed place, so
// both consumers read a block once and decode it without its lane table. Keep q*scale integral and the
// separate minimum product rounded.
fn q4_values(
    k: &mut KernelBuilder,
    w: Reg,
    lane: Reg,
    mut emit: impl FnMut(&mut KernelBuilder, usize, Reg),
) {
    let at = k.reg(RegClass::B64);
    let [d, dm, b, offset] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let [q, tmp, scale, min] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let low: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let words: [Reg; 3] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let halves: [Reg; 8] = std::array::from_fn(|_| k.reg(RegClass::B16));
    for (i, half) in halves.iter().enumerate() {
        k.line(format!("ld.global.b16 {half}, [{w}+{}];", 2 * i));
    }
    k.line(format!("mad.wide.u32 {at}, {lane}, 1, {w};"));
    for (i, r) in low.iter().enumerate() {
        k.line(format!("ld.global.u8 {r}, [{at}+{}];", 16 + 32 * i));
    }
    k.line(format!("cvt.f32.f16 {d}, {};", halves[0]));
    k.line(format!("cvt.f32.f16 {dm}, {};", halves[1]));
    k.line(format!("neg.f32 {dm}, {dm};"));
    for (r, pair) in words.iter().zip(halves[2..].chunks(2)) {
        k.line(format!("mov.b32 {r}, {{{}, {}}};", pair[0], pair[1]));
    }
    for g in 0..8 {
        six_bits(k, words, g, tmp, [scale, min]);
        k.line(format!("bfe.u32 {q}, {}, {}, 4;", low[g / 2], g % 2 * 4));
        k.line(format!("mul.lo.u32 {q}, {q}, {scale};"));
        k.line(format!("cvt.rn.f32.u32 {offset}, {min};"));
        k.line(format!("mul.rn.f32 {offset}, {offset}, {dm};"));
        k.line(format!("cvt.rn.f32.u32 {b}, {q};"));
        k.line(format!("fma.rn.f32 {b}, {d}, {b}, {offset};"));
        emit(k, 128 * g, b);
    }
}

// The lane's activations of a whole block, read before its codes are used.
fn block_inputs(k: &mut KernelBuilder, x: Reg) -> [Reg; 8] {
    let a: [Reg; 8] = std::array::from_fn(|_| k.reg(RegClass::F32));
    for (g, a) in a.iter().enumerate() {
        k.line(format!("ld.global.f32 {a}, [{x}+{}];", 128 * g));
    }
    a
}

fn q4_block(k: &mut KernelBuilder, w: Reg, x: Reg, lane: Reg, sum: Reg) {
    let a = block_inputs(k, x);
    q4_values(k, w, lane, |k, offset, b| {
        k.line(format!(
            "fma.rn.f32 {sum}, {}, {b}, {sum};",
            a[offset / 128]
        ));
    });
    k.line(format!("add.u64 {x}, {x}, 1024;"));
}

// One lane walks the same column of each 32-value group in order.
// Keep q*scale integral and the separate minimum product rounded.
fn q5_block(k: &mut KernelBuilder, w: Reg, x: Reg, lane: Reg, sum: Reg) {
    let at = k.reg(RegClass::B64);
    let half = k.reg(RegClass::B16);
    let [d, dm, a, b, offset] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let [high, q, tmp, scale, min] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("ld.global.b16 {half}, [{w}];"));
    k.line(format!("cvt.f32.f16 {d}, {half};"));
    k.line(format!("ld.global.b16 {half}, [{w}+2];"));
    k.line(format!("cvt.f32.f16 {dm}, {half};"));
    k.line(format!("mad.wide.u32 {at}, {lane}, 1, {w};"));
    k.line(format!("ld.global.u8 {high}, [{at}+16];"));
    let low: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let sc: [Reg; 3] = std::array::from_fn(|_| k.reg(RegClass::B32));
    for (i, r) in low.iter().enumerate() {
        k.line(format!("ld.global.u8 {r}, [{at}+{}];", 48 + i * 32));
    }
    for (i, r) in sc.iter().enumerate() {
        let other = k.reg(RegClass::B16);
        k.line(format!("ld.global.b16 {half}, [{w}+{}];", 4 + i * 4));
        k.line(format!("ld.global.b16 {other}, [{w}+{}];", 6 + i * 4));
        k.line(format!("mov.b32 {r}, {{{half}, {other}}};"));
    }
    for g in 0..8 {
        k.line(format!("ld.global.f32 {a}, [{x}+{}];", g * 128));
        six_bits(k, sc, g, tmp, [scale, min]);
        k.line(format!("bfe.u32 {tmp}, {high}, {g}, 1;"));
        k.line(format!("bfe.u32 {q}, {}, {}, 4;", low[g / 2], g % 2 * 4));
        k.line(format!("mad.lo.u32 {q}, {tmp}, 16, {q};"));
        k.line(format!("mul.lo.u32 {q}, {q}, {scale};"));
        k.line(format!("cvt.rn.f32.u32 {offset}, {min};"));
        k.line(format!("mul.rn.f32 {offset}, {offset}, {dm};"));
        k.line(format!("neg.f32 {offset}, {offset};"));
        k.line(format!("cvt.rn.f32.u32 {b}, {q};"));
        k.line(format!("fma.rn.f32 {b}, {d}, {b}, {offset};"));
        k.line(format!("fma.rn.f32 {sum}, {a}, {b}, {sum};"));
    }
    k.line(format!("add.u64 {x}, {x}, 1024;"));
}

// Q6_K stores four low-byte groups and two high-byte groups per lane.
// Accumulate in the same eight 32-column steps as the table program.
// Each of the eight groups has a signed scale per half warp. Both
// consumers use the same bit positions, sign extension and FP32 products.
fn q6_values(
    k: &mut KernelBuilder,
    w: Reg,
    lane: Reg,
    mut emit: impl FnMut(&mut KernelBuilder, usize, Reg),
) {
    let at = k.reg(RegClass::B64);
    let half = k.reg(RegClass::B16);
    let [base, code, high, scale] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [d, b, m] = std::array::from_fn(|_| k.reg(RegClass::F32));
    k.line(format!("ld.global.b16 {half}, [{w}+208];"));
    k.line(format!("cvt.f32.f16 {d}, {half};"));
    k.line(format!("mad.wide.u32 {at}, {lane}, 1, {w};"));
    let low: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let top: [Reg; 2] = std::array::from_fn(|_| k.reg(RegClass::B32));
    for (i, r) in low.iter().chain(&top).enumerate() {
        k.line(format!("ld.global.u8 {r}, [{at}+{}];", 32 * i));
    }
    k.line(format!("shr.u32 {base}, {lane}, 4;"));
    k.line(format!("mad.wide.u32 {at}, {base}, 1, {w};"));
    for step in 0..8 {
        k.line(format!("ld.global.s8 {scale}, [{at}+{}];", 192 + 2 * step));

        k.line(format!(
            "bfe.u32 {code}, {}, {}, 4;",
            low[step / 4 * 2 + step % 2],
            step / 2 % 2 * 4
        ));
        k.line(format!(
            "bfe.u32 {high}, {}, {}, 2;",
            top[step / 4],
            step % 4 * 2
        ));
        k.line(format!("mad.lo.u32 {code}, {high}, 16, {code};"));
        k.line(format!("sub.s32 {code}, {code}, 32;"));
        k.line(format!("cvt.rn.f32.s32 {m}, {scale};"));
        k.line(format!("cvt.rn.f32.s32 {b}, {code};"));
        k.line(format!("mul.rn.f32 {b}, {b}, {m};"));
        k.line(format!("mul.rn.f32 {b}, {b}, {d};"));
        emit(k, 128 * step, b);
    }
}

fn q6_block(k: &mut KernelBuilder, w: Reg, x: Reg, lane: Reg, sum: Reg) {
    let a = k.reg(RegClass::F32);
    q6_values(k, w, lane, |k, offset, b| {
        k.line(format!("ld.global.f32 {a}, [{x}+{offset}];"));
        k.line(format!("fma.rn.f32 {sum}, {a}, {b}, {sum};"));
    });
    k.line(format!("add.u64 {x}, {x}, 1024;"));
}

// IQ3_S and IQ3_XXS keep four levels per grid index. A lane reads the same
// column of all eight 32-value groups, so its index byte, sign field and
// scale sit at fixed places. One round of loads takes every field of the
// block and a second one the literal books. The fields, the integer and
// FP32 products and the FMA order are the table program's.
fn iq3_block(k: &mut KernelBuilder, ggml: u32, [w, x, book, lane, sum]: [Reg; 5]) {
    let [quad, column, byte, bit, tmp, m] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [at, addr] = std::array::from_fn(|_| k.reg(RegClass::B64));
    let [d, b, t] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let half = k.reg(RegClass::B16);
    let p = k.reg(RegClass::Pred);
    let a: [Reg; 8] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let q: [Reg; 8] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let s: [Reg; 8] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("shr.u32 {quad}, {lane}, 2;"));
    k.line(format!("and.b32 {column}, {lane}, 3;"));
    k.line(format!("shr.u32 {byte}, {lane}, 3;"));
    k.line(format!("and.b32 {bit}, {lane}, 7;"));
    k.line(format!("ld.global.b16 {half}, [{w}];"));
    k.line(format!("mad.wide.u32 {at}, {quad}, 1, {w};"));
    for g in 0..8 {
        k.line(format!("ld.global.f32 {}, [{x}+{}];", a[g], 128 * g));
        k.line(format!("ld.global.u8 {}, [{at}+{}];", q[g], 2 + 8 * g));
    }
    // The level field of each group ends up in the low bits of its register.
    let levels: [Reg; 8] = if ggml == 21 {
        let high: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::B32));
        let scales: [Reg; 2] = std::array::from_fn(|_| k.reg(RegClass::B32));
        k.line(format!("mad.wide.u32 {at}, {byte}, 1, {w};"));
        for (g, sign) in s.iter().enumerate() {
            k.line(format!("ld.global.u8 {sign}, [{at}+{}];", 74 + 4 * g));
        }
        for (i, r) in high.iter().enumerate() {
            k.line(format!("ld.global.u16 {r}, [{w}+{}];", 66 + 2 * i));
        }
        for (i, r) in scales.iter().enumerate() {
            k.line(format!("ld.global.u16 {r}, [{w}+{}];", 106 + 2 * i));
        }
        k.line(format!("cvt.f32.f16 {d}, {half};"));
        for (g, index) in q.iter().enumerate() {
            k.line(format!("add.u32 {tmp}, {quad}, {};", g % 2 * 8));
            k.line(format!("bfe.u32 {tmp}, {}, {tmp}, 1;", high[g / 2]));
            k.line(format!("mad.lo.u32 {index}, {tmp}, 256, {index};"));
        }
        std::array::from_fn(|g| {
            let level = k.reg(RegClass::B32);
            let from = g % 4 * 4;
            k.line(format!("bfe.u32 {level}, {}, {from}, 4;", scales[g / 4]));
            level
        })
    } else {
        // Seven bits per eight values select a sign mask, four a scale.
        // The word is only aligned to two bytes.
        let [low, top]: [[Reg; 8]; 2] =
            std::array::from_fn(|_| std::array::from_fn(|_| k.reg(RegClass::B16)));
        for g in 0..8 {
            k.line(format!("ld.global.b16 {}, [{w}+{}];", low[g], 66 + 4 * g));
            k.line(format!("ld.global.b16 {}, [{w}+{}];", top[g], 68 + 4 * g));
        }
        k.line(format!("cvt.f32.f16 {d}, {half};"));
        k.line(format!("mul.rn.f32 {d}, {d}, 0f3e800000;"));
        k.line(format!("mul.lo.u32 {byte}, {byte}, 7;"));
        std::array::from_fn(|g| {
            let level = k.reg(RegClass::B32);
            k.line(format!("mov.b32 {level}, {{{}, {}}};", low[g], top[g]));
            k.line(format!("bfe.u32 {tmp}, {level}, {byte}, 7;"));
            k.line(format!("mad.wide.u32 {addr}, {tmp}, 1, {book};"));
            k.line(format!("ld.global.u8 {}, [{addr}+4096];", s[g]));
            k.line(format!("shr.u32 {level}, {level}, 28;"));
            level
        })
    };
    for index in q {
        k.line(format!("mad.lo.u32 {index}, {index}, 4, {column};"));
        k.line(format!("mad.wide.u32 {addr}, {index}, 1, {book};"));
        k.line(format!("ld.global.u8 {index}, [{addr}+4224];"));
    }
    for g in 0..8 {
        k.line(format!("bfe.u32 {tmp}, {}, {bit}, 1;", s[g]));
        k.line(format!("setp.ne.u32 {p}, {tmp}, 0;"));
        k.line(format!("@{p} neg.s32 {}, {};", q[g], q[g]));
        k.line(format!("mad.lo.u32 {m}, {}, 2, 1;", levels[g]));
        k.line(format!("cvt.rn.f32.s32 {t}, {m};"));
        k.line(format!("cvt.rn.f32.s32 {b}, {};", q[g]));
        k.line(format!("mul.rn.f32 {b}, {b}, {t};"));
        k.line(format!("mul.rn.f32 {b}, {b}, {d};"));
        k.line(format!("fma.rn.f32 {sum}, {}, {b}, {sum};", a[g]));
    }
    k.line(format!("add.u64 {x}, {x}, 1024;"));
}

// IQ2_XXS, IQ2_XS, IQ2_S and IQ1_S keep eight levels per grid index, so eight neighbouring lanes share
// one. As in `iq3_block`, one round of loads takes every field of the block and a second one the literal
// books. A weight is an odd multiplier times a level, 11 bits at most, times an eighth of the block's
// factor. That is exact in FP32, so the order of its factors does not matter.
fn iq2_block(k: &mut KernelBuilder, ggml: u32, [w, x, book, lane, sum]: [Reg; 5]) {
    let [eighth, column, shift, tmp] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [at, entry, to] = std::array::from_fn(|_| k.reg(RegClass::B64));
    let [d, b, scale] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let half = k.reg(RegClass::B16);
    let index: [Reg; 8] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let sign: [Reg; 8] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let level: [Reg; 8] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("shr.u32 {eighth}, {lane}, 3;"));
    k.line(format!("and.b32 {column}, {lane}, 7;"));
    k.line(format!("mad.wide.u32 {entry}, {column}, 1, {book};"));
    // The kind, bytes, first offset and group stride of an index.
    let (kind, size, from, step) = match ggml {
        16 => ("u8", 1, 2, 8),
        17 => ("u16", 2, 2, 8),
        _ => ("u8", 1, 2, 4),
    };
    k.line(format!("mad.wide.u32 {at}, {eighth}, {size}, {w};"));
    k.line(format!("ld.global.b16 {half}, [{w}];"));
    let a = block_inputs(k, x);
    for (g, r) in index.iter().enumerate() {
        k.line(format!("ld.global.{kind} {r}, [{at}+{}];", from + step * g));
    }
    // Eight bytes, one a group, as four words of two.
    let bytes = |k: &mut KernelBuilder, from: usize| -> [Reg; 4] {
        std::array::from_fn(|i| {
            let pair = k.reg(RegClass::B32);
            k.line(format!("ld.global.u16 {pair}, [{w}+{}];", from + 2 * i));
            pair
        })
    };
    // The sixteen columns of a lane's half share a four-bit level in IQ2_XS and IQ2_S.
    let nibbles = |k: &mut KernelBuilder, words: [Reg; 4]| {
        k.line(format!("shr.u32 {shift}, {lane}, 4;"));
        k.line(format!("shl.b32 {shift}, {shift}, 2;"));
        for word in words {
            k.line(format!("shr.u32 {word}, {word}, {shift};"));
        }
        for (g, r) in level.iter().enumerate() {
            k.line(format!("bfe.u32 {r}, {}, {}, 4;", words[g / 2], g % 2 * 8));
        }
    };
    match ggml {
        16 => {
            // Seven bits per eight values select a sign mask, four per group a level. The word is only
            // aligned to two bytes.
            let [low, top]: [[Reg; 8]; 2] =
                std::array::from_fn(|_| std::array::from_fn(|_| k.reg(RegClass::B16)));
            for g in 0..8 {
                k.line(format!("ld.global.b16 {}, [{w}+{}];", low[g], 6 + 8 * g));
                k.line(format!("ld.global.b16 {}, [{w}+{}];", top[g], 8 + 8 * g));
            }
            k.line(format!("mul.lo.u32 {shift}, {eighth}, 7;"));
            for g in 0..8 {
                k.line(format!("mov.b32 {}, {{{}, {}}};", level[g], low[g], top[g]));
                k.line(format!("bfe.u32 {}, {}, {shift}, 7;", sign[g], level[g]));
                k.line(format!("shr.u32 {}, {}, 28;", level[g], level[g]));
            }
        }
        17 => {
            let scales = bytes(k, 66);
            nibbles(k, scales);
            for (index, sign) in index.iter().zip(sign) {
                k.line(format!("shr.u32 {sign}, {index}, 9;"));
                k.line(format!("and.b32 {index}, {index}, 511;"));
            }
        }
        22 => {
            for (g, r) in sign.iter().enumerate() {
                k.line(format!("ld.global.u8 {r}, [{at}+{}];", 34 + 4 * g));
            }
            let tops = bytes(k, 66);
            let scales = bytes(k, 74);
            k.line(format!("shl.b32 {shift}, {eighth}, 1;"));
            for top in tops {
                k.line(format!("shr.u32 {top}, {top}, {shift};"));
            }
            for (g, index) in index.iter().enumerate() {
                k.line(format!("bfe.u32 {tmp}, {}, {}, 2;", tops[g / 2], g % 2 * 8));
                k.line(format!("mad.lo.u32 {index}, {tmp}, 256, {index};"));
            }
            nibbles(k, scales);
        }
        _ => {
            for (g, r) in sign.iter().enumerate() {
                k.line(format!("ld.global.u16 {r}, [{w}+{}];", 34 + 2 * g));
            }
            k.line(format!("mul.lo.u32 {shift}, {eighth}, 3;"));
            for g in 0..8 {
                k.line(format!("bfe.u32 {tmp}, {}, {shift}, 3;", sign[g]));
                k.line(format!(
                    "mad.lo.u32 {}, {tmp}, 256, {};",
                    index[g], index[g]
                ));
                k.line(format!("bfe.u32 {}, {}, 12, 3;", level[g], sign[g]));
                k.line(format!("shr.u32 {}, {}, 15;", sign[g], sign[g]));
            }
        }
    }
    let signed = if ggml == 19 { "s8" } else { "u8" };
    for index in index {
        k.line(format!("mad.wide.u32 {to}, {index}, 8, {entry};"));
        k.line(format!("ld.global.{signed} {index}, [{to}+4224];"));
    }
    if matches!(ggml, 16 | 17) {
        for sign in sign {
            k.line(format!("mad.wide.u32 {to}, {sign}, 1, {book};"));
            k.line(format!("ld.global.u8 {sign}, [{to}+4096];"));
        }
    }
    k.line(format!("cvt.f32.f16 {d}, {half};"));
    k.line(format!("mul.rn.f32 {d}, {d}, 0f3e000000;"));
    if ggml != 19 {
        k.line(format!("sub.u32 {column}, 31, {column};"));
    }
    for g in 0..8 {
        k.line(format!("mad.lo.u32 {}, {}, 2, 1;", level[g], level[g]));
        k.line(format!("cvt.rn.f32.u32 {scale}, {};", level[g]));
        k.line(format!("mul.rn.f32 {scale}, {scale}, {d};"));
        if ggml == 19 {
            // An eighth is added to the group's levels or taken from them.
            k.line(format!("mad.lo.s32 {tmp}, {}, -2, 1;", sign[g]));
            k.line(format!("mad.lo.s32 {tmp}, {}, 8, {tmp};", index[g]));
            k.line(format!("cvt.rn.f32.s32 {b}, {tmp};"));
            k.line(format!("mul.rn.f32 {b}, {b}, {scale};"));
        } else {
            // No grid level is zero, so the sign may follow the product.
            k.line(format!("cvt.rn.f32.u32 {b}, {};", index[g]));
            k.line(format!("mul.rn.f32 {b}, {b}, {scale};"));
            k.line(format!("shl.b32 {}, {}, {column};", sign[g], sign[g]));
            k.line(format!("and.b32 {}, {}, 0x80000000;", sign[g], sign[g]));
            k.line(format!("mov.b32 {tmp}, {b};"));
            k.line(format!("xor.b32 {tmp}, {tmp}, {};", sign[g]));
            k.line(format!("mov.b32 {b}, {tmp};"));
        }
        k.line(format!("fma.rn.f32 {sum}, {}, {b}, {sum};", a[g]));
    }
    k.line(format!("add.u64 {x}, {x}, 1024;"));
}

// IQ4_XS keeps the 32 codes of a group in the low nibbles and then the high nibbles of 16 bytes. The
// product keeps a negative zero when one factor is negative and the other is zero.
fn iq4_block(k: &mut KernelBuilder, [w, x, book, lane, sum]: [Reg; 5]) {
    let [shift, tops, levels, tmp, m] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [at, to] = std::array::from_fn(|_| k.reg(RegClass::B64));
    let [d, b, t] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let halves: [Reg; 3] = std::array::from_fn(|_| k.reg(RegClass::B16));
    let q: [Reg; 8] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("and.b32 {tmp}, {lane}, 15;"));
    k.line(format!("mad.wide.u32 {at}, {tmp}, 1, {w};"));
    k.line(format!("shr.u32 {shift}, {lane}, 4;"));
    k.line(format!("shl.b32 {shift}, {shift}, 2;"));
    for (half, from) in halves.iter().zip([0, 4, 6]) {
        k.line(format!("ld.global.b16 {half}, [{w}+{from}];"));
    }
    k.line(format!("ld.global.u16 {tops}, [{w}+2];"));
    let a = block_inputs(k, x);
    for (g, r) in q.iter().enumerate() {
        k.line(format!("ld.global.u8 {r}, [{at}+{}];", 8 + 16 * g));
    }
    for r in q {
        k.line(format!("bfe.u32 {r}, {r}, {shift}, 4;"));
        k.line(format!("mad.wide.u32 {to}, {r}, 1, {book};"));
        k.line(format!("ld.global.s8 {r}, [{to}+4224];"));
    }
    k.line(format!("cvt.f32.f16 {d}, {};", halves[0]));
    k.line(format!(
        "mov.b32 {levels}, {{{}, {}}};",
        halves[1], halves[2]
    ));
    for g in 0..8 {
        k.line(format!("bfe.u32 {m}, {levels}, {}, 4;", 4 * g));
        k.line(format!("bfe.u32 {tmp}, {tops}, {}, 2;", 2 * g));
        k.line(format!("mad.lo.u32 {m}, {tmp}, 16, {m};"));
        k.line(format!("sub.s32 {m}, {m}, 32;"));
        k.line(format!("cvt.rn.f32.s32 {t}, {m};"));
        k.line(format!("cvt.rn.f32.s32 {b}, {};", q[g]));
        k.line(format!("mul.rn.f32 {b}, {b}, {t};"));
        k.line(format!("mul.rn.f32 {b}, {b}, {d};"));
        k.line(format!("fma.rn.f32 {sum}, {}, {b}, {sum};", a[g]));
    }
    k.line(format!("add.u64 {x}, {x}, 1024;"));
}

/// One exact-width Q8_0 or Q4_K row. Q4_K also binds its packed lane table.
pub fn nano_packed_embedding_grid(ggml: u32, bytes: [usize; 3]) -> Option<LaunchConfig> {
    let blocks = match (ggml, bytes) {
        (8, [3264, 12288, 0]) => 96,
        (12, [1728, 12288, 4224]) => 12,
        _ => return None,
    };
    Some(LaunchConfig {
        grid: [blocks, 1, 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Decode one selected Q8_0 or Q4_K row with the same arithmetic as the product.
/// Bind disjoint source and destination, then the Q4_K map when applicable.
/// # Errors
/// Invalid type, PTX or target.
pub fn nano_packed_embedding(target: Target, ggml: u32) -> Result<PtxKernel, EmitError> {
    let (stride, width) = match ggml {
        8 => (34, 32),
        12 => (144, 256),
        _ => return Err(EmitError::BadOperand("invalid Nano embedding type")),
    };
    let mut k = KernelBuilder::new(target, &format!("nano_fetch_{ggml}"))?;
    k.exact_block([32, 1, 1])?;
    k.param("src", ArgKind::Ptr)?;
    k.param("out", ArgKind::Ptr)?;
    if ggml == 12 {
        k.param("table", ArgKind::Ptr)?;
    }
    let w = k.ld_param("src")?;
    let y = k.ld_param("out")?;
    let lane = k.reg(RegClass::B32);
    let tile = k.reg(RegClass::B32);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {tile}, %ctaid.x;"));
    k.line(format!("mad.wide.u32 {w}, {tile}, {stride}, {w};"));
    k.line(format!("mad.lo.u32 {tile}, {tile}, {width}, {lane};"));
    k.line(format!("mad.wide.u32 {y}, {tile}, 4, {y};"));
    if ggml == 8 {
        let at = column(&mut k, ggml, w, lane);
        let raw = direct_load(&mut k, ggml, w, at, 0);
        let value = direct_weight(&mut k, ggml, lane, raw);
        k.line(format!("st.global.f32 [{y}], {value};"));
    } else {
        q4_values(&mut k, w, lane, |k, offset, value| {
            k.line(format!("st.global.f32 [{y}+{offset}], {value};"));
        });
    }
    k.finish()
}

/// Exact byte views for one selected Q6_K token row and its FP32 destination, in binding order.
/// Check disjointness and alignment before supplying the views.
pub fn nano_embedding_q6_grid(bytes: [usize; 2]) -> Option<LaunchConfig> {
    (bytes == [2520, 12288]).then_some(LaunchConfig {
        grid: [12, 1, 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Decode exactly one 3072-wide Nano Q6_K embedding into a disjoint FP32 row.
/// Bind the selected 2520-byte row at two-byte alignment and 12288 output bytes.
/// Use twelve single-warp blocks, one per GGUF block.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_embedding_q6(target: Target) -> Result<PtxKernel, EmitError> {
    let mut builder = KernelBuilder::new(target, "nano_fetch_six")?;
    let k = &mut builder;
    k.exact_block([32, 1, 1])?;
    k.param("src", ArgKind::Ptr)?;
    k.param("out", ArgKind::Ptr)?;
    let w = k.ld_param("src")?;
    let y = k.ld_param("out")?;
    let lane = k.reg(RegClass::B32);
    let tile = k.reg(RegClass::B32);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {tile}, %ctaid.x;"));
    k.line(format!("mad.wide.u32 {w}, {tile}, 210, {w};"));
    k.line(format!("mad.lo.u32 {tile}, {tile}, 256, {lane};"));
    k.line(format!("mad.wide.u32 {y}, {tile}, 4, {y};"));
    q6_values(k, w, lane, |k, offset, b| {
        k.line(format!("st.global.f32 [{y}+{offset}], {b};"));
    });
    builder.finish()
}

/// Bind weight rows, input, output and width in that order.
/// K and IQ types also require a fifth pointer to the unmodified byte
/// table returned by tenta_quant::packed_lanes::compile for this type.
/// Bind that table at four-byte alignment. The weight
/// span must satisfy product_grid, with disjoint FP32 input and output.
/// Each lane accumulates its column in successive blocks with FP32 FMA.
/// # Errors
/// Unsupported physical format or invalid PTX.
pub fn nano_product(target: Target, ggml: u32) -> Result<PtxKernel, EmitError> {
    product_program(target, ggml, false, false, 1)
}

/// Pack the up or down projections of one token in local gate order.
/// Bind exactly the contiguous expert bank described by `bank_bytes`.
/// The 16-byte descriptors contain a weight byte offset (u64), an
/// activation offset and an output offset (u32 each). Up projections
/// share one latent vector. Down projections each read one activation.
/// The first byte of the packet must be eight-byte aligned on the device.
/// Invalid input leaves the packet untouched. Skip ranks with no jobs.
pub fn pack_experts(
    ggml: u32,
    width: u32,
    bank_bytes: u64,
    selected: &[usize],
    activations: &[f32],
    output_bytes: usize,
    packet: &mut [u8],
) -> Option<LaunchConfig> {
    let header = selected.len().checked_mul(16)?;
    let (descriptors, payload) = packet.split_at_mut_checked(header)?;
    if payload.len() != std::mem::size_of_val(activations) {
        return None;
    }
    let launch = expert_descriptors(
        ggml,
        width,
        bank_bytes,
        selected,
        payload.len(),
        output_bytes,
        descriptors,
    )?;
    for (dst, x) in payload.as_chunks_mut::<4>().0.iter_mut().zip(activations) {
        dst.copy_from_slice(&x.to_le_bytes());
    }
    Some(launch)
}

/// Write just the down projection descriptors. The preceding up projection
/// fills the adjacent activation region on the same stream. The device view
/// must span both the descriptors and that exact region, in selection order.
pub fn down_descriptors(
    ggml: u32,
    bank_bytes: u64,
    selected: &[usize],
    activation_bytes: usize,
    output_bytes: usize,
    descriptors: &mut [u8],
) -> Option<LaunchConfig> {
    expert_descriptors(
        ggml,
        4096,
        bank_bytes,
        selected,
        activation_bytes,
        output_bytes,
        descriptors,
    )
}

fn expert_descriptors(
    ggml: u32,
    width: u32,
    bank_bytes: u64,
    selected: &[usize],
    payload_bytes: usize,
    output_bytes: usize,
    descriptors: &mut [u8],
) -> Option<LaunchConfig> {
    let count = selected.len();
    if !(1..=10).contains(&count) {
        return None;
    }
    let (rows, vectors) = match width {
        768 => (4096, 1),
        4096 => (768, count),
        _ => return None,
    };
    let block = if (12..=23).contains(&ggml) { 256 } else { 32 };
    let bytes = u64::from(width / block * step(ggml)? * rows);
    let experts = bank_bytes / bytes;
    let header = count * 16;
    if !(1..=512).contains(&experts)
        || !bank_bytes.is_multiple_of(bytes)
        || payload_bytes != vectors * width as usize * 4
        || descriptors.len() != header
        || output_bytes != count * rows as usize * 4
        || selected
            .iter()
            .enumerate()
            .any(|(i, &id)| id >= experts as usize || selected[..i].contains(&id))
    {
        return None;
    }
    let mut launch = product_grid(ggml, width, rows, bytes)?;
    launch.grid[1] = count as u32;
    for (slot, (desc, &id)) in descriptors
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .zip(selected)
        .enumerate()
    {
        let input = if vectors == 1 {
            0
        } else {
            slot * width as usize * 4
        };
        desc[..8].copy_from_slice(&(bytes * id as u64).to_le_bytes());
        desc[8..12].copy_from_slice(&((header + input) as u32).to_le_bytes());
        desc[12..].copy_from_slice(&(slot as u32 * rows * 4).to_le_bytes());
    }
    Some(launch)
}

/// Use the same argument order as nano_product with the bank, packet
/// and disjoint output checked by pack_experts. Never accept descriptors
/// from the model or the client. Keep the packet unchanged until completion.
/// # Errors
/// Unsupported physical format or invalid PTX.
pub fn experts(target: Target, ggml: u32) -> Result<PtxKernel, EmitError> {
    product_program(target, ggml, true, false, 1)
}

/// Emit the bounded squared ReLU directly into the next projection's input.
/// The contiguous form uses product_grid. The grouped form uses the 768-wide
/// up packet from pack_experts. Both accept the same arguments as their
/// respective unactivated product. Never apply this to a down projection.
/// # Errors
/// Unsupported physical format or invalid PTX.
pub fn nano_up(target: Target, ggml: u32, grouped: bool) -> Result<PtxKernel, EmitError> {
    product_program(target, ggml, grouped, true, 1)
}

/// Keep the row mapping and its exact block size together. On SM86 a
/// four-warp block amortizes scheduling across independent projections
/// of the same input. A partial tile cannot use this unguarded mapping.
#[cfg(any(test, target_os = "linux", target_os = "windows"))]
pub(crate) fn coordinator_product(
    target: Target,
    ggml: u32,
    width: u32,
    rows: u32,
    bytes: u64,
    activate: bool,
) -> Result<(PtxKernel, LaunchConfig), EmitError> {
    let mut grid = product_grid(ggml, width, rows, bytes)
        .ok_or(EmitError::BadOperand("invalid Nano projection grid"))?;
    if matches!(target, Target::Sm86) && rows.is_multiple_of(4) {
        grid.grid[0] /= 4;
        grid.block[1] = 4;
    }
    let kernel = product_program(target, ggml, false, activate, grid.block[1])?;
    Ok((kernel, grid))
}

fn product_program(
    target: Target,
    ggml: u32,
    grouped: bool,
    activate: bool,
    warps: u32,
) -> Result<PtxKernel, EmitError> {
    let bytes = step(ggml).ok_or(EmitError::BadOperand("Nano matrix encoding"))?;
    let name = match (grouped, activate) {
        (false, false) => "nano_product",
        (true, false) => "nano_experts",
        (false, true) => "nano_up",
        (true, true) => "nano_experts_up",
    };
    let tile = if warps == 1 { "" } else { "_wide" };
    let mut k = KernelBuilder::new(target, &format!("{name}{tile}_{ggml}"))?;
    k.exact_block([32, warps, 1])?;
    for name in ["weights", "input", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("width", ArgKind::U32)?;
    let mapped = (12..=23).contains(&ggml);
    if mapped {
        k.param("table", ArgKind::Ptr)?;
    }
    let w = k.ld_param("weights")?;
    let x = k.ld_param("input")?;
    let y = k.ld_param("out")?;
    let n = k.ld_param("width")?;
    let [lane, row, stride, t] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [a, b, sum] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let p = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    if warps > 1 {
        k.line(format!("mov.u32 {t}, %tid.y;"));
        k.line(format!("mad.lo.u32 {row}, {row}, {warps}, {t};"));
    }
    if grouped {
        let slot = k.reg(RegClass::B32);
        let desc = k.reg(RegClass::B64);
        let offset = k.reg(RegClass::B64);
        k.line(format!("mov.u32 {slot}, %ctaid.y;"));
        k.line(format!("mad.wide.u32 {desc}, {slot}, 16, {x};"));
        k.line(format!("ld.global.u64 {offset}, [{desc}];"));
        k.line(format!("add.u64 {w}, {w}, {offset};"));
        k.line(format!("ld.global.u32 {t}, [{desc}+8];"));
        k.line(format!("mad.wide.u32 {x}, {t}, 1, {x};"));
        k.line(format!("ld.global.u32 {t}, [{desc}+12];"));
        k.line(format!("mad.wide.u32 {y}, {t}, 1, {y};"));
    }
    let shift = if mapped { 8 } else { 5 };
    k.line(format!("shr.u32 {n}, {n}, {shift};"));
    k.line(format!("setp.eq.u32 {p}, {n}, 0;"));
    k.line(format!("@{p} ret;"));
    k.line(format!("mul.lo.u32 {stride}, {n}, {bytes};"));
    k.line(format!("mad.wide.u32 {w}, {row}, {stride}, {w};"));
    k.line(format!("mad.wide.u32 {x}, {lane}, 4, {x};"));
    k.line(format!("mad.wide.u32 {y}, {row}, 4, {y};"));
    k.line(format!("mov.b32 {sum}, 0;"));
    let book = if mapped {
        Some(k.ld_param("table")?)
    } else {
        None
    };
    let direct = matches!(ggml, 0 | 8 | 30 | 39);
    if direct {
        // GB10 dense Q8 decode uses a single code load per lane for each pair of blocks.
        // The FMA order and the single-block remainder stay unchanged.
        let paired = matches!(target, Target::Sm121a) && ggml == 8 && !grouped && warps == 1;
        let ahead = AHEAD;
        k.line(format!("setp.lt.u32 {p}, {n}, {ahead};"));
        k.line(format!("@{p} bra block_loop;"));
        k.label("tile_loop")?;
        if paired {
            q8_pairs(&mut k, [w, x, lane, sum]);
        } else {
            direct_blocks(&mut k, ggml, bytes, [w, x, lane, sum], ahead);
        }
        k.line(format!("add.u64 {x}, {x}, {};", 128 * ahead));
        k.line(format!("add.u64 {w}, {w}, {};", bytes * ahead));
        k.line(format!("sub.u32 {n}, {n}, {ahead};"));
        k.line(format!("setp.ge.u32 {p}, {n}, {ahead};"));
        k.line(format!("@{p} bra tile_loop;"));
        k.line(format!("setp.eq.u32 {p}, {n}, 0;"));
        k.line(format!("@{p} bra reduce;"));
    }
    k.label("block_loop")?;
    match (ggml, book) {
        (12, _) => q4_block(&mut k, w, x, lane, sum),
        (13, _) => q5_block(&mut k, w, x, lane, sum),
        (14, _) => q6_block(&mut k, w, x, lane, sum),
        (16 | 17 | 19 | 22, Some(book)) => iq2_block(&mut k, ggml, [w, x, book, lane, sum]),
        (18 | 21, Some(book)) => iq3_block(&mut k, ggml, [w, x, book, lane, sum]),
        (23, Some(book)) => iq4_block(&mut k, [w, x, book, lane, sum]),
        _ => {
            direct_blocks(&mut k, ggml, bytes, [w, x, lane, sum], 1);
            k.line(format!("add.u64 {x}, {x}, 128;"));
        }
    }
    k.line(format!("add.u64 {w}, {w}, {bytes};"));
    k.line(format!("sub.u32 {n}, {n}, 1;"));
    k.line(format!("setp.ne.u32 {p}, {n}, 0;"));
    k.line(format!("@{p} bra block_loop;"));
    k.label("reduce")?;
    for d in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {t}, {sum};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {t}, {t}, {d}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {a}, {t};"));
        k.line(format!("add.rn.f32 {sum}, {sum}, {a};"));
    }
    if activate {
        // With a positive cap, max(0, 16*tanh(x/16)) is unchanged by
        // clipping negative finite inputs before tanh.
        k.line(format!("max.f32 {sum}, {sum}, 0f00000000;"));
        k.line(format!("mul.rn.f32 {sum}, {sum}, 0f3d800000;"));
        // Below 1/4 the degree-nine odd Taylor polynomial avoids
        // cancellation in (1 - exp(-2x)) / (1 + exp(-2x)).
        let z = k.reg(RegClass::F32);
        k.line(format!("setp.lt.f32 {p}, {sum}, 0f3e800000;"));
        k.line(format!("mul.rn.f32 {z}, {sum}, {sum};"));
        k.line(format!("fma.rn.f32 {a}, {z}, 0f3cb327a4, 0fbd5d0dd1;"));
        k.line(format!("fma.rn.f32 {a}, {a}, {z}, 0f3e088889;"));
        k.line(format!("fma.rn.f32 {a}, {a}, {z}, 0fbeaaaaab;"));
        k.line(format!("fma.rn.f32 {a}, {a}, {z}, 0f3f800000;"));
        k.line(format!("mul.rn.f32 {a}, {a}, {sum};"));
        k.line(format!("mul.rn.f32 {b}, {sum}, 0fc038aa3b;"));
        k.line(format!("ex2.approx.f32 {b}, {b};"));
        k.line(format!("sub.rn.f32 {z}, 0f3f800000, {b};"));
        k.line(format!("add.rn.f32 {b}, 0f3f800000, {b};"));
        k.line(format!("div.rn.f32 {b}, {z}, {b};"));
        k.line(format!("selp.f32 {sum}, {a}, {b}, {p};"));
        k.line(format!("mul.rn.f32 {sum}, {sum}, 0f41800000;"));
        k.line(format!("mul.rn.f32 {sum}, {sum}, {sum};"));
    }
    k.line(format!("setp.eq.u32 {p}, {lane}, 0;"));
    k.line(format!("@{p} st.global.f32 [{y}], {sum};"));
    k.line("ret;");
    k.finish()
}

#[cfg(any(test, target_os = "linux", target_os = "windows"))]
/// Address every job of a prompt block for one grouped launch. A job names a
/// matrix of the bank and an input row, and both may repeat. One contiguous
/// matrix over T rows is the jobs (0, 0..T). An expert bank takes all picks of
/// the block, its up jobs reading latent rows and its down jobs the activation
/// their own position wrote. Job `i` writes output row `i`.
///
/// Each job runs the warps of a one-row launch, so its bits do not depend on
/// the other jobs. `shape` is (columns, rows) of one matrix. The input rows
/// follow the descriptors directly in the same view. A launch holds at most
/// 65535 jobs, the bound of the second grid dimension.
pub(crate) fn block_descriptors(
    ggml: u32,
    shape: (u32, u32),
    bank_bytes: u64,
    jobs: &[(usize, usize)],
    input_bytes: usize,
    output_bytes: usize,
    descriptors: &mut [u8],
) -> Option<LaunchConfig> {
    let (width, rows) = shape;
    let group = if (12..=23).contains(&ggml) { 256 } else { 32 };
    let stride = (width / group).checked_mul(step(ggml)?)?;
    let bytes = u64::from(stride) * u64::from(rows);
    let mut launch = product_grid(ggml, width, rows, bytes)?;
    let input = width as usize * 4;
    let output = rows as usize * 4;
    let header = jobs.len().checked_mul(16)?;
    let end = u32::try_from(header.checked_add(input_bytes)?).ok()?;
    if !(1..=65535).contains(&jobs.len())
        || !bank_bytes.is_multiple_of(bytes)
        || !input_bytes.is_multiple_of(input)
        || jobs.len().checked_mul(output) != Some(output_bytes)
        || u32::try_from(output_bytes).is_err()
        || descriptors.len() != header
        || jobs
            .iter()
            .any(|&(matrix, row)| matrix as u64 >= bank_bytes / bytes || row >= input_bytes / input)
    {
        return None;
    }
    launch.grid[1] = jobs.len() as u32;
    let slots = descriptors.as_chunks_mut::<16>().0.iter_mut();
    for (i, (slot, &(matrix, row))) in slots.zip(jobs).enumerate() {
        let source = header + row * input;
        debug_assert!(source + input <= end as usize);
        slot[..8].copy_from_slice(&(bytes * matrix as u64).to_le_bytes());
        slot[8..12].copy_from_slice(&(source as u32).to_le_bytes());
        slot[12..].copy_from_slice(&((i * output) as u32).to_le_bytes());
    }
    Some(launch)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_embedding_requires_a_whole_row_and_its_own_table() {
        for (code, sizes, blocks, stores) in [
            (8, [3264_usize, 12288, 0], 96, 1),
            (12, [1728, 12288, 4224], 12, 8),
        ] {
            let config = nano_packed_embedding_grid(code, sizes).unwrap();
            assert_eq!(config.grid, [blocks, 1, 1]);
            assert_eq!(config.block, [32, 1, 1]);
            assert_eq!(config.dynamic_shared_bytes, 0);
            for (i, &size) in sizes.iter().enumerate() {
                for invalid in [size.wrapping_sub(1), size + 1, usize::MAX] {
                    let mut views = sizes;
                    views[i] = invalid;
                    assert!(nano_packed_embedding_grid(code, views).is_none());
                }
            }
            for target in [Target::Sm86, Target::Sm121a] {
                let kernel = nano_packed_embedding(target, code).unwrap();
                let text = kernel.image.text();
                assert_eq!(text.matches("st.global.f32").count(), stores);
                assert!(!text.contains("ld.global.f32"));
                assert_eq!(text.matches("ld.global.s8").count(), usize::from(code == 8));
            }
        }
        for code in [0, 13, 14, 39, u32::MAX] {
            assert!(nano_packed_embedding_grid(code, [3264, 12288, 0]).is_none());
            assert!(nano_packed_embedding(Target::Sm86, code).is_err());
        }
    }

    #[test]
    fn coordinator_tiles_preserve_rows_and_leave_expert_packets_alone() {
        for (target, rows, warps) in [
            (Target::Sm86, 1, 1),
            (Target::Sm86, 4, 4),
            (Target::Sm86, 4095, 1),
            (Target::Sm86, 4096, 4),
            (Target::Sm121a, 4096, 1),
        ] {
            for (code, stride) in [(8, 272u64), (14, 210), (39, 136)] {
                for up in [false, true] {
                    let bytes = u64::from(rows) * stride;
                    let (program, grid) =
                        coordinator_product(target, code, 256, rows, bytes, up).unwrap();
                    assert_eq!(grid.block, [32, warps, 1]);
                    assert_eq!(grid.grid, [rows / warps, 1, 1]);
                    let text = program.image.text();
                    assert_eq!(text.contains("%tid.y"), warps == 4);
                    assert_eq!(text.contains("0f3d800000"), up);
                    assert!(coordinator_product(target, code, 256, rows, bytes - 1, up).is_err());
                }
            }
        }
        let packet = nano_up(Target::Sm86, 8, true).unwrap();
        assert!(!packet.image.text().contains("%tid.y"));
        assert!(packet.image.text().contains("%ctaid.y"));
    }

    #[test]
    fn only_up_projections_activate_after_the_last_warp_add() {
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            for code in [0, 8, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 30, 39] {
                for grouped in [false, true] {
                    let plain = if grouped {
                        experts(target, code)
                    } else {
                        nano_product(target, code)
                    }
                    .unwrap();
                    assert!(!plain.image.text().contains("0f3d800000"));
                    let up = nano_up(target, code, grouped).unwrap();
                    let text = up.image.text();
                    let (before, after) = text.split_once("0f3d800000").unwrap();
                    assert!(before.contains("add.rn.f32"));
                    assert!(
                        after.find("0f41800000").unwrap() < after.find("st.global.f32").unwrap()
                    );
                    assert!(after.contains("div.rn.f32"));
                    assert_eq!(text.matches("st.global.f32").count(), 1);
                }
            }
        }
        assert!(nano_up(Target::Sm86, 999, true).is_err());
    }
    #[test]
    fn exact_views_for_nano_embedding_q6_grid() {
        let sizes = [2520, 12288];
        let shape = nano_embedding_q6_grid(sizes).unwrap();
        assert_eq!(shape.grid, [12, 1, 1]);
        assert_eq!(shape.block, [32, 1, 1]);
        for (i, size) in sizes.iter().enumerate() {
            for bad in [0, *size - 1, *size + 1, usize::MAX] {
                let mut views = sizes;
                views[i] = bad;
                assert!(nano_embedding_q6_grid(views).is_none());
            }
        }
    }

    #[test]
    fn embedding_visits_all_twelve_q6_blocks_with_one_warp_each() {
        for target in [Target::Sm86, Target::Sm121a] {
            let code = nano_embedding_q6(target).unwrap();
            let text = code.image.text();
            assert_eq!(text.matches("st.global.f32").count(), 8);
            assert_eq!(text.matches("ld.global.s8").count(), 8);
            assert!(!text.contains("ld.global.f32"));
            assert!(text.contains(", 210,"));
            assert!(text.contains(", 256,"));
        }
    }

    #[test]
    fn one_packet_shares_latent_inputs_and_separates_down_inputs() {
        for width in [768_u32, 4096] {
            let count = 10;
            let rows = if width == 768 { 4096_u32 } else { 768 };
            let codes = [0, 8, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 30, 39];
            let n = width as usize * if width == 768 { 1 } else { count };
            let xs: Vec<_> = (0..n).map(|i| i as f32 - 200.).collect();
            let ids = [127, 0, 38, 19, 2, 9, 65, 112, 81, 3];
            let out = rows as usize * 4 * count;
            for code in codes {
                let cols = if (12..=23).contains(&code) { 256 } else { 32 };
                let matrix = u64::from(rows * (width / cols) * step(code).unwrap());
                let mut packet = vec![0; 160 + n * 4];
                let grid =
                    pack_experts(code, width, 128 * matrix, &ids, &xs, out, &mut packet).unwrap();
                if width == 4096 {
                    for count in 1..=ids.len() {
                        let mut desc = vec![0xaa; 16 * count];
                        let act = count * 4096 * 4;
                        let size = count * 768 * 4;
                        for delta in [0, 2] {
                            let mut wrong = vec![0xaa; 16 * count - 1 + delta];
                            assert!(
                                down_descriptors(
                                    code,
                                    128 * matrix,
                                    &ids[..count],
                                    act,
                                    size,
                                    &mut wrong
                                )
                                .is_none()
                            );
                            assert!(wrong.iter().all(|&x| x == 0xaa));
                        }
                        let mut wrong = ids[..count].to_vec();
                        wrong[0] = 128;
                        assert!(
                            down_descriptors(code, 128 * matrix, &wrong, act, size, &mut desc)
                                .is_none()
                        );
                        if count > 1 {
                            wrong[0] = wrong[1];
                            assert!(
                                down_descriptors(code, 128 * matrix, &wrong, act, size, &mut desc)
                                    .is_none()
                            );
                        }
                        assert!(desc.iter().all(|&x| x == 0xaa));
                        for (a, o) in [
                            (act - 1, size),
                            (act, size - 1),
                            (act + 1, size),
                            (act, size + 1),
                        ] {
                            assert!(
                                down_descriptors(
                                    code,
                                    128 * matrix,
                                    &ids[..count],
                                    a,
                                    o,
                                    &mut desc
                                )
                                .is_none()
                            );
                            assert!(desc.iter().all(|&x| x == 0xaa));
                        }
                        let mut reference = vec![0; act + desc.len()];
                        let expected = pack_experts(
                            code,
                            width,
                            128 * matrix,
                            &ids[..count],
                            &xs[..4096 * count],
                            size,
                            &mut reference,
                        )
                        .unwrap();
                        let actual = down_descriptors(
                            code,
                            128 * matrix,
                            &ids[..count],
                            act,
                            size,
                            &mut desc,
                        )
                        .unwrap();
                        assert_eq!(actual.grid, expected.grid);
                        assert_eq!(actual.block, expected.block);
                        for (slot, &expert) in ids[..count].iter().enumerate() {
                            let start = slot * 16;
                            assert_eq!(
                                &desc[start..start + 8],
                                &(expert as u64 * matrix).to_le_bytes()
                            );
                            assert_eq!(
                                &desc[start + 8..start + 12],
                                &((count * 16 + slot * 4096 * 4) as u32).to_le_bytes()
                            );
                            assert_eq!(
                                &desc[start + 12..start + 16],
                                &((slot * 768 * 4) as u32).to_le_bytes()
                            );
                        }
                        assert_eq!(desc, reference[..count * 16]);
                    }
                }
                assert_eq!(grid.grid, [rows, 10, 1]);
                for (i, id) in ids.into_iter().enumerate() {
                    let at = i * 16;
                    assert_eq!(&packet[at..at + 8], &(matrix * id as u64).to_le_bytes());
                    let x = 160
                        + if width == 768 {
                            0
                        } else {
                            i as u32 * width * 4
                        };
                    assert_eq!(&packet[at + 8..at + 12], &x.to_le_bytes());
                    assert_eq!(
                        &packet[at + 12..at + 16],
                        &(i as u32 * rows * 4).to_le_bytes()
                    );
                }
                for (raw, x) in packet[160..].as_chunks::<4>().0.iter().zip(&xs) {
                    assert_eq!(*raw, x.to_le_bytes());
                }
                for target in [Target::Sm86, Target::Sm121a] {
                    experts(target, code).unwrap();
                }
            }
        }
    }

    #[test]
    fn packet_refuses_wrong_ranges_before_mutation() {
        let matrix = 4096 * 3 * 144;
        let x = vec![1.; 768];
        let out = 2 * 4096 * 4;
        let mut packet = vec![42; 32 + 768 * 4];
        for (bank, ids) in [
            (2 * matrix, &[0, 2][..]),
            (2 * matrix, &[0, 0]),
            (2 * matrix - 1, &[0, 1]),
            (513 * matrix, &[0, 1]),
            (0, &[0, 1]),
            (matrix, &[]),
            (matrix, &[0; 11]),
        ] {
            assert!(pack_experts(12, 768, bank, ids, &x, out, &mut packet).is_none());
        }
        assert!(pack_experts(12, 768, 2 * matrix, &[1, 0], &x, out - 1, &mut packet).is_none());
        assert!(pack_experts(12, 768, 2 * matrix, &[1, 0], &x, out, &mut packet[1..]).is_none());
        assert!(pack_experts(12, 768, 2 * matrix, &[1, 0], &x[1..], out, &mut packet).is_none());
        assert!(packet.iter().all(|&b| b == 42));
    }

    #[test]
    fn direct_five_bit_columns_match_codes_scales_and_minima() {
        let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
        let data = tenta_quant::packed_lanes::compile(&registry, 13).unwrap();
        let run = |start: u32, length: u32| start | (length << 11);
        for col in 0..256_u32 {
            let at = col as usize * 16;
            let field = |offset: usize| {
                u32::from_le_bytes(data[at + offset..at + offset + 4].try_into().unwrap())
            };
            let g = col / 32;
            let lane = col % 32;
            let lo = (48 + g / 2 * 32 + lane) * 8 + g % 2 * 4;
            let hi = (16 + lane) * 8 + g;
            assert_eq!(field(0), run(lo, 4) | (run(hi, 1) << 16));
            for i in 0..2 {
                let base = (4 + i * 4 + g % 4) * 8;
                let expected = if g < 4 {
                    run(base, 6)
                } else {
                    run((12 + g % 4) * 8 + i * 4, 4) | (run(base + 6, 2) << 16)
                };
                assert_eq!(field(4 + i as usize * 4), expected);
            }
        }
    }

    #[test]
    fn direct_six_bit_columns_match_both_registry_fields() {
        let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
        let data = tenta_quant::packed_lanes::compile(&registry, 14).unwrap();
        for col in 0..256_u32 {
            let at = col as usize * 16;
            let q = u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
            let m = u32::from_le_bytes(data[at + 4..at + 8].try_into().unwrap());
            let i = col / 32;
            let lane = col % 32;
            let lo = (i / 4 * 64 + i % 2 * 32 + lane) * 8 + i / 2 % 2 * 4;
            let hi = (128 + i / 4 * 32 + lane) * 8 + i % 4 * 2;
            assert_eq!(q, lo | (4 << 11) | ((hi | (2 << 11)) << 16));
            assert_eq!(m, ((192 + col / 16) * 8) | (8 << 11));
        }
    }
    #[test]
    fn direct_three_bit_columns_match_the_registry_fields() {
        let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
        let run = |start: u32, length: u32| start | (length << 11);
        for code in [18, 21] {
            let data = tenta_quant::packed_lanes::compile(&registry, code).unwrap();
            for col in 0..256_u32 {
                let words: [u32; 4] = std::array::from_fn(|i| {
                    let at = col as usize * 16 + i * 4;
                    u32::from_le_bytes(data[at..at + 4].try_into().unwrap())
                });
                let (g, lane) = (col / 32, col % 32);
                let index = run((2 + 8 * g + lane / 4) * 8, 8);
                let expected = if code == 21 {
                    [
                        index | (run((66 + g) * 8 + lane / 4, 1) << 16),
                        run((106 + g / 2) * 8 + g % 2 * 4, 4),
                        run((74 + 4 * g + lane / 8) * 8 + lane % 8, 1),
                        lane % 4,
                    ]
                } else {
                    let word = (66 + 4 * g) * 8;
                    [
                        index,
                        run(word + 28, 4),
                        run(word + lane / 8 * 7, 7),
                        (lane % 4) | ((lane % 8) << 8),
                    ]
                };
                assert_eq!(words, expected, "type {code} column {col}");
            }
        }
    }

    #[test]
    fn direct_two_bit_and_four_bit_columns_match_the_registry_fields() {
        let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
        let run = |start: u32, length: u32| start | (length << 11);
        for code in [12, 16, 17, 19, 22, 23] {
            let data = tenta_quant::packed_lanes::compile(&registry, code).unwrap();
            for col in 0..256_u32 {
                let words: [u32; 4] = std::array::from_fn(|i| {
                    let at = col as usize * 16 + i * 4;
                    u32::from_le_bytes(data[at..at + 4].try_into().unwrap())
                });
                let (g, lane) = (col / 32, col % 32);
                let (eighth, column, half) = (lane / 8, lane % 8, lane / 16);
                let expected = match code {
                    12 => {
                        let six = |i: u32| {
                            let base = (4 + i * 4 + g % 4) * 8;
                            if g < 4 {
                                run(base, 6)
                            } else {
                                run((12 + g % 4) * 8 + i * 4, 4) | (run(base + 6, 2) << 16)
                            }
                        };
                        let low = run((16 + g / 2 * 32 + lane) * 8 + g % 2 * 4, 4);
                        [low, six(0), six(1), 0]
                    }
                    16 => {
                        let word = (6 + 8 * g) * 8;
                        [
                            run((2 + 8 * g + eighth) * 8, 8),
                            run(word + 28, 4),
                            run(word + 7 * eighth, 7),
                            column | (column << 8),
                        ]
                    }
                    17 => {
                        let index = (2 + 8 * g + 2 * eighth) * 8;
                        [
                            run(index, 9),
                            run((66 + g) * 8 + 4 * half, 4),
                            run(index + 9, 7),
                            column | (column << 8),
                        ]
                    }
                    19 => {
                        let shared = (34 + 2 * g) * 8;
                        [
                            run((2 + 4 * g + eighth) * 8, 8) | (run(shared + 3 * eighth, 3) << 16),
                            run(shared + 12, 3),
                            run(shared + 15, 1),
                            column,
                        ]
                    }
                    22 => [
                        run((2 + 4 * g + eighth) * 8, 8)
                            | (run((66 + g) * 8 + 2 * eighth, 2) << 16),
                        run((74 + g) * 8 + 4 * half, 4),
                        run((34 + 4 * g + eighth) * 8 + column, 1),
                        column,
                    ],
                    _ => [
                        run((8 + 16 * g + lane % 16) * 8 + 4 * half, 4),
                        run((4 + g / 2) * 8 + g % 2 * 4, 4) | (run(2 * 8 + 2 * g, 2) << 16),
                        0,
                        0,
                    ],
                };
                assert_eq!(words, expected, "type {code} column {col}");
            }
            // A sign may follow the product, since no level is zero.
            let book = &data[4224..];
            assert!(matches!(code, 12 | 19) || !book.contains(&0));
            assert!(code != 19 || book.iter().all(|level| matches!(level, 0 | 1 | 255)));
        }
    }

    #[test]
    fn independent_reads_precede_the_first_sum() {
        for target in [Target::Sm86, Target::Sm121a] {
            for (code, reads) in [(0, 16), (30, 16), (8, 24), (39, 24)] {
                for grouped in [false, true] {
                    let module = if grouped {
                        experts(target, code)
                    } else {
                        nano_product(target, code)
                    };
                    let module = module.unwrap();
                    let text = module.image.text();
                    let (_, tile) = text.split_once("tile_loop:").unwrap();
                    let (tile, rest) = tile.split_once("block_loop:").unwrap();
                    let (ahead, sums) = tile.split_once("fma.rn.f32").unwrap();
                    let blocks = 8;
                    let paired = matches!((target, code, grouped), (Target::Sm121a, 8, false));
                    let loads = if paired { 13 } else { reads };
                    assert_eq!(ahead.matches("ld.global").count(), loads);
                    if paired {
                        assert_eq!(ahead.matches("ld.global.u16").count(), 5);
                        assert_eq!(tile.matches("shfl.sync.idx.b32").count(), 16);
                        assert_eq!(tile.matches("bfe.s32").count(), 8);
                        let broadcasts = tile
                            .lines()
                            .filter(|line| line.contains("shfl.sync.idx.b32"))
                            .step_by(2);
                        for (source, line) in broadcasts.enumerate() {
                            assert!(line.contains(&format!(", {source}, 0x1f, 0xffffffff;")));
                        }
                    }
                    assert!(!sums.contains("ld.global"));
                    assert_eq!(tile.matches("fma.rn.f32").count(), blocks);
                    assert_eq!(rest.matches("fma.rn.f32").count(), 1);
                    assert_eq!(rest.matches("ld.global").count(), reads / 8);
                }
            }
            for (code, reads) in [
                (12, 20),
                (16, 49),
                (17, 37),
                (18, 49),
                (19, 33),
                (21, 39),
                (22, 41),
                (23, 28),
            ] {
                let module = experts(target, code).unwrap();
                let text = module.image.text();
                assert!(!text.contains("sub_loop"));
                let (_, block) = text.split_once("block_loop:").unwrap();
                let (ahead, sums) = block.split_once("fma.rn.f32").unwrap();
                assert_eq!(ahead.matches("ld.global").count(), reads);
                assert!(!sums.contains("ld.global"));
                // The first sum is behind the split. A Q4_K weight takes an FMA of its own.
                let weights = if code == 12 { 8 } else { 0 };
                assert_eq!(sums.matches("fma.rn.f32").count(), 7 + weights);
            }
        }
    }

    #[test]
    fn exact_matrix_span_and_instruction_forms() {
        for (code, stride) in [(0, 12288), (8, 3264), (30, 6144), (39, 1632)] {
            for target in [Target::Sm86, Target::Sm121a] {
                nano_product(target, code).unwrap();
            }
            let size = 512 * stride;
            assert_eq!(
                product_grid(code, 3072, 512, size).unwrap().grid,
                [512, 1, 1]
            );
            assert!(product_grid(code, 3072, 512, size - 1).is_none());
            assert!(product_grid(code, 3073, 512, size).is_none());
            assert!(product_grid(code, 3072, 512, size + 1).is_none());
        }
        assert!(product_grid(39, 0, 1, 0).is_none());
        assert!(product_grid(8, 32, 0, 0).is_none());
        assert!(product_grid(0, u32::MAX - 31, 1, 0).is_none());
        assert!(nano_product(Target::Sm86, 15).is_err());
        for (code, stride) in [
            (12, 144),
            (13, 176),
            (14, 210),
            (16, 66),
            (17, 74),
            (18, 98),
            (19, 50),
            (21, 110),
            (22, 82),
            (23, 136),
        ] {
            for target in [Target::Sm86, Target::Sm121a] {
                nano_product(target, code).unwrap();
            }
            assert!(product_grid(code, 256, 1, stride).is_some());
            assert!(product_grid(code, 288, 1, stride).is_none());
            assert!(product_grid(code, 256, 1, stride - 1).is_none());
        }
    }

    #[test]
    fn block_jobs_can_repeat_sources_but_never_destinations() {
        let mut bytes = [0; 48];
        let jobs = [(1, 0), (0, 1), (1, 0)];
        let launch = block_descriptors(12, (256, 2), 576, &jobs, 2048, 24, &mut bytes).unwrap();
        assert_eq!(launch.grid, [2, 3, 1]);
        for (row, (matrix, input, output)) in bytes.as_chunks::<16>().0.iter().zip([
            (288_u64, 48_u32, 0_u32),
            (0, 1072, 8),
            (288, 48, 16),
        ]) {
            assert_eq!(row[..8], matrix.to_le_bytes());
            assert_eq!(row[8..12], input.to_le_bytes());
            assert_eq!(row[12..], output.to_le_bytes());
        }
        let before = bytes;
        for bad in [(2, 0), (0, 2)] {
            let mut broken = jobs;
            broken[2] = bad;
            assert!(block_descriptors(12, (256, 2), 576, &broken, 2048, 24, &mut bytes).is_none());
        }
        for (bank, input, output) in [(575, 2048, 24), (576, 2047, 24), (576, 2048, 23)] {
            assert!(
                block_descriptors(12, (256, 2), bank, &jobs, input, output, &mut bytes).is_none()
            );
        }
        assert_eq!(before, bytes);
    }
}
