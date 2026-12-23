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

/// Bytes of its rows that a warp of the GB10 has in the second-level cache ahead of what it reads. A register that waits for
/// memory keeps another warp out, and a prefetch holds none.
const FETCHED: u32 = 512;

/// The prefetch of a warp's rows, a group of blocks at a time and never past their end.
struct Fetch {
    /// The sector of this lane, in the group that the next turn asks for.
    next: Reg,
    /// Bytes of a group.
    group: u32,
    /// Groups from the one a turn reads to the one it asks for.
    ahead: u32,
}

impl Fetch {
    /// Whether the one-warp program of a type prefetches its rows, as the GB10 measured each: an eighth to a third less
    /// time for these, and up to a fifth more for the types with the most reads a byte, which wait on those instead.
    const fn pays(target: Target, ggml: u32) -> bool {
        matches!(target, Target::Sm121a) && matches!(ggml, 8 | 12..=14 | 19 | 21 | 23 | 39)
    }

    /// Ask for the start of a warp's rows of `bytes` at `w`, before the first turn.
    fn start(k: &mut KernelBuilder, [w, lane, bytes]: [Reg; 3], group: u32) -> Self {
        let ahead = FETCHED.div_ceil(group);
        const _: () = assert!(FETCHED + 256 <= 32 * 32);
        let [sector, own] = std::array::from_fn(|_| k.reg(RegClass::B32));
        let [at, next] = std::array::from_fn(|_| k.reg(RegClass::B64));
        // Sectors 32 bytes apart and the last byte touch every sector, wherever the first one starts.
        k.line(format!("shl.b32 {sector}, {lane}, 5;"));
        k.line(format!("min.u32 {own}, {sector}, {};", group - 1));
        k.line(format!("mad.wide.u32 {next}, {own}, 1, {w};"));
        k.line(format!("add.u64 {next}, {next}, {};", ahead * group));
        k.line(format!("min.u32 {own}, {bytes}, {};", ahead * group));
        k.line(format!("sub.u32 {own}, {own}, 1;"));
        k.line(format!("min.u32 {sector}, {sector}, {own};"));
        k.line(format!("mad.wide.u32 {at}, {sector}, 1, {w};"));
        k.line(format!("prefetch.global.L2 [{at}];"));
        Self { next, group, ahead }
    }

    /// Ask for a later group, where the warp still has `n` blocks in groups of `blocks`, the one that this turn reads first.
    fn turn(&self, k: &mut KernelBuilder, n: Reg, blocks: u32, p: Reg) {
        k.line(format!(
            "setp.ge.u32 {p}, {n}, {};",
            (self.ahead + 1) * blocks
        ));
        k.line(format!("@{p} prefetch.global.L2 [{}];", self.next));
        k.line(format!("add.u64 {0}, {0}, {1};", self.next, self.group));
    }
}

/// Where a warp reads a row's blocks in pairs. The two half-warps read a block each and shuffles hand every lane its own
/// codes and scales, so a pair costs one read and [`AHEAD`] scales another. A lane adds the blocks in their order.
struct Pairs {
    ggml: u32,
    /// The lane that holds this lane's codes of an even and of an odd block.
    from: [Reg; 2],
    /// The bit of this lane's code in what that lane read.
    shift: Reg,
    codes: Reg,
    scales: Reg,
    x: Reg,
}

impl Pairs {
    /// Whether the target's one-warp program of a type reads pairs.
    const fn read(target: Target, ggml: u32, warps: u32) -> bool {
        matches!(target, Target::Sm121a) && matches!(ggml, 8 | 39) && warps == 1
    }

    fn new(k: &mut KernelBuilder, ggml: u32, [w, x, lane]: [Reg; 3]) -> Self {
        let block = if ggml == 8 { 34 } else { 17 };
        let [half, own, low, high, index] = std::array::from_fn(|_| k.reg(RegClass::B32));
        let [codes, scales, input] = std::array::from_fn(|_| k.reg(RegClass::B64));
        k.line(format!("shr.u32 {half}, {lane}, 4;"));
        k.line(format!("and.b32 {own}, {lane}, 15;"));
        // `Q8_0`: sixteen byte pairs behind a binary16. MXFP4: sixteen bytes of two codes behind a byte.
        let [head, wide] = if ggml == 8 { [2, 2] } else { [1, 1] };
        k.line(format!("mul.lo.u32 {half}, {half}, {block};"));
        k.line(format!("mad.lo.u32 {own}, {own}, {wide}, {half};"));
        k.line(format!("add.u32 {own}, {own}, {head};"));
        k.line(format!("mad.wide.u32 {codes}, {own}, 1, {w};"));
        const _: () = assert!(AHEAD.is_power_of_two() && AHEAD <= 32 && AHEAD.is_multiple_of(2));
        k.line(format!("and.b32 {index}, {lane}, {};", AHEAD - 1));
        k.line(format!("mad.wide.u32 {scales}, {index}, {block}, {w};"));
        k.line(format!("mov.b64 {input}, {x};"));
        let shift = k.reg(RegClass::B32);
        if ggml == 8 {
            k.line(format!("shr.u32 {low}, {lane}, 1;"));
            k.line(format!("and.b32 {shift}, {lane}, 1;"));
            k.line(format!("shl.b32 {shift}, {shift}, 3;"));
        } else {
            k.line(format!("and.b32 {low}, {lane}, 15;"));
            k.line(format!("shr.u32 {shift}, {lane}, 4;"));
            k.line(format!("shl.b32 {shift}, {shift}, 2;"));
        }
        k.line(format!("add.u32 {high}, {low}, 16;"));
        Self {
            ggml,
            from: [low, high],
            shift,
            codes,
            scales,
            x: input,
        }
    }

    const fn block(&self) -> u32 {
        if self.ggml == 8 { 34 } else { 17 }
    }

    /// Read [`AHEAD`] blocks and add them to the lane's sum in their order.
    fn add(&self, k: &mut KernelBuilder, sum: Reg) {
        let kind = if self.ggml == 8 { "u16" } else { "u8" };
        let codes = (0..AHEAD / 2).map(|pair| {
            let code = k.reg(RegClass::B32);
            let at = 2 * pair * self.block();
            k.line(format!("ld.global.{kind} {code}, [{}+{at}];", self.codes));
            code
        });
        let codes: Vec<_> = codes.collect();
        let raw = k.reg(RegClass::B32);
        k.line(format!("ld.global.{kind} {raw}, [{}];", self.scales));
        let inputs = (0..AHEAD).map(|i| {
            let a = k.reg(RegClass::F32);
            k.line(format!("ld.global.f32 {a}, [{}+{}];", self.x, 128 * i));
            a
        });
        let inputs: Vec<_> = inputs.collect();
        // A lane widens the one scale that it read, and the shuffles hand it to all.
        let scales = k.reg(RegClass::F32);
        if self.ggml == 8 {
            let half = k.reg(RegClass::B16);
            k.line(format!("cvt.u16.u32 {half}, {raw};"));
            k.line(format!("cvt.f32.f16 {scales}, {half};"));
        } else {
            power(k, raw, scales);
        }
        for (i, a) in inputs.iter().enumerate() {
            let code = k.reg(RegClass::B32);
            let [scale, weight] = std::array::from_fn(|_| k.reg(RegClass::F32));
            k.line(format!(
                "shfl.sync.idx.b32 {scale}, {scales}, {i}, 0x1f, 0xffffffff;"
            ));
            k.line(format!(
                "shfl.sync.idx.b32 {code}, {}, {}, 0x1f, 0xffffffff;",
                codes[i / 2],
                self.from[i % 2]
            ));
            if self.ggml == 8 {
                k.line(format!("bfe.s32 {code}, {code}, {}, 8;", self.shift));
                k.line(format!("cvt.rn.f32.s32 {weight}, {code};"));
            } else {
                // The code's exponent and mantissa under an FP32 exponent field 126 too small, and its sign.
                k.line(format!("bfe.s32 {code}, {code}, {}, 4;", self.shift));
                k.line(format!("shl.b32 {code}, {code}, 22;"));
                k.line(format!("and.b32 {code}, {code}, 0x81c00000;"));
                k.line(format!("mov.b32 {weight}, {code};"));
                k.line(format!("mul.rn.f32 {weight}, {weight}, 0f7e800000;"));
            }
            k.line(format!("mul.rn.f32 {weight}, {weight}, {scale};"));
            k.line(format!("fma.rn.f32 {sum}, {a}, {weight}, {sum};"));
        }
    }

    /// Read the input from its start `x` for the next row, whose blocks follow those of a row of whole groups.
    fn again(&self, k: &mut KernelBuilder, x: Reg) {
        k.line(format!("mov.b64 {}, {x};", self.x));
    }

    /// Go on to the next group.
    fn advance(&self, k: &mut KernelBuilder) {
        for (at, step) in [
            (self.codes, self.block()),
            (self.scales, self.block()),
            (self.x, 128),
        ] {
            k.line(format!("add.u64 {at}, {at}, {};", AHEAD * step));
        }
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
    power(k, e, scale);
    k.line(format!("mul.rn.f32 {weight}, {weight}, {scale};"));
}

/// The FP32 value of an E8M0 byte.
fn power(k: &mut KernelBuilder, e: Reg, scale: Reg) {
    let tmp = k.reg(RegClass::B32);
    let p = k.reg(RegClass::Pred);
    k.line(format!("shl.b32 {tmp}, {e}, 23;"));
    k.line(format!("setp.eq.u32 {p}, {e}, 0;"));
    k.line(format!("@{p} mov.b32 {tmp}, 0x00400000;"));
    k.line(format!("setp.eq.u32 {p}, {e}, 255;"));
    k.line(format!("@{p} mov.b32 {tmp}, 0x7fc00000;"));
    k.line(format!("mov.b32 {scale}, {tmp};"));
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
    product_program(target, ggml, Form::Matrix, false, 1)
}

/// Pack the up or down projections of one token in local gate order.
/// Bind exactly the contiguous expert bank described by `bank_bytes`.
/// The launch is that of the target's program for the encoding.
/// The 16-byte descriptors contain a weight byte offset (u64), an
/// activation offset and an output offset (u32 each). Up projections
/// share one latent vector. Down projections each read one activation.
/// The first byte of the packet must be eight-byte aligned on the device.
/// Invalid input leaves the packet untouched. Skip ranks with no jobs.
pub fn pack_experts(
    (target, ggml): (Target, u32),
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
        (target, ggml),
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
    (target, ggml): (Target, u32),
    bank_bytes: u64,
    selected: &[usize],
    activation_bytes: usize,
    output_bytes: usize,
    descriptors: &mut [u8],
) -> Option<LaunchConfig> {
    expert_descriptors(
        (target, ggml),
        4096,
        bank_bytes,
        selected,
        activation_bytes,
        output_bytes,
        descriptors,
    )
}

fn expert_descriptors(
    (target, ggml): (Target, u32),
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
    launch.grid[0] /= expert_rows(target, ggml);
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
    product_program(target, ggml, Form::Experts, false, 1)
}

/// Emit the bounded squared ReLU directly into the next projection's input.
/// The contiguous form uses product_grid. The grouped form uses the 768-wide
/// up packet from pack_experts. Both accept the same arguments as their
/// respective unactivated product. Never apply this to a down projection.
/// # Errors
/// Unsupported physical format or invalid PTX.
pub fn nano_up(target: Target, ggml: u32, grouped: bool) -> Result<PtxKernel, EmitError> {
    let form = if grouped { Form::Experts } else { Form::Matrix };
    product_program(target, ggml, form, true, 1)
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
    tile(target, &mut grid, rows.is_multiple_of(4));
    let kernel = product_program(target, ggml, Form::Matrix, activate, grid.block[1])?;
    Ok((kernel, grid))
}

#[cfg(any(test, target_os = "linux", target_os = "windows"))]
fn tile(target: Target, grid: &mut LaunchConfig, whole: bool) {
    if matches!(target, Target::Sm86) && whole {
        grid.grid[0] /= 4;
        grid.block[1] = 4;
    }
}

/// Most matrices of one launch: the input group of the recurrence.
#[cfg(any(test, target_os = "linux", target_os = "windows"))]
pub(crate) const MOST_PARTS: usize = 6;

/// One launch over the rows of several matrices of one encoding and width that read one input. Each part is the rows
/// and bytes of a matrix. A row runs as in [`coordinator_product`], so it has the same bits, and the card neither drains
/// nor fills between the matrices. Bind the arguments of the first matrix, whose output view reaches to the end of the
/// last one's, and then for each further matrix its weights, the launch row that it starts at, and the output rows that
/// lie between the launch's rows and its own.
#[cfg(any(test, target_os = "linux", target_os = "windows"))]
pub(crate) fn coordinator_group(
    target: Target,
    ggml: u32,
    width: u32,
    parts: &[(u32, u64)],
) -> Result<(PtxKernel, LaunchConfig), EmitError> {
    let invalid = EmitError::BadOperand("invalid Nano projection group");
    if !(2..=MOST_PARTS).contains(&parts.len()) {
        return Err(invalid);
    }
    let mut rows = 0u32;
    let mut whole = true;
    for &(count, bytes) in parts {
        let end = rows.checked_add(count).filter(|&n| n <= i32::MAX as u32);
        match (product_grid(ggml, width, count, bytes), end) {
            (Some(_), Some(end)) => rows = end,
            _ => return Err(invalid),
        }
        whole &= count.is_multiple_of(4);
    }
    let mut grid = LaunchConfig {
        grid: [rows, 1, 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    };
    tile(target, &mut grid, whole);
    let form = Form::Group(parts.len());
    let kernel = product_program(target, ggml, form, false, grid.block[1])?;
    Ok((kernel, grid))
}

/// Whose rows one launch takes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Form {
    /// Those of one contiguous matrix.
    Matrix,
    /// Those of so many matrices, which read one input.
    #[cfg_attr(
        not(any(test, target_os = "linux", target_os = "windows")),
        expect(dead_code, reason = "only a coordinator with a card builds one")
    )]
    Group(usize),
    /// Those of the picked matrices of a bank, each with a descriptor.
    Experts,
}

/// Consecutive rows of an expert that one warp of its one-row program adds, one after another. The rows of an `MXFP4`
/// expert are short, so a warp of the GB10 spends more on its start than on one of them: four take an eighth less time
/// than four warps of one. The other types gain nothing or lose.
#[must_use]
pub const fn expert_rows(target: Target, ggml: u32) -> u32 {
    if matches!(target, Target::Sm121a) && ggml == 39 {
        4
    } else {
        1
    }
}

/// Take the launch row of a group to its matrix: point `w` at its weights and `y` at its output, and make `row` its own.
fn part_of_row(
    k: &mut KernelBuilder,
    parts: usize,
    [w, y, row, p]: [Reg; 4],
) -> Result<(), EmitError> {
    let [first, skip] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {first}, 0;"));
    k.line(format!("mov.u32 {skip}, 0;"));
    for part in 1..parts {
        let weights = k.ld_param(&format!("weights{part}"))?;
        let from = k.ld_param(&format!("first{part}"))?;
        let apart = k.ld_param(&format!("skip{part}"))?;
        k.line(format!("setp.ge.u32 {p}, {row}, {from};"));
        k.line(format!("selp.b64 {w}, {weights}, {w}, {p};"));
        k.line(format!("selp.b32 {first}, {from}, {first}, {p};"));
        k.line(format!("selp.b32 {skip}, {apart}, {skip}, {p};"));
    }
    k.line(format!("add.u32 {skip}, {skip}, {first};"));
    k.line(format!("mad.wide.u32 {y}, {skip}, 4, {y};"));
    k.line(format!("sub.u32 {row}, {row}, {first};"));
    Ok(())
}

fn product_program(
    target: Target,
    ggml: u32,
    form: Form,
    activate: bool,
    warps: u32,
) -> Result<PtxKernel, EmitError> {
    let bytes = step(ggml).ok_or(EmitError::BadOperand("Nano matrix encoding"))?;
    let name = match (form, activate) {
        (Form::Matrix, false) => "nano_product".to_owned(),
        (Form::Group(parts), false) => format!("nano_products{parts}"),
        (Form::Experts, false) => "nano_experts".to_owned(),
        (Form::Matrix, true) => "nano_up".to_owned(),
        (Form::Experts, true) => "nano_experts_up".to_owned(),
        (Form::Group(_), true) => return Err(EmitError::BadOperand("Nano activation of a group")),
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
    if let Form::Group(parts) = form {
        for part in 1..parts {
            k.param(&format!("weights{part}"), ArgKind::Ptr)?;
            k.param(&format!("first{part}"), ArgKind::U32)?;
            k.param(&format!("skip{part}"), ArgKind::U32)?;
        }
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
    if let Form::Group(parts) = form {
        part_of_row(&mut k, parts, [w, y, row, p])?;
    }
    if form == Form::Experts {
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
    let several = match form {
        Form::Experts => expert_rows(target, ggml),
        _ => 1,
    };
    if several > 1 {
        k.line(format!("mul.lo.u32 {row}, {row}, {several};"));
    }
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
    let group = if direct { AHEAD } else { 1 };
    // What a warp of several rows starts each of them from: the input, the blocks of a row and the rows that it still has.
    // `rest` counts the blocks of them all.
    let mut rest = n;
    let mut rows = None;
    if several > 1 {
        let [blocks, left] = std::array::from_fn(|_| k.reg(RegClass::B32));
        let from = k.reg(RegClass::B64);
        rest = k.reg(RegClass::B32);
        k.line(format!("mov.b64 {from}, {x};"));
        k.line(format!("mov.u32 {blocks}, {n};"));
        k.line(format!("mov.u32 {left}, {several};"));
        k.line(format!("mul.lo.u32 {rest}, {n}, {several};"));
        k.line(format!("mul.lo.u32 {stride}, {stride}, {several};"));
        rows = Some((from, blocks, left));
    }
    let fetch =
        Fetch::pays(target, ggml).then(|| Fetch::start(&mut k, [w, lane, stride], group * bytes));
    let pairs = Pairs::read(target, ggml, warps).then(|| Pairs::new(&mut k, ggml, [w, x, lane]));
    if rows.is_some() {
        k.label("row_loop")?;
    }
    if direct {
        k.line(format!("setp.lt.u32 {p}, {n}, {AHEAD};"));
        k.line(format!("@{p} bra block_loop;"));
        k.label("tile_loop")?;
        if let Some(fetch) = &fetch {
            fetch.turn(&mut k, rest, AHEAD, p);
        }
        match &pairs {
            Some(pairs) => {
                pairs.add(&mut k, sum);
                pairs.advance(&mut k);
            }
            None => direct_blocks(&mut k, ggml, bytes, [w, x, lane, sum], AHEAD),
        }
        k.line(format!("add.u64 {x}, {x}, {};", 128 * AHEAD));
        k.line(format!("add.u64 {w}, {w}, {};", bytes * AHEAD));
        k.line(format!("sub.u32 {n}, {n}, {AHEAD};"));
        if several > 1 {
            k.line(format!("sub.u32 {rest}, {rest}, {AHEAD};"));
        }
        k.line(format!("setp.ge.u32 {p}, {n}, {AHEAD};"));
        k.line(format!("@{p} bra tile_loop;"));
        k.line(format!("setp.eq.u32 {p}, {n}, 0;"));
        k.line(format!("@{p} bra reduce;"));
    }
    k.label("block_loop")?;
    if let Some(fetch) = fetch.as_ref().filter(|_| !direct) {
        fetch.turn(&mut k, rest, 1, p);
    }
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
    if several > 1 {
        k.line(format!("sub.u32 {rest}, {rest}, 1;"));
    }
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
    if let Some((from, blocks, left)) = rows {
        k.line(format!("sub.u32 {left}, {left}, 1;"));
        k.line(format!("setp.eq.u32 {p}, {left}, 0;"));
        k.line(format!("@{p} ret;"));
        // The weights of the next row follow. Its input starts over.
        k.line(format!("mov.b64 {x}, {from};"));
        if let Some(pairs) = &pairs {
            pairs.again(&mut k, from);
        }
        k.line(format!("mov.u32 {n}, {blocks};"));
        k.line(format!("mov.b32 {sum}, 0;"));
        k.line(format!("add.u64 {y}, {y}, 4;"));
        k.line("bra row_loop;");
    }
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
    (target, ggml): (Target, u32),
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
    if !rows.is_multiple_of(expert_rows(target, ggml)) {
        return None;
    }
    launch.grid[0] /= expert_rows(target, ggml);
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
                let grid = pack_experts(
                    (Target::Sm86, code),
                    width,
                    128 * matrix,
                    &ids,
                    &xs,
                    out,
                    &mut packet,
                )
                .unwrap();
                if width == 4096 {
                    for count in 1..=ids.len() {
                        let mut desc = vec![0xaa; 16 * count];
                        let act = count * 4096 * 4;
                        let size = count * 768 * 4;
                        for delta in [0, 2] {
                            let mut wrong = vec![0xaa; 16 * count - 1 + delta];
                            assert!(
                                down_descriptors(
                                    (Target::Sm86, code),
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
                            down_descriptors(
                                (Target::Sm86, code),
                                128 * matrix,
                                &wrong,
                                act,
                                size,
                                &mut desc
                            )
                            .is_none()
                        );
                        if count > 1 {
                            wrong[0] = wrong[1];
                            assert!(
                                down_descriptors(
                                    (Target::Sm86, code),
                                    128 * matrix,
                                    &wrong,
                                    act,
                                    size,
                                    &mut desc
                                )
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
                                    (Target::Sm86, code),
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
                            (Target::Sm86, code),
                            width,
                            128 * matrix,
                            &ids[..count],
                            &xs[..4096 * count],
                            size,
                            &mut reference,
                        )
                        .unwrap();
                        let actual = down_descriptors(
                            (Target::Sm86, code),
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
            assert!(
                pack_experts((Target::Sm86, 12), 768, bank, ids, &x, out, &mut packet).is_none()
            );
        }
        assert!(
            pack_experts(
                (Target::Sm86, 12),
                768,
                2 * matrix,
                &[1, 0],
                &x,
                out - 1,
                &mut packet
            )
            .is_none()
        );
        assert!(
            pack_experts(
                (Target::Sm86, 12),
                768,
                2 * matrix,
                &[1, 0],
                &x,
                out,
                &mut packet[1..]
            )
            .is_none()
        );
        assert!(
            pack_experts(
                (Target::Sm86, 12),
                768,
                2 * matrix,
                &[1, 0],
                &x[1..],
                out,
                &mut packet
            )
            .is_none()
        );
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
                    let (tile, rest) = text.split_once("block_loop:").unwrap();
                    assert_eq!(rest.matches("fma.rn.f32").count(), 1);
                    assert_eq!(rest.matches("ld.global").count(), reads / 8);
                    let (start, tile) = tile.split_once("tile_loop:").unwrap();
                    let (ahead, sums) = tile.split_once("fma.rn.f32").unwrap();
                    let paired = Pairs::read(target, code, 1);
                    let loads = if paired { 13 } else { reads };
                    assert_eq!(ahead.matches("ld.global").count(), loads);
                    assert!(!sums.contains("ld.global"));
                    assert_eq!(tile.matches("fma.rn.f32").count(), 8);
                    let shuffles = if paired { 16 } else { 0 };
                    assert_eq!(tile.matches("shfl.sync.idx.b32").count(), shuffles);
                    // A row's start is asked for once and every turn asks for a later group, where there is one.
                    let fetched = usize::from(Fetch::pays(target, code));
                    assert_eq!(start.matches(" prefetch.").count(), fetched);
                    assert_eq!(tile.matches(" prefetch.").count(), fetched);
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
        let launch = block_descriptors(
            (Target::Sm86, 12),
            (256, 2),
            576,
            &jobs,
            2048,
            24,
            &mut bytes,
        )
        .unwrap();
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
            assert!(
                block_descriptors(
                    (Target::Sm86, 12),
                    (256, 2),
                    576,
                    &broken,
                    2048,
                    24,
                    &mut bytes
                )
                .is_none()
            );
        }
        for (bank, input, output) in [(575, 2048, 24), (576, 2047, 24), (576, 2048, 23)] {
            assert!(
                block_descriptors(
                    (Target::Sm86, 12),
                    (256, 2),
                    bank,
                    &jobs,
                    input,
                    output,
                    &mut bytes
                )
                .is_none()
            );
        }
        assert_eq!(before, bytes);
    }

    /// Rows of a type at every whole and broken count of groups, against one FP32 chain a column and the lanes' tree.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    #[ignore = "opens card 0"]
    fn a_row_has_the_bits_of_one_chain_a_column_on_a_card() {
        use crate::driver::{Arg, Driver, ModuleMap};
        let card = Driver::load().unwrap().open(0).unwrap();
        let target = crate::engine::target_of(&card).unwrap();
        let modules = ModuleMap::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        const LEVELS: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
        for code in [8, 39] {
            let kernel = nano_product(target, code).unwrap();
            let loaded = modules.load(&card, &kernel.descriptor, &kernel.image);
            let loaded = loaded.unwrap();
            for blocks in (1..=41).chain([96, 128, 384]) {
                let rows = 19;
                let mut file = Vec::new();
                let mut weights = Vec::new();
                for _ in 0..rows * blocks {
                    let bits = next();
                    if code == 8 {
                        let scale = 0x2c00 | (bits as u16 & 0x07ff);
                        file.extend(scale.to_le_bytes());
                        let scale = f32::from_bits((u32::from(scale) << 13) + (112 << 23));
                        for _ in 0..32 {
                            let value = next() as i8;
                            file.push(value.cast_unsigned());
                            weights.push(f32::from(value) * scale);
                        }
                    } else {
                        let scale = [0, 1, 90, 160, 120][(bits % 9).min(4) as usize]
                            + (bits >> 8) as u8 % 9;
                        file.push(scale);
                        let bytes = [0; 16].map(|_| next() as u8);
                        file.extend(bytes);
                        for column in 0..32 {
                            let value = bytes[column % 16] >> (column / 16 * 4);
                            let size = LEVELS[usize::from(value & 7)];
                            let size = if value & 8 == 0 { size } else { -size };
                            let scale = f32::from_bits((u32::from(scale) << 23).max(1 << 22));
                            weights.push(size * scale);
                        }
                    }
                }
                let input: Vec<f32> = (0..32 * blocks)
                    .map(|_| (next() >> 40) as f32 / (1 << 21) as f32 - 4.)
                    .collect();
                let expected = weights.chunks(input.len()).map(|row| {
                    let mut lanes = [0_f32; 32];
                    for (i, (a, b)) in input.iter().zip(row).enumerate() {
                        lanes[i % 32] = a.mul_add(*b, lanes[i % 32]);
                    }
                    for d in [16, 8, 4, 2, 1] {
                        lanes = std::array::from_fn(|lane| lanes[lane] + lanes[lane ^ d]);
                    }
                    lanes[0].to_bits()
                });
                let place = |bytes: &[u8]| {
                    let buffer = card.alloc(bytes.len()).unwrap();
                    buffer.write(bytes).unwrap();
                    buffer
                };
                let width = input.len() as u32;
                let grid = product_grid(code, width, rows as u32, file.len() as u64).unwrap();
                let weights = place(&file);
                let row: Vec<_> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
                let [row, out] = [row, vec![0; 4 * rows]].map(|bytes| place(&bytes));
                let args = [
                    Arg::Ptr(&weights),
                    Arg::Ptr(&row),
                    Arg::Ptr(&out),
                    Arg::U32(width),
                ];
                loaded.launch(&grid, &args, None).unwrap();
                let mut found = vec![0; 4 * rows];
                out.read(&mut found).unwrap();
                let found = found.as_chunks::<4>().0.iter();
                let found: Vec<_> = found.map(|word| u32::from_le_bytes(*word)).collect();
                assert_eq!(found, expected.collect::<Vec<_>>(), "{code} {blocks}");
            }
        }
    }

    #[test]
    fn a_group_takes_two_to_six_whole_matrices_of_one_shape() {
        let part = |rows: u32| (rows, u64::from(rows) * 8 * 34);
        for (target, rows, grid, warps) in [
            (Target::Sm121a, vec![12, 4, 72], 88, 1),
            (Target::Sm86, vec![12, 4, 72], 22, 4),
            (Target::Sm86, vec![12, 5], 17, 1),
        ] {
            let parts: Vec<_> = rows.iter().map(|&n| part(n)).collect();
            let (kernel, launch) = coordinator_group(target, 8, 256, &parts).unwrap();
            assert_eq!(launch.grid, [grid, 1, 1]);
            assert_eq!(launch.block, [32, warps, 1]);
            let further = 3 * (parts.len() - 1);
            assert_eq!(kernel.descriptor.args.len(), 4 + further);
        }
        let refused =
            |parts: &[(u32, u64)]| coordinator_group(Target::Sm86, 8, 256, parts).is_err();
        assert!(refused(&[part(4)]));
        assert!(refused(&[part(4); MOST_PARTS + 1]));
        assert!(refused(&[part(4), (4, 1)]));
        assert!(refused(&[part(4), part(0)]));
        assert!(!refused(&[part(4); MOST_PARTS]));
    }

    /// Several matrices in one launch write what each writes alone, and nothing between their rows.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    #[ignore = "opens card 0"]
    fn a_group_has_the_bits_of_its_matrices_on_a_card() {
        use crate::driver::{Arg, Driver, ModuleMap};
        const GAP: u32 = 3;
        let card = Driver::load().unwrap().open(0).unwrap();
        let target = crate::engine::target_of(&card).unwrap();
        let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
        let modules = ModuleMap::new();
        let place = |bytes: &[u8]| {
            let buffer = card.alloc(bytes.len()).unwrap();
            buffer.write(bytes).unwrap();
            buffer
        };
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut noise = |bytes: usize| -> Vec<u8> {
            let words = (0..bytes.div_ceil(8)).flat_map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed.to_le_bytes()
            });
            words.take(bytes).collect()
        };
        for code in [0, 8, 12, 13, 14, 23, 30, 39] {
            let width = 768;
            let group = if (12..=23).contains(&code) { 256 } else { 32 };
            let stride = (width / group * step(code).unwrap()) as usize;
            let table = tenta_quant::packed_lanes::compile(&registry, code).map(|t| place(&t));
            let table = table.filter(|_| group == 256);
            let input: Vec<u8> = (0..width)
                .flat_map(|i| (0.37 * i as f32 - 90.).to_le_bytes())
                .collect();
            let input = place(&input);
            for counts in [
                vec![96, 8, 24],
                vec![96, 288, 144, 72, 24, 48],
                vec![7, 1, 30],
            ] {
                let files: Vec<_> = counts
                    .iter()
                    .map(|&rows| place(&noise(rows as usize * stride)))
                    .collect();
                let parts: Vec<_> = counts
                    .iter()
                    .zip(&files)
                    .map(|(&rows, file)| (rows, file.len() as u64))
                    .collect();
                let rows = counts.iter().sum::<u32>() + GAP * (counts.len() as u32 - 1);
                let blank = vec![0xa5; 4 * rows as usize];
                let [alone, merged] = [&blank; 2].map(|bytes| place(bytes));
                let (kernel, grid) = coordinator_group(target, code, width, &parts).unwrap();
                let loaded = modules.load(&card, &kernel.descriptor, &kernel.image);
                let mut args = vec![Arg::Ptr(&files[0]), Arg::Ptr(&input), Arg::Ptr(&merged)];
                args.push(Arg::U32(width));
                args.extend(table.as_ref().map(Arg::Ptr));
                let mut first = 0;
                for (i, (&(rows, bytes), file)) in parts.iter().zip(&files).enumerate() {
                    let skip = GAP * i as u32;
                    if i > 0 {
                        args.extend([Arg::Ptr(file), Arg::U32(first), Arg::U32(skip)]);
                    }
                    let (kernel, grid) =
                        coordinator_product(target, code, width, rows, bytes, false).unwrap();
                    let single = modules.load(&card, &kernel.descriptor, &kernel.image);
                    let at = 4 * (first + skip) as usize;
                    let out = alone.view(at, 4 * rows as usize).unwrap();
                    let mut args = vec![Arg::Ptr(file), Arg::Ptr(&input), Arg::View(&out)];
                    args.push(Arg::U32(width));
                    args.extend(table.as_ref().map(Arg::Ptr));
                    single.unwrap().launch(&grid, &args, None).unwrap();
                    first += rows;
                }
                loaded.unwrap().launch(&grid, &args, None).unwrap();
                let [alone, merged] = [alone, merged].map(|buffer| {
                    let mut bytes = blank.clone();
                    buffer.read(&mut bytes).unwrap();
                    bytes
                });
                assert!(alone != blank);
                assert!(alone == merged, "{code} {counts:?}");
            }
        }
    }

    #[test]
    fn only_short_expert_rows_share_a_warp() {
        for target in [Target::Sm86, Target::Sm121a] {
            for code in [8, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 39] {
                let several = expert_rows(target, code);
                assert_eq!(several == 4, target == Target::Sm121a && code == 39);
                let text = experts(target, code).unwrap().image.text().to_owned();
                assert_eq!(text.contains("row_loop"), several > 1);
                let single = nano_product(target, code).unwrap();
                assert!(!single.image.text().contains("row_loop"));
            }
        }
        // The rows of a launch are whole warps.
        let jobs = [(0, 0)];
        let grid = |rows: u32| {
            let bytes = u64::from(rows) * 24 * 17;
            let shape = (768, rows);
            let out = 4 * rows as usize;
            let kind = (Target::Sm121a, 39);
            block_descriptors(kind, shape, bytes, &jobs, 3072, out, &mut [0; 16])
        };
        assert_eq!(grid(4096).unwrap().grid, [1024, 1, 1]);
        assert!(grid(4094).is_none());
    }
}
