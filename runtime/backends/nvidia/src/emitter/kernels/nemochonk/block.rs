// =============================================================================
// File: block.rs
// Description: Nano GDP convolution, rates, delta corrections and output gate over the tokens of a prompt block.
// Example: let launch = nano_gate_rows_grid(16, [98304, 98304, 6144, 98304])?;
// =============================================================================

//! A coordinator product of a prompt block writes `[tokens, rows]`, so each projection is one plane of its
//! own and a token's values are no longer one contiguous row. These programs read the planes. Each token has
//! the instructions of `nano_convolution`, `nano_rates` or `nano_gate`, in their order, so its values have
//! the bits of that many one-token launches. The bits of a NaN are not part of this.
//!
//! `nano_delta_rows` keeps every product and sum of `nano_delta_f32`, whose state is the same. There a row
//! has 32 lanes that meet at distances 16, 8, 4, 2 and 1. Here it has eight, and a lane holds the cells of
//! four of those lanes, so the first two meetings are additions inside it. IEEE addition commutes, so both
//! ends of a meeting hold the same sum and either may keep it.
//!
//! **Waits.** A token's inputs are new to the card's caches, and a warp that asks for them token by token
//! waits for memory at each one. The convolution asks for a whole tile of tokens at once. The delta rule
//! needs its tokens in order, so it asks for the next tile before it starts on the one it holds.

use super::{emit_exp, emit_sigmoid, emit_tenta_softplus};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Most consecutive tokens of one block.
pub const MOST_TOKENS: usize = 1024;

/// Consecutive tokens whose inputs a warp or a block asks for together.
const TILE: u32 = 8;

/// Output columns of the query, key and value planes of one token.
const PLANES: [u32; 3] = [3072, 9216, 4608];
const COLUMNS: u32 = PLANES[0] + PLANES[1] + PLANES[2];
/// Warps of 128 columns that end the query plane and the key planes.
const QUERY_WARPS: u32 = PLANES[0] / 128;
const KEY_WARPS: u32 = QUERY_WARPS + PLANES[1] / 128;
/// Bytes of one token's mixed row.
const MIXED: u32 = 4 * COLUMNS;

/// Each GDP query head has 128 columns.
const HEADS: u32 = PLANES[0] / 128;
/// Warps of one delta block, which hold half of a head's 64 state rows, four each.
const DELTA_WARPS: u32 = 8;
/// Shared bytes of one token in a delta block: the head's query and three keys, three values for each of
/// the block's rows, and the head's four rates.
const VALUES_AT: u32 = 4 * 512;
const RATES_AT: u32 = VALUES_AT + 3 * 128;
const HELD: u32 = RATES_AT + 16;

fn launch(tokens: usize, grid: [u32; 2]) -> Option<LaunchConfig> {
    (1..=MOST_TOKENS).contains(&tokens).then_some(LaunchConfig {
        grid: [grid[0], grid[1], 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Exact byte views of the projection planes, filters, layer history and mixed rows, in binding order.
pub fn nano_convolution_rows_grid(tokens: usize, bytes: [usize; 4]) -> Option<LaunchConfig> {
    let shape = launch(tokens, [COLUMNS / 128, (tokens as u32).div_ceil(TILE)])?;
    (bytes == [67584 * tokens, 270336, 202752, 67584 * tokens]).then_some(shape)
}

/// Prepare consecutive GDP tokens. Bind the FP32 planes Q [tokens,3072], K [tokens,9216] and V
/// [tokens,4608] back to back, weights [16896,4] oldest first, mutable history [3,16896] newest first and
/// mixed output [tokens,16896], then the token count. The planes must not overlap the other views.
///
/// One warp owns 128 columns of eight tokens. A token needs only the three rows before it, which are inputs
/// too, so the tiles do not wait for each other. It reads all its rows before the first sum. Only the first
/// tile touches the history: it reads the old one and, after its own tokens, stores the block's last rows.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_convolution_rows(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_conv_rows")?;
    k.exact_block([32, 1, 1])?;
    for name in ["planes", "weights", "history", "mixed"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("tokens", ArgKind::U32)?;
    let x = k.ld_param("planes")?;
    let w = k.ld_param("weights")?;
    let h = k.ld_param("history")?;
    let y = k.ld_param("mixed")?;
    let n = k.ld_param("tokens")?;
    let [lane, group, index, start, pitch, at, tmp] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [first, left] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let input = k.reg(RegClass::B64);
    let [scale, total, other] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let values: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::F32));
    // Four columns a lane, each with four taps. The three tokens before the tile come first.
    let taps: [Reg; 16] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let rows: [[Reg; 4]; TILE as usize + 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| k.reg(RegClass::F32)));
    let [norm, key, end] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {first}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {first}, {first}, {TILE};"));
    k.line(format!("setp.ge.u32 {end}, {first}, {n};"));
    k.line(format!("@{end} ret;"));
    k.line(format!("sub.u32 {left}, {n}, {first};"));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {group}, %ctaid.x;"));
    k.line(format!("setp.lt.u32 {norm}, {group}, {KEY_WARPS};"));
    k.line(format!("mad.lo.u32 {index}, {group}, 128, {lane};"));
    // The first column of the warp's plane and the bytes of a token there.
    k.line(format!("mov.u32 {start}, {};", PLANES[0] + PLANES[1]));
    k.line(format!("mov.u32 {pitch}, {};", 4 * PLANES[2]));
    k.line(format!("@{norm} mov.u32 {start}, {};", PLANES[0]));
    k.line(format!("@{norm} mov.u32 {pitch}, {};", 4 * PLANES[1]));
    k.line(format!("setp.lt.u32 {key}, {group}, {QUERY_WARPS};"));
    k.line(format!("@{key} mov.u32 {start}, 0;"));
    k.line(format!("@{key} mov.u32 {pitch}, {};", 4 * PLANES[0]));
    k.line(format!("sub.u32 {at}, {index}, {start};"));
    k.line(format!("mad.lo.u32 {at}, {start}, {n}, {at};"));
    k.line(format!("mad.wide.u32 {x}, {at}, 4, {x};"));
    for (p, bytes) in [(w, 16), (h, 4), (y, 4)] {
        k.line(format!("mad.wide.u32 {p}, {index}, {bytes}, {p};"));
    }
    k.line(format!("mad.wide.u32 {y}, {first}, {MIXED}, {y};"));
    let read = |k: &mut KernelBuilder, from: Reg, row: &[Reg; 4]| {
        for (step, value) in row.iter().enumerate() {
            k.line(format!("ld.global.f32 {value}, [{from}+{}];", 128 * step));
        }
    };
    // The warp's columns of a token at most three before the block. Those are history planes.
    let place = |k: &mut KernelBuilder, token: Reg| {
        let inside = k.reg(RegClass::Pred);
        let back = k.reg(RegClass::B32);
        let [from, old] = std::array::from_fn(|_| k.reg(RegClass::B64));
        k.line(format!("setp.lt.u32 {inside}, {token}, {n};"));
        k.line(format!("not.b32 {back}, {token};"));
        k.line(format!("mad.wide.u32 {old}, {back}, {MIXED}, {h};"));
        k.line(format!("mad.wide.u32 {from}, {token}, {pitch}, {x};"));
        k.line(format!("selp.b64 {from}, {from}, {old}, {inside};"));
        from
    };
    for (i, tap) in taps.iter().enumerate() {
        let at = i / 4 * 512 + 12 - i % 4 * 4;
        k.line(format!("ld.global.f32 {tap}, [{w}+{at}];"));
    }
    for (i, row) in rows.iter().take(3).enumerate() {
        k.line(format!("sub.u32 {tmp}, {first}, {};", 3 - i));
        let from = place(&mut k, tmp);
        read(&mut k, from, row);
    }
    k.line(format!("mad.wide.u32 {input}, {first}, {pitch}, {x};"));
    for t in 0..TILE as usize {
        if t > 0 {
            k.line(format!("setp.eq.u32 {end}, {left}, {t};"));
            k.line(format!("@{end} bra loaded;"));
            k.line(format!("mad.wide.u32 {input}, {pitch}, 1, {input};"));
        }
        read(&mut k, input, &rows[3 + t]);
    }
    k.label("loaded")?;
    for t in 0..TILE as usize {
        if t > 0 {
            k.line(format!("setp.eq.u32 {end}, {left}, {t};"));
            k.line(format!("@{end} bra mixed_rows;"));
        }
        k.line(format!("mov.f32 {total}, 0f00000000;"));
        for (step, dst) in values.iter().enumerate() {
            k.line(format!("mov.f32 {dst}, 0f00000000;"));
            for i in 0..4 {
                let (p, tap) = (rows[3 + t - i][step], taps[4 * step + i]);
                k.line(format!("fma.rn.f32 {dst}, {p}, {tap}, {dst};"));
            }
            k.line(format!("neg.f32 {other}, {dst};"));
            let e = emit_exp(&mut k, other);
            k.line(format!("add.rn.f32 {e}, {e}, 0f3f800000;"));
            k.line(format!("div.rn.f32 {dst}, {dst}, {e};"));
            k.line(format!("fma.rn.f32 {total}, {dst}, {dst}, {total};"));
        }
        for distance in [16, 8, 4, 2, 1] {
            k.line(format!("mov.b32 {tmp}, {total};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {tmp}, {tmp}, {distance}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {other}, {tmp};"));
            k.line(format!("add.rn.f32 {total}, {total}, {other};"));
        }
        k.line(format!("add.rn.f32 {total}, {total}, 0f358637bd;"));
        k.line(format!("sqrt.rn.f32 {scale}, {total};"));
        for (i, p) in values.iter().enumerate() {
            let at = MIXED as usize * t + 128 * i;
            k.line(format!("@{norm} div.rn.f32 {p}, {p}, {scale};"));
            k.line(format!("st.global.f32 [{y}+{at}], {p};"));
        }
    }
    k.label("mixed_rows")?;
    k.line(format!("setp.ne.u32 {end}, {first}, 0;"));
    k.line(format!("@{end} ret;"));
    // A block of one or two tokens keeps some old planes, so every read comes before the first store.
    let last: [[Reg; 4]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| k.reg(RegClass::F32)));
    for (i, row) in last.iter().enumerate() {
        k.line(format!("sub.u32 {tmp}, {n}, {};", i + 1));
        let from = place(&mut k, tmp);
        read(&mut k, from, row);
    }
    for (i, row) in last.iter().enumerate() {
        for (step, value) in row.iter().enumerate() {
            let at = MIXED as usize * i + 128 * step;
            k.line(format!("st.global.f32 [{h}+{at}], {value};"));
        }
    }
    k.line("ret;");
    k.finish()
}

/// Exact byte views of the mixed rows, the rates, the layer's state and the results.
pub fn nano_delta_rows_grid(tokens: usize, bytes: [usize; 4]) -> Option<LaunchConfig> {
    let mut shape = launch(tokens, [2 * HEADS, 1])?;
    shape.block[1] = DELTA_WARPS;
    (bytes == [67584 * tokens, 384 * tokens, 786432, 6144 * tokens]).then_some(shape)
}

/// `nano_delta_f32` for the 24 heads of a block. Bind disjoint FP32 mixed rows [tokens,16896], rates
/// [tokens,96], mutable state [24,64,128] and results [tokens,24,64], then the token count. The mixed rows
/// and the state start at multiples of 16 bytes.
///
/// A block owns 32 state rows of one head, a warp four and a lane 16 cells of one row. Its warps read a
/// tile of tokens into registers together, each input once, and hand it over in shared memory. They ask for
/// the next tile before they work on this one.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_delta_rows(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_delta_rows")?;
    k.exact_block([32, DELTA_WARPS, 1])?;
    k.shared(TILE * HELD, 0);
    for name in ["mixed", "rates", "state", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("tokens", ArgKind::U32)?;
    let x = k.ld_param("mixed")?;
    let r = k.ld_param("rates")?;
    let s = k.ld_param("state")?;
    let y = k.ld_param("out")?;
    let n = k.ld_param("tokens")?;
    let [lane, warp, block, slot, tmp] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [first, left, count, last] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [leader, quarter, done, again] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    k.line(format!("setp.eq.u32 {again}, {n}, 0;"));
    k.line(format!("@{again} ret;"));
    k.line(format!("sub.u32 {last}, {n}, 1;"));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    k.line(format!("mov.u32 {block}, %ctaid.x;"));

    // What a thread brings in from a tile: a sixteenth of one plane of the head for four tokens, two apart,
    // one state row's values for one token, and in the first four lanes one of that token's rates.
    let [turn, plane] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("shr.u32 {turn}, {warp}, 2;"));
    k.line(format!("and.b32 {plane}, {warp}, 3;"));
    let [keys_from, values_from, rates_from] = std::array::from_fn(|_| k.reg(RegClass::B64));
    k.line(format!("shr.u32 {tmp}, {block}, 1;"));
    k.line(format!("mad.lo.u32 {slot}, {plane}, {HEADS}, {tmp};"));
    k.line(format!("mad.lo.u32 {slot}, {slot}, 32, {lane};"));
    k.line(format!("mad.wide.u32 {keys_from}, {slot}, 16, {x};"));
    k.line(format!("mad.lo.u32 {slot}, {block}, 32, {lane};"));
    k.line(format!("mad.wide.u32 {values_from}, {slot}, 4, {x};"));
    k.line(format!("and.b32 {slot}, {lane}, 3;"));
    k.line(format!("mad.lo.u32 {slot}, {slot}, {HEADS}, {tmp};"));
    k.line(format!("mad.wide.u32 {rates_from}, {slot}, 4, {r};"));
    let [base, keys_to, own_to] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {base}, smem;"));
    k.line(format!("mad.lo.u32 {keys_to}, {turn}, {HELD}, {base};"));
    k.line(format!("mad.lo.u32 {keys_to}, {plane}, 512, {keys_to};"));
    k.line(format!("mad.lo.u32 {keys_to}, {lane}, 16, {keys_to};"));
    k.line(format!("mad.lo.u32 {own_to}, {warp}, {HELD}, {base};"));
    k.line(format!("mad.lo.u32 {own_to}, {lane}, 4, {own_to};"));
    k.line(format!("setp.lt.u32 {quarter}, {lane}, 4;"));
    let held: [[Reg; 4]; 4] =
        std::array::from_fn(|_| std::array::from_fn(|_| k.reg(RegClass::F32)));
    let own: [Reg; 3] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let own_rate = k.reg(RegClass::F32);
    // A tile that passes the end reads the block's last token there, and no warp looks at it.
    let fetch = |k: &mut KernelBuilder| {
        let token = k.reg(RegClass::B32);
        let from = k.reg(RegClass::B64);
        for (i, [a, b, c, d]) in held.iter().enumerate() {
            k.line(format!("add.u32 {token}, {first}, {turn};"));
            k.line(format!("add.u32 {token}, {token}, {};", 2 * i));
            k.line(format!("min.u32 {token}, {token}, {last};"));
            k.line(format!(
                "mad.wide.u32 {from}, {token}, {MIXED}, {keys_from};"
            ));
            k.line(format!(
                "ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{from}];"
            ));
        }
        k.line(format!("add.u32 {token}, {first}, {warp};"));
        k.line(format!("min.u32 {token}, {token}, {last};"));
        k.line(format!(
            "mad.wide.u32 {from}, {token}, {MIXED}, {values_from};"
        ));
        for (i, value) in own.iter().enumerate() {
            let at = HEADS as usize * (2048 + 256 * i);
            k.line(format!("ld.global.f32 {value}, [{from}+{at}];"));
        }
        k.line(format!("mad.wide.u32 {from}, {token}, 384, {rates_from};"));
        k.line(format!("ld.global.f32 {own_rate}, [{from}];"));
    };

    // What a lane works on: one state row and four groups of four cells, eight groups apart.
    let [part, row] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("and.b32 {part}, {lane}, 7;"));
    k.line(format!("setp.eq.u32 {leader}, {part}, 0;"));
    k.line(format!("shr.u32 {row}, {lane}, 3;"));
    k.line(format!("mad.lo.u32 {row}, {warp}, 4, {row};"));
    k.line(format!("mad.lo.u32 {slot}, {block}, 32, {row};"));
    k.line(format!("mad.wide.u32 {y}, {slot}, 4, {y};"));
    k.line(format!("mad.lo.u32 {slot}, {slot}, 32, {part};"));
    k.line(format!("mad.wide.u32 {s}, {slot}, 16, {s};"));
    let [part_at, row_at, head_at] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let cells: [[Reg; 4]; 4] =
        std::array::from_fn(|_| std::array::from_fn(|_| k.reg(RegClass::F32)));
    let keys: [[[Reg; 4]; 4]; 4] = std::array::from_fn(|_| {
        std::array::from_fn(|_| std::array::from_fn(|_| k.reg(RegClass::F32)))
    });
    let values: [Reg; 3] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let rates: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let sums: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let other = k.reg(RegClass::F32);
    let tail = k.reg(RegClass::Pred);
    for (i, [a, b, c, d]) in cells.iter().enumerate() {
        k.line(format!(
            "ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{s}+{}];",
            128 * i
        ));
    }
    k.line(format!("mov.u32 {first}, 0;"));
    fetch(&mut k);

    k.label("tile")?;
    for (i, [a, b, c, d]) in held.iter().enumerate() {
        let at = 2 * HELD as usize * i;
        k.line(format!(
            "st.shared.v4.f32 [{keys_to}+{at}], {{{a}, {b}, {c}, {d}}};"
        ));
    }
    for (i, value) in own.iter().enumerate() {
        let at = VALUES_AT as usize + 128 * i;
        k.line(format!("st.shared.f32 [{own_to}+{at}], {value};"));
    }
    k.line(format!(
        "@{quarter} st.shared.f32 [{own_to}+{RATES_AT}], {own_rate};"
    ));
    k.line("bar.sync 0;");
    k.line(format!("sub.u32 {left}, {n}, {first};"));
    k.line(format!("min.u32 {count}, {left}, {TILE};"));
    k.line(format!("add.u32 {first}, {first}, {TILE};"));
    k.line(format!("setp.le.u32 {done}, {left}, {TILE};"));
    k.line(format!("@{done} bra asked;"));
    fetch(&mut k);
    k.label("asked")?;
    k.line(format!("mad.lo.u32 {part_at}, {part}, 16, {base};"));
    k.line(format!("mad.lo.u32 {row_at}, {row}, 4, {base};"));
    k.line(format!("mov.u32 {head_at}, {base};"));

    k.label("token")?;
    for (i, rate) in rates.iter().enumerate() {
        let at = RATES_AT as usize + 4 * i;
        k.line(format!("ld.shared.f32 {rate}, [{head_at}+{at}];"));
    }
    for (i, value) in values.iter().enumerate() {
        let at = VALUES_AT as usize + 128 * i;
        k.line(format!("ld.shared.f32 {value}, [{row_at}+{at}];"));
    }
    for (plane, parts) in keys.iter().enumerate() {
        for (i, [a, b, c, d]) in parts.iter().enumerate() {
            k.line(format!(
                "ld.shared.v4.f32 {{{a}, {b}, {c}, {d}}}, [{part_at}+{}];",
                512 * plane + 128 * i
            ));
        }
    }
    // The decay of nano_delta_f32 with its halved tail.
    let rate = rates[0];
    k.line(format!(
        "setp.lt.f32 {tail}, {rate}, 0f{:08X};",
        (-87.0_f32).to_bits()
    ));
    k.line(format!("@{tail} mul.rn.f32 {rate}, {rate}, 0f3F000000;"));
    let decay = emit_exp(&mut k, rate);
    k.line(format!("@{tail} mul.rn.f32 {decay}, {decay}, {decay};"));
    for c in cells.iter().flatten() {
        k.line(format!("mul.rn.f32 {c}, {c}, {decay};"));
    }
    for plane in [1, 2, 3, 0] {
        for (i, sum) in sums.iter().enumerate() {
            let (cell, key) = (&cells[i], &keys[plane][i]);
            k.line(format!("mul.rn.f32 {sum}, {}, {};", cell[0], key[0]));
            for j in 1..4 {
                k.line(format!("fma.rn.f32 {sum}, {}, {}, {sum};", cell[j], key[j]));
            }
        }
        // Lanes 16 and then 8 apart in nano_delta_f32.
        let sum = sums[0];
        k.line(format!("add.rn.f32 {sum}, {sum}, {};", sums[2]));
        k.line(format!("add.rn.f32 {}, {}, {};", sums[1], sums[1], sums[3]));
        k.line(format!("add.rn.f32 {sum}, {sum}, {};", sums[1]));
        for distance in [4, 2, 1] {
            k.line(format!("mov.b32 {tmp}, {sum};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {tmp}, {tmp}, {distance}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {other}, {tmp};"));
            k.line(format!("add.rn.f32 {sum}, {sum}, {other};"));
        }
        if plane == 0 {
            k.line(format!(
                "mul.rn.f32 {sum}, {sum}, 0f{:08X};",
                (1.0_f32 / 128.0_f32.sqrt()).to_bits()
            ));
            k.line(format!("@{leader} st.global.f32 [{y}], {sum};"));
        } else {
            let (value, rate) = (values[plane - 1], rates[plane]);
            k.line(format!("sub.rn.f32 {value}, {value}, {sum};"));
            k.line(format!("mul.rn.f32 {value}, {value}, {rate};"));
            for (c, key) in cells.iter().flatten().zip(keys[plane].iter().flatten()) {
                k.line(format!("fma.rn.f32 {c}, {key}, {value}, {c};"));
            }
        }
    }
    for at in [part_at, row_at, head_at] {
        k.line(format!("add.u32 {at}, {at}, {HELD};"));
    }
    k.line(format!("add.u64 {y}, {y}, {};", HEADS * 256));
    k.line(format!("sub.u32 {count}, {count}, 1;"));
    k.line(format!("setp.ne.u32 {again}, {count}, 0;"));
    k.line(format!("@{again} bra token;"));
    k.line(format!("@{done} bra stored;"));
    // Every warp is done with this tile before the next one takes its place.
    k.line("bar.sync 0;");
    k.line("bra tile;");
    k.label("stored")?;
    for (i, [a, b, c, d]) in cells.iter().enumerate() {
        k.line(format!(
            "st.global.v4.f32 [{s}+{}], {{{a}, {b}, {c}, {d}}};",
            128 * i
        ));
    }
    k.line("ret;");
    k.finish()
}

/// Exact byte views of the beta and alpha planes, the layer's 48 gains and the rate rows.
pub fn nano_rates_rows_grid(tokens: usize, bytes: [usize; 3]) -> Option<LaunchConfig> {
    let shape = launch(tokens, [3, tokens as u32])?;
    (bytes == [384 * tokens, 192, 384 * tokens]).then_some(shape)
}

/// `nano_rates` for every token of a block. Bind beta [tokens,72] and alpha [tokens,24] back to back, the
/// gains [48] and the rate rows [tokens,96], then the token count.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_rates_rows(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_rates_rows")?;
    k.exact_block([32, 1, 1])?;
    for name in ["projected", "gains", "rates"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("tokens", ArgKind::U32)?;
    let src = k.ld_param("projected")?;
    let gains = k.ld_param("gains")?;
    let out = k.ld_param("rates")?;
    let n = k.ld_param("tokens")?;
    let [lane, token, slot, at, to] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [raw, value] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let [x, y, z] = std::array::from_fn(|_| k.reg(RegClass::F64));
    let [decay, good, finite] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {slot}, %ctaid.x;"));
    k.line(format!("mov.u32 {token}, %ctaid.y;"));
    k.line(format!("mad.lo.u32 {slot}, {slot}, 32, {lane};"));
    k.line(format!("mad.lo.u32 {to}, {token}, 96, {slot};"));
    k.line(format!("mad.wide.u32 {out}, {to}, 4, {out};"));
    k.line(format!("setp.lt.u32 {decay}, {slot}, 24;"));
    // Slots 0 to 23 read the token's alphas, which start after every beta.
    k.line(format!("mad.lo.u32 {at}, {token}, 24, {slot};"));
    k.line(format!("mad.lo.u32 {at}, {n}, 72, {at};"));
    k.line(format!("sub.u32 {to}, {slot}, 24;"));
    k.line(format!("@!{decay} mad.lo.u32 {at}, {token}, 72, {to};"));
    k.line(format!("mad.wide.u32 {src}, {at}, 4, {src};"));
    k.line(format!("ld.global.f32 {raw}, [{src}];"));
    k.line(format!("testp.finite.f32 {good}, {raw};"));
    k.line(format!("cvt.f64.f32 {x}, {raw};"));
    k.line(format!("@{decay} bra decay_row;"));
    emit_sigmoid(&mut k, x, y, "B")?;
    k.line("bra round_row;");
    k.label("decay_row")?;
    k.line(format!("mad.wide.u32 {gains}, {slot}, 4, {gains};"));
    k.line(format!("ld.global.f32 {raw}, [{gains}];"));
    k.line(format!("cvt.f64.f32 {z}, {raw};"));
    k.line(format!("add.rn.f64 {x}, {x}, {z};"));
    emit_tenta_softplus(&mut k, x, y)?;
    k.line(format!("ld.global.f32 {raw}, [{gains}+96];"));
    k.line(format!("cvt.f64.f32 {z}, {raw};"));
    k.line(format!("mul.rn.f64 {y}, {z}, {y};"));
    k.label("round_row")?;
    k.line(format!("cvt.rn.f32.f64 {value}, {y};"));
    k.line(format!("testp.finite.f32 {finite}, {value};"));
    k.line(format!("and.pred {good}, {good}, {finite};"));
    k.line(format!("@!{good} mov.f32 {value}, 0f7fc00000;"));
    k.line(format!("st.global.f32 [{out}], {value};"));
    k.line("ret;");
    k.finish()
}

/// Exact byte views of the GDP results, their gates, the norm gain and the gated rows.
pub fn nano_gate_rows_grid(tokens: usize, bytes: [usize; 4]) -> Option<LaunchConfig> {
    let shape = launch(tokens, [24, tokens as u32])?;
    (bytes == [6144 * tokens, 6144 * tokens, 6144, 6144 * tokens]).then_some(shape)
}

/// `nano_gate` for every token of a block. Bind result, gate and out as [tokens,24,64] and the gain as
/// [24,64]. The output must not overlap the other views.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_gate_rows(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_gate_rows")?;
    k.exact_block([32, 1, 1])?;
    for name in ["result", "gate", "gain", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    let src = k.ld_param("result")?;
    let gate = k.ld_param("gate")?;
    let gain = k.ld_param("gain")?;
    let out = k.ld_param("out")?;
    let [lane, slot, at, low, high] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let raw = k.reg(RegClass::F32);
    let [g, s, total, other] = std::array::from_fn(|_| k.reg(RegClass::F64));
    let cells: [Reg; 2] = std::array::from_fn(|_| k.reg(RegClass::F64));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {slot}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {slot}, {slot}, 64, {lane};"));
    k.line(format!("mov.u32 {at}, %ctaid.y;"));
    k.line(format!("mad.lo.u32 {at}, {at}, 1536, {slot};"));
    k.line(format!("mad.wide.u32 {gain}, {slot}, 4, {gain};"));
    for p in [src, gate, out] {
        k.line(format!("mad.wide.u32 {p}, {at}, 4, {p};"));
    }
    for (i, a) in cells.iter().enumerate() {
        k.line(format!("ld.global.f32 {raw}, [{gate}+{}];", 128 * i));
        k.line(format!("cvt.f64.f32 {g}, {raw};"));
        emit_sigmoid(&mut k, g, s, ["L", "H"][i])?;
        k.line(format!("ld.global.f32 {raw}, [{src}+{}];", 128 * i));
        k.line(format!("cvt.f64.f32 {a}, {raw};"));
        k.line(format!("mul.rn.f64 {a}, {a}, {g};"));
        k.line(format!("mul.rn.f64 {a}, {a}, {s};"));
    }
    k.line(format!("mul.rn.f64 {total}, {}, {};", cells[0], cells[0]));
    k.line(format!("mul.rn.f64 {other}, {}, {};", cells[1], cells[1]));
    k.line(format!("add.rn.f64 {total}, {total}, {other};"));
    for d in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b64 {{{low}, {high}}}, {total};"));
        for part in [low, high] {
            k.line(format!(
                "shfl.sync.bfly.b32 {part}, {part}, {d}, 0x1f, 0xffffffff;"
            ));
        }
        k.line(format!("mov.b64 {other}, {{{low}, {high}}};"));
        k.line(format!("add.rn.f64 {total}, {total}, {other};"));
    }
    k.line(format!("mul.rn.f64 {total}, {total}, 0d3F90000000000000;"));
    k.line(format!(
        "add.rn.f64 {total}, {total}, 0d{:016X};",
        1e-5_f64.to_bits()
    ));
    k.line(format!("sqrt.rn.f64 {total}, {total};"));
    for (i, a) in cells.iter().enumerate() {
        k.line(format!("ld.global.f32 {raw}, [{gain}+{}];", 128 * i));
        k.line(format!("cvt.f64.f32 {g}, {raw};"));
        k.line(format!("div.rn.f64 {a}, {a}, {total};"));
        k.line(format!("mul.rn.f64 {a}, {a}, {g};"));
        k.line(format!("cvt.rn.f32.f64 {raw}, {a};"));
        k.line(format!("st.global.f32 [{out}+{}], {raw};", 128 * i));
    }
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests;
