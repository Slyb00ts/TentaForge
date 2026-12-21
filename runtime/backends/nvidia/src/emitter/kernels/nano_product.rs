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

/// Apply the E8M0 scale to the signed E2M1 value. Codes 0..15 in
/// each block read the low nibbles, 16..31 the same bytes' high nibbles.
fn mx(k: &mut KernelBuilder, base: Reg, lane: Reg, weight: Reg) {
    let [e, code, shift, tmp] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let p = k.reg(RegClass::Pred);
    let at = k.reg(RegClass::B64);
    let scale = k.reg(RegClass::F32);
    k.line(format!("ld.global.u8 {e}, [{base}];"));
    k.line(format!("and.b32 {tmp}, {lane}, 15;"));
    k.line(format!("mad.wide.u32 {at}, {tmp}, 1, {base};"));
    k.line(format!("ld.global.u8 {code}, [{at}+1];"));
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

// Each selector holds up to two runs. Read the next byte only when
// the run spans bytes, including for fields in the last byte of a row.
fn extract(k: &mut KernelBuilder, w: Reg, plan: Reg, offset: u32) -> Reg {
    let [word, index, bit, width, first, part, high, result] =
        std::array::from_fn(|_| k.reg(RegClass::B32));
    let addr = k.reg(RegClass::B64);
    let p = k.reg(RegClass::Pred);
    k.line(format!("ld.global.u32 {word}, [{plan}+{offset}];"));
    for base in [0, 16] {
        k.line(format!("bfe.u32 {bit}, {word}, {base}, 3;"));
        k.line(format!("bfe.u32 {index}, {word}, {}, 8;", base + 3));
        k.line(format!("bfe.u32 {width}, {word}, {}, 4;", base + 11));
        k.line(format!("mad.wide.u32 {addr}, {index}, 1, {w};"));
        k.line(format!("ld.global.u8 {part}, [{addr}];"));
        k.line(format!("add.u32 {index}, {bit}, {width};"));
        k.line(format!("setp.gt.u32 {p}, {index}, 8;"));
        k.line(format!("mov.u32 {high}, 0;"));
        k.line(format!("@{p} ld.global.u8 {high}, [{addr}+1];"));
        k.line(format!("mad.lo.u32 {part}, {high}, 256, {part};"));
        k.line(format!("bfe.u32 {part}, {part}, {bit}, {width};"));
        if base == 0 {
            k.line(format!("mov.b32 {first}, {width};"));
            k.line(format!("mov.b32 {result}, {part};"));
        } else {
            k.line(format!("shl.b32 {part}, {part}, {first};"));
            k.line(format!("or.b32 {result}, {result}, {part};"));
        }
    }
    result
}

fn indexed(k: &mut KernelBuilder, code: u32, w: Reg, book: Reg, plan: Reg, weight: Reg) {
    let [coord, tmp] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let p = k.reg(RegClass::Pred);
    let addr = k.reg(RegClass::B64);
    let [d, t] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let half = k.reg(RegClass::B16);
    let scale = if code == 14 { 208 } else { 0 };
    k.line(format!("ld.global.b16 {half}, [{w}+{scale}];"));
    k.line(format!("cvt.f32.f16 {d}, {half};"));
    let q = extract(k, w, plan, 0);
    let m = extract(k, w, plan, 4);
    if matches!(code, 12 | 13) {
        let minimum = extract(k, w, plan, 8);
        k.line(format!("ld.global.b16 {half}, [{w}+2];"));
        k.line(format!("cvt.f32.f16 {t}, {half};"));
        k.line(format!("cvt.rn.f32.u32 {weight}, {minimum};"));
        k.line(format!("mul.rn.f32 {t}, {weight}, {t};"));
        k.line(format!("mul.lo.u32 {tmp}, {q}, {m};"));
        k.line(format!("cvt.rn.f32.u32 {weight}, {tmp};"));
        k.line(format!("neg.f32 {t}, {t};"));
        k.line(format!("fma.rn.f32 {weight}, {d}, {weight}, {t};"));
        return;
    }
    if code == 14 {
        k.line(format!("sub.s32 {q}, {q}, 32;"));
        k.line(format!("bfe.s32 {m}, {m}, 0, 8;"));
    } else if code == 23 {
        k.line(format!("mad.wide.u32 {addr}, {q}, 1, {book};"));
        k.line(format!("ld.global.s8 {q}, [{addr}+4224];"));
        k.line(format!("sub.s32 {m}, {m}, 32;"));
    } else {
        let aux = extract(k, w, plan, 8);
        let stride = if matches!(code, 18 | 21) { 4 } else { 8 };
        k.line(format!("ld.global.u32 {coord}, [{plan}+12];"));
        k.line(format!("and.b32 {tmp}, {coord}, 255;"));
        k.line(format!("mad.lo.u32 {q}, {q}, {stride}, {tmp};"));
        k.line(format!("mad.wide.u32 {addr}, {q}, 1, {book};"));
        k.line(format!("mad.lo.u32 {m}, {m}, 2, 1;"));
        if code == 19 {
            k.line(format!("ld.global.s8 {q}, [{addr}+4224];"));
            k.line(format!("mad.lo.s32 {tmp}, {aux}, -2, 1;"));
            k.line(format!("mad.lo.s32 {q}, {q}, 8, {tmp};"));
        } else {
            k.line(format!("ld.global.u8 {q}, [{addr}+4224];"));
            if matches!(code, 16..=18) {
                k.line(format!("mad.wide.u32 {addr}, {aux}, 1, {book};"));
                k.line(format!("ld.global.u8 {aux}, [{addr}+4096];"));
                k.line(format!("shr.u32 {coord}, {coord}, 8;"));
                k.line(format!("bfe.u32 {aux}, {aux}, {coord}, 1;"));
            }
            k.line(format!("setp.ne.u32 {p}, {aux}, 0;"));
            k.line(format!("@{p} neg.s32 {q}, {q};"));
        }
        if code != 21 {
            let factor = if code == 18 {
                "0f3e800000"
            } else {
                "0f3e000000"
            };
            k.line(format!("mul.rn.f32 {d}, {d}, {factor};"));
        }
    }
    // Q6_K and IQ4_XS preserve a negative zero when one factor is
    // negative and the other is zero. Both integers fit exactly in FP32.
    k.line(format!("cvt.rn.f32.s32 {t}, {m};"));
    k.line(format!("cvt.rn.f32.s32 {weight}, {q};"));
    k.line(format!("mul.rn.f32 {weight}, {weight}, {t};"));
    k.line(format!("mul.rn.f32 {weight}, {weight}, {d};"));
}

// Q6_K stores four low-byte groups and two high-byte groups per lane.
// Accumulate in the same eight 32-column steps as the table program.
fn q6_block(k: &mut KernelBuilder, w: Reg, x: Reg, lane: Reg, sum: Reg) {
    let at = k.reg(RegClass::B64);
    let half = k.reg(RegClass::B16);
    let [base, code, high, scale] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [d, a, b, m] = std::array::from_fn(|_| k.reg(RegClass::F32));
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
        k.line(format!("ld.global.f32 {a}, [{x}+{}];", 128 * step));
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
        k.line(format!("fma.rn.f32 {sum}, {a}, {b}, {sum};"));
    }
    k.line(format!("add.u64 {x}, {x}, 1024;"));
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
    let bytes = step(ggml).ok_or(EmitError::BadOperand("Nano matrix encoding"))?;
    let mut k = KernelBuilder::new(target, &format!("nano_product_{ggml}"))?;
    k.exact_block([32, 1, 1])?;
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
    let shift = if mapped { 8 } else { 5 };
    k.line(format!("shr.u32 {n}, {n}, {shift};"));
    k.line(format!("setp.eq.u32 {p}, {n}, 0;"));
    k.line(format!("@{p} ret;"));
    k.line(format!("mul.lo.u32 {stride}, {n}, {bytes};"));
    k.line(format!("mad.wide.u32 {w}, {row}, {stride}, {w};"));
    k.line(format!("mad.wide.u32 {x}, {lane}, 4, {x};"));
    k.line(format!("mad.wide.u32 {y}, {row}, 4, {y};"));
    k.line(format!("mov.b32 {sum}, 0;"));
    let sub = k.reg(RegClass::B32);
    let plan = k.reg(RegClass::B64);
    let book = if mapped {
        Some(k.ld_param("table")?)
    } else {
        None
    };
    k.label("block_loop")?;
    if ggml == 14 {
        q6_block(&mut k, w, x, lane, sum);
    } else {
        if let Some(table) = book {
            k.line(format!("mad.wide.u32 {plan}, {lane}, 16, {table};"));
            k.line(format!("mov.u32 {sub}, 8;"));
            k.label("sub_loop")?;
        }
        k.line(format!("ld.global.f32 {a}, [{x}];"));
        let at = k.reg(RegClass::B64);
        match ggml {
            0 => {
                k.line(format!("mad.wide.u32 {at}, {lane}, 4, {w};"));
                k.line(format!("ld.global.f32 {b}, [{at}];"));
            }
            30 => {
                k.line(format!("mad.wide.u32 {at}, {lane}, 2, {w};"));
                k.line(format!("ld.global.u16 {t}, [{at}];"));
                k.line(format!("shl.b32 {t}, {t}, 16;"));
                k.line(format!("mov.b32 {b}, {t};"));
            }
            8 => {
                let half = k.reg(RegClass::B16);
                let scale = k.reg(RegClass::F32);
                k.line(format!("ld.global.b16 {half}, [{w}];"));
                k.line(format!("mad.wide.u32 {at}, {lane}, 1, {w};"));
                k.line(format!("ld.global.s8 {t}, [{at}+2];"));
                k.line(format!("cvt.f32.f16 {scale}, {half};"));
                k.line(format!("cvt.rn.f32.s32 {b}, {t};"));
                k.line(format!("mul.rn.f32 {b}, {b}, {scale};"));
            }
            39 => mx(&mut k, w, lane, b),
            _ => indexed(
                &mut k,
                ggml,
                w,
                book.ok_or(EmitError::BadOperand("missing Nano map"))?,
                plan,
                b,
            ),
        }
        k.line(format!("fma.rn.f32 {sum}, {a}, {b}, {sum};"));
        k.line(format!("add.u64 {x}, {x}, 128;"));
        if mapped {
            k.line(format!("add.u64 {plan}, {plan}, 512;"));
            k.line(format!("sub.u32 {sub}, {sub}, 1;"));
            k.line(format!("setp.ne.u32 {p}, {sub}, 0;"));
            k.line(format!("@{p} bra sub_loop;"));
        }
    }
    k.line(format!("add.u64 {w}, {w}, {bytes};"));
    k.line(format!("sub.u32 {n}, {n}, 1;"));
    k.line(format!("setp.ne.u32 {p}, {n}, 0;"));
    k.line(format!("@{p} bra block_loop;"));
    for d in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {t}, {sum};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {t}, {t}, {d}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {a}, {t};"));
        k.line(format!("add.rn.f32 {sum}, {sum}, {a};"));
    }
    k.line(format!("setp.eq.u32 {p}, {lane}, 0;"));
    k.line(format!("@{p} st.global.f32 [{y}], {sum};"));
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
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
}
