// =============================================================================
// File: fp4_native_bench.rs
// Description: How close the production MXFP4 prompt GEMM (`mxfp4_w4a4_gemm_pipelined`, which already issues the
//              native block-scaled FP4 `mma` kind::mxf4nvf4 m16n8k64) is to this card's FP4 `mma` peak.
//              (1) An `mma` loop microbenchmark (independent accumulator chains per warp, warps per SM swept,
//              MXFP4 2X ue8m0 and NVFP4 4X ue4m3) gives the issue-rate ceiling; (2) the pipelined kernel is
//              timed at the engine's shapes in several configurations and compared with that ceiling and
//              byte-for-byte with the plain tiled kernel.
// Example: cargo run --release -p tenta-backend-nvidia --example fp4_native_bench -- [micro|gemm]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, sync::Arc, time::Instant};

    use tenta_backend_nvidia::{
        driver::{Arg, DeviceBuffer, Driver, Function, LoadedModule},
        emitter::{EmitError, KernelBuilder, PtxKernel, RegClass, kernels::mxfp4_gemm as g},
        kernel::{ArgKind, LaunchConfig, Target},
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    /// A loop of `iters` rounds of `chains` independent block-scaled mmas per warp; no memory traffic inside.
    fn mma_loop(chains: u32, nv: bool) -> Result<PtxKernel, EmitError> {
        let mut k = KernelBuilder::new(Target::Sm121a, "fp4_mma_loop")?;
        k.param("out", ArgKind::Ptr)?;
        k.param("iters", ArgKind::U32)?;
        let out = k.ld_param("out")?;
        let iters = k.ld_param("iters")?;
        let a = [(); 4].map(|()| k.reg(RegClass::B32));
        let b = [(); 2].map(|()| k.reg(RegClass::B32));
        let (sa, sb) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
        let sel = k.reg(RegClass::B16);
        k.line(format!("mov.b16 {sel}, 0;"));
        let tid = k.reg(RegClass::B32);
        k.line(format!("mov.u32 {tid}, %tid.x;"));
        for (i, r) in a.iter().chain(b.iter()).enumerate() {
            k.line(format!(
                "xor.b32 {r}, {tid}, {};",
                0x1234_5671u32.wrapping_mul(i as u32 + 1)
            ));
        }
        let scale = if nv { 0x3838_3838u32 } else { 0x7f7f_7f7f };
        k.line(format!("mov.b32 {sa}, {scale};"));
        k.line(format!("mov.b32 {sb}, {scale};"));
        let acc: Vec<[_; 4]> = (0..chains)
            .map(|_| [(); 4].map(|()| k.reg(RegClass::F32)))
            .collect();
        for c in &acc {
            for r in c {
                k.line(format!("mov.b32 {r}, 0f00000000;"));
            }
        }
        let (cnt, again) = (k.reg(RegClass::B32), k.reg(RegClass::Pred));
        k.line(format!("mov.u32 {cnt}, 0;"));
        k.label("LOOP")?;
        for c in &acc {
            if nv {
                k.mma_nvfp4_m16n8k64(*c, a, b, sa, sb, sel)?;
            } else {
                k.mma_mxfp4_m16n8k64(*c, a, b, sa, sb, sel)?;
            }
        }
        k.line(format!("add.u32 {cnt}, {cnt}, 1;"));
        k.line(format!("setp.lt.u32 {again}, {cnt}, {iters};"));
        k.line(format!("@{again} bra LOOP;"));
        let sum = k.reg(RegClass::F32);
        k.line(format!("mov.b32 {sum}, 0f00000000;"));
        for c in &acc {
            for r in c {
                k.line(format!("add.rn.f32 {sum}, {sum}, {r};"));
            }
        }
        let (addr, gid) = (k.reg(RegClass::B64), k.reg(RegClass::B32));
        k.line(format!("mov.u32 {gid}, %ctaid.x;"));
        let nt = k.reg(RegClass::B32);
        k.line(format!("mov.u32 {nt}, %ntid.x;"));
        k.line(format!("mad.lo.u32 {gid}, {gid}, {nt}, {tid};"));
        k.line(format!("mad.wide.u32 {addr}, {gid}, 4, {out};"));
        k.line(format!("st.global.f32 [{addr}], {sum};"));
        k.line("ret;");
        k.finish()
    }

    /// Exhaustive checks of the fused epilogue's three replacements. `which`: 0 reciprocal (`1 / e` for every `e` in
    /// `[1, 2^125)`), 1 the E2M1 conversion (every non-NaN `f32`), 2 `v / scale` as `v * inverse` (every `v`, every
    /// scale byte). Counts mismatches in `out[0]`; one thread a value, `start` the first.
    fn verify_kernel(which: u32) -> Result<PtxKernel, EmitError> {
        let mut k = KernelBuilder::new(Target::Sm121a, "verify")?;
        k.exact_block([256, 1, 1])?;
        k.param("out", ArgKind::Ptr)?;
        k.param("start", ArgKind::U32)?;
        k.param("count", ArgKind::U32)?;
        let out = k.ld_param("out")?;
        let start = k.ld_param("start")?;
        let count = k.ld_param("count")?;
        let (tid, id, bits) = (
            k.reg(RegClass::B32),
            k.reg(RegClass::B32),
            k.reg(RegClass::B32),
        );
        let past = k.reg(RegClass::Pred);
        k.line(format!("mov.u32 {tid}, %tid.x;"));
        k.line(format!("mov.u32 {id}, %ctaid.x;"));
        k.line(format!("mad.lo.u32 {id}, {id}, 256, {tid};"));
        k.line(format!("setp.ge.u32 {past}, {id}, {count};"));
        k.line(format!("@{past} ret;"));
        k.line(format!("add.u32 {bits}, {id}, {start};"));
        let bad = k.reg(RegClass::Pred);
        let x = k.reg(RegClass::F32);
        k.line(format!("mov.b32 {x}, {bits};"));
        match which {
            0 => {
                let (want, got) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
                k.line(format!("div.rn.f32 {want}, 0f3F800000, {x};"));
                let (seed, negated, t, r, rem) = (
                    k.reg(RegClass::B32),
                    k.reg(RegClass::F32),
                    k.reg(RegClass::F32),
                    k.reg(RegClass::F32),
                    k.reg(RegClass::F32),
                );
                k.line(format!("mov.b32 {seed}, {x};"));
                k.line(format!("sub.s32 {seed}, 0x7EF311C3, {seed};"));
                k.line(format!("mov.b32 {r}, {seed};"));
                k.line(format!("neg.f32 {negated}, {x};"));
                for _ in 0..3 {
                    k.line(format!("fma.rn.f32 {t}, {negated}, {r}, 0f3F800000;"));
                    k.line(format!("fma.rn.f32 {r}, {r}, {t}, {r};"));
                }
                k.line(format!("fma.rn.f32 {rem}, {negated}, {r}, 0f3F800000;"));
                k.line(format!("fma.rn.f32 {got}, {r}, {rem}, {r};"));
                let (a, b) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
                k.line(format!("mov.b32 {a}, {want};"));
                k.line(format!("mov.b32 {b}, {got};"));
                k.line(format!("setp.ne.u32 {bad}, {a}, {b};"));
                let tie = k.reg(RegClass::Pred);
                k.line(format!("and.b32 {a}, {bits}, 0x7fffff;"));
                k.line(format!("setp.eq.u32 {tie}, {a}, 0x7fffff;"));
                k.line(format!("and.pred {bad}, {bad}, !{tie};"));
            }
            1 => {
                let (a, code, passed) = (
                    k.reg(RegClass::F32),
                    k.reg(RegClass::B32),
                    k.reg(RegClass::Pred),
                );
                k.line(format!("abs.f32 {a}, {x};"));
                k.line(format!("mov.b32 {code}, 0;"));
                for (threshold, inclusive) in [
                    ("0f3E800000", false),
                    ("0f3F400000", true),
                    ("0f3FA00000", false),
                    ("0f3FE00000", true),
                    ("0f40200000", false),
                    ("0f40600000", true),
                    ("0f40A00000", false),
                ] {
                    let cmp = if inclusive { "ge" } else { "gt" };
                    k.line(format!("setp.{cmp}.f32 {passed}, {a}, {threshold};"));
                    k.line(format!("@{passed} add.u32 {code}, {code}, 1;"));
                }
                let (negative, nonzero) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
                k.line(format!("setp.lt.f32 {negative}, {x}, 0f00000000;"));
                k.line(format!("setp.ne.u32 {nonzero}, {code}, 0;"));
                k.line(format!("and.pred {negative}, {negative}, {nonzero};"));
                k.line(format!("@{negative} or.b32 {code}, {code}, 8;"));
                // the new road: two copies of the value, the low nibble is the one under test
                let (byte, high, zl, zh) = (
                    k.reg(RegClass::B32),
                    k.reg(RegClass::B32),
                    k.reg(RegClass::Pred),
                    k.reg(RegClass::Pred),
                );
                k.line(format!("{{ .reg .b8 packed; cvt.rn.satfinite.e2m1x2.f32 packed, {x}, {x}; cvt.u32.u8 {byte}, packed; }}"));
                k.line(format!("and.b32 {high}, {byte}, 7;"));
                k.line(format!("setp.eq.u32 {zl}, {high}, 0;"));
                k.line(format!("and.b32 {high}, {byte}, 0x70;"));
                k.line(format!("setp.eq.u32 {zh}, {high}, 0;"));
                k.line(format!("@{zl} and.b32 {byte}, {byte}, 0xf7;"));
                k.line(format!("@{zh} and.b32 {byte}, {byte}, 0x7f;"));
                // the old code, both nibbles, against the new byte
                let (want, nan) = (k.reg(RegClass::B32), k.reg(RegClass::Pred));
                k.line(format!("shl.b32 {want}, {code}, 4;"));
                k.line(format!("or.b32 {want}, {want}, {code};"));
                k.line(format!("setp.ne.u32 {bad}, {want}, {byte};"));
                k.line(format!("setp.nan.f32 {nan}, {x}, {x};"));
                k.line(format!("and.pred {bad}, {bad}, !{nan};"));
            }
            _ => {
                let (eb, want, got, scale, inverse, a, b) = (
                    k.reg(RegClass::B32),
                    k.reg(RegClass::F32),
                    k.reg(RegClass::F32),
                    k.reg(RegClass::F32),
                    k.reg(RegClass::F32),
                    k.reg(RegClass::B32),
                    k.reg(RegClass::B32),
                );
                let (sb, ib, zero, nan_w, nan_g, differ) = (
                    k.reg(RegClass::B32),
                    k.reg(RegClass::B32),
                    k.reg(RegClass::Pred),
                    k.reg(RegClass::Pred),
                    k.reg(RegClass::Pred),
                    k.reg(RegClass::Pred),
                );
                k.line(format!("mov.pred {bad}, 0;"));
                k.line(format!("mov.u32 {eb}, 0;"));
                k.label("EB")?;
                k.line(format!("shl.b32 {sb}, {eb}, 23;"));
                k.line(format!("setp.eq.u32 {zero}, {eb}, 0;"));
                k.line(format!("@{zero} mov.b32 {sb}, 0x00400000;"));
                k.line(format!("mov.b32 {scale}, {sb};"));
                k.line(format!("sub.u32 {ib}, 254, {eb};"));
                k.line(format!("shl.b32 {ib}, {ib}, 23;"));
                k.line(format!("setp.eq.u32 {zero}, {eb}, 254;"));
                k.line(format!("@{zero} mov.b32 {ib}, 0x00400000;"));
                k.line(format!("mov.b32 {inverse}, {ib};"));
                k.line(format!("div.rn.f32 {want}, {x}, {scale};"));
                k.line(format!("mul.rn.f32 {got}, {x}, {inverse};"));
                k.line(format!("mov.b32 {a}, {want};"));
                k.line(format!("mov.b32 {b}, {got};"));
                k.line(format!("setp.ne.u32 {differ}, {a}, {b};"));
                k.line(format!("setp.nan.f32 {nan_w}, {want}, {want};"));
                k.line(format!("setp.nan.f32 {nan_g}, {got}, {got};"));
                k.line(format!("and.pred {nan_w}, {nan_w}, {nan_g};"));
                k.line(format!("and.pred {differ}, {differ}, !{nan_w};"));
                k.line(format!("or.pred {bad}, {bad}, {differ};"));
                k.line(format!("add.u32 {eb}, {eb}, 1;"));
                k.line(format!("setp.lt.u32 {zero}, {eb}, 255;"));
                k.line(format!("@{zero} bra EB;"));
            }
        }
        k.line(format!("@{bad} red.global.add.u32 [{out}], 1;"));
        k.line(format!("@{bad} st.global.u32 [{out}+4], {bits};"));
        k.line("ret;");
        k.finish()
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let what = args.get(1).map_or("all", String::as_str);
        let iters: u32 = env::var("ITERS").map_or(50, |s| s.parse().unwrap());
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let load = |kernel: Result<PtxKernel, EmitError>| -> R<(Arc<LoadedModule>, Function)> {
            let kernel = kernel.map_err(|x| format!("{x:?}"))?;
            if let Ok(dir) = env::var("DUMP_PTX") {
                std::fs::write(
                    format!(
                        "{dir}/{}_{}.ptx",
                        kernel.descriptor.name,
                        kernel.image.text().len()
                    ),
                    kernel.image.text(),
                )?;
            }
            let module = card.load_ptx(kernel.image.text())?;
            let function = module.function(&kernel.descriptor.name)?;
            Ok((module, function))
        };
        if what == "verify" {
            let out = card.alloc(64)?;
            for (which, name, first, total) in [
                (0u32, "1/e, e in [1, 2^120)", 0x3f80_0000u32, 0x3c00_0000u64),
                (1, "E2M1 codes, all f32", 0, 1 << 32),
                (2, "v/scale as v*inverse, all v, 255 scales", 0, 1 << 32),
            ] {
                let (_m, f) = load(verify_kernel(which))?;
                out.fill(0)?;
                let mut done = 0u64;
                let chunk = 1u64 << 28;
                while done < total {
                    let n = chunk.min(total - done);
                    f.launch(
                        [(n as u32).div_ceil(256), 1, 1],
                        [256, 1, 1],
                        0,
                        &[
                            Arg::Ptr(&out),
                            Arg::U32(first.wrapping_add(done as u32)),
                            Arg::U32(n as u32),
                        ],
                        None,
                    )?;
                    card.synchronize()?;
                    done += n;
                }
                let mut host = [0u8; 4];
                let mut all = vec![0u8; 64];
                out.read(&mut all)?;
                host.copy_from_slice(&all[..4]);
                println!(
                    "verify {name}: {} values, {} mismatches, a bad input {:08x}",
                    total,
                    u32::from_le_bytes(host),
                    u32::from_le_bytes(all[4..8].try_into().unwrap())
                );
            }
        }
        if what == "all" || what == "micro" {
            println!("== mma loop: 48 SMs assumed; TFLOP/s = 16384 flops per mma");
            let sms: u32 = env::var("SMS").map_or(48, |s| s.parse().unwrap());
            let out = card.alloc(1 << 24)?;
            for nv in [false, true] {
                for chains in [4u32, 8, 16] {
                    let (_m, f) = load(mma_loop(chains, nv))?;
                    for warps in [4u32, 8, 16, 32] {
                        let grid = [sms * 2, 1, 1];
                        let block = [warps * 32, 1, 1];
                        let rounds = 4000u32;
                        let launch =
                            || f.launch(grid, block, 0, &[Arg::Ptr(&out), Arg::U32(rounds)], None);
                        launch()?;
                        card.synchronize()?;
                        let t = Instant::now();
                        for _ in 0..5 {
                            launch()?;
                        }
                        card.synchronize()?;
                        let s = t.elapsed().as_secs_f64() / 5.0;
                        let mmas = f64::from(grid[0])
                            * f64::from(warps)
                            * f64::from(chains)
                            * f64::from(rounds);
                        println!(
                            "{} chains {chains:2} warps/block {warps:2} (2 blocks/SM): {:7.1} TFLOP/s, {:.1} regs",
                            if nv { "nvfp4" } else { "mxfp4" },
                            mmas * 16384.0 / s / 1e12,
                            f64::from(f.attributes()?.registers)
                        );
                    }
                }
            }
        }
        if what == "all" || what == "gemm" {
            let mut state = 0x1357_9bdf_2468_ace0u64;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let mut shapes = vec![(5120u32, 17408u32), (17408, 5120), (5120, 6144)];
            let mut ms = vec![256u32, 1024];
            if let Ok(v) = env::var("SHAPES") {
                shapes = v
                    .split(',')
                    .map(|x| {
                        let (a, b) = x.split_once('x').unwrap();
                        (a.parse().unwrap(), b.parse().unwrap())
                    })
                    .collect();
            }
            if let Ok(v) = env::var("MS") {
                ms = v.split(',').map(|x| x.parse().unwrap()).collect();
            }
            for m in ms {
                for (k, n) in shapes.clone() {
                    let (kk, nn, mm) = (k as usize, n as usize, m as usize);
                    let w_bytes: Vec<u8> = (0..nn * kk / 2).map(|_| (next() >> 32) as u8).collect();
                    let w_tm = card.alloc(w_bytes.len() + (64 << 20))?;
                    w_tm.write(&g::tile_major_repack(&w_bytes, nn, kk))?;
                    let w_scale = card.alloc(nn * kk / 32)?;
                    let edge = env::var_os("EDGE").is_some();
                    let pick = |v: u64| -> u8 {
                        if edge {
                            [0u8, 1, 2, 3, 60, 127, 100, 90, 120, 130, 140, 100][(v % 12) as usize]
                        } else {
                            110 + (v % 20) as u8
                        }
                    };
                    w_scale.write(&(0..nn * kk / 32).map(|_| pick(next())).collect::<Vec<_>>())?;
                    let x_data = card.alloc(mm * kk / 2)?;
                    x_data.write(
                        &(0..mm * kk / 2)
                            .map(|_| (next() >> 32) as u8)
                            .collect::<Vec<_>>(),
                    )?;
                    let x_scale = card.alloc(mm * kk / 32)?;
                    x_scale.write(&(0..mm * kk / 32).map(|_| pick(next())).collect::<Vec<_>>())?;
                    let out_bytes = mm * nn * 4;
                    let flops = 2.0 * f64::from(k) * f64::from(n) * f64::from(m);
                    let launch_of = |f: &Function, l: &LaunchConfig, out: &DeviceBuffer| {
                        f.launch(
                            l.grid,
                            l.block,
                            l.dynamic_shared_bytes,
                            &[
                                Arg::Ptr(&w_tm),
                                Arg::Ptr(&w_scale),
                                Arg::Ptr(&x_data),
                                Arg::Ptr(&x_scale),
                                Arg::Ptr(out),
                                Arg::U32(k),
                                Arg::U32(n),
                                Arg::U32(m),
                            ],
                            None,
                        )
                    };
                    let run = |f: &Function, l: &LaunchConfig| -> R<Vec<u8>> {
                        let out = card.alloc(out_bytes)?;
                        out.fill(0xee)?;
                        launch_of(f, l, &out)?;
                        card.synchronize()?;
                        let mut host = vec![0u8; out_bytes];
                        out.read(&mut host)?;
                        Ok(host)
                    };
                    let time = |f: &Function, l: &LaunchConfig| -> R<f64> {
                        let out = card.alloc(out_bytes)?;
                        for _ in 0..5 {
                            launch_of(f, l, &out)?;
                        }
                        card.synchronize()?;
                        let t = Instant::now();
                        for _ in 0..iters {
                            launch_of(f, l, &out)?;
                        }
                        card.synchronize()?;
                        Ok(t.elapsed().as_secs_f64() * 1e6 / f64::from(iters))
                    };
                    let (_m0, tiled) = load(g::mxfp4_w4a4_gemm_tiled(Target::Sm121a))?;
                    let tl = g::launch_config_tiled(k, n, m).map_err(|x| format!("{x:?}"))?;
                    let reference = run(&tiled, &tl)?;
                    println!("-- K {k} N {n} M {m}");
                    let us = time(&tiled, &tl)?;
                    println!(
                        "  tiled                 {us:8.1} us {:6.1} TFLOP/s",
                        flops / us / 1e6
                    );
                    for (tokens, stages, ksteps, rows) in [
                        (128u32, 3u32, 2u32, 2u32),
                        (128, 3, 2, 4),
                        (128, 4, 2, 2),
                        (128, 2, 2, 2),
                        (128, 3, 2, 1),
                        (64, 3, 4, 2),
                        (64, 3, 2, 2),
                        (64, 4, 2, 2),
                        (64, 4, 4, 2),
                    ] {
                        let Ok(launch) =
                            g::launch_config_pipelined(k, n, m, tokens, stages, ksteps)
                        else {
                            continue;
                        };
                        let Ok((_mm, f)) = load(g::mxfp4_w4a4_gemm_pipelined(
                            Target::Sm121a,
                            tokens,
                            stages,
                            ksteps,
                            rows,
                        )) else {
                            continue;
                        };
                        let got = run(&f, &launch)?;
                        let diff = got.iter().zip(&reference).filter(|(a, b)| a != b).count();
                        let us = time(&f, &launch)?;
                        println!(
                            "  pipelined {tokens}:{stages}:{ksteps}:{rows}  {us:8.1} us {:6.1} TFLOP/s  {diff} differing bytes ({} regs)",
                            flops / us / 1e6,
                            f.attributes()?.registers
                        );
                    }
                    if n % 64 == 0 && env::var_os("NOFUSE").is_none() {
                        // the production gate/up: both products and the down quantiser in one kernel, no f32 output
                        let act = card.alloc(mm * nn / 2)?;
                        let act_scale = card.alloc(mm * nn / 32)?;
                        for (tokens, stages, ksteps, _divided) in [
                            (128u32, 3u32, 2u32, false),
                            (128, 4, 2, false),
                            (128, 5, 2, false),
                            (128, 4, 4, false),
                            (64, 3, 2, false),
                        ] {
                            let Ok(launch) =
                                g::launch_config_pipelined_silu(k, n, m, tokens, stages, ksteps)
                            else {
                                continue;
                            };
                            let (_mm, f) = match load(g::mxfp4_w4a4_gemm_pipelined_silu(
                                Target::Sm121a,
                                tokens,
                                stages,
                                ksteps,
                            )) {
                                Ok(x) => x,
                                Err(e) => {
                                    println!("  fused load failed: {e}");
                                    continue;
                                }
                            };
                            let go = || {
                                f.launch(
                                    launch.grid,
                                    launch.block,
                                    launch.dynamic_shared_bytes,
                                    &[
                                        Arg::Ptr(&w_tm),
                                        Arg::Ptr(&w_scale),
                                        Arg::Ptr(&w_tm),
                                        Arg::Ptr(&w_scale),
                                        Arg::Ptr(&x_data),
                                        Arg::Ptr(&x_scale),
                                        Arg::Ptr(&act),
                                        Arg::Ptr(&act_scale),
                                        Arg::U32(k),
                                        Arg::U32(n),
                                        Arg::U32(m),
                                    ],
                                    None,
                                )
                            };
                            act.fill(0xee)?;
                            act_scale.fill(0xee)?;
                            go()?;
                            card.synchronize()?;
                            let (mut ha, mut hs) =
                                (vec![0u8; mm * nn / 2], vec![0u8; mm * nn / 32]);
                            act.read(&mut ha)?;
                            act_scale.read(&mut hs)?;
                            let fnv = |v: &[u8]| {
                                v.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                                    (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3)
                                })
                            };
                            println!(
                                "  fused {tokens}:{stages}:{ksteps} output hash codes {:016x} scales {:016x}",
                                fnv(&ha),
                                fnv(&hs)
                            );
                            for _ in 0..5 {
                                go()?;
                            }
                            card.synchronize()?;
                            let t = Instant::now();
                            for _ in 0..iters {
                                go()?;
                            }
                            card.synchronize()?;
                            let us = t.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
                            println!(
                                "  gate+up fused silu {tokens}:{stages}:{ksteps}  {us:8.1} us {:6.1} TFLOP/s (both products counted, {} regs)",
                                2.0 * flops / us / 1e6,
                                f.attributes()?.registers
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    real::main()
}

/// These instruments drive an NVIDIA card through the Linux driver layer.
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {
    eprintln!("this instrument needs Linux and an NVIDIA card");
}
