// =============================================================================
// File: tma_copy_spike.rs
// Description: Diagnostic spike: the global-to-shared copy path of a 128 x 64 FP4 prompt tile alone (no `mma`), once
//              with the `cp.async` ring the product kernels use (every thread copies) and once with TMA
//              (`cp.async.bulk.tensor` issued by one producer thread, `mbarrier` full/empty pipeline), over the
//              traffic of a 5120 x 17408 x 256 product (K = 5120 FP4 = 2,560 bytes a row): the time of the copies is
//              the bound the product cannot beat. Checks the bytes TMA delivers against the source.
// Example: cargo run --release -p tenta-backend-nvidia --example tma_copy_spike
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::time::Instant;

    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::{KernelBuilder, RegClass},
        kernel::{ArgKind, Target},
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;
    const STAGES: u32 = 4;
    const A_BYTES: u32 = 16384; // 128 rows x 128 bytes
    const B_BYTES: u32 = 8192; // 64 rows x 128 bytes
    const STAGE_BYTES: u32 = A_BYTES + B_BYTES;
    const DATA: u32 = 1024; // barriers first

    fn err(e: impl std::fmt::Debug) -> String {
        format!("{e:?}")
    }

    /// The TMA ring: warp 4 lane 0 produces, warps 0-3 consume. Each consumer thread xors one word of every A stage
    /// and thread 0 of the block also stores a word of the last B stage, so the result checks the delivered bytes.
    fn tma_kernel() -> R<tenta_backend_nvidia::emitter::PtxKernel> {
        let mut k = KernelBuilder::new(Target::Sm121a, "tma_copy_ring").map_err(err)?;
        k.exact_block([160, 1, 1]).map_err(err)?;
        k.shared(0, DATA + STAGES * STAGE_BYTES);
        for n in ["tmap_a", "tmap_b", "out"] {
            k.param(n, ArgKind::Ptr).map_err(err)?;
        }
        k.param("chunks", ArgKind::U32).map_err(err)?;
        let (ta, tb, out) = (
            k.ld_param("tmap_a").map_err(err)?,
            k.ld_param("tmap_b").map_err(err)?,
            k.ld_param("out").map_err(err)?,
        );
        let chunks = k.ld_param("chunks").map_err(err)?;
        let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
        let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
        let (tid, warp, lane, base, c, s, ph, par, addr, a_dst, b_dst, full, empty, x, y, acc, w) = (
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
        );
        let (pq, pdone, pw, pmore) = (p(&mut k), p(&mut k), p(&mut k), p(&mut k));
        let o = k.reg(RegClass::B64);
        k.line(format!("mov.u32 {tid}, %tid.x;"));
        k.line(format!("shr.u32 {warp}, {tid}, 5;"));
        k.line(format!("and.b32 {lane}, {tid}, 31;"));
        k.line(format!("mov.u32 {base}, smem;"));
        k.line(format!("setp.eq.u32 {pq}, {tid}, 0;"));
        // barriers: full[s] at base + 8 s (count 1), empty[s] at base + 64 + 8 s (count 4: one arrive a consumer warp)
        for st in 0..STAGES {
            k.line(format!(
                "@{pq} mbarrier.init.shared::cta.b64 [{base}+{}], 1;",
                8 * st
            ));
            k.line(format!(
                "@{pq} mbarrier.init.shared::cta.b64 [{base}+{}], 4;",
                64 + 8 * st
            ));
        }
        k.line("fence.proxy.async.shared::cta;");
        k.line("bar.sync 0;");
        k.line(format!("setp.eq.u32 {pw}, {warp}, 4;"));
        k.line(format!("@{pw} bra PRODUCER;"));
        // ---- consumers
        k.line(format!("mov.u32 {c}, 0;"));
        k.line(format!("mov.u32 {acc}, 0;"));
        k.label("CLOOP").map_err(err)?;
        k.line(format!("setp.ge.u32 {pdone}, {c}, {chunks};"));
        k.line(format!("@{pdone} bra CEND;"));
        k.line(format!("rem.u32 {s}, {c}, {STAGES};"));
        k.line(format!("div.u32 {ph}, {c}, {STAGES};"));
        k.line(format!("and.b32 {ph}, {ph}, 1;"));
        k.line(format!("shl.b32 {full}, {s}, 3;"));
        k.line(format!("add.u32 {full}, {full}, {base};"));
        k.label("CWAIT").map_err(err)?;
        k.line(format!(
            "mbarrier.try_wait.parity.shared::cta.b64 {pq}, [{full}], {ph};"
        ));
        k.line(format!("@!{pq} bra CWAIT;"));
        k.line(format!("mad.lo.u32 {a_dst}, {s}, {STAGE_BYTES}, {DATA};"));
        k.line(format!("add.u32 {a_dst}, {a_dst}, {base};"));
        k.line(format!("mad.lo.u32 {addr}, {tid}, 4, {a_dst};"));
        k.line(format!("ld.shared.u32 {x}, [{addr}];"));
        k.line(format!("xor.b32 {acc}, {acc}, {x};"));
        k.line(format!("add.u32 {addr}, {a_dst}, {A_BYTES};"));
        k.line(format!("mad.lo.u32 {addr}, {tid}, 4, {addr};"));
        k.line(format!("ld.shared.u32 {y}, [{addr}];"));
        k.line(format!("xor.b32 {acc}, {acc}, {y};"));
        k.line("bar.warp.sync 0xffffffff;");
        k.line(format!("shl.b32 {empty}, {s}, 3;"));
        k.line(format!("add.u32 {empty}, {empty}, {base};"));
        k.line(format!("setp.eq.u32 {pq}, {lane}, 0;"));
        k.line(format!(
            "@{pq} mbarrier.arrive.shared::cta.b64 _, [{empty}+64];"
        ));
        k.line(format!("add.u32 {c}, {c}, 1;"));
        k.line("bra CLOOP;");
        k.label("CEND").map_err(err)?;
        k.line(format!("mov.u32 {w}, %ctaid.y;"));
        k.line(format!("mov.u32 {x}, %ctaid.x;"));
        k.line(format!("mad.lo.u32 {w}, {w}, 4, {x};"));
        k.line(format!("mad.lo.u32 {w}, {w}, 128, {tid};"));
        k.line(format!("mad.wide.u32 {o}, {w}, 4, {out};"));
        k.line(format!("st.global.u32 [{o}], {acc};"));
        k.line("ret;");
        // ---- producer: warp 4, lane 0
        k.label("PRODUCER").map_err(err)?;
        k.line(format!("setp.ne.u32 {pq}, {lane}, 0;"));
        k.line(format!("@{pq} ret;"));
        k.line(format!("mov.u32 {c}, 0;"));
        k.label("PLOOP").map_err(err)?;
        k.line(format!("setp.ge.u32 {pdone}, {c}, {chunks};"));
        k.line(format!("@{pdone} ret;"));
        k.line(format!("rem.u32 {s}, {c}, {STAGES};"));
        k.line(format!("div.u32 {ph}, {c}, {STAGES};"));
        k.line(format!("setp.lt.u32 {pmore}, {c}, {STAGES};"));
        k.line(format!("@{pmore} bra PISSUE;"));
        // wait for the consumers to release this stage: parity of the previous use
        k.line(format!("sub.u32 {par}, {ph}, 1;"));
        k.line(format!("and.b32 {par}, {par}, 1;"));
        k.line(format!("shl.b32 {empty}, {s}, 3;"));
        k.line(format!("add.u32 {empty}, {empty}, {base};"));
        k.label("PWAIT").map_err(err)?;
        k.line(format!(
            "mbarrier.try_wait.parity.shared::cta.b64 {pq}, [{empty}+64], {par};"
        ));
        k.line(format!("@!{pq} bra PWAIT;"));
        k.label("PISSUE").map_err(err)?;
        k.line(format!("shl.b32 {full}, {s}, 3;"));
        k.line(format!("add.u32 {full}, {full}, {base};"));
        k.line(format!("mad.lo.u32 {a_dst}, {s}, {STAGE_BYTES}, {DATA};"));
        k.line(format!("add.u32 {a_dst}, {a_dst}, {base};"));
        k.line(format!("add.u32 {b_dst}, {a_dst}, {A_BYTES};"));
        k.line(format!(
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [{full}], {STAGE_BYTES};"
        ));
        k.line(format!("mul.lo.u32 {x}, {c}, 128;"));
        k.line(format!("mov.u32 {y}, %ctaid.y;"));
        k.line(format!("mul.lo.u32 {y}, {y}, 128;"));
        k.line(format!(
            "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [{a_dst}], [{ta}, {{{x}, {y}}}], [{full}];"
        ));
        k.line(format!("mov.u32 {y}, %ctaid.x;"));
        k.line(format!("mul.lo.u32 {y}, {y}, 64;"));
        k.line(format!(
            "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [{b_dst}], [{tb}, {{{x}, {y}}}], [{full}];"
        ));
        k.line(format!("add.u32 {c}, {c}, 1;"));
        k.line("bra PLOOP;");
        k.finish().map_err(err).map_err(Into::into)
    }

    /// The same ring with every thread copying through `cp.async` (16 bytes a request).
    fn cp_kernel() -> R<tenta_backend_nvidia::emitter::PtxKernel> {
        let mut k = KernelBuilder::new(Target::Sm121a, "cp_async_copy_ring").map_err(err)?;
        k.exact_block([128, 1, 1]).map_err(err)?;
        k.shared(0, DATA + STAGES * STAGE_BYTES);
        for n in ["a", "b", "out"] {
            k.param(n, ArgKind::Ptr).map_err(err)?;
        }
        k.param("chunks", ArgKind::U32).map_err(err)?;
        let (a, b, out) = (
            k.ld_param("a").map_err(err)?,
            k.ld_param("b").map_err(err)?,
            k.ld_param("out").map_err(err)?,
        );
        let chunks = k.ld_param("chunks").map_err(err)?;
        let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
        let (tid, base, c, s, issued, dst, x, y, acc, row, col, w, tmp) = (
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
        );
        let (pmore, pdone) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
        let (ga, gb, o) = (
            k.reg(RegClass::B64),
            k.reg(RegClass::B64),
            k.reg(RegClass::B64),
        );
        k.line(format!("mov.u32 {tid}, %tid.x;"));
        k.line(format!("mov.u32 {base}, smem;"));
        k.line(format!("mov.u32 {acc}, 0;"));
        // issue chunk `n` into stage `n % STAGES` (a macro-like closure over text)
        let issue = |k: &mut KernelBuilder, n: tenta_backend_nvidia::emitter::Reg| {
            k.line(format!("rem.u32 {s}, {n}, {STAGES};"));
            k.line(format!("mad.lo.u32 {dst}, {s}, {STAGE_BYTES}, {DATA};"));
            k.line(format!("add.u32 {dst}, {dst}, {base};"));
            // A: 1024 pieces of 16 bytes: piece p = i * 128 + tid, row p / 8, column 16 * (p % 8)
            for i in 0..8u32 {
                k.line(format!("add.u32 {tmp}, {tid}, {};", i * 128));
                k.line(format!("shr.u32 {row}, {tmp}, 3;"));
                k.line(format!("and.b32 {col}, {tmp}, 7;"));
                k.line(format!("shl.b32 {col}, {col}, 4;"));
                k.line(format!("mov.u32 {w}, %ctaid.y;"));
                k.line(format!("mad.lo.u32 {w}, {w}, 128, {row}; "));
                k.line(format!("mul.wide.u32 {ga}, {w}, 2560;"));
                k.line(format!("mad.lo.u32 {x}, {n}, 128, {col};"));
                k.line(format!("cvt.u64.u32 {gb}, {x};"));
                k.line(format!("add.u64 {ga}, {ga}, {gb};"));
                k.line(format!("add.u64 {ga}, {ga}, {a};"));
                k.line(format!("shl.b32 {x}, {tmp}, 4;"));
                k.line(format!("add.u32 {x}, {x}, {dst};"));
                k.line(format!("cp.async.cg.shared.global [{x}], [{ga}], 16;"));
            }
            for i in 0..4u32 {
                k.line(format!("add.u32 {tmp}, {tid}, {};", i * 128));
                k.line(format!("shr.u32 {row}, {tmp}, 3;"));
                k.line(format!("and.b32 {col}, {tmp}, 7;"));
                k.line(format!("shl.b32 {col}, {col}, 4;"));
                k.line(format!("mov.u32 {w}, %ctaid.x;"));
                k.line(format!("mad.lo.u32 {w}, {w}, 64, {row};"));
                k.line(format!("mul.wide.u32 {ga}, {w}, 2560;"));
                k.line(format!("mad.lo.u32 {x}, {n}, 128, {col};"));
                k.line(format!("cvt.u64.u32 {gb}, {x};"));
                k.line(format!("add.u64 {ga}, {ga}, {gb};"));
                k.line(format!("add.u64 {ga}, {ga}, {b};"));
                k.line(format!("shl.b32 {x}, {tmp}, 4;"));
                k.line(format!("add.u32 {x}, {x}, {dst};"));
                k.line(format!("add.u32 {x}, {x}, {A_BYTES};"));
                k.line(format!("cp.async.cg.shared.global [{x}], [{ga}], 16;"));
            }
            k.line("cp.async.commit_group;");
        };
        k.line(format!("mov.u32 {issued}, 0;"));
        k.line(format!("setp.lt.u32 {pmore}, {issued}, {chunks};"));
        k.line(format!("@!{pmore} bra SKIP0;"));
        issue(&mut k, issued);
        k.line("bra NEXT0;");
        k.label("SKIP0").map_err(err)?;
        k.line("cp.async.commit_group;");
        k.label("NEXT0").map_err(err)?;
        // the prologue above issues one chunk; issue the rest of the ring's lead the same way inside the loop
        k.line(format!("mov.u32 {c}, 0;"));
        k.line(format!("mov.u32 {issued}, 1;"));
        k.label("LOOP").map_err(err)?;
        k.line(format!("setp.ge.u32 {pdone}, {c}, {chunks};"));
        k.line(format!("@{pdone} bra END;"));
        // keep STAGES - 1 chunks in flight: issue chunk c + STAGES - 1 (if any), then wait for chunk c
        k.line(format!("add.u32 {y}, {c}, {};", STAGES - 2));
        k.line(format!("setp.lt.u32 {pmore}, {y}, {chunks};"));
        k.line(format!("setp.lt.u32 {pdone}, {issued}, {y};"));
        k.label("TOPUP").map_err(err)?;
        k.line(format!("add.u32 {y}, {c}, {};", STAGES - 1));
        k.line(format!("setp.ge.u32 {pdone}, {issued}, {y};"));
        k.line(format!("@{pdone} bra TOPPED;"));
        k.line(format!("setp.lt.u32 {pmore}, {issued}, {chunks};"));
        k.line(format!("@!{pmore} bra TOPEMPTY;"));
        issue(&mut k, issued);
        k.line("bra TOPCNT;");
        k.label("TOPEMPTY").map_err(err)?;
        k.line("cp.async.commit_group;");
        k.label("TOPCNT").map_err(err)?;
        k.line(format!("add.u32 {issued}, {issued}, 1;"));
        k.line("bra TOPUP;");
        k.label("TOPPED").map_err(err)?;
        k.line(format!("cp.async.wait_group {};", STAGES - 2));
        k.line("bar.sync 0;");
        k.line(format!("rem.u32 {s}, {c}, {STAGES};"));
        k.line(format!("mad.lo.u32 {dst}, {s}, {STAGE_BYTES}, {DATA};"));
        k.line(format!("add.u32 {dst}, {dst}, {base};"));
        k.line(format!("mad.lo.u32 {x}, {tid}, 4, {dst};"));
        k.line(format!("ld.shared.u32 {y}, [{x}];"));
        k.line(format!("xor.b32 {acc}, {acc}, {y};"));
        k.line(format!("add.u32 {x}, {dst}, {A_BYTES};"));
        k.line(format!("mad.lo.u32 {x}, {tid}, 4, {x};"));
        k.line(format!("ld.shared.u32 {y}, [{x}];"));
        k.line(format!("xor.b32 {acc}, {acc}, {y};"));
        k.line("bar.sync 0;");
        k.line(format!("add.u32 {c}, {c}, 1;"));
        k.line("bra LOOP;");
        k.label("END").map_err(err)?;
        k.line(format!("mov.u32 {w}, %ctaid.y;"));
        k.line(format!("mov.u32 {x}, %ctaid.x;"));
        k.line(format!("mad.lo.u32 {w}, {w}, 4, {x};"));
        k.line(format!("mad.lo.u32 {w}, {w}, 128, {tid};"));
        k.line(format!("mad.wide.u32 {o}, {w}, 4, {out};"));
        k.line(format!("st.global.u32 [{o}], {acc};"));
        k.line("ret;");
        k.finish().map_err(err).map_err(Into::into)
    }

    pub fn main() -> R<()> {
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let (n, k_bytes, m) = (17408usize, 2560usize, 256usize);
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let a_host: Vec<u8> = (0..n * k_bytes).map(|_| (next() >> 33) as u8).collect();
        let b_host: Vec<u8> = (0..m * k_bytes).map(|_| (next() >> 33) as u8).collect();
        let a = card.alloc(a_host.len())?;
        a.write(&a_host)?;
        let b = card.alloc(b_host.len())?;
        b.write(&b_host)?;
        let blocks = 4 * (n / 128);
        let out = card.alloc(blocks * 128 * 4)?;
        let map_a = card.encode_tensor_map_2d(
            &a.view(0, a.len())?,
            k_bytes as u64,
            n as u64,
            k_bytes as u64,
            128,
            128,
            0,
        )?;
        let map_b = card.encode_tensor_map_2d(
            &b.view(0, b.len())?,
            k_bytes as u64,
            m as u64,
            k_bytes as u64,
            128,
            64,
            0,
        )?;
        let ta = card.alloc(128)?;
        ta.write(&map_a)?;
        let tb = card.alloc(128)?;
        tb.write(&map_b)?;
        let chunks = (k_bytes / 128) as u32;

        let tma = tma_kernel()?;
        let module = card.load_ptx(tma.image.text())?;
        let tma_fn = module.function("tma_copy_ring")?;
        let cp = cp_kernel()?;
        let module2 = card.load_ptx(cp.image.text())?;
        let cp_fn = module2.function("cp_async_copy_ring")?;
        let shared = DATA + STAGES * STAGE_BYTES;
        let grid = [4u32, (n / 128) as u32, 1];

        let expected = |slot_x: usize, slot_y: usize, tid: usize| -> u32 {
            // xor over chunks of word `tid` of the A stage and of the B stage
            let mut acc = 0u32;
            for c in 0..chunks as usize {
                let rows = |buf: &Vec<u8>, row0: usize, rowl: usize| -> u32 {
                    let off = (row0 + rowl) * k_bytes + c * 128 + (tid * 4) % 128;
                    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
                };
                // thread tid reads byte tid * 4 of the stage's A tile (row tid / 32, column 4 * (tid % 32)) and of the B tile
                acc ^= rows(&a_host, slot_y * 128, tid / 32);
                acc ^= rows(&b_host, slot_x * 64, tid / 32);
            }
            acc
        };

        let launch_tma = || {
            tma_fn.launch(
                grid,
                [160, 1, 1],
                shared,
                &[
                    Arg::Ptr(&ta),
                    Arg::Ptr(&tb),
                    Arg::Ptr(&out),
                    Arg::U32(chunks),
                ],
                None,
            )
        };
        out.fill(0)?;
        launch_tma()?;
        card.synchronize()?;
        let mut host = vec![0u8; blocks * 128 * 4];
        out.read(&mut host)?;
        let mut wrong = 0;
        for (slot_y, slot_x) in [(0usize, 0usize), (5, 2), (100, 3), (135, 1)] {
            for tid in [0usize, 1, 31, 32, 77, 127] {
                let w = (slot_y * 4 + slot_x) * 128 + tid;
                let got = u32::from_le_bytes(host[w * 4..w * 4 + 4].try_into().unwrap());
                if got != expected(slot_x, slot_y, tid) {
                    wrong += 1;
                }
            }
        }
        println!("TMA bytes against the source: {wrong} of 24 sampled words differ");
        let time =
            |f: &dyn Fn() -> Result<(), tenta_backend_nvidia::driver::DriverError>| -> R<f64> {
                f()?;
                card.synchronize()?;
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let start = Instant::now();
                    for _ in 0..20 {
                        f()?;
                    }
                    card.synchronize()?;
                    best = best.min(start.elapsed().as_secs_f64() / 20.0);
                }
                Ok(best * 1e6)
            };
        let bytes = blocks as f64 * f64::from(chunks) * f64::from(STAGE_BYTES);
        let t_tma = time(&launch_tma)?;
        println!(
            "TMA ring: {t_tma:.1} us ({:.0} GB/s into shared memory)",
            bytes / t_tma / 1e3
        );
        let launch_cp = || {
            cp_fn.launch(
                grid,
                [128, 1, 1],
                shared,
                &[Arg::Ptr(&a), Arg::Ptr(&b), Arg::Ptr(&out), Arg::U32(chunks)],
                None,
            )
        };
        out.fill(0)?;
        launch_cp()?;
        card.synchronize()?;
        out.read(&mut host)?;
        let mut wrong_cp = 0;
        for (slot_y, slot_x) in [(0usize, 0usize), (5, 2), (100, 3), (135, 1)] {
            for tid in [0usize, 1, 31, 32, 77, 127] {
                let w = (slot_y * 4 + slot_x) * 128 + tid;
                let got = u32::from_le_bytes(host[w * 4..w * 4 + 4].try_into().unwrap());
                if got != expected(slot_x, slot_y, tid) {
                    wrong_cp += 1;
                }
            }
        }
        println!("cp.async bytes against the source: {wrong_cp} of 24 sampled words differ");
        let t_cp = time(&launch_cp)?;
        println!(
            "cp.async ring: {t_cp:.1} us ({:.0} GB/s into shared memory)",
            bytes / t_cp / 1e3
        );
        Ok(())
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    real::main()
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {}
