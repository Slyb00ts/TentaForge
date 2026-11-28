// =============================================================================
// File: mma_peak.rs
// Description: Diagnostic: throughput of the block-scaled FP4 `mma` alone (independent accumulators, register
//              operands, no memory traffic) on the card, to bound what a product kernel can reach.
// Example: cargo run --release -p tenta-backend-nvidia --example mma_peak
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

    pub fn main() -> R<()> {
        let mut k = KernelBuilder::new(Target::Sm121a, "mma_peak").map_err(|e| format!("{e:?}"))?;
        k.exact_block([128, 1, 1]).map_err(|e| format!("{e:?}"))?;
        k.param("out", ArgKind::Ptr).map_err(|e| format!("{e:?}"))?;
        k.param("iters", ArgKind::U32)
            .map_err(|e| format!("{e:?}"))?;
        let out = k.ld_param("out").map_err(|e| format!("{e:?}"))?;
        let iters = k.ld_param("iters").map_err(|e| format!("{e:?}"))?;
        let a: Vec<_> = (0..4).map(|_| k.reg(RegClass::B32)).collect();
        let b: Vec<_> = (0..2).map(|_| k.reg(RegClass::B32)).collect();
        let (sa, sb) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
        let sel = k.reg(RegClass::B16);
        for (i, r) in a.iter().chain(&b).enumerate() {
            k.line(format!("mov.b32 {r}, {};", 0x1234_5678u32 + i as u32));
        }
        k.line(format!("mov.b32 {sa}, 0x7f7f7f7f;"));
        k.line(format!("mov.b32 {sb}, 0x7f7f7f7f;"));
        k.line(format!("mov.b16 {sel}, 0;"));
        let chains = 8;
        let acc: Vec<[_; 4]> = (0..chains)
            .map(|_| {
                [
                    k.reg(RegClass::F32),
                    k.reg(RegClass::F32),
                    k.reg(RegClass::F32),
                    k.reg(RegClass::F32),
                ]
            })
            .collect();
        for c in &acc {
            for r in c {
                k.line(format!("mov.b32 {r}, 0f00000000;"));
            }
        }
        let again = k.reg(RegClass::Pred);
        k.label("LOOP").map_err(|e| format!("{e:?}"))?;
        for c in &acc {
            k.mma_mxfp4_m16n8k64(*c, [a[0], a[1], a[2], a[3]], [b[0], b[1]], sa, sb, sel)
                .map_err(|e| format!("{e:?}"))?;
        }
        k.line(format!("sub.u32 {iters}, {iters}, 1;"));
        k.line(format!("setp.ne.u32 {again}, {iters}, 0;"));
        k.line(format!("@{again} bra LOOP;"));
        let (p, tid) = (k.reg(RegClass::B64), k.reg(RegClass::B32));
        k.line(format!("mov.u32 {tid}, %tid.x;"));
        k.line(format!("mad.wide.u32 {p}, {tid}, 4, {out};"));
        let total = k.reg(RegClass::F32);
        k.line(format!("mov.b32 {total}, 0f00000000;"));
        for c in &acc {
            k.line(format!("add.rn.f32 {total}, {total}, {};", c[0]));
        }
        k.line(format!("st.global.f32 [{p}], {total};"));
        k.line("ret;");
        let kernel = k.finish().map_err(|e| format!("{e:?}"))?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let module = card.load_ptx(kernel.image.text())?;
        let f = module.function(&kernel.descriptor.name)?;
        let out_buf = card.alloc(4096)?;
        for blocks in [48u32, 96, 192, 384] {
            let iters = 2000u32;
            let started = Instant::now();
            f.launch(
                [blocks, 1, 1],
                [128, 1, 1],
                0,
                &[Arg::Ptr(&out_buf), Arg::U32(iters)],
                None,
            )?;
            card.synchronize()?;
            let s = started.elapsed().as_secs_f64();
            let flops = f64::from(blocks) * 4.0 * f64::from(iters) * chains as f64 * 16384.0;
            println!("{blocks} blocks: {:.1} TFLOP/s", flops / s / 1e12);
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
