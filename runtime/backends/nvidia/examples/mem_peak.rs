// =============================================================================
// File: mem_peak.rs
// Description: Diagnostic: the read bandwidth of the card's memory with a plain coalesced 16-byte-per-lane stream, and with
//              the weight-product access pattern (a warp reads 16 rows of 32 bytes a step), to bound the decode product.
// Example: cargo run --release -p tenta-backend-nvidia --example mem_peak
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
        let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
        let mut k = KernelBuilder::new(Target::Sm121a, "stream_read").map_err(e)?;
        k.exact_block([256, 1, 1]).map_err(e)?;
        k.param("src", ArgKind::Ptr).map_err(e)?;
        k.param("out", ArgKind::Ptr).map_err(e)?;
        k.param("chunks", ArgKind::U32).map_err(e)?;
        let (src, out, chunks) = (
            k.ld_param("src").map_err(e)?,
            k.ld_param("out").map_err(e)?,
            k.ld_param("chunks").map_err(e)?,
        );
        let (tid, bid, i, acc, v0, v1, v2, v3) = (
            k.reg(RegClass::B32),
            k.reg(RegClass::B32),
            k.reg(RegClass::B32),
            k.reg(RegClass::B32),
            k.reg(RegClass::B32),
            k.reg(RegClass::B32),
            k.reg(RegClass::B32),
            k.reg(RegClass::B32),
        );
        let (p, o) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
        let again = k.reg(RegClass::Pred);
        k.line(format!("mov.u32 {tid}, %tid.x;"));
        k.line(format!("mov.u32 {bid}, %ctaid.x;"));
        // block b reads `chunks` consecutive 4 KiB tiles starting at b * chunks * 4096; lane reads 16 B a 4 KiB tile
        k.line(format!("mul.lo.u32 {i}, {bid}, {chunks};"));
        k.line(format!("mad.wide.u32 {p}, {i}, 4096, {src};"));
        k.line(format!("mad.wide.u32 {o}, {tid}, 16, {p};"));
        k.line(format!("mov.u32 {acc}, 0;"));
        k.line(format!("mov.u32 {i}, {chunks};"));
        k.label("L").map_err(e)?;
        k.line(format!(
            "ld.global.nc.v4.u32 {{{v0},{v1},{v2},{v3}}}, [{o}];"
        ));
        k.line(format!("xor.b32 {acc}, {acc}, {v0};"));
        k.line(format!("xor.b32 {acc}, {acc}, {v1};"));
        k.line(format!("xor.b32 {acc}, {acc}, {v2};"));
        k.line(format!("xor.b32 {acc}, {acc}, {v3};"));
        k.line(format!("add.u64 {o}, {o}, 4096;"));
        k.line(format!("sub.u32 {i}, {i}, 1;"));
        k.line(format!("setp.ne.u32 {again}, {i}, 0;"));
        k.line(format!("@{again} bra L;"));
        k.line(format!("mad.wide.u32 {o}, {tid}, 4, {out};"));
        k.line(format!("st.global.u32 [{o}], {acc};"));
        k.line("ret;");
        let kernel = k.finish().map_err(e)?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let module = card.load_ptx(kernel.image.text())?;
        let f = module.function(&kernel.descriptor.name)?;
        let bytes: usize = 1 << 30;
        let src = card.alloc(bytes)?;
        src.fill(1)?;
        let out = card.alloc(4096)?;
        for blocks in [96u32, 384, 1536, 6144] {
            let chunks = (bytes / 4096) as u32 / blocks;
            let touched = f64::from(blocks) * f64::from(chunks) * 4096.0;
            f.launch(
                [blocks, 1, 1],
                [256, 1, 1],
                0,
                &[Arg::Ptr(&src), Arg::Ptr(&out), Arg::U32(chunks)],
                None,
            )?;
            card.synchronize()?;
            let started = Instant::now();
            for _ in 0..5 {
                f.launch(
                    [blocks, 1, 1],
                    [256, 1, 1],
                    0,
                    &[Arg::Ptr(&src), Arg::Ptr(&out), Arg::U32(chunks)],
                    None,
                )?;
            }
            card.synchronize()?;
            let s = started.elapsed().as_secs_f64() / 5.0;
            println!("{blocks} blocks: {:.0} GB/s", touched / s / 1e9);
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
