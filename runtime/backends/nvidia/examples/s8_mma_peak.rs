// =============================================================================
// File: s8_mma_peak.rs
// Description: Diagnostic: the throughput of the integer `mma.sync.m16n8k32.s8` alone (independent accumulators, register
//              operands, no memory traffic) on the card, to bound what a W4A4 product kernel of the sm_86 profile can
//              reach.
// Example: cargo run --release -p tenta-backend-nvidia --example s8_mma_peak
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run().map_err(|e| e.into())
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn run() -> Result<(), String> {
    use std::time::Instant;
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::{KernelBuilder, RegClass},
        kernel::{ArgKind, Target},
    };
    let m = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
    let d = |x: tenta_backend_nvidia::driver::DriverError| format!("{x:?}");
    let driver = Driver::load().map_err(d)?;
    let card = driver.open(0).map_err(d)?;
    let sms = card.info().multiprocessors;
    for chains in [4usize, 8, 12, 16] {
        let mut k =
            KernelBuilder::new(Target::Sm86, &format!("s8_mma_peak_{chains}")).map_err(m)?;
        k.exact_block([256, 1, 1]).map_err(m)?;
        k.param("out", ArgKind::Ptr).map_err(m)?;
        k.param("iterations", ArgKind::U32).map_err(m)?;
        let out = k.ld_param("out").map_err(m)?;
        let iterations = k.ld_param("iterations").map_err(m)?;
        let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
        let a = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
        let b = [r(&mut k), r(&mut k)];
        let tid = r(&mut k);
        k.line(format!("mov.u32 {tid}, %tid.x;"));
        for (i, reg) in a.iter().chain(b.iter()).enumerate() {
            k.line(format!(
                "add.u32 {reg}, {tid}, {};",
                0x01010101u32 * (i as u32 + 1)
            ));
        }
        let accs: Vec<[tenta_backend_nvidia::emitter::Reg; 4]> = (0..chains)
            .map(|_| [r(&mut k), r(&mut k), r(&mut k), r(&mut k)])
            .collect();
        for acc in &accs {
            for reg in acc {
                k.line(format!("mov.b32 {reg}, 0;"));
            }
        }
        let i = r(&mut k);
        let more = k.reg(RegClass::Pred);
        k.line(format!("mov.u32 {i}, 0;"));
        k.label("LOOP").map_err(m)?;
        for acc in &accs {
            k.mma_s8_m16n8k32_to(*acc, a, b, *acc).map_err(m)?;
        }
        k.line(format!("add.u32 {i}, {i}, 1;"));
        k.line(format!("setp.lt.u32 {more}, {i}, {iterations};"));
        k.line(format!("@{more} bra LOOP;"));
        let sum = r(&mut k);
        k.line(format!("mov.b32 {sum}, 0;"));
        for acc in &accs {
            for reg in acc {
                k.line(format!("xor.b32 {sum}, {sum}, {reg};"));
            }
        }
        let addr = k.reg(RegClass::B64);
        k.line(format!("mul.wide.u32 {addr}, {tid}, 4;"));
        k.line(format!("add.u64 {addr}, {addr}, {out};"));
        k.line(format!("st.global.u32 [{addr}], {sum};"));
        k.line("ret;");
        let kernel = k.finish().map_err(m)?;
        let module = card.load_ptx(kernel.image.text()).map_err(d)?;
        let function = module.function(&kernel.descriptor.name).map_err(d)?;
        let buffer = card.alloc(256 * 4).map_err(d)?;
        let iterations = 20_000u32;
        let blocks = sms * 4;
        let launch = || {
            function.launch(
                [blocks, 1, 1],
                [256, 1, 1],
                0,
                &[Arg::Ptr(&buffer), Arg::U32(iterations)],
                None,
            )
        };
        launch().map_err(d)?;
        card.synchronize().map_err(d)?;
        let started = Instant::now();
        launch().map_err(d)?;
        card.synchronize().map_err(d)?;
        let seconds = started.elapsed().as_secs_f64();
        // a warp-wide mma.m16n8k32 is 16 x 8 x 32 multiply-adds = 8192 operations
        let ops = f64::from(blocks) * 8.0 * f64::from(iterations) * chains as f64 * 8192.0;
        println!(
            "{chains} independent accumulators a warp, {sms} multiprocessors: {:.0} TOPS",
            ops / seconds / 1e12
        );
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {}
