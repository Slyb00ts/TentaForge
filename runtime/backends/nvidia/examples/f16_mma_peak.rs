// =============================================================================
// File: f16_mma_peak.rs
// Description: The sustained throughput of `mma.m16n8k16` (f16 inputs, f32 accumulate) with register operands and no
//              memory traffic: the ceiling any f16 product on the matrix unit can reach on this card at its clocks.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo run --release -p tenta-backend-nvidia --example f16_mma_peak
// =============================================================================

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_nvidia::driver::{Arg, Driver, ModuleMap};
    use tenta_backend_nvidia::emitter::{EmitError, KernelBuilder, RegClass};
    use tenta_backend_nvidia::kernel::{ArgKind, LaunchConfig, Target};

    let e = |x: EmitError| format!("{x:?}");
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let target = if card.info().compute_capability.0 == 12 {
        Target::Sm121a
    } else {
        Target::Sm86
    };
    let mut k = KernelBuilder::new(target, "f16_mma_peak").map_err(e)?;
    k.exact_block([256, 1, 1]).map_err(e)?;
    k.param("out", ArgKind::Ptr).map_err(e)?;
    k.param("iterations", ArgKind::U32).map_err(e)?;
    let out = k.ld_param("out").map_err(e)?;
    let iterations = k.ld_param("iterations").map_err(e)?;
    let acc: Vec<_> = (0..8)
        .map(|_| std::array::from_fn::<_, 4, _>(|_| k.reg(RegClass::F32)))
        .collect();
    for reg in acc.iter().flatten() {
        k.line(format!("mov.b32 {reg}, 0f00000000;"));
    }
    let a: [_; 4] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let b: [_; 2] = std::array::from_fn(|_| k.reg(RegClass::B32));
    for reg in a.iter().chain(&b) {
        k.line(format!("mov.b32 {reg}, 0x30003000;"));
    }
    let (count, more) = (k.reg(RegClass::B32), k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {count}, 0;"));
    k.label("TOP").map_err(e)?;
    for c in &acc {
        k.mma_f16_m16n8k16_to(*c, a, b, *c).map_err(e)?;
    }
    k.line(format!("add.u32 {count}, {count}, 1;"));
    k.line(format!("setp.lt.u32 {more}, {count}, {iterations};"));
    k.line(format!("@{more} bra TOP;"));
    let sum = k.reg(RegClass::F32);
    k.line(format!("mov.b32 {sum}, 0f00000000;"));
    for reg in acc.iter().flatten() {
        k.line(format!("add.rn.f32 {sum}, {sum}, {reg};"));
    }
    let (tid, addr) = (k.reg(RegClass::B32), k.reg(RegClass::B64));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mad.wide.u32 {addr}, {tid}, 4, {out};"));
    k.line(format!("st.global.f32 [{addr}], {sum};"));
    k.line("ret;");
    let kernel = k.finish().map_err(e)?;

    let multiprocessors = card.info().multiprocessors;
    let function = ModuleMap::new().load(&card, &kernel.descriptor, &kernel.image)?;
    let out = card.alloc(1024)?;
    let iterations = 20_000u32;
    for per_multiprocessor in [1u32, 2, 3] {
        let blocks = multiprocessors * per_multiprocessor;
        let config = LaunchConfig {
            grid: [blocks, 1, 1],
            block: [256, 1, 1],
            dynamic_shared_bytes: 0,
        };
        function.launch(&config, &[Arg::Ptr(&out), Arg::U32(1000)], None)?;
        card.synchronize()?;
        let start = Instant::now();
        function.launch(&config, &[Arg::Ptr(&out), Arg::U32(iterations)], None)?;
        card.synchronize()?;
        let seconds = start.elapsed().as_secs_f64();
        // 4096 flop an instruction, 8 warps a block, 8 instructions an iteration
        let flop = 4096.0 * 8.0 * 8.0 * f64::from(iterations) * f64::from(blocks);
        println!(
            "{per_multiprocessor} block(s) of 8 warps a multiprocessor: {:.1} TFLOP/s",
            flop / seconds / 1e12
        );
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
