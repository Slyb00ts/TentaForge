// =============================================================================
// File: arch_numerics_probe.rs
// Description: What the matrix unit and `ex2.approx.ftz` of the card compute, as bit patterns: eight `mma.m16n8k16` f16
//              cases whose f32 result shows how the sixteen products and the accumulator are added, a stream of 4096
//              tiles of random operands (an FNV hash of the results) and a sweep of `ex2.approx.ftz` over 2^21
//              arguments (an FNV hash). Two tiny kernels from our own emitter; no model, no side effect.
//              Finding (RTX 3090 at PCI 82:00.0, sm_86, against the GB10, sm_121a; the same output on a second 3090): `ex2.approx.ftz` is identical (fnv
//              642d5509602502b9 on both). The `mma` is not. The 3090 adds the k = 16 products as two groups of eight, each
//              group (with the running accumulator) added with truncation; the GB10 adds all sixteen products and the
//              accumulator as one truncating group (2^24 + 15 ones = 2^24 + 14 there). The 3090's cases (the first shows
//              two groups: 2^24 and seven ones truncate to +6, and the other seven ones to +6 again):
//                  2^24 first, 14 ones, a zero           2^24 + 12
//                  2^24 first, 15 ones                   2^24 + 14   (two groups: +6 and +8)
//                  15 ones, 2^24 last                    2^24 + 14
//                  2^24 at k = 8, 15 ones                2^24 + 14   (+8, then 2^24 and 7 ones truncated to +6)
//                  accumulator 2^24, 16 ones             2^24 + 16   (+8 and +8)
//              The stream hash is cb16780f1bf54a9d on the 3090 and bb2a4ce96d1a5a35 on the GB10. Any kernel built on
//              `mma` (the flash attention, the K-quant and MXFP4 products) therefore gives different bits on the two
//              architectures, and the same bits only among the cards of one: the golden digests are per architecture
//              (`evidence/TF-P02-104/solo-digests-sm86.txt`).
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo run --release -p tenta-backend-nvidia --example arch_numerics_probe
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::driver::{Arg, Driver, ModuleMap};
    use tenta_backend_nvidia::emitter::{EmitError, KernelBuilder, RegClass};
    use tenta_backend_nvidia::kernel::{ArgKind, LaunchConfig, Target};
    let e = |x: EmitError| format!("{x:?}");
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let target = match card.info().compute_capability {
        (12, _) => Target::Sm121a,
        (8, 9) => Target::Sm89,
        _ => Target::Sm86,
    };
    println!("compute capability {:?}", card.info().compute_capability);
    // mma probe kernel: one warp a tile, fragments straight from memory
    let mut k = KernelBuilder::new(target, "mma_probe").map_err(e)?;
    k.exact_block([32, 1, 1]).map_err(e)?;
    for name in ["a", "b", "c", "d"] {
        k.param(name, ArgKind::Ptr).map_err(e)?;
    }
    let (pa, pb, pc, pd) = (
        k.ld_param("a").map_err(e)?,
        k.ld_param("b").map_err(e)?,
        k.ld_param("c").map_err(e)?,
        k.ld_param("d").map_err(e)?,
    );
    let (tid, blk, idx) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let addr = k.reg(RegClass::B64);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {blk}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {blk}, 32, {tid};"));
    let a: [_; 4] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let b: [_; 2] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let c: [_; 4] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let d: [_; 4] = std::array::from_fn(|_| k.reg(RegClass::F32));
    for (ptr, regs, kind) in [
        (pa, &a[..], "b32"),
        (pb, &b[..], "b32"),
        (pc, &c[..], "f32"),
    ] {
        k.line(format!(
            "mad.wide.u32 {addr}, {idx}, {}, {ptr};",
            4 * regs.len()
        ));
        for (i, reg) in regs.iter().enumerate() {
            k.line(format!("ld.global.{kind} {reg}, [{addr}+{}];", 4 * i));
        }
    }
    k.mma_f16_m16n8k16_to(d, a, b, c).map_err(e)?;
    k.line(format!("mad.wide.u32 {addr}, {idx}, 16, {pd};"));
    for (i, reg) in d.iter().enumerate() {
        k.line(format!("st.global.f32 [{addr}+{}], {reg};", 4 * i));
    }
    k.line("ret;");
    let mma_kernel = k.finish().map_err(e)?;
    let mma = ModuleMap::new().load(&card, &mma_kernel.descriptor, &mma_kernel.image)?;
    // ex2 probe kernel
    let mut k = KernelBuilder::new(target, "ex2_probe").map_err(e)?;
    k.exact_block([256, 1, 1]).map_err(e)?;
    k.param("x", ArgKind::Ptr).map_err(e)?;
    k.param("y", ArgKind::Ptr).map_err(e)?;
    let (px, py) = (k.ld_param("x").map_err(e)?, k.ld_param("y").map_err(e)?);
    let (tid, blk, idx) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let (addr, v) = (k.reg(RegClass::B64), k.reg(RegClass::F32));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {blk}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {blk}, 256, {tid};"));
    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {px};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line(format!("ex2.approx.ftz.f32 {v}, {v};"));
    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {py};"));
    k.line(format!("st.global.f32 [{addr}], {v};"));
    k.line("ret;");
    let ex2_kernel = k.finish().map_err(e)?;
    let ex2 = ModuleMap::new().load(&card, &ex2_kernel.descriptor, &ex2_kernel.image)?;
    let fnv = |bytes: &[u8]| {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &x in bytes {
            h = (h ^ u64::from(x)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    };
    let f16_bits = tenta_backend_nvidia::emitter::kernels::attention::f32_to_f16_bits;
    let words = |v: &[u32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    let floats = |v: &[f32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    let read_f32 = |buf: &tenta_backend_nvidia::driver::DeviceBuffer,
                    n: usize|
     -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let mut bytes = vec![0u8; 4 * n];
        buf.read(&mut bytes)?;
        Ok((0..n)
            .map(|i| {
                f32::from_le_bytes([
                    bytes[4 * i],
                    bytes[4 * i + 1],
                    bytes[4 * i + 2],
                    bytes[4 * i + 3],
                ])
            })
            .collect())
    };
    // Fragment registers of A (16x16 row major), B (16x8, b[k][j]) and C (16x8) for lane l.
    let pack = |lo: f32, hi: f32| u32::from(f16_bits(lo)) | (u32::from(f16_bits(hi)) << 16);
    let fragments = |am: &[[f32; 16]; 16], bm: &[[f32; 8]; 16], cm: &[[f32; 8]; 16]| {
        let (mut fa, mut fb, mut fc) = (Vec::new(), Vec::new(), Vec::new());
        for lane in 0..32usize {
            let (g, t) = (lane / 4, lane % 4);
            fa.extend([
                pack(am[g][2 * t], am[g][2 * t + 1]),
                pack(am[g + 8][2 * t], am[g + 8][2 * t + 1]),
                pack(am[g][2 * t + 8], am[g][2 * t + 9]),
                pack(am[g + 8][2 * t + 8], am[g + 8][2 * t + 9]),
            ]);
            fb.extend([
                pack(bm[2 * t][g], bm[2 * t + 1][g]),
                pack(bm[2 * t + 8][g], bm[2 * t + 9][g]),
            ]);
            fc.extend([
                cm[g][2 * t],
                cm[g][2 * t + 1],
                cm[g + 8][2 * t],
                cm[g + 8][2 * t + 1],
            ]);
        }
        (fa, fb, fc)
    };
    let run = |fa: &[u32],
               fb: &[u32],
               fc: &[f32],
               warps: usize|
     -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let (da, db, dc, dd) = (
            card.alloc(4 * fa.len())?,
            card.alloc(4 * fb.len())?,
            card.alloc(4 * fc.len())?,
            card.alloc(4 * fc.len())?,
        );
        da.write(&words(fa))?;
        db.write(&words(fb))?;
        dc.write(&floats(fc))?;
        mma.launch(
            &LaunchConfig {
                grid: [warps as u32, 1, 1],
                block: [32, 1, 1],
                dynamic_shared_bytes: 0,
            },
            &[Arg::Ptr(&da), Arg::Ptr(&db), Arg::Ptr(&dc), Arg::Ptr(&dd)],
            None,
        )?;
        card.synchronize()?;
        read_f32(&dd, fc.len())
    };
    // crafted accumulation cases: row 0 of A against column 0 of B -> tile (0,0) = lane 0's first result
    let big = 4096.0f32; // 4096*4096 = 2^24
    let case = |products: [f32; 16], c00: f32| -> Result<f32, Box<dyn std::error::Error>> {
        let (mut am, mut bm, mut cm) = ([[0f32; 16]; 16], [[0f32; 8]; 16], [[0f32; 8]; 16]);
        for kk in 0..16 {
            if products[kk] == 2f32.powi(24) {
                am[0][kk] = big;
                bm[kk][0] = big;
            } else {
                am[0][kk] = products[kk];
                bm[kk][0] = 1.0;
            }
        }
        cm[0][0] = c00;
        let (fa, fb, fc) = fragments(&am, &bm, &cm);
        Ok(run(&fa, &fb, &fc, 1)?[0])
    };
    let g = 2f32.powi(24);
    let mut ones = [1f32; 16];
    let mut results = Vec::new();
    ones[0] = g;
    ones[15] = 0.0;
    results.push(("2^24 first, 14 ones, a zero", case(ones, 0.0)?));
    ones[15] = 1.0;
    results.push(("2^24 first, 15 ones", case(ones, 0.0)?));
    let mut last = [1f32; 16];
    last[15] = g;
    results.push(("15 ones, 2^24 last", case(last, 0.0)?));
    let mut mid = [1f32; 16];
    mid[8] = g;
    results.push(("2^24 at k=8, 15 ones", case(mid, 0.0)?));
    results.push(("accumulator 2^24, 16 ones", case([1f32; 16], g)?));
    let mut quarter = [0.25f32; 16];
    quarter[0] = g;
    results.push(("2^24 first, 15 quarters", case(quarter, 0.0)?));
    let mut tiny = [2f32.powi(-9); 16];
    tiny[0] = 1.0;
    results.push((
        "1.0 first, 15 x 2^-9 (24-bit alignment edge)",
        case(tiny, 0.0)?,
    ));
    let mut tiny2 = [2f32.powi(-12); 16];
    tiny2[0] = 1.0;
    results.push(("1.0 first, 15 x 2^-12", case(tiny2, 0.0)?));
    for (name, value) in &results {
        println!("mma case {name}: {value:.1} bits {:#010x}", value.to_bits());
    }
    // fixed pseudo-random stream: many tiles
    let warps = 4096usize;
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let half = |next: &mut dyn FnMut() -> u64| -> f32 {
        let r = next();
        let magnitude =
            f32::from_bits((((r >> 8) as u32) & 0x007f_ffff) | ((100 + (r as u32 & 15)) << 23));
        if r >> 63 == 0 { magnitude } else { -magnitude }
    };
    let (mut fa, mut fb, mut fc) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..warps {
        let (mut am, mut bm, mut cm) = ([[0f32; 16]; 16], [[0f32; 8]; 16], [[0f32; 8]; 16]);
        for row in &mut am {
            for v in row {
                *v = half(&mut next);
            }
        }
        for row in &mut bm {
            for v in row {
                *v = half(&mut next);
            }
        }
        for row in &mut cm {
            for v in row {
                *v = half(&mut next) * 8.0;
            }
        }
        let (a1, b1, c1) = fragments(&am, &bm, &cm);
        fa.extend(a1);
        fb.extend(b1);
        fc.extend(c1);
    }
    let out = run(&fa, &fb, &fc, warps)?;
    println!("mma stream {warps} tiles: fnv {:016x}", fnv(&floats(&out)));
    // exp2 over a fixed sweep in [-40, 0]
    let n = 1usize << 21;
    let xs: Vec<f32> = (0..n).map(|i| -(i as f32) * (40.0 / n as f32)).collect();
    let (dx, dy) = (card.alloc(4 * n)?, card.alloc(4 * n)?);
    dx.write(&floats(&xs))?;
    ex2.launch(
        &LaunchConfig {
            grid: [(n / 256) as u32, 1, 1],
            block: [256, 1, 1],
            dynamic_shared_bytes: 0,
        },
        &[Arg::Ptr(&dx), Arg::Ptr(&dy)],
        None,
    )?;
    card.synchronize()?;
    let ys = read_f32(&dy, n)?;
    let (mut off, mut max_ulp) = (0usize, 0i64);
    for (x, y) in xs.iter().zip(&ys) {
        let exact = (f64::from(*x)).exp2() as f32;
        let ulp = i64::from(y.to_bits()) - i64::from(exact.to_bits());
        if ulp != 0 {
            off += 1;
        }
        max_ulp = max_ulp.max(ulp.abs());
    }
    println!(
        "ex2.approx.ftz sweep {n}: fnv {:016x}; differs from the f64 exp2 rounded to f32 at {off} arguments, at most {max_ulp} ulp",
        fnv(&floats(&ys))
    );
    Ok(())
}
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {}
