// =============================================================================
// File: decode_flash_e4m3_check.rs
// Description: The one-row tensor-core decode attention over an E4M3 pool (`paged_flash_decode_split_e4m3`) against the
//              same kernel over the f16 pool the codes mean (every code times its layer's static scale, exact): the
//              scales are powers of two, so the folds of decision A of 2026-12-17 are one and the outputs must agree bit
//              for bit (the staging is the only difference), and the time of each
//              over one paged pool at several lengths. Diagnostic harness.
// Example: cargo run --release -p tenta-backend-nvidia --example decode_flash_e4m3_check -- [--q-heads 24] [--kv-heads 4] [--head-dim 256] [--rows 1] [--split 256]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::chunks_exact_to_as_chunks
)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    // the planes' static scales: powers of two of a release's declared order (0.004 and 0.003), so each is its own power
    // of two and its fold is one
    const K_SCALE: f32 = 1.0 / 256.0;
    const V_SCALE: f32 = 1.0 / 128.0;
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::{
            kv_e4m3::{e4m3_decode_bits, kv_code},
            paged_flash_decode::{
                paged_flash_decode_launch_config, paged_flash_decode_split_e4m3,
                paged_flash_decode_split_f16,
            },
            paged_flash_split::{
                paged_flash_combine_f32, paged_flash_combine_launch_config, split_workspace_floats,
            },
        },
        kernel::Target,
    };
    let args: Vec<String> = std::env::args().collect();
    let value = |name: &str| args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone());
    let number = |name: &str, default: usize| value(name).map_or(default, |v| v.parse().unwrap());
    let q_heads = number("--q-heads", 24);
    let kv_heads = number("--kv-heads", 4);
    let d = number("--head-dim", 256);
    let rows = number("--rows", 1);
    let split_size = number("--split", 256) as u32;
    let t = match value("--target").as_deref() {
        Some("sm121a") => Target::Sm121a,
        _ => Target::Sm86,
    };
    struct Rng(u64);
    impl Rng {
        fn f32(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }
    fn half(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let man = bits & 0x7f_ffff;
        if exp >= 31 {
            return sign | 0x7c00;
        }
        if exp <= 0 {
            // a subnormal half: the significand shifted down, rounded to nearest even
            let shift = (14 - exp) as u32;
            if shift > 24 {
                return sign;
            }
            let m = man | 0x80_0000;
            let mut h = m >> shift;
            let rem = m & ((1u32 << shift) - 1);
            let halfway = 1u32 << (shift - 1);
            if rem > halfway || (rem == halfway && (h & 1) == 1) {
                h += 1;
            }
            return sign | h as u16;
        }
        let mut h = (exp as u32) << 10 | (man >> 13);
        let rem = man & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
            h += 1;
        }
        sign | h as u16
    }
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let load =
        |k: tenta_backend_nvidia::emitter::PtxKernel| -> Result<_, Box<dyn std::error::Error>> {
            let module = card.load_ptx(k.image.text())?;
            let f = module.function(&k.descriptor.name)?;
            Ok((module, f))
        };
    let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
    let (_a, flash16) = load(
        paged_flash_decode_split_f16(
            t,
            d as u32,
            tenta_backend_nvidia::emitter::kernels::paged_flash::AttentionAccumulate::F32,
        )
        .map_err(e)?,
    )?;
    let (_b, flash8) = load(
        paged_flash_decode_split_e4m3(
            t,
            d as u32,
            tenta_backend_nvidia::emitter::kernels::paged_flash::AttentionAccumulate::F32,
        )
        .map_err(e)?,
    )?;
    let (_c, combine) = load(
        paged_flash_combine_f32(
            t,
            d as u32,
            tenta_backend_nvidia::emitter::kernels::paged_flash::AttentionAccumulate::F32,
        )
        .map_err(e)?,
    )?;
    let bp = 16usize;
    let up = |bytes: &[u8]| -> Result<_, Box<dyn std::error::Error>> {
        let b = card.alloc(bytes.len().max(16))?;
        b.write(bytes)?;
        Ok(b)
    };
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let scale = 1.0 / (d as f32).sqrt();
    for positions in [2048usize, 8192, 32768, 131_072] {
        let max_blocks = positions / bp;
        // sixteen distinct blocks of rows, repeated (K and V from different ones); a row is d codes under the plane's
        // static scale
        let rows_per_block = kv_heads * bp;
        let make = |rng: &mut Rng, s: f32| -> (Vec<u8>, Vec<u16>) {
            let mut codes = Vec::new();
            let mut halves = Vec::new();
            for _ in 0..rows_per_block {
                let c: Vec<u8> = (0..d).map(|_| kv_code(rng.f32() * 1.5, s)).collect();
                halves.extend(
                    c.iter()
                        .map(|&b| half(e4m3_decode_bits(b).unwrap_or(0.0) * s)),
                );
                codes.extend_from_slice(&c);
            }
            (codes, halves)
        };
        let k_blocks: Vec<_> = (0..16).map(|_| make(&mut rng, K_SCALE)).collect();
        let v_blocks: Vec<_> = (0..16).map(|_| make(&mut rng, V_SCALE)).collect();
        let build = |blocks: &[(Vec<u8>, Vec<u16>)]| -> (Vec<u8>, Vec<u8>) {
            let mut c = Vec::new();
            let mut h = Vec::new();
            for b in 0..max_blocks {
                let (codes, halves) = &blocks[b % 16];
                c.extend_from_slice(codes);
                h.extend(halves.iter().flat_map(|x| x.to_le_bytes()));
            }
            (c, h)
        };
        let (k8, k16) = build(&k_blocks);
        let (v8, v16) = build(&v_blocks);
        let (k8d, v8d, k16d, v16d) = (up(&k8)?, up(&v8)?, up(&k16)?, up(&v16)?);
        let table: Vec<u8> = (0..rows)
            .flat_map(|_| (0..max_blocks as u32).flat_map(u32::to_le_bytes))
            .collect();
        let lens: Vec<u8> = (0..rows)
            .flat_map(|i| ((positions - i * 37).max(17) as u32).to_le_bytes())
            .collect();
        let (td, ld) = (up(&table)?, up(&lens)?);
        let q: Vec<f32> = (0..rows * q_heads * d).map(|_| rng.f32() * 2.0).collect();
        let qd = up(&q.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let splits = (positions as u32).div_ceil(split_size);
        let floats = split_workspace_floats(
            rows,
            q_heads as u32,
            d as u32,
            splits,
            tenta_backend_nvidia::emitter::kernels::paged_flash::AttentionAccumulate::F32,
        ) * 4;
        let (work8, work16) = (card.alloc(floats)?, card.alloc(floats)?);
        let (out8, out16) = (
            card.alloc(rows * q_heads * d * 4)?,
            card.alloc(rows * q_heads * d * 4)?,
        );
        let dc = paged_flash_decode_launch_config(rows as u32, kv_heads as u32, splits)
            .ok_or("decode launch")?;
        let cc = paged_flash_combine_launch_config(rows as u32, q_heads as u32, d as u32)
            .ok_or("combine launch")?;
        let run = |function: &tenta_backend_nvidia::driver::Function,
                   k: &tenta_backend_nvidia::driver::DeviceBuffer,
                   v: &tenta_backend_nvidia::driver::DeviceBuffer,
                   work: &tenta_backend_nvidia::driver::DeviceBuffer,
                   out: &tenta_backend_nvidia::driver::DeviceBuffer,
                   codes: bool|
         -> Result<(), Box<dyn std::error::Error>> {
            let mut launch_args = vec![
                Arg::Ptr(&qd),
                Arg::Ptr(k),
                Arg::Ptr(v),
                Arg::Ptr(&td),
                Arg::Ptr(&ld),
                Arg::Ptr(work),
                Arg::U32(q_heads as u32),
                Arg::U32(kv_heads as u32),
                Arg::U32(max_blocks as u32),
                Arg::U32(1),
                Arg::U32(splits),
                Arg::U32(split_size),
                Arg::U32(0),
                Arg::U32(scale.to_bits()),
                Arg::U64(0),
                Arg::U64(0),
                Arg::U32(u32::MAX),
            ];
            if codes {
                launch_args.extend([Arg::U32(K_SCALE.to_bits()), Arg::U32(V_SCALE.to_bits())]);
            }
            function.launch(dc.grid, dc.block, 0, &launch_args, None)?;
            combine.launch(
                cc.grid,
                cc.block,
                0,
                &[
                    Arg::Ptr(work),
                    Arg::Ptr(&ld),
                    Arg::Ptr(out),
                    Arg::U32(q_heads as u32),
                    Arg::U32(splits),
                    Arg::U32(split_size),
                    Arg::U32(0),
                    Arg::U32(0),
                    Arg::U32(q_heads as u32),
                ],
                None,
            )?;
            Ok(())
        };
        run(&flash16, &k16d, &v16d, &work16, &out16, false)?;
        run(&flash8, &k8d, &v8d, &work8, &out8, true)?;
        card.synchronize()?;
        let time = |f: &dyn Fn() -> Result<(), Box<dyn std::error::Error>>| -> Result<f64, Box<dyn std::error::Error>> {
            let started = Instant::now();
            for _ in 0..30 {
                f()?;
            }
            card.synchronize()?;
            Ok(started.elapsed().as_secs_f64() / 30.0)
        };
        let t16 = time(&|| run(&flash16, &k16d, &v16d, &work16, &out16, false))?;
        let t8 = time(&|| run(&flash8, &k8d, &v8d, &work8, &out8, true))?;
        let read = |b: &tenta_backend_nvidia::driver::DeviceBuffer| -> Result<Vec<u32>, Box<dyn std::error::Error>> {
            let mut bytes = vec![0u8; rows * q_heads * d * 4];
            b.read(&mut bytes)?;
            Ok(bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        };
        let (a, b) = (read(&out16)?, read(&out8)?);
        let same = a == b;
        let finite = b.iter().all(|x| f32::from_bits(*x).is_finite());
        let bytes8 = (positions * kv_heads * d * 2) as f64;
        println!(
            "{rows} row(s) at {positions} positions: f16 pool {:.1} us, E4M3 pool {:.1} us ({:.2}x, {:.0} GB/s of codes); E4M3 equals the f16 kernel over the dequantised pool bit for bit: {same}; finite: {finite}",
            t16 * 1e6,
            t8 * 1e6,
            t16 / t8,
            bytes8 * rows as f64 / t8 / 1e9
        );
        if !same || !finite {
            return Err(format!(
                "{rows} row(s) at {positions} positions: same {same}, finite {finite}"
            )
            .into());
        }
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {}
