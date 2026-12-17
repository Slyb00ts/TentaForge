// =============================================================================
// File: paged_flash_e4m3_check.rs
// Description: The E4M3 paged flash prompt attention against the f16 one: a pool of random E4M3 codes (read under a static
//              key and value scale, the launch's last words) and the same pool decoded to f16 on the host (code value
//              times scale, rounded to nearest-even); both kernels must answer the same bits. Also the time of each.
// Example: cargo run --release -p tenta-backend-nvidia --features nvidia --example paged_flash_e4m3_check
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[allow(clippy::too_many_lines, clippy::chunks_exact_to_as_chunks)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::paged_flash::{
            paged_flash_launch_config, paged_flash_prompt_e4m3, paged_flash_prompt_f16,
        },
        kernel::Target,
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
    fn decode(code: u8) -> f32 {
        let sign = if code & 0x80 != 0 { -1.0 } else { 1.0 };
        let (e, m) = (i32::from((code >> 3) & 15), f32::from(code & 7));
        if e == 0 {
            sign * m / 512.0
        } else {
            sign * (1.0 + m / 8.0) * 2f32.powi(e - 7)
        }
    }
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let t = if std::env::args().any(|a| a == "sm121a") {
        Target::Sm121a
    } else {
        Target::Sm86
    };
    let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
    let wide = std::env::args().any(|a| a == "d256");
    let (q_heads, kv_heads, d, bp) = if wide {
        (24usize, 4usize, 256usize, 16usize)
    } else {
        (32usize, 8usize, 128usize, 16usize)
    };
    let positions = 2048usize;
    let max_blocks = positions / bp;
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let up = |bytes: &[u8]| -> Result<_, Box<dyn std::error::Error>> {
        let b = card.alloc(bytes.len().max(16))?;
        b.write(bytes)?;
        Ok(b)
    };
    let mut order: Vec<u32> = (0..max_blocks as u32).collect();
    for i in (1..order.len()).rev() {
        let j = (rng.f32().abs() * 1e6) as usize % (i + 1);
        order.swap(i, j);
    }
    let rows_total = max_blocks * kv_heads * bp;
    // powers of two: each scale is its own power of two and its fold is one (decision A of 2026-12-17)
    let scales = [0.5f32, 2.0f32];
    let mut pools_e4m3 = [Vec::new(), Vec::new()];
    let mut pools_f16 = [Vec::new(), Vec::new()];
    for which in 0..2 {
        let scale = scales[which];
        for _ in 0..rows_total {
            let mut codes = Vec::with_capacity(d);
            for _ in 0..d {
                let mut c = ((rng.f32() * 0.5 + 0.5) * 255.0) as u8;
                if c & 0x7f == 0x7f {
                    c ^= 1;
                }
                codes.push(c);
            }
            pools_e4m3[which].extend_from_slice(&codes);
            for c in codes {
                pools_f16[which].extend_from_slice(&half(decode(c) * scale).to_le_bytes());
            }
        }
    }
    let (_a, f16m) = {
        let k = paged_flash_prompt_f16(t, d as u32).map_err(e)?;
        let m = card.load_ptx(k.image.text())?;
        let f = m.function(&k.descriptor.name)?;
        (m, f)
    };
    let (_b, e4m3m) = {
        let k = paged_flash_prompt_e4m3(t, d as u32).map_err(e)?;
        let m = card.load_ptx(k.image.text())?;
        let f = m.function(&k.descriptor.name)?;
        (m, f)
    };
    println!(
        "registers: f16 {}, e4m3 {}",
        f16m.attributes()?.registers,
        e4m3m.attributes()?.registers
    );
    println!(
        "local bytes: f16 {}, e4m3 {}",
        f16m.attributes()?.local_bytes,
        e4m3m.attributes()?.local_bytes
    );
    let (k8, v8) = (up(&pools_e4m3[0])?, up(&pools_e4m3[1])?);
    let (k16, v16) = (up(&pools_f16[0])?, up(&pools_f16[1])?);
    let scale = 1.0 / (d as f32).sqrt();
    let run = |function: &tenta_backend_nvidia::driver::Function,
               kd: &_,
               vd: &_,
               p0: usize,
               rows: usize,
               q: &[f32],
               cache: &[f32]|
     -> Result<(Vec<f32>, f64), Box<dyn std::error::Error>> {
        let table: Vec<u8> = (0..rows)
            .flat_map(|_| order.iter().flat_map(|b| b.to_le_bytes()))
            .collect();
        let lens: Vec<u8> = (0..rows)
            .flat_map(|i| ((p0 + i + 1) as u32).to_le_bytes())
            .collect();
        let (td, ld) = (up(&table)?, up(&lens)?);
        let qd = up(&q.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let out = card.alloc(rows * q_heads * d * 4)?;
        let mut args = vec![
            Arg::Ptr(&qd),
            Arg::Ptr(kd),
            Arg::Ptr(vd),
            Arg::Ptr(&td),
            Arg::Ptr(&ld),
            Arg::Ptr(&out),
            Arg::U32(q_heads as u32),
            Arg::U32(kv_heads as u32),
            Arg::U32(max_blocks as u32),
            Arg::U32(rows as u32),
            Arg::U32(scale.to_bits()),
        ];
        args.extend(cache.iter().map(|s| Arg::U32(s.to_bits())));
        let cfg =
            paged_flash_launch_config(rows as u32, rows as u32, q_heads as u32).ok_or("launch")?;
        function.launch(cfg.grid, cfg.block, 0, &args, None)?;
        card.synchronize()?;
        let started = Instant::now();
        for _ in 0..20 {
            function.launch(cfg.grid, cfg.block, 0, &args, None)?;
        }
        card.synchronize()?;
        let each = started.elapsed().as_secs_f64() / 20.0;
        let mut bytes = vec![0u8; rows * q_heads * d * 4];
        out.read(&mut bytes)?;
        Ok((
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            each,
        ))
    };
    for p0 in [0usize, 256, 768, 1792] {
        let rows = 256usize;
        let q: Vec<f32> = (0..rows * q_heads * d).map(|_| rng.f32() * 2.0).collect();
        let (want, tf) = run(&f16m, &k16, &v16, p0, rows, &q, &[])?;
        let (got, te) = run(&e4m3m, &k8, &v8, p0, rows, &q, &scales)?;
        let same = got
            .iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        println!(
            "chunk of {rows} rows at position {p0}: f16 pool {:.1} us, e4m3 pool {:.1} us ({:.2}x), bits equal: {same}",
            tf * 1e6,
            te * 1e6,
            te / tf
        );
        if !same {
            return Err(
                format!("chunk of {rows} rows at position {p0}: e4m3 differs from f16").into(),
            );
        }
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {}
