// =============================================================================
// File: encoder_flash_check.rs
// Description: Device check of `encoder_flash_attention_f16` against the f32 definition of `encoder_attention`: head
//              widths 64 and 128, causal, bidirectional and sliding radius, grouped key/value heads, lengths that do and do
//              not fill a tile; the largest difference relative to the largest output, and the time of a long input
//              against the simple kernel. `encoder_flash_attention_f16_half_out` is checked in every case to store the
//              `f32` kernel's output rounded to nearest even, bit for bit.
// Example: cargo run --release -p tenta-backend-nvidia --example encoder_flash_check
// =============================================================================

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments, clippy::chunks_exact_to_as_chunks)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// `value` rounded to the nearest `f16` (ties to even), as the bits.
    fn half_bits(value: f32) -> u16 {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let abs = bits & 0x7fff_ffff;
        if abs > 0x7f80_0000 {
            return sign | 0x7e00;
        }
        if abs >= 0x477f_f000 {
            return sign | 0x7c00;
        }
        if abs < 0x3300_0000 {
            return sign;
        }
        let exponent = (abs >> 23) as i32 - 127;
        let (quotient, remainder, halfway) = if exponent < -14 {
            let mantissa = (abs & 0x7f_ffff) | 0x80_0000;
            let shift = (-exponent - 1) as u32;
            (
                mantissa >> shift,
                mantissa & ((1 << shift) - 1),
                1u32 << (shift - 1),
            )
        } else {
            (
                (((exponent + 15) as u32) << 10) | ((abs & 0x7f_ffff) >> 13),
                abs & 0x1fff,
                0x1000,
            )
        };
        let up = remainder > halfway || (remainder == halfway && quotient & 1 == 1);
        sign | (quotient + u32::from(up)) as u16
    }
    use std::time::Instant;
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::{
            encoder_attention::{
                NO_RADIUS, encoder_attention_f32, encoder_attention_reference, launch_config,
            },
            encoder_flash::{
                convert_launch_config, encoder_flash_attention_f16,
                encoder_flash_attention_f16_half_out, f32_to_f16_rows, flash_launch_config,
            },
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
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let load =
        |k: tenta_backend_nvidia::emitter::PtxKernel| -> Result<_, Box<dyn std::error::Error>> {
            let module = card.load_ptx(k.image.text())?;
            let f = module.function(&k.descriptor.name)?;
            Ok((module, f))
        };
    let (_m0, convert) = load(f32_to_f16_rows(Target::Sm86).map_err(|e| format!("{e:?}"))?)?;
    let (_m1, simple) = load(encoder_attention_f32(Target::Sm86).map_err(|e| format!("{e:?}"))?)?;
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let up = |x: &[f32]| -> Result<_, Box<dyn std::error::Error>> {
        let b = card.alloc(x.len() * 4)?;
        b.write(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
        Ok(b)
    };
    let read = |b: &tenta_backend_nvidia::driver::DeviceBuffer,
                n: usize|
     -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let mut bytes = vec![0u8; n * 4];
        b.read(&mut bytes)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    };
    let mut worst = 0f32;
    let mut half_differ = 0usize;
    for d in [64usize, 128, 256, 512] {
        let (_m2, flash) = load(
            encoder_flash_attention_f16(Target::Sm86, d as u32).map_err(|e| format!("{e:?}"))?,
        )?;
        let (_m3, flash_half) = load(
            encoder_flash_attention_f16_half_out(Target::Sm86, d as u32)
                .map_err(|e| format!("{e:?}"))?,
        )?;
        for (n, q_heads, kv_heads) in [
            (1usize, 4usize, 2usize),
            (63, 4, 2),
            (64, 8, 2),
            (130, 16, 8),
            (333, 8, 4),
        ] {
            for (causal, radius) in [
                (true, None),
                (false, None),
                (false, Some(40usize)),
                (true, Some(70)),
            ] {
                let q: Vec<f32> = (0..n * q_heads * d).map(|_| rng.f32() * 2.0).collect();
                let k: Vec<f32> = (0..n * kv_heads * d).map(|_| rng.f32() * 2.0).collect();
                let v: Vec<f32> = (0..n * kv_heads * d).map(|_| rng.f32()).collect();
                let scale = 1.0 / (d as f32).sqrt();
                let (qd, kd, vd) = (up(&q)?, up(&k)?, up(&v)?);
                let (qh, kh, vh) = (
                    card.alloc(q.len() * 2)?,
                    card.alloc(k.len() * 2)?,
                    card.alloc(v.len() * 2)?,
                );
                for (src, dst, len) in [
                    (&qd, &qh, q.len()),
                    (&kd, &kh, k.len()),
                    (&vd, &vh, v.len()),
                ] {
                    let c = convert_launch_config(len as u32).ok_or("convert")?;
                    convert.launch(
                        c.grid,
                        c.block,
                        0,
                        &[Arg::Ptr(src), Arg::Ptr(dst), Arg::U32(len as u32)],
                        None,
                    )?;
                }
                let out = card.alloc(n * q_heads * d * 4)?;
                let out_half = card.alloc(n * q_heads * d * 2)?;
                let mut g = flash_launch_config(n as u32, q_heads as u32).ok_or("launch")?;
                g.grid[2] =
                    tenta_backend_nvidia::emitter::kernels::encoder_flash::flash_slices(d as u32);
                for (kernel, into) in [(&flash, &out), (&flash_half, &out_half)] {
                    kernel.launch(
                        g.grid,
                        g.block,
                        0,
                        &[
                            Arg::Ptr(&qh),
                            Arg::Ptr(&kh),
                            Arg::Ptr(&vh),
                            Arg::Ptr(into),
                            Arg::U32(n as u32),
                            Arg::U32(q_heads as u32),
                            Arg::U32(kv_heads as u32),
                            Arg::U32(u32::from(causal)),
                            Arg::U32(radius.map_or(NO_RADIUS, |r| r as u32)),
                            Arg::U32(scale.to_bits()),
                        ],
                        None,
                    )?;
                }
                card.synchronize()?;
                let got = read(&out, n * q_heads * d)?;
                // the half output is the f32 output rounded to nearest even, value for value
                let mut halves = vec![0u8; n * q_heads * d * 2];
                out_half.read(&mut halves)?;
                half_differ += got
                    .iter()
                    .zip(halves.chunks_exact(2))
                    .filter(|(v, h)| half_bits(**v) != u16::from_le_bytes([h[0], h[1]]))
                    .count();
                let want = encoder_attention_reference(
                    &q, &k, &v, n, q_heads, kv_heads, d, causal, radius, scale,
                );
                let largest = want.iter().fold(0f32, |m, x| m.max(x.abs()));
                let diff = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max)
                    / largest.max(1e-6);
                worst = worst.max(diff);
                println!(
                    "d {d} n {n} heads {q_heads}/{kv_heads} causal {causal} radius {radius:?}: relative difference {diff:.2e}"
                );
            }
        }
        // a long input against the simple kernel
        let (n, q_heads, kv_heads) = (4096usize, 32usize, 8usize);
        let q: Vec<f32> = (0..n * q_heads * d).map(|_| rng.f32()).collect();
        let k: Vec<f32> = (0..n * kv_heads * d).map(|_| rng.f32()).collect();
        let v: Vec<f32> = (0..n * kv_heads * d).map(|_| rng.f32()).collect();
        let (qd, kd, vd) = (up(&q)?, up(&k)?, up(&v)?);
        let (qh, kh, vh) = (
            card.alloc(q.len() * 2)?,
            card.alloc(k.len() * 2)?,
            card.alloc(v.len() * 2)?,
        );
        for (src, dst, len) in [
            (&qd, &qh, q.len()),
            (&kd, &kh, k.len()),
            (&vd, &vh, v.len()),
        ] {
            let c = convert_launch_config(len as u32).ok_or("convert")?;
            convert.launch(
                c.grid,
                c.block,
                0,
                &[Arg::Ptr(src), Arg::Ptr(dst), Arg::U32(len as u32)],
                None,
            )?;
        }
        let out = card.alloc(n * q_heads * d * 4)?;
        let mut g = flash_launch_config(n as u32, q_heads as u32).ok_or("launch")?;
        g.grid[2] = tenta_backend_nvidia::emitter::kernels::encoder_flash::flash_slices(d as u32);
        let scale = 1.0 / (d as f32).sqrt();
        let run_flash = || -> Result<f64, Box<dyn std::error::Error>> {
            let t = Instant::now();
            flash.launch(
                g.grid,
                g.block,
                0,
                &[
                    Arg::Ptr(&qh),
                    Arg::Ptr(&kh),
                    Arg::Ptr(&vh),
                    Arg::Ptr(&out),
                    Arg::U32(n as u32),
                    Arg::U32(q_heads as u32),
                    Arg::U32(kv_heads as u32),
                    Arg::U32(0),
                    Arg::U32(NO_RADIUS),
                    Arg::U32(scale.to_bits()),
                ],
                None,
            )?;
            card.synchronize()?;
            Ok(t.elapsed().as_secs_f64())
        };
        run_flash()?;
        let tf = run_flash()?;
        let sg = launch_config(n as u32, q_heads as u32).ok_or("launch")?;
        let t = Instant::now();
        simple.launch(
            sg.grid,
            sg.block,
            0,
            &[
                Arg::Ptr(&qd),
                Arg::Ptr(&kd),
                Arg::Ptr(&vd),
                Arg::Ptr(&out),
                Arg::U32(n as u32),
                Arg::U32(q_heads as u32),
                Arg::U32(kv_heads as u32),
                Arg::U32(d as u32),
                Arg::U32(0),
                Arg::U32(NO_RADIUS),
                Arg::U32(scale.to_bits()),
            ],
            None,
        )?;
        card.synchronize()?;
        let ts = t.elapsed().as_secs_f64();
        let flops = 4.0 * (n * n) as f64 * d as f64 * q_heads as f64;
        println!(
            "d {d} n {n} bidirectional, {q_heads} heads: flash {:.2} ms ({:.1} TFLOP/s), simple {:.1} ms",
            tf * 1e3,
            flops / tf / 1e12,
            ts * 1e3
        );
    }
    println!("worst relative difference {worst:.2e}");
    println!(
        "half output values that are not the f32 output rounded to nearest even: {half_differ}"
    );
    if half_differ > 0 {
        return Err("the half-output kernel differs".into());
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
