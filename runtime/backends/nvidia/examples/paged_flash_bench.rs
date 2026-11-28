// =============================================================================
// File: paged_flash_bench.rs
// Description: The paged tensor-core prompt attention (`paged_flash_prompt_f16`, half probabilities) against the exact
//              `prompt_attention_f16` over one seat's paged pool: the largest output difference relative to the largest
//              output, the time of each at chunk positions 0, 256, 768 and 1792, and the chunk-width invariance of the
//              flash kernel (the same rows alone and inside a wider chunk answer the same bits).
// Example: cargo run --release -p tenta-backend-nvidia --example paged_flash_bench
// =============================================================================

#[cfg(any(target_os = "linux", windows))]
#[allow(clippy::too_many_lines, clippy::chunks_exact_to_as_chunks)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::{
            attention::{prompt_attention_f16, prompt_attention_launch_config},
            paged_flash::{paged_flash_launch_config, paged_flash_prompt_f16},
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
            return sign;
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
    let t = Target::Sm121a;
    let load =
        |k: tenta_backend_nvidia::emitter::PtxKernel| -> Result<_, Box<dyn std::error::Error>> {
            let module = card.load_ptx(k.image.text())?;
            let f = module.function(&k.descriptor.name)?;
            Ok((module, f))
        };
    let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
    let (_a, exact) = load(prompt_attention_f16(t, 128).map_err(e)?)?;
    let (_b, flash) = load(paged_flash_prompt_f16(t, 128).map_err(e)?)?;
    let (q_heads, kv_heads, d, bp) = (32usize, 8usize, 128usize, 16usize);
    let positions = 2048usize;
    let max_blocks = positions / bp;
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let up = |bytes: &[u8]| -> Result<_, Box<dyn std::error::Error>> {
        let b = card.alloc(bytes.len().max(16))?;
        b.write(bytes)?;
        Ok(b)
    };
    // the pool: a shuffled block order, so the table is not the identity
    let mut order: Vec<u32> = (0..max_blocks as u32).collect();
    for i in (1..order.len()).rev() {
        let j = (rng.f32().abs() * 1e6) as usize % (i + 1);
        order.swap(i, j);
    }
    let pool_elems = max_blocks * kv_heads * bp * d;
    let kpool: Vec<u16> = (0..pool_elems).map(|_| half(rng.f32() * 1.5)).collect();
    let vpool: Vec<u16> = (0..pool_elems).map(|_| half(rng.f32())).collect();
    let (kd, vd) = (
        up(&kpool
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect::<Vec<u8>>())?,
        up(&vpool
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect::<Vec<u8>>())?,
    );
    let scale = 1.0 / (d as f32).sqrt();
    let run = |function: &tenta_backend_nvidia::driver::Function,
               flash_kernel: bool,
               p0: usize,
               rows: usize,
               q: &[f32]|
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
            Arg::Ptr(&kd),
            Arg::Ptr(&vd),
            Arg::Ptr(&td),
            Arg::Ptr(&ld),
            Arg::Ptr(&out),
            Arg::U32(q_heads as u32),
            Arg::U32(kv_heads as u32),
        ];
        let cfg = if flash_kernel {
            args.extend([
                Arg::U32(max_blocks as u32),
                Arg::U32(rows as u32),
                Arg::U32(scale.to_bits()),
            ]);
            paged_flash_launch_config(rows as u32, rows as u32, q_heads as u32).ok_or("launch")?
        } else {
            args.extend([
                Arg::U32(bp as u32),
                Arg::U32(max_blocks as u32),
                Arg::U32(scale.to_bits()),
                Arg::U32(rows as u32),
            ]);
            prompt_attention_launch_config(rows as u32, rows as u32, q_heads as u32, d as u32)
                .ok_or("launch")?
        };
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
        let (want, te) = run(&exact, false, p0, rows, &q)?;
        let (got, tf) = run(&flash, true, p0, rows, &q)?;
        let largest = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let diff = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
            / largest;
        println!(
            "chunk of {rows} rows at position {p0}: exact {:.1} us, flash {:.1} us ({:.1}x), largest difference {diff:.2e} of the largest output",
            te * 1e6,
            tf * 1e6,
            te / tf
        );
    }
    // chunk invariance of the flash kernel: rows 100..164 of a 256-row chunk at 768 against the same rows as a chunk of 64 at 868
    {
        let rows = 256usize;
        let q: Vec<f32> = (0..rows * q_heads * d).map(|_| rng.f32() * 2.0).collect();
        let (whole, _) = run(&flash, true, 768, rows, &q)?;
        let (part, _) = run(
            &flash,
            true,
            868,
            64,
            &q[100 * q_heads * d..164 * q_heads * d],
        )?;
        let same = whole[100 * q_heads * d..164 * q_heads * d]
            .iter()
            .zip(&part)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        println!(
            "rows 100..164 of a 256-row chunk equal the same rows as a 64-row chunk bit for bit: {same}"
        );
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
