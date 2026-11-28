// =============================================================================
// File: prompt_attention_check.rs
// Description: The exact prompt attention (`prompt_attention_f16`, or `prompt_attention_e4m3` with `--e4m3`) against
//              the decode kernel of the same cache (the definition of its bits) over a long paged prefix: every output
//              of `--rows` prompt rows a seat (`--seats`, the rows of seat `s` at positions `p0 .. p0 + rows`) must be
//              bit-identical to `decode_attention_*` of the same row, and the prompt kernel's time per launch is
//              printed. `--data sink` gives position 0 a key every query favours and keys a shared direction (a
//              running maximum that rarely moves, as in a model); `--data random` uniform values (it moves often).
//              With `--flash` the tensor-core half-probability kernel (`paged_flash_prompt_f16`) is timed too, and its
//              largest difference from the exact output relative to the largest output printed.
// Example: cargo run --release -p tenta-backend-nvidia --example prompt_attention_check -- [--head-dim 256]
//          [--positions 32768] [--rows 256] [--seats 1] [--data sink|random] [--q-scale 1] [--e4m3] [--flash] [--iters 10]
// =============================================================================

#[cfg(target_os = "linux")]
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::chunks_exact_to_as_chunks
)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::{
            attention::{
                attention_launch_config, decode_attention_e4m3, decode_attention_f16,
                f32_to_f16_bits, prompt_attention_e4m3, prompt_attention_f16,
                prompt_attention_launch_config,
            },
            paged_flash::{
                paged_flash_launch_config, paged_flash_prompt_f16, paged_flash_supports,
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
        fn byte(&mut self) -> u8 {
            self.f32();
            (self.0 >> 24) as u8
        }
    }
    let args: Vec<String> = std::env::args().collect();
    let value = |name: &str| args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone());
    let number = |name: &str, d: usize| value(name).map_or(d, |v| v.parse().unwrap());
    let has = |name: &str| args.iter().any(|a| a == name);
    let d = number("--head-dim", 256);
    let positions = number("--positions", 32768);
    let rows = number("--rows", 256);
    let seats = number("--seats", 1);
    let iters = number("--iters", 10);
    let e4m3 = has("--e4m3");
    let sink = value("--data").is_none_or(|v| v == "sink");
    // the queries' scale: larger scores, a sharper softmax
    let q_scale: f32 = value("--q-scale").map_or(1.0, |v| v.parse().unwrap());
    let (q_heads, kv_heads, bp) = (24usize, 4usize, 16usize);
    let p0 = positions
        .checked_sub(rows)
        .ok_or("--positions below --rows")?;
    let max_blocks = positions.div_ceil(bp);
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let t = Target::Sm121a;
    let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
    let load =
        |k: tenta_backend_nvidia::emitter::PtxKernel| -> Result<_, Box<dyn std::error::Error>> {
            let module = card.load_ptx(k.image.text())?;
            let f = module.function(&k.descriptor.name)?;
            Ok((module, f))
        };
    let (_pm, prompt) = load(if e4m3 {
        prompt_attention_e4m3(t, d as u32).map_err(e)?
    } else {
        prompt_attention_f16(t, d as u32).map_err(e)?
    })?;
    let (_dm, decode) = load(if e4m3 {
        decode_attention_e4m3(t, d as u32).map_err(e)?
    } else {
        decode_attention_f16(t, d as u32).map_err(e)?
    })?;
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let up = |bytes: &[u8]| -> Result<_, Box<dyn std::error::Error>> {
        let b = card.alloc(bytes.len().max(16))?;
        b.write(bytes)?;
        Ok(b)
    };
    // every seat its own shuffled blocks
    let blocks_total = seats * max_blocks;
    let mut order: Vec<u32> = (0..blocks_total as u32).collect();
    for i in (1..order.len()).rev() {
        let j = (rng.byte() as usize * 65_537 + rng.byte() as usize * 257 + rng.byte() as usize)
            % (i + 1);
        order.swap(i, j);
    }
    // keys: a shared direction plus noise (sink data), position 0 of every seat along the queries' direction
    let direction: Vec<f32> = (0..d).map(|_| rng.f32()).collect();
    let key = |rng: &mut Rng, slot: usize, position: usize| -> Vec<f32> {
        (0..d)
            .map(|i| {
                if !sink {
                    return rng.f32() * 1.5;
                }
                let noise = rng.f32() * 0.6;
                if position == 0 && slot == 0 {
                    direction[i] * 3.0
                } else {
                    direction[i] * 0.3 + noise
                }
            })
            .collect()
    };
    let row_bytes = if e4m3 { d + 4 } else { 2 * d };
    let pool_bytes = blocks_total * kv_heads * bp * row_bytes;
    let (mut kpool, mut vpool) = (vec![0u8; pool_bytes], vec![0u8; pool_bytes]);
    for s in 0..seats {
        for p in 0..positions {
            let blk = order[s * max_blocks + p / bp] as usize;
            for h in 0..kv_heads {
                let at = ((blk * kv_heads + h) * bp + p % bp) * row_bytes;
                let k = key(&mut rng, h, p);
                let v: Vec<f32> = (0..d).map(|_| rng.f32()).collect();
                for (pool, x) in [(&mut kpool, &k), (&mut vpool, &v)] {
                    if e4m3 {
                        for i in 0..d {
                            // a finite code (never 0x7f/0xff) and a positive scale
                            let mut c = rng.byte();
                            if c & 0x7f == 0x7f {
                                c ^= 1;
                            }
                            pool[at + i] = c;
                        }
                        let scale = (x[0].abs() + 0.01) / 64.0;
                        pool[at + d..at + d + 4].copy_from_slice(&scale.to_le_bytes());
                    } else {
                        for (i, value) in x.iter().enumerate() {
                            pool[at + 2 * i..at + 2 * i + 2]
                                .copy_from_slice(&f32_to_f16_bits(*value).to_le_bytes());
                        }
                    }
                }
            }
        }
    }
    let (kd, vd) = (up(&kpool)?, up(&vpool)?);
    let m = seats * rows;
    let table: Vec<u8> = (0..m)
        .flat_map(|r| {
            let s = r / rows;
            order[s * max_blocks..(s + 1) * max_blocks]
                .iter()
                .flat_map(|b| b.to_le_bytes())
                .collect::<Vec<u8>>()
        })
        .collect();
    let lens: Vec<u8> = (0..m)
        .flat_map(|r| ((p0 + r % rows + 1) as u32).to_le_bytes())
        .collect();
    let q: Vec<f32> = (0..m * q_heads * d)
        .map(|i| {
            q_scale
                * if sink {
                    direction[i % d] * 0.5 + rng.f32() * 0.5
                } else {
                    rng.f32() * 2.0
                }
        })
        .collect();
    let (td, ld) = (up(&table)?, up(&lens)?);
    let qd = up(&q.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    let (po, dout) = (
        card.alloc(m * q_heads * d * 4)?,
        card.alloc(m * q_heads * d * 4)?,
    );
    let scale = 1.0 / (d as f32).sqrt();
    let block_bytes = (kv_heads * bp * row_bytes) as u32;
    let arguments = |out, extra: u32| {
        vec![
            Arg::Ptr(&qd),
            Arg::Ptr(&kd),
            Arg::Ptr(&vd),
            Arg::Ptr(&td),
            Arg::Ptr(&ld),
            Arg::Ptr(out),
            Arg::U32(q_heads as u32),
            Arg::U32(kv_heads as u32),
            Arg::U32(bp as u32),
            Arg::U32(max_blocks as u32),
            Arg::U32(scale.to_bits()),
            Arg::U32(extra),
        ]
    };
    let pc = prompt_attention_launch_config(m as u32, rows as u32, q_heads as u32, d as u32)
        .ok_or("prompt launch")?;
    let pa = arguments(&po, rows as u32);
    prompt.launch(pc.grid, pc.block, pc.dynamic_shared_bytes, &pa, None)?;
    let dc = attention_launch_config(m as u32, q_heads as u32).ok_or("decode launch")?;
    let mut da = arguments(&dout, block_bytes);
    if !e4m3 {
        da.pop();
    }
    decode.launch(dc.grid, dc.block, 0, &da, None)?;
    card.synchronize()?;
    let read = |b: &tenta_backend_nvidia::driver::DeviceBuffer| -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let mut bytes = vec![0u8; m * q_heads * d * 4];
        b.read(&mut bytes)?;
        Ok(bytes)
    };
    let (got, want) = (read(&po)?, read(&dout)?);
    let differing = got
        .chunks_exact(4)
        .zip(want.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    let started = Instant::now();
    for _ in 0..iters {
        prompt.launch(pc.grid, pc.block, pc.dynamic_shared_bytes, &pa, None)?;
    }
    card.synchronize()?;
    let each = started.elapsed().as_secs_f64() / iters as f64;
    // the work of a launch: every (row, head, position) pair, a score of 2d and an update of 3d floating operations
    let pairs: f64 = (0..m).map(|r| (p0 + r % rows + 1) as f64).sum::<f64>() * q_heads as f64;
    println!(
        "{} d={d} rows={rows}x{seats} at {p0}..{positions} data={}: {:.3} ms a launch, {:.2} T pair-flops/s (5d a pair), {differing} of {} outputs differ from the decode kernel",
        if e4m3 { "e4m3" } else { "f16" },
        if sink { "sink" } else { "random" },
        each * 1e3,
        pairs * 5.0 * d as f64 / each / 1e12,
        m * q_heads * d
    );
    if has("--flash") && !e4m3 && paged_flash_supports(d as u32) {
        let (_fm, flash) = load(paged_flash_prompt_f16(t, d as u32).map_err(e)?)?;
        let fo = card.alloc(m * q_heads * d * 4)?;
        let fa = vec![
            Arg::Ptr(&qd),
            Arg::Ptr(&kd),
            Arg::Ptr(&vd),
            Arg::Ptr(&td),
            Arg::Ptr(&ld),
            Arg::Ptr(&fo),
            Arg::U32(q_heads as u32),
            Arg::U32(kv_heads as u32),
            Arg::U32(max_blocks as u32),
            Arg::U32(rows as u32),
            Arg::U32(scale.to_bits()),
        ];
        let fc = paged_flash_launch_config(m as u32, rows as u32, q_heads as u32)
            .ok_or("flash launch")?;
        flash.launch(fc.grid, fc.block, fc.dynamic_shared_bytes, &fa, None)?;
        card.synchronize()?;
        let started = Instant::now();
        for _ in 0..iters {
            flash.launch(fc.grid, fc.block, fc.dynamic_shared_bytes, &fa, None)?;
        }
        card.synchronize()?;
        let each_flash = started.elapsed().as_secs_f64() / iters as f64;
        let flash_out = read(&fo)?;
        // a digest of the flash output's bytes (its own bits are fixed by its arithmetic)
        let digest = flash_out.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
        let as_f32 = |b: &[u8]| -> Vec<f32> {
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let (fx, ex) = (as_f32(&flash_out), as_f32(&want));
        let largest = ex.iter().fold(0f32, |a, v| a.max(v.abs()));
        let diff = fx
            .iter()
            .zip(&ex)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        println!(
            "flash f16: {:.3} ms a launch ({:.2}x the exact), largest difference {:.2e} of the largest output ({largest:.3}), output digest {digest:016x}",
            each_flash * 1e3,
            each / each_flash,
            diff / largest
        );
    }
    if differing != 0 {
        return Err("the prompt kernel is not the decode kernel's bits".into());
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
