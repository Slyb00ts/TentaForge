// =============================================================================
// File: split_bench.rs
// Description: Times the prompt split attention (`paged_flash_split_f16`) and its combine on a 256-row chunk at a given context
//              position (default 15,360 of a 32-head, 8-key-head, 128-wide model: the 16k-token prefill's last chunks), with the
//              TFLOP/s of the causal work and an FNV digest of the output rows, so a kernel variant is checked bit for bit against the original; a split other than the decode attention's 256 is a numerics experiment (timing only).
//              The third argument is the most splits a block walks (1 by default; the launch walks them where it admits a
//              walk, `paged_flash_split_walk`, and prints the walk it took; any walk keeps the digest).
// Example: cargo run --release -p tenta-backend-nvidia --example split_bench -- [position] [split positions] [walk]
// =============================================================================

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::paged_flash_split::{
            PromptSplitSpan, paged_flash_combine_f32, paged_flash_combine_launch_config,
            paged_flash_prompt_split_f16, paged_flash_split_launch_config,
        },
        kernel::Target,
    };
    let args: Vec<String> = std::env::args().collect();
    let position: u32 = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(15360);
    let base: u32 = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(256);
    let most: u32 = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(1);
    let env = |n: &str, d: u32| -> u32 {
        std::env::var(n)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    // shape and architecture from the environment: QH query heads, KVH key heads, D head width, ROWS chunk rows, HG heads
    // a launch (as the engine's head groups), SM121=1 for the GB10's kernels
    let (q_heads, kv_heads, d, rows) = (
        env("QH", 32),
        env("KVH", 8),
        env("D", 128),
        env("ROWS", 256),
    );
    let heads = env("HG", q_heads).min(q_heads);
    let target = if env("SM121", 0) == 1 {
        Target::Sm121a
    } else {
        Target::Sm86
    };
    // a fifth argument `f32` asks for the single-precision accumulation (sm_86's default is half precision, the GB10's single)
    let accumulate =
        if target == Target::Sm121a || std::env::args().nth(5).as_deref() == Some("f32") {
            tenta_backend_nvidia::emitter::kernels::paged_flash::AttentionAccumulate::F32
        } else {
            tenta_backend_nvidia::emitter::kernels::paged_flash::AttentionAccumulate::F16
        };
    let card = Driver::load()?.open(0)?;
    let load =
        |k: tenta_backend_nvidia::emitter::PtxKernel| -> Result<_, Box<dyn std::error::Error>> {
            let module = card.load_ptx(k.image.text())?;
            let f = module.function(&k.descriptor.name)?;
            Ok((module, f))
        };
    let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
    let (_m1, split) = load(paged_flash_prompt_split_f16(target, d, accumulate).map_err(e)?)?;
    let (_m2, combine) = load(paged_flash_combine_f32(target, d, accumulate).map_err(e)?)?;
    let length = position + rows;
    let blocks = length.div_ceil(16);
    let max_blocks = blocks;
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    let half = |v: f32| -> u16 { f32_to_half(v) };
    let pool_len = (blocks * kv_heads * 16 * d) as usize;
    let mut kb = Vec::with_capacity(pool_len * 2);
    let mut vb = Vec::with_capacity(pool_len * 2);
    for _ in 0..pool_len {
        kb.extend_from_slice(&half(next() * 2.0).to_le_bytes());
        vb.extend_from_slice(&half(next()).to_le_bytes());
    }
    let upload = |b: &[u8]| -> Result<_, Box<dyn std::error::Error>> {
        let buf = card.alloc(b.len().max(16))?;
        buf.write(b)?;
        Ok(buf)
    };
    let (kp, vp) = (upload(&kb)?, upload(&vb)?);
    let table: Vec<u8> = (0..max_blocks).flat_map(|b| b.to_le_bytes()).collect();
    let mut table_rows = Vec::new();
    for _ in 0..rows {
        table_rows.extend_from_slice(&table);
    }
    let table_d = upload(&table_rows)?;
    let lens: Vec<u8> = (0..rows)
        .flat_map(|r| (position + r + 1).to_le_bytes())
        .collect();
    let lens_d = upload(&lens)?;
    let q: Vec<u8> = (0..rows * q_heads * d)
        .flat_map(|_| (next() * 2.0).to_le_bytes())
        .collect();
    let q_d = upload(&q)?;
    let splits = length.div_ceil(base);
    let work =
        card.alloc(rows as usize * q_heads as usize * splits as usize * (d as usize + 4) * 4)?;
    let out = card.alloc((rows * q_heads * d * 4) as usize)?;
    let span = PromptSplitSpan {
        first: 0,
        count: splits,
        splits,
        split: base,
    };
    let launch =
        paged_flash_split_launch_config(rows, rows, heads, d, span, most).ok_or("launch")?;
    let (fc, walk) = (launch.config, launch.walk);
    let cc = paged_flash_combine_launch_config(rows, heads, d).ok_or("combine launch")?;
    let run = |split_only: bool| -> Result<(), Box<dyn std::error::Error>> {
        split.launch(
            fc.grid,
            fc.block,
            fc.dynamic_shared_bytes,
            &[
                Arg::Ptr(&q_d),
                Arg::Ptr(&kp),
                Arg::Ptr(&vp),
                Arg::Ptr(&table_d),
                Arg::Ptr(&lens_d),
                Arg::Ptr(&work),
                Arg::U32(q_heads),
                Arg::U32(kv_heads),
                Arg::U32(max_blocks),
                Arg::U32(rows),
                Arg::U32(splits),
                Arg::U32(base),
                Arg::U32(0),
                Arg::U32((1.0 / (d as f32).sqrt()).to_bits()),
                Arg::U32(0),
                Arg::U32(0),
                Arg::U32(heads),
                Arg::U32(0),
                Arg::U32(walk),
            ],
            None,
        )?;
        if !split_only {
            combine.launch(
                cc.grid,
                cc.block,
                0,
                &[
                    Arg::Ptr(&work),
                    Arg::Ptr(&lens_d),
                    Arg::Ptr(&out),
                    Arg::U32(q_heads),
                    Arg::U32(splits),
                    Arg::U32(base),
                    Arg::U32(0),
                    Arg::U32(0),
                    Arg::U32(heads),
                ],
                None,
            )?;
        }
        Ok(())
    };
    run(false)?;
    card.synchronize()?;
    let mut bytes = vec![0u8; (rows * q_heads * d * 4) as usize];
    out.read(&mut bytes)?;
    let digest = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
    });
    let time = |split_only: bool| -> Result<f64, Box<dyn std::error::Error>> {
        let mut best = f64::MAX;
        for _ in 0..5 {
            let started = Instant::now();
            for _ in 0..10 {
                run(split_only)?;
            }
            card.synchronize()?;
            best = best.min(started.elapsed().as_secs_f64() / 10.0);
        }
        Ok(best)
    };
    let (both, only) = (time(false)?, time(true)?);
    // causal pairs of the chunk: each row r attends position + r + 1 keys
    let pairs: f64 = (0..rows).map(|r| f64::from(position + r + 1)).sum();
    let flops = pairs * f64::from(heads) * f64::from(d) * 4.0;
    println!(
        "position {position} split of {base} walk {walk}: split {:.1} us ({:.1} TFLOP/s), combine {:.1} us, digest {digest:016x}",
        only * 1e6,
        flops / only / 1e12,
        (both - only) * 1e6
    );
    Ok(())
}

#[cfg(target_os = "linux")]
fn f32_to_half(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let man = bits & 0x7f_ffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7bff
    } else {
        sign | ((exp as u16) << 10) | ((man >> 13) as u16)
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {}
