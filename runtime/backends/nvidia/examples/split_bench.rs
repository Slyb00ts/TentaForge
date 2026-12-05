// =============================================================================
// File: split_bench.rs
// Description: Times the prompt split attention (`paged_flash_split_f16`) and its combine on a 256-row chunk at a given context
//              position (default 15,360 of a 32-head, 8-key-head, 128-wide model: the 16k-token prefill's last chunks), with the
//              TFLOP/s of the causal work and an FNV digest of the output rows, so a kernel variant is checked bit for bit against the original; a split other than the decode attention's 256 is a numerics experiment (timing only).
//              The third argument is the most splits a block walks (1 by default; the launch walks them where it admits a
//              walk, `paged_flash_split_walk`, and prints the walk it took; any walk keeps the digest). The blocks that walk
//              are the launch's (`PromptSplitLaunch::spread` on the card's SMs) or `--walkers` (a measurement; any count
//              keeps the digest), and `--ptx <file>` loads the split kernel from a PTX file of the same name and parameters
//              (a diagnostic variant; its digest says whether it kept the bits).
//              The shape and architecture are named arguments: `--q-heads` (32), `--kv-heads` (8), `--head-dim` (128),
//              `--rows` (chunk rows, 256), `--heads` (heads a launch, as the engine's head groups; all of them by default),
//              `--target sm86|sm89|sm121a` (sm86) and `--accumulate f16|f32` (sm_86's default is half precision, sm_89's
//              and the GB10's single, the only accumulation the GB10's kernels take). An argument set whose sizes overflow
//              is refused before any allocation.
// Example: cargo run --release -p tenta-backend-nvidia --example split_bench -- [position] [split positions] [walk]
//          [--q-heads 8] [--kv-heads 1] [--head-dim 512] [--rows 1024] [--heads 1] [--target sm86] [--accumulate f16]
//          [--walkers 19] [--ptx variant.ptx]
// =============================================================================

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::{
            paged_flash::AttentionAccumulate,
            paged_flash_split::{
                PromptSplitSpan, paged_flash_combine_f32, paged_flash_combine_launch_config,
                paged_flash_prompt_split_f16, paged_flash_split_launch_config,
            },
        },
        kernel::Target,
    };
    // the positional arguments, then each `--name value` pair; an unknown name or a name without a value is refused
    let mut positional: Vec<String> = Vec::new();
    let mut named: Vec<(String, String)> = Vec::new();
    let mut words = std::env::args().skip(1);
    while let Some(word) = words.next() {
        if let Some(name) = word.strip_prefix("--") {
            let value = words.next().ok_or(format!("--{name} needs a value"))?;
            named.push((name.to_string(), value));
        } else {
            positional.push(word);
        }
    }
    const NAMES: [&str; 9] = [
        "ptx",
        "walkers",
        "q-heads",
        "kv-heads",
        "head-dim",
        "rows",
        "heads",
        "target",
        "accumulate",
    ];
    if let Some((name, _)) = named.iter().find(|(n, _)| !NAMES.contains(&n.as_str())) {
        return Err(format!("unknown argument --{name}").into());
    }
    let text = |name: &str| {
        named
            .iter()
            .rev()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    };
    let number = |name: &str, d: u32| -> Result<u32, Box<dyn std::error::Error>> {
        text(name).map_or(Ok(d), |v| {
            v.parse()
                .map_err(|_| format!("--{name} {v}: not a count").into())
        })
    };
    let at = |i: usize, d: u32| -> Result<u32, Box<dyn std::error::Error>> {
        positional.get(i).map_or(Ok(d), |v| {
            v.parse()
                .map_err(|_| format!("argument {v}: not a count").into())
        })
    };
    let (position, base, most) = (at(0, 15360)?, at(1, 256)?, at(2, 1)?);
    let (q_heads, kv_heads, d, rows) = (
        number("q-heads", 32)?,
        number("kv-heads", 8)?,
        number("head-dim", 128)?,
        number("rows", 256)?,
    );
    let heads = number("heads", q_heads)?.min(q_heads);
    let target = match text("target").unwrap_or("sm86") {
        "sm86" => Target::Sm86,
        "sm89" => Target::Sm89,
        "sm121a" => Target::Sm121a,
        other => return Err(format!("--target {other}: sm86, sm89 or sm121a").into()),
    };
    let accumulate = match (target, text("accumulate")) {
        (Target::Sm121a | Target::Sm89, None) | (_, Some("f32")) => AttentionAccumulate::F32,
        (Target::Sm121a, Some(_)) => return Err("the GB10's kernels accumulate in f32".into()),
        (_, None | Some("f16")) => AttentionAccumulate::F16,
        (_, Some(other)) => return Err(format!("--accumulate {other}: f16 or f32").into()),
    };
    // every size the arguments give, in `usize` and checked, before any allocation: a set whose sizes overflow is refused
    if base == 0 {
        return Err("split positions: 0, a split takes at least one position".into());
    }
    let overflow = || {
        format!(
            "position {position}, --rows {rows}, --q-heads {q_heads}, --kv-heads {kv_heads}, --head-dim {d}: \
             the sizes these give overflow"
        )
    };
    let product = |factors: &[u32]| {
        factors
            .iter()
            .try_fold(1usize, |p, &f| p.checked_mul(usize::try_from(f).ok()?))
            .ok_or_else(overflow)
    };
    let length = position.checked_add(rows).ok_or_else(overflow)?;
    let blocks = length.div_ceil(16);
    let max_blocks = blocks;
    let splits = length.div_ceil(base);
    let pool_bytes = product(&[blocks, kv_heads, 16, d, 2])?;
    let pool_len = pool_bytes / 2;
    let table_bytes = product(&[rows, max_blocks, 4])?;
    let q_len = product(&[rows, q_heads, d])?;
    let out_bytes = product(&[rows, q_heads, d, 4])?;
    let work_bytes = product(&[
        rows,
        q_heads,
        splits,
        d.checked_add(4).ok_or_else(overflow)?,
        4,
    ])?;
    let card = Driver::load()?.open(0)?;
    let load =
        |k: tenta_backend_nvidia::emitter::PtxKernel| -> Result<_, Box<dyn std::error::Error>> {
            let module = card.load_ptx(k.image.text())?;
            let f = module.function(&k.descriptor.name)?;
            Ok((module, f))
        };
    let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
    let built = paged_flash_prompt_split_f16(target, d, accumulate).map_err(e)?;
    let (_m1, split) = match text("ptx") {
        Some(path) => {
            let module = card.load_ptx(&std::fs::read_to_string(path)?)?;
            let f = module.function(&built.descriptor.name)?;
            (module, f)
        }
        None => load(built)?,
    };
    let (_m2, combine) = load(paged_flash_combine_f32(target, d, accumulate).map_err(e)?)?;
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    let half = |v: f32| -> u16 { f32_to_half(v) };
    let mut kb = Vec::with_capacity(pool_bytes);
    let mut vb = Vec::with_capacity(pool_bytes);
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
    let mut table_rows = Vec::with_capacity(table_bytes);
    for _ in 0..rows {
        table_rows.extend_from_slice(&table);
    }
    let table_d = upload(&table_rows)?;
    let lens: Vec<u8> = (0..rows)
        .flat_map(|r| (position + r + 1).to_le_bytes())
        .collect();
    let lens_d = upload(&lens)?;
    let q: Vec<u8> = (0..q_len)
        .flat_map(|_| (next() * 2.0).to_le_bytes())
        .collect();
    let q_d = upload(&q)?;
    let work = card.alloc(work_bytes)?;
    let out = card.alloc(out_bytes)?;
    let span = PromptSplitSpan {
        first: 0,
        count: splits,
        splits,
        split: base,
    };
    let launch =
        paged_flash_split_launch_config(rows, rows, heads, d, span, most).ok_or("launch")?;
    let launch = match text("walkers") {
        Some(_) => launch.walked_by(number("walkers", 0)?, heads, launch.config.grid[1]),
        None => launch.spread(heads, launch.config.grid[1], card.info().multiprocessors),
    };
    let (fc, walk, walkers) = (launch.config, launch.walk, launch.walkers);
    let cc = paged_flash_combine_launch_config(rows, heads, d).ok_or("combine launch")?;
    // the split kernel, the combine, or both
    let run = |splits_run: bool, combine_run: bool| -> Result<(), Box<dyn std::error::Error>> {
        if splits_run {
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
                    Arg::U32(walkers),
                ],
                None,
            )?;
        }
        if combine_run {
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
    run(true, true)?;
    card.synchronize()?;
    let mut bytes = vec![0u8; out_bytes];
    out.read(&mut bytes)?;
    let digest = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
    });
    let time = |splits_run: bool, combine_run: bool| -> Result<f64, Box<dyn std::error::Error>> {
        let mut best = f64::MAX;
        for _ in 0..5 {
            let started = Instant::now();
            for _ in 0..10 {
                run(splits_run, combine_run)?;
            }
            card.synchronize()?;
            best = best.min(started.elapsed().as_secs_f64() / 10.0);
        }
        Ok(best)
    };
    let (only, combined) = (time(true, false)?, time(false, true)?);
    // causal pairs of the chunk: each row r attends position + r + 1 keys
    let pairs: f64 = (0..rows).map(|r| f64::from(position + r + 1)).sum();
    let flops = pairs * f64::from(heads) * f64::from(d) * 4.0;
    println!(
        "position {position} split of {base} walk {walk} walkers {walkers} grid {}: split {:.1} us ({:.1} TFLOP/s), combine {:.1} us, digest {digest:016x}",
        fc.grid[2],
        only * 1e6,
        flops / only / 1e12,
        combined * 1e6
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
