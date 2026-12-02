// =============================================================================
// File: dense_pack.rs
// Description: Diagnostic: the dense llama engine (`dense::DenseEngine`) on Bielik prefilling one prompt a seat
//              in chunks of `width` tokens, `seats` seats' chunks packed into each pass (`seats x width` rows of
//              `width` a seat), against the same prompts one chunk a pass. Prints the median time of a pass and
//              the prompt tokens a second for each plan, and checks every seat's last logits are the same bits
//              as its prompt alone in 256-token chunks. Diagnostic harness, not the serving path.
// Example: cargo run --release -p tenta-backend-nvidia --example dense_pack -- <gguf> [--prompt 512] [--plans 1x256,2x256,4x256,1x128,4x128] [--repeats 7]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, io, time::Instant};

    use tenta_backend_nvidia::{
        dense::DenseEngine,
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, EngineLimits, StepRow},
        loader::GgufFile,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    /// A prompt of `len` tokens of its own for each seed.
    fn tokens(seed: u32, len: usize) -> Vec<u32> {
        (0..len as u32)
            .map(|n| 1000 + (seed * 7919 + n * 31 + n * n) % 20000)
            .collect()
    }

    /// Prefills `prompts[i]` on seat `i` in chunks of `width`, `pack` seats' chunks a pass; answers the time of
    /// every pass in milliseconds and each seat's last logits.
    fn prefill(
        engine: &mut DenseEngine,
        prompts: &[Vec<u32>],
        width: usize,
        pack: usize,
    ) -> R<(Vec<f64>, Vec<Vec<f32>>)> {
        let mut times = Vec::new();
        let mut last = vec![Vec::new(); prompts.len()];
        let len = prompts[0].len();
        for group in (0..prompts.len()).collect::<Vec<_>>().chunks(pack) {
            for start in (0..len).step_by(width) {
                let rows: Vec<StepRow> = group
                    .iter()
                    .flat_map(|&seat| {
                        (start..start + width).map(move |p| StepRow {
                            slot: seat as u32,
                            token: prompts[seat][p],
                            position: p as u32,
                        })
                    })
                    .collect();
                let t = Instant::now();
                engine.step(&rows, width)?;
                times.push(t.elapsed().as_secs_f64() * 1e3);
                if start + width == len {
                    for (k, &seat) in group.iter().enumerate() {
                        last[seat] = engine.logits(k * width + width - 1)?;
                    }
                }
            }
        }
        Ok((times, last))
    }

    fn same_bits(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        if args.len() < 2 {
            return Err("dense_pack <gguf> [flags]".into());
        }
        let (mut len, mut repeats) = (512usize, 7usize);
        let mut plans = vec![(1usize, 256usize), (2, 256), (4, 256), (1, 128), (4, 128)];
        let mut it = args[2..].iter();
        while let Some(flag) = it.next() {
            let value = it
                .next()
                .ok_or_else(|| io::Error::other(format!("{flag} needs a value")))?;
            match flag.as_str() {
                "--prompt" => len = value.parse()?,
                "--repeats" => repeats = value.parse()?,
                "--plans" => {
                    plans = value
                        .split(',')
                        .map(|p| {
                            let (a, b) = p.split_once('x').ok_or("a plan is <seats>x<width>")?;
                            Ok((a.parse()?, b.parse()?))
                        })
                        .collect::<R<_>>()?;
                }
                other => return Err(format!("unknown argument {other}").into()),
            }
        }
        if plans.iter().any(|&(_, w)| w == 0 || !len.is_multiple_of(w)) {
            return Err("every width divides the prompt".into());
        }
        let seats = plans.iter().map(|p| p.0).max().unwrap_or(1).max(1);
        let max_rows = plans
            .iter()
            .map(|&(s, w)| s * w)
            .max()
            .unwrap_or(1)
            .max(256);
        let max_blocks = len.div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * max_blocks,
            max_blocks,
            max_rows,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut file = GgufFile::open(&args[1])?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let mut engine = DenseEngine::from_gguf(&card, &mut file, limits, None)?;
        for slot in 0..seats {
            let row: Vec<u32> = (0..max_blocks)
                .map(|b| (slot * max_blocks + b) as u32)
                .collect();
            engine.set_table_row(slot, &row)?;
        }
        println!("dense_pack limits {limits:?}, prompt {len} tokens a seat");
        let prompts: Vec<Vec<u32>> = (0..seats as u32).map(|s| tokens(s + 1, len)).collect();
        // each seat alone in 256-token chunks (or the whole prompt when shorter) is the reference
        let solo_width = if len.is_multiple_of(256) { 256 } else { len };
        let (_, solo) = prefill(&mut engine, &prompts, solo_width, 1)?;
        let mut mismatches = 0usize;
        for &(pack, width) in &plans {
            let used = &prompts[..pack];
            let mut passes = Vec::new();
            let mut wholes = Vec::new();
            let mut phases = vec![Vec::new(); len / width];
            for r in 0..=repeats {
                let t = Instant::now();
                let (times, last) = prefill(&mut engine, used, width, pack)?;
                let whole = t.elapsed().as_secs_f64() * 1e3;
                for (seat, logits) in last.iter().enumerate() {
                    if !same_bits(logits, &solo[seat]) {
                        mismatches += 1;
                        println!("  MISMATCH: plan {pack}x{width} seat {seat} repeat {r}");
                    }
                }
                if r > 0 {
                    for (n, &t) in times.iter().enumerate() {
                        let phase = n % phases.len();
                        phases[phase].push(t);
                    }
                    passes.extend(times);
                    wholes.push(whole);
                }
            }
            passes.sort_by(f64::total_cmp);
            wholes.sort_by(f64::total_cmp);
            let pass = passes[passes.len() / 2];
            let whole = wholes[wholes.len() / 2];
            let rows = pack * width;
            println!(
                "plan {pack}x{width}: {rows} rows a pass, {:.2} ms a pass (median, min {:.2}, max {:.2}), \
                 {:.0} tokens/s a pass; {} prompts of {len} in {:.1} ms, {:.0} tokens/s",
                pass,
                passes[0],
                passes[passes.len() - 1],
                rows as f64 / pass * 1e3,
                pack,
                whole,
                (pack * len) as f64 / whole * 1e3
            );
            let by_phase: Vec<String> = phases
                .iter_mut()
                .enumerate()
                .map(|(n, t)| {
                    t.sort_by(f64::total_cmp);
                    format!(
                        "positions {}..{}: {:.2} ms",
                        n * width,
                        (n + 1) * width,
                        t[t.len() / 2]
                    )
                })
                .collect();
            println!("  by chunk: {}", by_phase.join(", "));
        }
        println!(
            "bits: {} (every seat's last logits against its prompt alone in chunks of {solo_width})",
            if mismatches == 0 {
                "all equal".to_string()
            } else {
                format!("{mismatches} differ")
            }
        );
        if mismatches > 0 {
            return Err("packed logits differ".into());
        }
        Ok(())
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    real::main()
}

/// These instruments drive an NVIDIA card through the Linux driver layer.
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {
    eprintln!("this instrument needs Linux and an NVIDIA card");
}
