// =============================================================================
// File: dflash_pass_bench.rs
// Description: Times the decode step of a tensor group with the DFlash drafter attached, with the plain pass forced and
//              with the drafter's pass forced: two seats prefilled with the same prompt, then `--steps` decode steps of
//              both seats (two rows), the milliseconds of each step recorded after the first ten.
// Example: cargo run --release -p tenta-backend-nvidia --example dflash_pass_bench -- <gguf> <drafter dir> <ids file> --cards 0,1,2,3 --steps 300
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, fs, path::Path, time::Instant};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, StepRow},
        tp::TensorGroup,
    };
    use tenta_serving::dflash::DFlashImage;

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    const BENCH_SEATS: usize = 2;

    fn argmax(row: &[f32]) -> u32 {
        let mut best = 0usize;
        for (i, v) in row.iter().enumerate() {
            if *v > row[best] {
                best = i;
            }
        }
        best as u32
    }

    fn run(
        group: &mut TensorGroup<Engine>,
        tokens: &[u32],
        steps: usize,
        pass: bool,
    ) -> R<Vec<f64>> {
        group.force_pass(Some(pass));
        for slot in 0..BENCH_SEATS {
            group.reset_slot(slot)?;
        }
        let rows = tokens.len();
        let mut next = [0u32; BENCH_SEATS];
        for (slot, newest) in next.iter_mut().enumerate() {
            let prefill: Vec<StepRow> = tokens
                .iter()
                .enumerate()
                .map(|(i, t)| StepRow {
                    slot: slot as u32,
                    token: *t,
                    position: i as u32,
                })
                .collect();
            group.step(&prefill, rows)?;
            *newest = argmax(&group.logits(rows - 1)?);
        }
        let mut times = Vec::new();
        for step in 0..steps {
            let decode: Vec<StepRow> = (0..BENCH_SEATS)
                .map(|slot| StepRow {
                    slot: slot as u32,
                    token: next[slot],
                    position: (rows + step) as u32,
                })
                .collect();
            let begin = Instant::now();
            group.step(&decode, 1)?;
            let logits = group.logits(0)?;
            let second = group.logits(1)?;
            let elapsed = begin.elapsed().as_secs_f64() * 1e3;
            next[0] = argmax(&logits);
            next[1] = argmax(&second);
            if step >= 10 {
                times.push(elapsed);
            }
        }
        Ok(times)
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        if args.len() < 4 {
            return Err("usage: dflash_pass_bench <gguf> <drafter dir> <ids file> [--cards 0,1] [--steps 300]".into());
        }
        let (mut cards, mut steps, mut only) = (vec![0u32, 1], 300usize, String::new());
        let mut it = args[4..].iter();
        while let Some(flag) = it.next() {
            let value = it.next().ok_or("a flag needs a value")?;
            match flag.as_str() {
                "--cards" => {
                    cards = value
                        .split(',')
                        .map(|s| s.trim().parse())
                        .collect::<Result<_, _>>()?
                }
                "--steps" => steps = value.parse()?,
                "--only" => only = value.clone(),
                other => return Err(format!("unknown argument {other}").into()),
            }
        }
        let config = fs::read(format!("{}/config.json", args[2]))?;
        let weights = fs::read(format!("{}/model.safetensors", args[2]))?;
        let image =
            DFlashImage::convert_dflash2(&config, &weights, 16).map_err(|e| format!("{e:?}"))?;
        let tokens: Vec<u32> = fs::read_to_string(&args[3])?
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|t| !t.is_empty())
            .map(|t| t.parse().unwrap())
            .collect();
        let rows = tokens.len();
        let max_blocks = (rows + steps + 1).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let limits = EngineLimits {
            seats: BENCH_SEATS,
            pool_blocks: BENCH_SEATS * max_blocks,
            max_blocks,
            max_rows: rows.max(256),
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let driver = Driver::load()?;
        let opened = cards
            .iter()
            .map(|&o| driver.open(o))
            .collect::<Result<Vec<_>, _>>()?;
        let mut group = TensorGroup::<Engine>::load(&opened, Path::new(&args[1]), limits, None)?;
        for slot in 0..BENCH_SEATS {
            let row: Vec<u32> = (0..max_blocks)
                .map(|b| (slot * max_blocks + b) as u32)
                .collect();
            group.set_table_row(slot, &row)?;
        }
        group.attach_dflash(&image.shape, &image.bytes)?;
        for round in 0..3 {
            for pass in [false, true] {
                if (only == "plain" && pass) || (only == "drafter" && !pass) {
                    continue;
                }
                let mut times = run(&mut group, &tokens, steps, pass)?;
                times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let mean = times.iter().sum::<f64>() / times.len() as f64;
                println!(
                    "round {round} pass={}: median {:.3} ms, mean {mean:.3} ms, p10 {:.3}, p90 {:.3}",
                    if pass { "drafter" } else { "plain" },
                    times[times.len() / 2],
                    times[times.len() / 10],
                    times[times.len() * 9 / 10]
                );
            }
        }
        Ok(())
    }
}

/// These instruments drive NVIDIA cards through the Linux driver layer.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    real::main()
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {
    eprintln!("this instrument needs Linux and an NVIDIA card");
}
