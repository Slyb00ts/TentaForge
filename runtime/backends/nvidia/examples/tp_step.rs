// =============================================================================
// File: tp_step.rs
// Description: The whole Qwen 3.8 decode step on one card (`engine::Engine`) or as a tensor group across several
//              (`tp::TensorGroup<Engine>`): `--rows R` seats decode the same prompt, then greedy tokens of seat 0, one row a
//              seat a step. Prints the top logit of every deciding step and the milliseconds a step; `--dump` writes
//              the logits of every deciding step's first and last row, `--compare` reads such a file and reports the
//              largest difference and the bit-identical rows.
// Example: cargo run --release -p tenta-backend-nvidia --example tp_step -- <gguf> <tokens a,b,.. | @file> --cards 0,1,3,4 [--rows 16] [--predict 8] [--dump f] [--compare f] [--layers N]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, io, path::Path, time::Instant};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, StepRow},
        loader::{GgufFile, f32_values},
        tp::TensorGroup,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    // a test engine held once: its variants size apart is no cost
    #[allow(clippy::large_enum_variant)]
    enum Runner {
        One(Box<Engine>),
        Group(TensorGroup<Engine>),
    }

    impl Runner {
        fn step(&mut self, rows: &[StepRow]) -> R<()> {
            match self {
                Self::One(engine) => engine.step(rows, 1)?,
                Self::Group(group) => group.step(rows, 1)?,
            }
            Ok(())
        }

        fn logits(&self, row: usize) -> R<Vec<f32>> {
            Ok(match self {
                Self::One(engine) => engine.logits(row)?,
                Self::Group(group) => group.logits(row)?,
            })
        }

        fn set_table_row(&mut self, slot: usize, row: &[u32]) -> R<()> {
            match self {
                Self::One(engine) => engine.set_table_row(slot, row)?,
                Self::Group(group) => group.set_table_row(slot, row)?,
            }
            Ok(())
        }
    }

    fn top(row: &[f32]) -> (usize, f32) {
        row.iter()
            .copied()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |best, (token, logit)| {
                if logit > best.1 { (token, logit) } else { best }
            })
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let list = match args[2].strip_prefix('@') {
            Some(path) => std::fs::read_to_string(path)?,
            None => args[2].clone(),
        };
        let tokens: Vec<u32> = list
            .split(',')
            .map(|s| s.trim().parse())
            .collect::<Result<_, _>>()?;
        let (mut cards, mut rows_n, mut predict, mut layers_limit) =
            (vec![0u32], 1usize, 8usize, None);
        let (mut dump, mut compare) = (None::<String>, None::<String>);
        let mut it = args[3..].iter();
        while let Some(flag) = it.next() {
            let value = it
                .next()
                .ok_or_else(|| io::Error::other(format!("{flag} needs a value")))?;
            match flag.as_str() {
                "--cards" => {
                    cards = value
                        .split(',')
                        .map(|s| s.trim().parse())
                        .collect::<Result<_, _>>()?
                }
                "--rows" => rows_n = value.parse()?,
                "--predict" => predict = value.parse()?,
                "--layers" => layers_limit = Some(value.parse()?),
                "--dump" => dump = Some(value.clone()),
                "--compare" => compare = Some(value.clone()),
                other => return Err(format!("unknown argument {other}").into()),
            }
        }
        let steps_total = tokens.len() + predict;
        let max_blocks = (steps_total + 1).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let limits = EngineLimits {
            seats: rows_n,
            pool_blocks: rows_n * max_blocks,
            max_blocks,
            max_rows: rows_n,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let started = Instant::now();
        let driver = Driver::load()?;
        let opened = cards
            .iter()
            .map(|&o| driver.open(o))
            .collect::<Result<Vec<_>, _>>()?;
        let mut runner = if opened.len() == 1 {
            let mut file = GgufFile::open(&args[1])?;
            Runner::One(Box::new(Engine::from_gguf(
                &opened[0],
                &mut file,
                limits,
                layers_limit,
            )?))
        } else {
            Runner::Group(TensorGroup::<Engine>::load(
                &opened,
                Path::new(&args[1]),
                limits,
                layers_limit,
            )?)
        };
        for slot in 0..rows_n {
            let row: Vec<u32> = (0..max_blocks)
                .map(|b| (slot * max_blocks + b) as u32)
                .collect();
            runner.set_table_row(slot, &row)?;
        }
        println!(
            "tp_step cards={cards:?} rows={rows_n} resident {:.1}s",
            started.elapsed().as_secs_f64()
        );
        let mut sequence = tokens.clone();
        let (mut produced, mut kept, mut times) = (Vec::new(), Vec::<f32>::new(), Vec::new());
        for step in 0..steps_total {
            let rows: Vec<StepRow> = (0..rows_n)
                .map(|slot| StepRow {
                    slot: slot as u32,
                    token: sequence[step],
                    position: step as u32,
                })
                .collect();
            let at = Instant::now();
            runner.step(&rows)?;
            times.push(at.elapsed().as_secs_f64() * 1e3);
            if step + 1 >= tokens.len() {
                let first = runner.logits(0)?;
                let last = runner.logits(rows_n - 1)?;
                let (token, logit) = top(&first);
                println!(
                    "tp_step step={} position={step} top={token} logit={logit:.6} last_row_same={}",
                    step + 1 - tokens.len(),
                    first == last
                );
                kept.extend(&first);
                kept.extend(&last);
                produced.push(token as u32);
                if step + 1 < steps_total {
                    sequence.push(token as u32);
                }
            }
        }
        // the first steps carry the module loads and the caches' warm-up
        let warm = &times[times.len().min(3)..];
        let mean = warm.iter().sum::<f64>() / warm.len().max(1) as f64;
        let best = warm.iter().copied().fold(f64::INFINITY, f64::min);
        println!(
            "predicted tokens: {produced:?}; {} steps of {rows_n} rows: {mean:.2} ms a step (mean of {}), best {best:.2} ms",
            times.len(),
            warm.len()
        );
        if let Some(path) = dump {
            let bytes: Vec<u8> = kept.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(&path, bytes)?;
            println!(
                "dumped {} logits rows to {path}",
                kept.len() / first_len(&runner)?
            );
        }
        if let Some(path) = compare {
            let reference = f32_values(&std::fs::read(&path)?);
            if reference.len() != kept.len() {
                return Err(format!(
                    "{path} holds {} logits, this run {}",
                    reference.len(),
                    kept.len()
                )
                .into());
            }
            let width = first_len(&runner)?;
            let (mut max_diff, mut identical) = (0f32, 0usize);
            for (ours, theirs) in kept.chunks(width).zip(reference.chunks(width)) {
                let same = ours
                    .iter()
                    .zip(theirs)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                identical += usize::from(same);
                for (a, b) in ours.iter().zip(theirs) {
                    max_diff = max_diff.max((a - b).abs());
                }
            }
            println!(
                "compared with {path}: {identical} of {} logits rows bit-identical, max abs difference {max_diff:e}",
                kept.len() / width
            );
        }
        Ok(())
    }

    fn first_len(runner: &Runner) -> R<usize> {
        Ok(runner.logits(0)?.len())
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
