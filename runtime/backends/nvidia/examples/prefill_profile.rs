// =============================================================================
// File: prefill_profile.rs
// Description: Times a prompt of `--chunks` chunks of `--rows` tokens of one seat through the first `--layers` layers
//              of the engine on one card, or of a tensor group with `--cards a,b,..` (diagnostic; the layers' kinds
//              follow the model: three recurrent, then one attention). Every chunk but the last leaves out the head;
//              `--dump f` writes the last row's logits, `--compare f` tells whether they are bit-identical; `--kernels`
//              turns the backend's kernel profile on and prints the last round's kernels by time.
// Example: cargo run --release -p tenta-backend-nvidia --example prefill_profile -- <gguf> [--rows 256] [--layers 4] [--pos 0] [--chunks 1] [--cards 0,4] [--table-blocks n] [--half] [--rounds n] [--dump f] [--compare f] [--kernels]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, path::Path, time::Instant};

    use tenta_backend_nvidia::{
        driver::{Driver, profile},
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
        fn step(&mut self, rows: &[StepRow], per_seat: usize, headless: bool) -> R<()> {
            match self {
                Self::One(engine) => engine.step_prompt(rows, per_seat, headless)?,
                Self::Group(group) => group.step_prompt(rows, per_seat, headless)?,
            }
            Ok(())
        }

        fn reset_slot(&self, slot: usize) -> R<()> {
            match self {
                Self::One(engine) => engine.reset_slot(slot)?,
                Self::Group(group) => group.reset_slot(slot)?,
            }
            Ok(())
        }

        fn logits(&self, row: usize) -> R<Vec<f32>> {
            Ok(match self {
                Self::One(engine) => engine.logits(row)?,
                Self::Group(group) => group.logits(row)?,
            })
        }
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let value = |name: &str| args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone());
        let flag = |name: &str, d: usize| value(name).map_or(d, |v| v.parse().unwrap());
        let (rows, layers, pos, chunks) = (
            flag("--rows", 256),
            flag("--layers", 4),
            flag("--pos", 0),
            flag("--chunks", 1),
        );
        let cards: Vec<u32> = value("--cards").map_or_else(
            || vec![0],
            |v| v.split(',').map(|c| c.trim().parse().unwrap()).collect(),
        );
        if args.iter().any(|a| a == "--kernels") {
            tenta_backend_nvidia::diagnostics::kernel_profile();
        }
        let driver = Driver::load()?;
        let opened = cards
            .iter()
            .map(|&o| driver.open(o))
            .collect::<Result<Vec<_>, _>>()?;
        let max_blocks = (pos + chunks * rows + 1)
            .div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize)
            .max(flag("--table-blocks", 0));
        let limits = EngineLimits {
            seats: 1,
            pool_blocks: max_blocks,
            max_blocks,
            max_rows: rows,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let table: Vec<u32> = (0..max_blocks as u32).collect();
        let mut runner = if opened.len() == 1 {
            let mut file = GgufFile::open(&args[1])?;
            let mut engine = Engine::from_gguf(&opened[0], &mut file, limits, Some(layers))?;
            engine.set_table_row(0, &table)?;
            Runner::One(Box::new(engine))
        } else {
            let mut group =
                TensorGroup::<Engine>::load(&opened, Path::new(&args[1]), limits, Some(layers))?;
            group.set_table_row(0, &table)?;
            Runner::Group(group)
        };
        if let Some(dir) = value("--drafter") {
            let config = std::fs::read(format!("{dir}/config.json"))?;
            let weights = std::fs::read(format!("{dir}/model.safetensors"))?;
            let image = tenta_serving::dflash::DFlashImage::convert_dflash2(&config, &weights, 16)
                .map_err(|e| format!("{e:?}"))?;
            let Runner::One(engine) = &mut runner else {
                return Err("--drafter runs on one card".into());
            };
            engine.attach_dflash(&image.shape, &image.bytes)?;
        }
        if args.iter().any(|a| a == "--half") {
            match &mut runner {
                Runner::One(engine) => engine.set_half_prompt_attention(true)?,
                Runner::Group(group) => group.set_half_prompt_attention(true)?,
            }
        }
        let make = |p0: usize| -> Vec<StepRow> {
            (0..rows)
                .map(|i| StepRow {
                    slot: 0,
                    token: 1000 + ((p0 + i) as u32 * 7) % 5000,
                    position: (p0 + i) as u32,
                })
                .collect()
        };
        if pos > 0 {
            runner.step(&make(0).into_iter().take(1).collect::<Vec<_>>(), 1, false)?;
        }
        let mut kept = Vec::new();
        let rounds = flag("--rounds", 3);
        for round in 0..rounds {
            runner.reset_slot(0)?;
            profile::reset();
            let started = Instant::now();
            for chunk in 0..chunks {
                // `--prompt-end n`: the drafter passes over a chunk that ends a ring before n (ABI 48)
                if let (Some(end), Runner::One(engine)) = (value("--prompt-end"), &mut runner) {
                    let end: usize = end.parse()?;
                    engine.set_pass_over(pos + chunk * rows + rows + 4096 <= end);
                }
                runner.step(&make(pos + chunk * rows), rows, chunk + 1 < chunks)?;
            }
            if let Runner::One(engine) = &mut runner {
                engine.set_pass_over(false);
            }
            let ms = started.elapsed().as_secs_f64() * 1e3;
            println!(
                "round {round}: cards {cards:?}, {chunks} chunks of {rows} rows through {layers} layers in {ms:.1} ms \
                 ({:.1} ms a chunk, {:.0} prompt tokens/s)",
                ms / chunks as f64,
                (chunks * rows) as f64 / ms * 1e3
            );
            if round + 1 == rounds {
                // with --kernels: the kernels of the last round, by time (every rank's summed)
                for (name, count, ms) in profile::report()?.iter().take(16) {
                    println!("   {ms:>8.3} ms {count:>5} launches  {name}");
                }
                // the seat's last row: what the prompt decides
                kept = runner.logits(rows - 1)?;
            }
        }
        // what the prompt left in the seat, and what the next token decides from it: equal hashes across runs mean
        // equal recurrent state and cache
        let fnv = |bytes: &[u8]| {
            bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
            })
        };
        let state = match &runner {
            Runner::One(engine) => engine.snapshot_slot(0)?,
            Runner::Group(group) => group.snapshot_slot(0)?,
        };
        let next = StepRow {
            slot: 0,
            token: 77,
            position: (pos + chunks * rows) as u32,
        };
        runner.step(&[next], 1, false)?;
        let decided: Vec<u8> = runner
            .logits(0)?
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        println!(
            "seat state hash {:016x}, last prompt row logits hash {:016x}, next decode row logits hash {:016x}",
            fnv(&state),
            fnv(&kept
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()),
            fnv(&decided)
        );
        if let Some(path) = value("--dump") {
            let bytes: Vec<u8> = kept.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(&path, bytes)?;
            println!("dumped the last row's logits to {path}");
        }
        if let Some(path) = value("--compare") {
            let reference = f32_values(&std::fs::read(&path)?);
            if reference.len() != kept.len() {
                return Err(format!(
                    "{path} holds {} logits, this run {}",
                    reference.len(),
                    kept.len()
                )
                .into());
            }
            let differ = kept
                .iter()
                .zip(&reference)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            println!(
                "compared with {path}: {differ} of {} logits differ in their bits",
                kept.len()
            );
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
