// =============================================================================
// File: decode_step.rs
// Description: A whole Qwen 3.8 (qwen35 hybrid, MXFP4 W4A4 file) forward pass on the GB10 through `engine::Engine`, one
//              token at a time. Prints the top two logits of every position that decides a token, for comparison with
//              `qwen35-cpu-reference` (same `--tokens`, `--show`).
// Example: cargo run --release -p tenta-backend-nvidia --example decode_step -- <gguf> <tokens a,b,..> [--show a,b,..] [--layers N] [--predict K]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, io, time::Instant};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, StepRow},
        loader::GgufFile,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    fn top_two(row: &[f32]) -> ((usize, f32), (usize, f32)) {
        let mut best = ((0, f32::NEG_INFINITY), (0, f32::NEG_INFINITY));
        for (token, logit) in row.iter().copied().enumerate() {
            if logit > best.0.1 {
                best.1 = best.0;
                best.0 = (token, logit);
            } else if logit > best.1.1 {
                best.1 = (token, logit);
            }
        }
        best
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let tokens: Vec<u32> = args[2]
            .split(',')
            .map(|s| s.trim().parse())
            .collect::<Result<_, _>>()?;
        let (mut show, mut layers_limit, mut predict) = (Vec::<u32>::new(), None, 0usize);
        let mut it = args[3..].iter();
        while let Some(flag) = it.next() {
            let value = it
                .next()
                .ok_or_else(|| io::Error::other(format!("{flag} needs a value")))?;
            match flag.as_str() {
                "--show" => {
                    show = value
                        .split(',')
                        .map(|s| s.trim().parse())
                        .collect::<Result<_, _>>()?
                }
                "--layers" => layers_limit = Some(value.parse()?),
                "--predict" => predict = value.parse()?,
                other => return Err(format!("unknown argument {other}").into()),
            }
        }
        let started = Instant::now();
        let mut file = GgufFile::open(&args[1])?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let steps_total = tokens.len() + predict;
        let max_blocks = (steps_total + 1).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let limits = EngineLimits {
            seats: 1,
            pool_blocks: max_blocks,
            max_blocks,
            max_rows: 1,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = Engine::from_gguf(&card, &mut file, limits, layers_limit)?;
        engine.set_table_row(0, &(0..max_blocks as u32).collect::<Vec<_>>())?;
        println!(
            "decode_step on {} weights resident {:.1}s",
            card.info().name,
            started.elapsed().as_secs_f64()
        );
        let mut sequence = tokens.clone();
        let mut produced = Vec::new();
        let run_started = Instant::now();
        for step in 0..steps_total {
            engine.step(
                &[StepRow {
                    slot: 0,
                    token: sequence[step],
                    position: step as u32,
                }],
                1,
            )?;
            if step + 1 >= tokens.len() {
                let logits = engine.logits(0)?;
                let (top, second) = top_two(&logits);
                println!(
                    "decode_step step={} position={step} top={} logit={:.6} runner_up={} logit={:.6}",
                    step + 1 - tokens.len(),
                    top.0,
                    top.1,
                    second.0,
                    second.1
                );
                if !show.is_empty() {
                    let shown: Vec<String> = show
                        .iter()
                        .map(|id| format!("{id}:{:.6}", logits[*id as usize]))
                        .collect();
                    println!("decode_step shown={}", shown.join(","));
                }
                produced.push(top.0 as u32);
                if step + 1 < steps_total {
                    sequence.push(top.0 as u32);
                }
            }
        }
        println!(
            "predicted tokens: {produced:?}; forward passes {:.1}s total",
            run_started.elapsed().as_secs_f64()
        );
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
