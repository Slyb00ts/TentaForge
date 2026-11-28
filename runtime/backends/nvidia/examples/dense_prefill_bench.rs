// =============================================================================
// File: dense_prefill_bench.rs
// Description: Times prefill chunks of the dense llama engine (`dense::LlamaEngine`): `--rows` tokens of one seat at
//              `--chunks` consecutive chunk positions, the warm median a chunk and the tokens a second (diagnostic; run it
//              under `nsys profile` for the kernels' share).
// Example: cargo run --release -p tenta-backend-nvidia --example dense_prefill_bench -- <gguf> [--rows 256] [--chunks 4]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{env, time::Instant};
    use tenta_backend_nvidia::{
        dense::LlamaEngine,
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, EngineLimits, StepRow},
        loader::GgufFile,
    };
    let args: Vec<String> = env::args().collect();
    let flag = |name: &str, d: usize| {
        args.windows(2)
            .find(|w| w[0] == name)
            .map_or(d, |w| w[1].parse().unwrap())
    };
    let (rows, chunks) = (flag("--rows", 256), flag("--chunks", 4));
    let mut file = GgufFile::open(&args[1])?;
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let positions = rows * (chunks + 1) + 1024;
    let max_blocks = positions.div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize) + 1;
    let limits = EngineLimits {
        seats: 1,
        pool_blocks: max_blocks,
        max_blocks,
        max_rows: rows,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let mut engine = LlamaEngine::from_gguf(&card, &mut file, limits, None)?;
    engine.set_table_row(0, &(0..max_blocks as u32).collect::<Vec<_>>())?;
    let half = args.iter().any(|a| a == "--half");
    if half {
        engine.set_half_prompt_attention(true)?;
    }
    let mut times = Vec::new();
    for round in 0..3 {
        for chunk in 0..chunks {
            let start = chunk * rows;
            let step: Vec<StepRow> = (0..rows)
                .map(|i| StepRow {
                    slot: 0,
                    token: 1000 + ((start + i) % 5000) as u32,
                    position: (start + i) as u32,
                })
                .collect();
            let t = Instant::now();
            if half {
                engine.step_prompt(&step, rows)?;
            } else {
                engine.step(&step, rows)?;
            }
            let seconds = t.elapsed().as_secs_f64();
            if round > 0 {
                times.push(seconds);
            }
        }
    }
    if let Some(steps) = args
        .windows(2)
        .find(|w| w[0] == "--decode")
        .map(|w| w[1].parse::<usize>().unwrap())
    {
        // single-row decode steps after a short prompt: the median step and the weights' rate
        let mut token = 1000u32;
        let position = (chunks * rows) as u32;
        let mut each = Vec::new();
        for i in 0..steps {
            let t = Instant::now();
            engine.step(
                &[StepRow {
                    slot: 0,
                    token,
                    position,
                }],
                1,
            )?;
            let seconds = t.elapsed().as_secs_f64();
            if i >= 8 {
                each.push(seconds);
            }
            token = 1000 + (i as u32 * 7) % 5000;
        }
        each.sort_by(f64::total_cmp);
        println!(
            "decode steps at positions {}..: median {:.2} ms, {:.1} tokens/s",
            chunks * rows,
            each[each.len() / 2] * 1e3,
            1.0 / each[each.len() / 2]
        );
    }
    times.sort_by(f64::total_cmp);
    let median = times[times.len() / 2];
    println!(
        "prefill chunks of {rows} tokens: median {:.1} ms, {:.0} tokens/s",
        median * 1e3,
        rows as f64 / median
    );
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {}
