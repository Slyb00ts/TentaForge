// =============================================================================
// File: decode_profile.rs
// Description: Diagnostic: the whole hybrid model's decode step of `rows` seats, timed as a whole and per kernel
//              (the backend's kernel profile, turned on here: every launch bracketed by events, no graph), to see where a
//              step's time goes. Not the serving path.
// Example: cargo run --release -p tenta-backend-nvidia --example decode_profile -- <gguf> [rows ...]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, time::Instant};

    use tenta_backend_nvidia::{
        driver::{Driver, profile},
        engine::{Engine, EngineLimits, StepRow},
        loader::GgufFile,
    };

    pub fn main() -> Result<(), Box<dyn std::error::Error>> {
        let args: Vec<String> = env::args().collect();
        let counts: Vec<usize> = if args.len() > 2 {
            args[2..].iter().map(|v| v.parse().unwrap()).collect()
        } else {
            vec![1, 8]
        };
        let seats = counts.iter().copied().max().unwrap_or(1);
        let mut file = GgufFile::open(&args[1])?;
        tenta_backend_nvidia::diagnostics::kernel_profile();
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let blocks = 4usize;
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * blocks,
            max_blocks: blocks,
            max_rows: seats.max(8),
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = Engine::from_gguf(&card, &mut file, limits, None)?;
        for slot in 0..seats {
            let row: Vec<u32> = (0..blocks as u32)
                .map(|b| slot as u32 * blocks as u32 + b)
                .collect();
            engine.set_table_row(slot, &row)?;
        }
        for rows in counts {
            let step: Vec<StepRow> = (0..rows)
                .map(|s| StepRow {
                    slot: s as u32,
                    token: 1000 + s as u32,
                    position: 20,
                })
                .collect();
            for s in 0..rows {
                engine.reset_slot(s)?;
            }
            engine.step(&step, 1)?;
            profile::reset();
            let started = Instant::now();
            let n = 3_u32;
            for _ in 0..n {
                engine.step(&step, 1)?;
            }
            let ms = started.elapsed().as_secs_f64() * 1e3 / f64::from(n);
            println!("== {rows} rows: {ms:.2} ms a step");
            let report = profile::report()?;
            // what the plugin ABI adds to a step: every row's logits to the host, then a host scan of each
            let mut read = 0.0;
            let mut scan = 0.0;
            for _ in 0..n {
                engine.step(&step, 1)?;
                let t = Instant::now();
                let mut all = Vec::new();
                for row in 0..rows {
                    all.push(engine.logits(row)?);
                }
                read += t.elapsed().as_secs_f64() * 1e3;
                let t = Instant::now();
                let mut best = 0usize;
                for row in &all {
                    let mut top = f32::MIN;
                    for (i, v) in row.iter().enumerate() {
                        if *v > top {
                            top = *v;
                            best = i;
                        }
                    }
                }
                std::hint::black_box(best);
                scan += t.elapsed().as_secs_f64() * 1e3;
            }
            println!(
                "   logits to host {:.2} ms, host argmax {:.2} ms (a step of {rows} rows)",
                read / f64::from(n),
                scan / f64::from(n)
            );
            let total: f64 = report.iter().map(|r| r.2).sum::<f64>() / f64::from(n);
            println!("   kernels (sum of event spans): {total:.2} ms a step");
            for (name, count, kernel_ms) in report.iter().take(14) {
                println!(
                    "   {:>7.3} ms {:>5} launches  {name}",
                    kernel_ms / f64::from(n),
                    *count / u64::from(n)
                );
            }
        }
        Ok(())
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    real::main()
}

/// These instruments drive an NVIDIA card through the driver layer.
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {
    eprintln!("this instrument needs Linux or Windows and an NVIDIA card");
}
