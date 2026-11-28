// =============================================================================
// File: decode_rows.rs
// Description: Diagnostic: the time of one decode step of `rows` seats (one token each, all at one position) for several row
//              counts, through the whole engine.
// Example: cargo run --release -p tenta-backend-nvidia --example decode_rows -- <gguf> [layers]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, time::Instant};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{Engine, EngineLimits, StepRow},
        loader::GgufFile,
    };

    pub fn main() -> Result<(), Box<dyn std::error::Error>> {
        let args: Vec<String> = env::args().collect();
        let layers = args.get(2).map(|s| s.parse().unwrap());
        let mut file = GgufFile::open(&args[1])?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let seats = 64usize;
        let blocks = 4usize;
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * blocks,
            max_blocks: blocks,
            max_rows: 64,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = Engine::from_gguf(&card, &mut file, limits, layers)?;
        for slot in 0..seats {
            let row: Vec<u32> = (0..blocks as u32)
                .map(|b| slot as u32 * blocks as u32 + b)
                .collect();
            engine.set_table_row(slot, &row)?;
        }
        let counts: Vec<usize> = if args.len() > 3 {
            args[3..].iter().map(|v| v.parse().unwrap()).collect()
        } else {
            vec![1, 4, 8, 16, 32, 64]
        };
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
            let started = Instant::now();
            let n = 5;
            for _ in 0..n {
                engine.step(&step, 1)?;
            }
            let ms = started.elapsed().as_secs_f64() * 1e3 / f64::from(n);
            println!(
                "{rows} rows: {ms:.1} ms a step, {:.1} ms a row",
                ms / rows as f64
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
