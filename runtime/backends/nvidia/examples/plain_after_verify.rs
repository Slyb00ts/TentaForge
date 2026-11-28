// =============================================================================
// File: plain_after_verify.rs
// Description: Diagnostic: the time of a plain one-row decode step (the recorded graph) before verification is enabled, with
//              it enabled, and after verify rounds with their commits, on one seat at a long position.
// Example: cargo run --release -p tenta-backend-nvidia --example plain_after_verify -- <gguf>
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{env, time::Instant};
    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, SpeculativeRun, StepRow},
        loader::GgufFile,
    };
    let args: Vec<String> = env::args().collect();
    let mut file = GgufFile::open(&args[1])?;
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let max_blocks = 1400usize.div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize) + 2;
    let limits = EngineLimits {
        seats: 4,
        pool_blocks: 4 * max_blocks,
        max_blocks,
        max_rows: 512,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let mut engine = Engine::from_gguf(&card, &mut file, limits, None)?;
    for slot in 0..4u32 {
        let row: Vec<u32> = (0..max_blocks as u32)
            .map(|b| slot * max_blocks as u32 + b)
            .collect();
        engine.set_table_row(slot as usize, &row)?;
        engine.reset_slot(slot as usize)?;
    }
    engine.record_decode_graphs(1)?;
    let token = |i: usize| 1000 + ((i * 37 + i * i) % 20000) as u32;
    let mut done = 0;
    while done < 800 {
        let count = (800 - done).min(256);
        let rows: Vec<StepRow> = (done..done + count)
            .map(|i| StepRow {
                slot: 0,
                token: token(i),
                position: i as u32,
            })
            .collect();
        engine.step_prompt(&rows, count, true)?;
        done += count;
    }
    let mut position = 800usize;
    let time_plain = |engine: &mut Engine,
                      position: &mut usize,
                      label: &str|
     -> Result<(), Box<dyn std::error::Error>> {
        let started = Instant::now();
        for _ in 0..100 {
            engine.step_picks(&[StepRow {
                slot: 0,
                token: 5,
                position: *position as u32,
            }])?;
            *position += 1;
        }
        println!(
            "{label}: {:.3} ms a plain step",
            started.elapsed().as_secs_f64() * 10.0
        );
        Ok(())
    };
    time_plain(&mut engine, &mut position, "verification off")?;
    engine.enable_verify(8)?;
    time_plain(&mut engine, &mut position, "verification enabled")?;
    for _ in 0..20 {
        let tokens: Vec<u32> = (0..6).map(|i| token(position + i)).collect();
        engine.verify_step(&[SpeculativeRun {
            slot: 0,
            first: position as u32,
            tokens: tokens.clone(),
        }])?;
        engine.commit_verified(&[(0, 3)])?;
        position += 3;
    }
    time_plain(&mut engine, &mut position, "after 20 verify rounds")?;
    time_plain(&mut engine, &mut position, "and again")?;
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {}
