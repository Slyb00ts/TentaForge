// =============================================================================
// File: decode_ride_check.rs
// Description: Device check of a decode stream that rides one mixed pass in the middle. Seat A prefills a long prompt and
//              decodes greedily for N steps alone; seat B does the same but at step K its decode row is sent as a one-row
//              prompt call (as the plugin does for a decode row beside a prompt chunk) after a prompt chunk of a third seat. Every step's logits of A and B must be equal bit for bit, the
//              decode steps running as the recorded graph the server replays.
// Example: cargo run --release -p tenta-backend-nvidia --example decode_ride_check -- <gguf> [--half] [--ride 3]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::env;
    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, StepRow},
        loader::GgufFile,
    };
    let args: Vec<String> = env::args().collect();
    let mut file = GgufFile::open(&args[1])?;
    let ride: usize = args
        .iter()
        .position(|a| a == "--ride")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let max_blocks = 2200usize.div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize) + 2;
    let limits = EngineLimits {
        seats: 8,
        pool_blocks: 8 * max_blocks,
        max_blocks,
        max_rows: 512,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let mut engine = Engine::from_gguf(&card, &mut file, limits, None)?;
    if args.iter().any(|a| a == "--half") {
        engine.set_half_prompt_attention(true)?;
    }
    for slot in 0..8u32 {
        let row: Vec<u32> = (0..max_blocks as u32)
            .map(|b| slot * max_blocks as u32 + b)
            .collect();
        engine.set_table_row(slot as usize, &row)?;
        engine.reset_slot(slot as usize)?;
    }
    engine.record_decode_graphs(1)?;
    let token = |salt: u64, i: usize| {
        1000 + ((i as u64 * 37 + i as u64 * i as u64 + salt * 101) % 20000) as u32
    };
    let prompt = 1338usize;
    let steps = 80usize;
    let argmax = |logits: &[f32]| -> u32 {
        let mut best = 0usize;
        for (i, v) in logits.iter().enumerate() {
            if *v > logits[best] {
                best = i;
            }
        }
        best as u32
    };
    let prefill = |engine: &mut Engine, slot: u32| -> Result<(), Box<dyn std::error::Error>> {
        let mut done = 0;
        while done < prompt {
            let count = (prompt - done).min(256);
            let rows: Vec<StepRow> = (done..done + count)
                .map(|i| StepRow {
                    slot,
                    token: token(1, i),
                    position: i as u32,
                })
                .collect();
            let last = done + count == prompt;
            engine.step_prompt(&rows, count, !last)?;
            done += count;
        }
        Ok(())
    };
    // seat A alone
    prefill(&mut engine, 0)?;
    let mut a_logits: Vec<Vec<f32>> = vec![engine.logits(prompt % 256 - 1)?];
    let mut next_token = argmax(&a_logits[0]);
    for step in 0..steps {
        engine.step(
            &[StepRow {
                slot: 0,
                token: next_token,
                position: (prompt + step) as u32,
            }],
            1,
        )?;
        let l = engine.logits(0)?;
        next_token = argmax(&l);
        a_logits.push(l);
    }
    // seat B, riding a mixed pass at step `ride`
    prefill(&mut engine, 1)?;
    let mut b_logits: Vec<Vec<f32>> = vec![engine.logits(prompt % 256 - 1)?];
    let mut next_token = argmax(&b_logits[0]);
    for step in 0..steps {
        if step == ride {
            // the call the plugin makes for a decode row beside a prompt chunk: a one-row prompt call of its own
            let rows: Vec<StepRow> = (0..256)
                .map(|i| StepRow {
                    slot: 2,
                    token: token(2, i),
                    position: i as u32,
                })
                .collect();
            engine.step_prompt(&rows, 256, true)?;
            engine.step_prompt(
                &[StepRow {
                    slot: 1,
                    token: next_token,
                    position: (prompt + step) as u32,
                }],
                1,
                false,
            )?;
        } else {
            engine.step(
                &[StepRow {
                    slot: 1,
                    token: next_token,
                    position: (prompt + step) as u32,
                }],
                1,
            )?;
        }
        let l = engine.logits(0)?;
        next_token = argmax(&l);
        b_logits.push(l);
    }
    let mut first_bad = None;
    for (i, (a, b)) in a_logits.iter().zip(&b_logits).enumerate() {
        if a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits()) {
            first_bad = Some(i);
            break;
        }
    }
    match first_bad {
        None => println!("ALL IDENTICAL over {steps} decode steps with a ride at step {ride}"),
        Some(i) => {
            println!("DIFFERENCES from step {i} (the ride is step {})", ride + 1);
            std::process::exit(1);
        }
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {}
