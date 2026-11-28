// =============================================================================
// File: greedy_tokens.rs
// Description: Diagnostic: the greedy tokens a GGUF model answers after the prompt ids `1..=N` (the frozen prompt of
//              the AMD and Metal references), through the engine directly.
// Example: cargo run --release -p tenta-backend-nvidia --example greedy_tokens -- <gguf> [prompt tokens] [new tokens]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::env;

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{Engine, EngineLimits, StepRow},
        loader::GgufFile,
    };

    pub fn main() -> Result<(), Box<dyn std::error::Error>> {
        let args: Vec<String> = env::args().collect();
        let prompt: usize = args.get(2).map_or(512, |v| v.parse().unwrap_or(512));
        let new_tokens: usize = args.get(3).map_or(6, |v| v.parse().unwrap_or(6));
        let mut file = GgufFile::open(&args[1])?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let blocks = ((prompt + new_tokens).div_ceil(16) + 1) as usize;
        let limits = EngineLimits {
            seats: 2,
            pool_blocks: 2 * blocks,
            max_blocks: blocks,
            max_rows: 1024,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = Engine::from_gguf(&card, &mut file, limits, None)?;
        let row: Vec<u32> = (0..blocks as u32).collect();
        engine.set_table_row(0, &row)?;
        engine.reset_slot(0)?;
        let ids: Vec<u32> = if env::var("NATURAL").is_ok() {
            (0..prompt as u32)
                .map(|n| 1000 + (n * 37 + n * n) % 20000)
                .collect()
        } else {
            (1..=prompt as u32).collect()
        };
        let mut last = Vec::new();
        let width = if env::var("ONEBYONE").is_ok() { 1 } else { 256 };
        for (index, chunk) in ids.chunks(width).enumerate() {
            let rows: Vec<StepRow> = chunk
                .iter()
                .enumerate()
                .map(|(n, token)| StepRow {
                    slot: 0,
                    token: *token,
                    position: (index * width + n) as u32,
                })
                .collect();
            engine.step(&rows, rows.len())?;
            last = engine.logits(rows.len() - 1)?;
        }
        let argmax = |logits: &[f32]| {
            logits
                .iter()
                .enumerate()
                .fold(
                    (0usize, f32::MIN),
                    |best, (i, v)| if *v > best.1 { (i, *v) } else { best },
                )
        };
        if let Ok(path) = env::var("DUMP_LOGITS") {
            let bytes: Vec<u8> = last.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(path, bytes)?;
        }
        let mut out = Vec::new();
        let (mut token, mut value) = argmax(&last);
        for step in 0..new_tokens {
            out.push((token, value));
            engine.step(
                &[StepRow {
                    slot: 0,
                    token: token as u32,
                    position: (prompt + step) as u32,
                }],
                1,
            )?;
            (token, value) = argmax(&engine.logits(0)?);
        }
        println!(
            "tokens {:?}",
            out.iter().map(|(t, _)| *t).collect::<Vec<_>>()
        );
        println!(
            "logits {:?}",
            out.iter().map(|(_, v)| *v).collect::<Vec<_>>()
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
