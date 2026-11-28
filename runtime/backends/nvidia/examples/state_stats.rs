// =============================================================================
// File: state_stats.rs
// Description: Diagnostic: the magnitudes of the recurrent state a prompt leaves in every delta layer (largest
//              absolute value, rms, share below 2^-9 and 2^-14 of the largest), the figures a lower-precision state
//              storage is judged by.
// Example: cargo run --release -p tenta-backend-nvidia --example state_stats -- <gguf> [prompt tokens]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[allow(clippy::chunks_exact_to_as_chunks)]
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
        let mut file = GgufFile::open(&args[1])?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let blocks = prompt.div_ceil(16) + 2;
        let limits = EngineLimits {
            seats: 1,
            pool_blocks: blocks,
            max_blocks: blocks,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = Engine::from_gguf(&card, &mut file, limits, None)?;
        engine.set_table_row(0, &(0..blocks as u32).collect::<Vec<_>>())?;
        engine.reset_slot(0)?;
        // varied tokens: a repeating natural-looking range of ids
        let ids: Vec<u32> = (0..prompt as u32)
            .map(|n| 1000 + (n * 37 + n * n) % 20000)
            .collect();
        for (index, chunk) in ids.chunks(256).enumerate() {
            let rows: Vec<StepRow> = chunk
                .iter()
                .enumerate()
                .map(|(n, token)| StepRow {
                    slot: 0,
                    token: *token,
                    position: (index * 256 + n) as u32,
                })
                .collect();
            engine.step(&rows, rows.len())?;
        }
        let page = engine.snapshot_slot(0)?;
        let shape = engine.shape();
        let window = (shape.taps
            * (shape.key_heads * shape.width * 2 + shape.value_heads * shape.width))
            as usize
            * 4;
        let state = (shape.value_heads * shape.width * shape.width) as usize * 4;
        let layer = window + state;
        for l in 0..page.len() / layer {
            let values: Vec<f32> = page[l * layer + window..(l + 1) * layer]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let max = values.iter().fold(0f32, |a, v| a.max(v.abs()));
            let rms = (values.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>()
                / values.len() as f64)
                .sqrt();
            let small = values
                .iter()
                .filter(|v| v.abs() < max * 2f32.powi(-9))
                .count() as f64
                / values.len() as f64;
            if l % 8 == 0 || l == page.len() / layer - 1 {
                println!(
                    "delta layer {l}: max {max:.4}, rms {rms:.5}, below max*2^-9: {:.1}%",
                    small * 100.0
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

/// These instruments drive an NVIDIA card through the Linux driver layer.
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {
    eprintln!("this instrument needs Linux and an NVIDIA card");
}
