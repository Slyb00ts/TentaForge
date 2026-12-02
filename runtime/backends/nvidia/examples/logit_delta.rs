// =============================================================================
// File: logit_delta.rs
// Description: The logits of the dense llama engine's prompt attention (the split tile kernel) at the end of every 64-row chunk of
//              the model's own greedy continuations of short seeds, written by one run and compared by another (per-position max and mean
//              |dlogit|, whether the argmax flips, the top-1/top-2 margin and its change, the negative log-likelihood of the text's next token under each).
//              The accumulation width of the attention products is the last argument: `native` (the architecture's rule) or `f32`.
// Example: cargo run --release -p tenta-backend-nvidia --example logit_delta -- <gguf> write|compare <file> [sequences] [length] [native|f32]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::env;
    use tenta_backend_nvidia::{
        dense::DenseEngine,
        driver::Driver,
        emitter::kernels::paged_flash::AttentionAccumulate,
        engine::{CUDA_POOL_BLOCK_POSITIONS, EngineLimits, StepRow},
        loader::GgufFile,
    };
    let args: Vec<String> = env::args().collect();
    let (write, path) = (args[2] == "write", args[3].clone());
    let sequences: usize = args.get(4).map_or(24, |v| v.parse().unwrap());
    let length: usize = args.get(5).map_or(1280, |v| v.parse().unwrap());
    let accumulate = match args.get(6).map(String::as_str) {
        Some("f32") => Some(AttentionAccumulate::F32),
        Some("f16") => Some(AttentionAccumulate::F16),
        _ => None,
    };
    let mut file = GgufFile::open(&args[1])?;
    let card = Driver::load()?.open(0)?;
    let max_blocks = (length + 64).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize) + 1;
    let limits = EngineLimits {
        seats: 1,
        pool_blocks: max_blocks,
        max_blocks,
        max_rows: 256,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: accumulate,
    };
    let mut engine = DenseEngine::from_gguf(&card, &mut file, limits, None)?;
    engine.set_table_row(0, &(0..max_blocks as u32).collect::<Vec<_>>())?;
    engine.set_half_prompt_attention(true)?;
    let top = |l: &[f32]| {
        let (mut a, mut b) = (usize::MAX, usize::MAX);
        for (i, v) in l.iter().enumerate() {
            if a == usize::MAX || *v > l[a] {
                b = a;
                a = i;
            } else if b == usize::MAX || *v > l[b] {
                b = i;
            }
        }
        (a, l[a] - l[b])
    };
    let log_prob = |l: &[f32], id: usize| {
        let max = l.iter().copied().fold(f32::MIN, f32::max);
        let sum: f64 = l.iter().map(|v| f64::from(v - max).exp()).sum();
        f64::from(l[id] - max) - sum.ln()
    };
    let mut stored: Vec<u8> = Vec::new();
    let mut id_store: Vec<u8> = Vec::new();
    let id_file = if write {
        Vec::new()
    } else {
        std::fs::read(format!("{path}.ids"))?
    };
    let reference = if write {
        Vec::new()
    } else {
        std::fs::read(&path)?
    };
    let (
        mut positions,
        mut flips,
        mut worst,
        mut sum_mean,
        mut dm_sum,
        mut dm_max,
        mut nll_a,
        mut nll_b,
    ) = (0usize, 0usize, 0f32, 0f64, 0f64, 0f32, 0f64, 0f64);
    let mut cursor = 0usize;
    for s in 0..sequences {
        let ids_path = format!("{path}.ids");
        let ids: Vec<u32> = if write {
            let mut ids: Vec<u32> = vec![1, 2000 + 997 * s as u32, 3000 + 131 * s as u32];
            let mut position = 0u32;
            let mut feed = ids.clone();
            while ids.len() < length {
                let rows: Vec<StepRow> = feed
                    .iter()
                    .enumerate()
                    .map(|(n, t)| StepRow {
                        slot: 0,
                        token: *t,
                        position: position + n as u32,
                    })
                    .collect();
                engine.step(&rows, rows.len())?;
                position += rows.len() as u32;
                let (next, _) = top(&engine.logits(rows.len() - 1)?);
                ids.push(next as u32);
                feed = vec![next as u32];
            }
            id_store.extend(ids.iter().flat_map(|v| v.to_le_bytes()));
            let _ = &ids_path;
            ids
        } else {
            let bytes = &id_file[s * length * 4..(s + 1) * length * 4];
            (0..length)
                .map(|i| {
                    u32::from_le_bytes([
                        bytes[4 * i],
                        bytes[4 * i + 1],
                        bytes[4 * i + 2],
                        bytes[4 * i + 3],
                    ])
                })
                .collect()
        };
        for (c, chunk) in ids.chunks(64).enumerate() {
            let rows: Vec<StepRow> = chunk
                .iter()
                .enumerate()
                .map(|(n, t)| StepRow {
                    slot: 0,
                    token: *t,
                    position: (c * 64 + n) as u32,
                })
                .collect();
            engine.step_prompt(&rows, rows.len())?;
            let logits = engine.logits(rows.len() - 1)?;
            let next_id = ids.get(c * 64 + chunk.len()).copied();
            if write {
                for v in &logits {
                    stored.extend_from_slice(&v.to_le_bytes());
                }
                continue;
            }
            let bytes = &reference[cursor..cursor + logits.len() * 4];
            let base: Vec<f32> = (0..logits.len())
                .map(|i| {
                    f32::from_le_bytes([
                        bytes[4 * i],
                        bytes[4 * i + 1],
                        bytes[4 * i + 2],
                        bytes[4 * i + 3],
                    ])
                })
                .collect();
            cursor += logits.len() * 4;
            let (ta, ma) = top(&base);
            let (tb, mb) = top(&logits);
            let diff = base.iter().zip(&logits).map(|(a, b)| (a - b).abs());
            worst = worst.max(diff.clone().fold(0f32, f32::max));
            sum_mean += f64::from(diff.sum::<f32>()) / logits.len() as f64;
            positions += 1;
            flips += usize::from(ta != tb);
            dm_sum += f64::from((ma - mb).abs());
            dm_max = dm_max.max((ma - mb).abs());
            if let Some(id) = next_id {
                nll_a -= log_prob(&base, id as usize);
                nll_b -= log_prob(&logits, id as usize);
            }
        }
    }
    if write {
        std::fs::write(&path, stored)?;
        std::fs::write(format!("{path}.ids"), id_store)?;
        println!("wrote {sequences} sequences of {length} to {path}");
    } else {
        println!(
            "{positions} positions: argmax flips {flips} ({:.2} %), max |dlogit| {worst:.4}, mean |dlogit| {:.5}, top-1 margin change mean {:.4} max {dm_max:.4}, NLL of the next token {:.4} -> {:.4} per position",
            100.0 * flips as f64 / positions as f64,
            sum_mean / positions as f64,
            dm_sum / positions as f64,
            nll_a / positions as f64,
            nll_b / positions as f64
        );
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {}
