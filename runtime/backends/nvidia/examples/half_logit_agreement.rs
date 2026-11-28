// =============================================================================
// File: half_logit_agreement.rs
// Description: Diagnostic: the logit deviation of the half-probability prompt attention (`set_half_prompt_attention`)
//              from the exact prompt attention on the dense llama engine. Each sequence is the model's own greedy
//              continuation of a short seed (in-distribution text); both modes prefill it in chunks of 256 and the
//              logits at every chunk's last row are compared (max and mean |dlogit| over the vocabulary, top-1
//              agreement, the exact top-1/top-2 margin).
// Example: cargo run --release -p tenta-backend-nvidia --example half_logit_agreement -- <gguf> [sequences] [length]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::env;
    use tenta_backend_nvidia::{
        dense::LlamaEngine,
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, EngineLimits, StepRow},
        loader::GgufFile,
    };
    let args: Vec<String> = env::args().collect();
    let sequences: usize = args.get(2).map_or(6, |v| v.parse().unwrap());
    let length: usize = args.get(3).map_or(1280, |v| v.parse().unwrap());
    let mut file = GgufFile::open(&args[1])?;
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let max_blocks = (length + 64).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize) + 1;
    let limits = EngineLimits {
        seats: 1,
        pool_blocks: max_blocks,
        max_blocks,
        max_rows: 256,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let mut engine = LlamaEngine::from_gguf(&card, &mut file, limits, None)?;
    engine.set_table_row(0, &(0..max_blocks as u32).collect::<Vec<_>>())?;
    let top2 = |l: &[f32]| {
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
    let (mut rows_total, mut agree, mut worst, mut sum_mean) = (0usize, 0usize, 0f32, 0f64);
    let mut disagree_margins = Vec::new();
    let mut margins = Vec::new();
    for s in 0..sequences {
        // the model's own greedy continuation of a seed: natural text for the model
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
            let (next, _) = top2(&engine.logits(rows.len() - 1)?);
            ids.push(next as u32);
            feed = vec![next as u32];
        }
        let mut per_mode = Vec::new();
        for half in [false, true] {
            engine.set_half_prompt_attention(half)?;
            let mut at_ends = Vec::new();
            for (c, chunk) in ids.chunks(256).enumerate() {
                let rows: Vec<StepRow> = chunk
                    .iter()
                    .enumerate()
                    .map(|(n, t)| StepRow {
                        slot: 0,
                        token: *t,
                        position: (c * 256 + n) as u32,
                    })
                    .collect();
                if half {
                    engine.step_prompt(&rows, rows.len())?;
                } else {
                    engine.step(&rows, rows.len())?;
                }
                at_ends.push(engine.logits(rows.len() - 1)?);
            }
            per_mode.push(at_ends);
        }
        for (e, h) in per_mode[0].iter().zip(&per_mode[1]) {
            let (te, margin) = top2(e);
            let (th, _) = top2(h);
            let diff = e.iter().zip(h).map(|(a, b)| (a - b).abs());
            let max = diff.clone().fold(0f32, f32::max);
            worst = worst.max(max);
            sum_mean += f64::from(diff.sum::<f32>()) / e.len() as f64;
            rows_total += 1;
            margins.push(margin);
            if te == th {
                agree += 1;
            } else {
                disagree_margins.push(margin);
            }
        }
    }
    margins.sort_by(f32::total_cmp);
    println!(
        "{rows_total} positions: top-1 agreement {agree}/{rows_total}, max |dlogit| {worst:.4}, mean |dlogit| {:.5}, exact margin median {:.3} min {:.4}; margins at disagreements: {disagree_margins:?}",
        sum_mean / rows_total as f64,
        margins[margins.len() / 2],
        margins[0]
    );
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {}
