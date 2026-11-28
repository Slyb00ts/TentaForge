// =============================================================================
// File: engine_half_attention_quality.rs
// Description: The half-probability prompt attention (`Engine::set_half_prompt_attention`, `paged_flash_prompt_f16`)
//              against the exact prompt attention on the hybrid engine (Qwen), on real text: the prompts of a prompt-id
//              file (a JSON list of id lists) joined into one long prompt of `--tokens` ids, prefilled in chunks of 256
//              in each mode; at every chunk's last row the logits are compared (top-1 agreement, mean KL(exact || f16),
//              largest logit difference, the negative log-likelihood of the text's next token under each). The f16
//              prefill is run again in chunks of 128: the logits at the positions both chunkings end on must be the same
//              bits (a row's half-precision attention does not depend on its chunk). Diagnostic harness.
// Example: cargo run --release -p tenta-backend-nvidia --example engine_half_attention_quality -- <gguf> <ids.json> [--tokens 16384]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, time::Instant};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, StepRow},
        loader::GgufFile,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;
    /// Each chunk's last position and its logits.
    type Ends = Vec<(usize, Vec<f32>)>;

    /// Every flat `[...]` list of numbers in `text`, in order.
    fn id_lists(text: &str) -> Vec<Vec<u32>> {
        let mut lists = Vec::new();
        let mut rest = text;
        while let Some(open) = rest.find('[') {
            let after = &rest[open + 1..];
            let close = after.find(']').unwrap_or(after.len());
            let inner = &after[..close];
            if !inner.contains('[') {
                let ids: Option<Vec<u32>> =
                    inner.split(',').map(|n| n.trim().parse().ok()).collect();
                if let Some(ids) = ids.filter(|ids| !ids.is_empty()) {
                    lists.push(ids);
                }
                rest = &after[close.min(after.len())..];
            } else {
                rest = after;
            }
        }
        lists
    }

    /// `log(sum(exp(x)))`, in `f64`.
    fn log_sum_exp(logits: &[f32]) -> f64 {
        let max = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        max + logits
            .iter()
            .map(|&x| (f64::from(x) - max).exp())
            .sum::<f64>()
            .ln()
    }

    /// The logits at the last row of every chunk of `chunk` tokens, with the prefill's seconds.
    fn prefill(engine: &mut Engine, tokens: &[u32], chunk: usize) -> R<(Ends, f64)> {
        engine.reset_slot(0)?;
        let started = Instant::now();
        let mut ends = Vec::new();
        for (c, piece) in tokens.chunks(chunk).enumerate() {
            let rows: Vec<StepRow> = piece
                .iter()
                .enumerate()
                .map(|(n, &token)| StepRow {
                    slot: 0,
                    token,
                    position: (c * chunk + n) as u32,
                })
                .collect();
            engine.step_prompt(&rows, rows.len(), false)?;
            ends.push((c * chunk + piece.len() - 1, engine.logits(rows.len() - 1)?));
        }
        Ok((ends, started.elapsed().as_secs_f64()))
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        if args.len() < 3 {
            return Err("engine_half_attention_quality <gguf> <ids.json> [--tokens n]".into());
        }
        let wanted: usize = args
            .windows(2)
            .find(|w| w[0] == "--tokens")
            .map_or(Ok(16_384), |w| w[1].parse())?;
        let mut tokens: Vec<u32> = id_lists(&std::fs::read_to_string(&args[2])?)
            .into_iter()
            .flatten()
            .collect();
        tokens.truncate(wanted + 1);
        let tokens = tokens;
        let prompt = &tokens[..tokens.len() - 1];
        let max_blocks = tokens.len().div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize) + 1;
        let limits = EngineLimits {
            seats: 1,
            pool_blocks: max_blocks,
            max_blocks,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut file = GgufFile::open(&args[1])?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let mut engine = Engine::from_gguf(&card, &mut file, limits, None)?;
        engine.set_table_row(0, &(0..max_blocks as u32).collect::<Vec<_>>())?;
        let (exact, t_exact) = prefill(&mut engine, prompt, 256)?;
        engine.set_half_prompt_attention(true)?;
        let (half, t_half) = prefill(&mut engine, prompt, 256)?;
        let (half_128, _) = prefill(&mut engine, prompt, 128)?;
        let n = exact.len();
        let (mut nll_exact, mut nll_half, mut kl, mut worst, mut agree) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f32, 0usize);
        let top = |l: &[f32]| (0..l.len()).max_by(|&i, &j| l[i].total_cmp(&l[j]));
        for ((position, a), (_, b)) in exact.iter().zip(&half) {
            let next = tokens[position + 1] as usize;
            let (la, lb) = (log_sum_exp(a), log_sum_exp(b));
            nll_exact += la - f64::from(a[next]);
            nll_half += lb - f64::from(b[next]);
            kl += a
                .iter()
                .zip(b)
                .map(|(&x, &y)| {
                    let p = (f64::from(x) - la).exp();
                    p * ((f64::from(x) - la) - (f64::from(y) - lb))
                })
                .sum::<f64>();
            worst = worst.max(
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max),
            );
            agree += usize::from(top(a) == top(b));
        }
        // the positions both chunkings end on: the f16 bits must not depend on the chunk
        let differing = half
            .iter()
            .filter(|(position, logits)| {
                half_128
                    .iter()
                    .find(|(p, _)| p == position)
                    .is_none_or(|(_, other)| {
                        other
                            .iter()
                            .zip(logits)
                            .any(|(x, y)| x.to_bits() != y.to_bits())
                    })
            })
            .count();
        let n_f = n as f64;
        println!(
            "{} prompt tokens, {n} chunk ends: prefill exact {t_exact:.2} s, f16 {t_half:.2} s; next-token NLL exact {:.4} f16 {:.4}; mean KL(exact||f16) {:.5} nats; largest logit difference {worst:.3}; top-1 agreement {agree}/{n}; f16 chunk-of-128 against 256 at shared ends: {differing} of {n} differ",
            prompt.len(),
            nll_exact / n_f,
            nll_half / n_f,
            kl / n_f,
        );
        Ok(())
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    real::main()
}

/// This instrument drives an NVIDIA card through the Linux driver layer.
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {
    eprintln!("this instrument needs Linux and an NVIDIA card");
}
