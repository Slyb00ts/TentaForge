// =============================================================================
// File: engine_kv_quality.rs
// Description: The E4M3 key/value cache against the half-precision cache on real text, teacher forced: the hybrid engine
//              (`engine::Engine`, Qwen) reads each named prompt of a prompt-id file one token at a time, once with the f16
//              pool and once with the E4M3 pool, and the logits of every position are compared: mean negative
//              log-likelihood of the text's next token under each cache (the perplexity), the mean KL divergence
//              exact -> E4M3 over the softmax, the largest logit difference, and how often the top-1 token agrees.
//              Diagnostic harness, not the serving path.
// Example: cargo run --release -p tenta-backend-nvidia --example engine_kv_quality -- <gguf> <ids.json> medium,long
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::env;

    use tenta_backend_nvidia::{
        driver::Driver,
        emitter::kernels::recurrence::StateFormat,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, GgufSource, StepRow},
        loader::GgufFile,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    /// The numbers of the first flat `[...]` after `"key"` in `text`.
    fn numbers_after(text: &str, key: &str) -> Option<Vec<u32>> {
        let at = text.find(&format!("\"{key}\""))?;
        let rest = &text[at..];
        let open = rest.find('[')?;
        let close = rest[open..].find(']')? + open;
        rest[open + 1..close]
            .split(',')
            .map(|n| n.trim().parse().ok())
            .collect()
    }

    /// `log(sum(exp(x)))`, in `f64`.
    fn log_sum_exp(logits: &[f32]) -> f64 {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        max + logits
            .iter()
            .map(|&x| (x as f64 - max).exp())
            .sum::<f64>()
            .ln()
    }

    /// The logits of every position `0..tokens.len() - 1` (the distribution of the next token), one token a step.
    fn forced(e4m3: bool, gguf: &str, tokens: &[u32]) -> R<Vec<Vec<f32>>> {
        let max_blocks = tokens.len().div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize) + 1;
        let limits = EngineLimits {
            seats: 1,
            pool_blocks: max_blocks,
            max_blocks,
            max_rows: 1,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut file = GgufFile::open(gguf)?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let shape = Engine::shape_of(&file)?;
        let mut engine = Engine::from_source_in_kv(
            &card,
            &shape,
            &mut GgufSource(&mut file),
            limits,
            env::var("ENGINE_KV_LAYERS")
                .ok()
                .and_then(|v| v.parse().ok()),
            if e4m3 && env::var("ENGINE_KV_COMPARE").is_ok_and(|v| v == "state-f16") {
                StateFormat::F16
            } else {
                StateFormat::F32
            },
            e4m3 && !env::var("ENGINE_KV_COMPARE").is_ok_and(|v| v == "state-f16"),
        )?;
        engine.set_table_row(0, &(0..max_blocks as u32).collect::<Vec<_>>())?;
        let mut all = Vec::with_capacity(tokens.len());
        for (position, &token) in tokens[..tokens.len() - 1].iter().enumerate() {
            engine.step(
                &[StepRow {
                    slot: 0,
                    token,
                    position: position as u32,
                }],
                1,
            )?;
            all.push(engine.logits(0)?);
        }
        Ok(all)
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        if args.len() < 4 {
            return Err("engine_kv_quality <gguf> <ids.json> <name,name,...>".into());
        }
        let text = std::fs::read_to_string(&args[2])?;
        for name in args[3].split(',') {
            let tokens = numbers_after(&text, name).ok_or("no such prompt")?;
            let exact = forced(false, &args[1], &tokens)?;
            let e4m3 = forced(true, &args[1], &tokens)?;
            let n = exact.len();
            let (mut nll_exact, mut nll_e4m3, mut kl, mut worst, mut agree) =
                (0.0, 0.0, 0.0, 0.0f32, 0);
            for (position, (a, b)) in exact.iter().zip(&e4m3).enumerate() {
                let next = tokens[position + 1] as usize;
                let (la, lb) = (log_sum_exp(a), log_sum_exp(b));
                nll_exact += la - a[next] as f64;
                nll_e4m3 += lb - b[next] as f64;
                // KL(exact || e4m3) = sum p (log p - log q)
                kl += a
                    .iter()
                    .zip(b)
                    .map(|(&x, &y)| {
                        let p = (x as f64 - la).exp();
                        p * ((x as f64 - la) - (y as f64 - lb))
                    })
                    .sum::<f64>();
                worst = worst.max(
                    a.iter()
                        .zip(b)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max),
                );
                let top = |l: &[f32]| (0..l.len()).max_by(|&i, &j| l[i].total_cmp(&l[j]));
                agree += usize::from(top(a) == top(b));
            }
            let n_f = n as f64;
            println!(
                "{name}: {n} positions; perplexity exact {:.4} e4m3 {:.4} ({:+.2} %); mean KL(exact||e4m3) {:.5} nats; largest logit difference {:.3}; top-1 agreement {:.2} % ({agree}/{n})",
                (nll_exact / n_f).exp(),
                (nll_e4m3 / n_f).exp(),
                ((nll_e4m3 - nll_exact) / nll_exact) * 100.0,
                kl / n_f,
                worst,
                100.0 * agree as f64 / n_f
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
