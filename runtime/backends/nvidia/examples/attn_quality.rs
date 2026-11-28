// =============================================================================
// File: attn_quality.rs
// Description: Teacher-forced quality of the half-probability prompt attention against the exact (f32 probability) one on
//              natural text. A token sequence of `--tokens` ids is prefilled whole (chunks of 256, narrower chunks of
//              `--stride` ids inside the sampled windows so that the logits of a row every `--stride` positions can be
//              read) in three runs: exact, half, exact again. In the last `--window` positions and in a window of the same
//              width ending at half depth, per sampled position: top-1 agreement, KL(exact || other) in nats, and each
//              run's negative log-likelihood of the text's actual next token. The second exact run is the run-to-run scale.
//              Diagnostic harness, not the serving path.
// Example: cargo run --release -p tenta-backend-nvidia --example attn_quality -- <gguf> <ids.json> qwen|dense [--tokens 8192]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::env;

    use tenta_backend_nvidia::{
        dense::LlamaEngine,
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, StepRow},
        loader::GgufFile,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    fn id_list(text: &str) -> Vec<u32> {
        text.split(|c: char| !c.is_ascii_digit())
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().unwrap())
            .collect()
    }

    fn log_sum_exp(l: &[f32]) -> f64 {
        let max = f64::from(l.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        max + l
            .iter()
            .map(|&x| (f64::from(x) - max).exp())
            .sum::<f64>()
            .ln()
    }

    /// (position, logits) for the last row of every chunk that ends inside a sampled window.
    type Samples = Vec<(usize, Vec<f32>)>;

    fn plan(len: usize, window: usize, stride: usize) -> Vec<(usize, usize)> {
        let mid = (len / 2) / 256 * 256;
        let windows = [(mid - window, mid), (len - window, len)];
        let mut chunks = Vec::new();
        let mut at = 0;
        while at < len {
            let narrow = windows.iter().any(|&(a, b)| at >= a && at < b);
            let width = if narrow { stride } else { 256 };
            let end = (at + width).min(len);
            chunks.push((at, end));
            at = end;
        }
        chunks
    }

    fn run(
        tokens: &[u32],
        chunks: &[(usize, usize)],
        window_of: &dyn Fn(usize) -> bool,
        step: &mut dyn FnMut(&[StepRow]) -> R<()>,
        logits: &mut dyn FnMut(usize) -> R<Vec<f32>>,
    ) -> R<Samples> {
        let mut out = Vec::new();
        for &(a, b) in chunks {
            let rows: Vec<StepRow> = (a..b)
                .map(|p| StepRow {
                    slot: 0,
                    token: tokens[p],
                    position: p as u32,
                })
                .collect();
            step(&rows)?;
            if window_of(a) {
                out.push((b - 1, logits(rows.len() - 1)?));
            }
        }
        Ok(out)
    }

    struct Stat {
        agree: usize,
        n: usize,
        kl: f64,
        nll_a: f64,
        nll_b: f64,
        worst: f32,
    }

    fn compare(tokens: &[u32], a: &Samples, b: &Samples, keep: impl Fn(usize) -> bool) -> Stat {
        let top = |l: &[f32]| (0..l.len()).max_by(|&i, &j| l[i].total_cmp(&l[j]));
        let mut s = Stat {
            agree: 0,
            n: 0,
            kl: 0.0,
            nll_a: 0.0,
            nll_b: 0.0,
            worst: 0.0,
        };
        for ((p, x), (_, y)) in a.iter().zip(b) {
            if !keep(*p) {
                continue;
            }
            let (lx, ly) = (log_sum_exp(x), log_sum_exp(y));
            let next = tokens[p + 1] as usize;
            s.nll_a += lx - f64::from(x[next]);
            s.nll_b += ly - f64::from(y[next]);
            s.kl += x
                .iter()
                .zip(y)
                .map(|(&u, &v)| {
                    (f64::from(u) - lx).exp() * ((f64::from(u) - lx) - (f64::from(v) - ly))
                })
                .sum::<f64>();
            s.worst = s.worst.max(
                x.iter()
                    .zip(y)
                    .map(|(u, v)| (u - v).abs())
                    .fold(0.0, f32::max),
            );
            s.agree += usize::from(top(x) == top(y));
            s.n += 1;
        }
        s
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let flag = |name: &str, default: usize| -> usize {
            args.windows(2)
                .find(|w| w[0] == name)
                .map_or(default, |w| w[1].parse().unwrap())
        };
        let len = flag("--tokens", 8192);
        let window = flag("--window", 512);
        let stride = flag("--stride", 8);
        let mut tokens = id_list(&std::fs::read_to_string(&args[2])?);
        tokens.truncate(len + 1);
        assert!(tokens.len() == len + 1, "not enough ids");
        let chunks = plan(len, window, stride);
        let mid = (len / 2) / 256 * 256;
        let in_window = move |p: usize| (p >= mid - window && p < mid) || p >= len - window;
        let max_blocks = (len + 1).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize) + 1;
        let limits = EngineLimits {
            seats: 1,
            pool_blocks: max_blocks,
            max_blocks,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let table: Vec<u32> = (0..max_blocks as u32).collect();
        let mut file = GgufFile::open(&args[1])?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let mut runs: Vec<Samples> = Vec::new();
        if args[3] == "qwen" {
            let mut e = Engine::from_gguf(&card, &mut file, limits, None)?;
            e.set_table_row(0, &table)?;
            // diagnostic: `--flash-ref q,p`: the reference run is the half attention with both splits, the compared run the
            // one with the env's (TENTA_FLASH_QSPLIT / PSPLIT as launched)
            let flash_ref = args.iter().any(|a| a == "--flash-ref");
            let (q0, p0) = (
                env::var("TENTA_FLASH_QSPLIT").ok(),
                env::var("TENTA_FLASH_PSPLIT").ok(),
            );
            for (i, half) in [false, true, false].into_iter().enumerate() {
                e.reset_slot(0)?;
                if flash_ref {
                    // SAFETY: single-threaded harness.
                    unsafe {
                        if i == 1 {
                            if let Some(v) = &q0 {
                                env::set_var("TENTA_FLASH_QSPLIT", v);
                            } else {
                                env::remove_var("TENTA_FLASH_QSPLIT");
                            }
                            if let Some(v) = &p0 {
                                env::set_var("TENTA_FLASH_PSPLIT", v);
                            } else {
                                env::remove_var("TENTA_FLASH_PSPLIT");
                            }
                        } else {
                            env::set_var("TENTA_FLASH_QSPLIT", "1");
                            env::set_var("TENTA_FLASH_PSPLIT", "1");
                        }
                    }
                    e.set_half_prompt_attention(false)?;
                    e.set_half_prompt_attention(true)?;
                } else {
                    e.set_half_prompt_attention(half)?;
                }
                let cell = std::cell::RefCell::new(&mut e);
                runs.push(run(
                    &tokens,
                    &chunks,
                    &in_window,
                    &mut |r| Ok(cell.borrow_mut().step_prompt(r, r.len(), false)?),
                    &mut |i| Ok(cell.borrow().logits(i)?),
                )?);
            }
        } else {
            let mut e = LlamaEngine::from_gguf(&card, &mut file, limits, None)?;
            e.set_table_row(0, &table)?;
            for half in [false, true, false] {
                e.set_half_prompt_attention(half)?;
                let cell = std::cell::RefCell::new(&mut e);
                runs.push(run(
                    &tokens,
                    &chunks,
                    &in_window,
                    &mut |r| Ok(cell.borrow_mut().step_prompt(r, r.len())?),
                    &mut |i| Ok(cell.borrow().logits(i)?),
                )?);
            }
        }
        for (name, lo, hi) in [
            ("last512", len - window, len),
            ("half-depth", mid - window, mid),
        ] {
            for (label, b) in [("f32 vs half", &runs[1]), ("f32 vs f32 rerun", &runs[2])] {
                let s = compare(&tokens, &runs[0], b, |p| p >= lo && p < hi);
                let n = s.n as f64;
                println!(
                    "L={len} {name} {label}: n={} top1 {:.2}% meanKL {:.6} nll_f32 {:.4} nll_other {:.4} dNLL {:+.4} max|dlogit| {:.3}",
                    s.n,
                    100.0 * s.agree as f64 / n,
                    s.kl / n,
                    s.nll_a / n,
                    s.nll_b / n,
                    (s.nll_b - s.nll_a) / n,
                    s.worst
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

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {
    eprintln!("this instrument needs Linux and an NVIDIA card");
}
