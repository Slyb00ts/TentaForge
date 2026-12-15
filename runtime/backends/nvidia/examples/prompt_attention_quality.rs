// =============================================================================
// File: prompt_attention_quality.rs
// Description: Teacher-forced quality of the half-probability prompt attention against the exact one, on real text, on a
//              tensor group (`--cards a,b,..`, the key-split kernel), on the hybrid engine of one card (`qwen`) or the
//              dense engine of one card (`dense`). A real token sequence is prefilled in chunks of 256 up to `--tokens`
//              in each mode; the logits at every `--stride`-th position of the last `--window` positions decide the token
//              that follows every `--stride`-th of them (only a chunk's last row has logits), and the two modes are compared row by row: top-1 agreement, KL(exact || half)
//              in nats, the negative log-likelihood of the text's actual next token under each (dNLL), the largest logit
//              difference. Diagnostic harness, not the serving path.
// Example: cargo run --release -p tenta-backend-nvidia --example prompt_attention_quality -- <gguf> <ids.json> group|qwen|dense [--cards 0,1,2,3] [--tokens 8192] [--window 512]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, path::Path, time::Instant};

    use tenta_backend_nvidia::{
        dense::DenseEngine,
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, StepRow},
        loader::GgufFile,
        tp::TensorGroup,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    // a test engine held once: its variants size apart is no cost
    #[allow(clippy::large_enum_variant)]
    enum Runner {
        Group(TensorGroup<Engine>),
        Hybrid(Box<Engine>),
        Dense(Box<DenseEngine>),
    }

    impl Runner {
        fn half(&mut self, on: bool) -> R<()> {
            match self {
                Self::Group(e) => e.set_half_prompt_attention(on)?,
                Self::Hybrid(e) => e.set_half_prompt_attention(on)?,
                Self::Dense(e) => e.set_half_prompt_attention(on)?,
            }
            Ok(())
        }

        fn reset(&self) -> R<()> {
            match self {
                Self::Group(e) => e.reset_slot(0)?,
                Self::Hybrid(e) => e.reset_slot(0)?,
                Self::Dense(_) => {}
            }
            Ok(())
        }

        fn step(&mut self, rows: &[StepRow], headless: bool) -> R<()> {
            match self {
                Self::Group(e) => e.step_prompt(rows, rows.len(), headless)?,
                Self::Hybrid(e) => e.step_prompt(rows, rows.len(), headless)?,
                Self::Dense(e) => e.step_prompt(rows, rows.len())?,
            }
            Ok(())
        }

        fn logits(&self, row: usize) -> R<Vec<f32>> {
            Ok(match self {
                Self::Group(e) => e.logits(row)?,
                Self::Hybrid(e) => e.logits(row)?,
                Self::Dense(e) => e.logits(row)?,
            })
        }
    }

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

    /// Prefills `tokens[..len]` in chunks of 256; the rows of the chunks that cover the last `window` positions are
    /// handed to `visit` (position, logits).
    fn prefill(
        runner: &mut Runner,
        tokens: &[u32],
        len: usize,
        window: usize,
        stride: usize,
        visit: &mut dyn FnMut(usize, Vec<f32>),
    ) -> R<f64> {
        runner.reset()?;
        let started = Instant::now();
        let keep_from = len - window;
        let mut at = 0;
        while at < len {
            // the window is fed in chunks of `stride` rows, because only a chunk's last row has logits
            let end = if at < keep_from {
                (at + 256).min(keep_from)
            } else {
                (at + stride).min(len)
            };
            let rows: Vec<StepRow> = (at..end)
                .map(|p| StepRow {
                    slot: 0,
                    token: tokens[p],
                    position: p as u32,
                })
                .collect();
            let read = at >= keep_from;
            runner.step(&rows, !read)?;
            if read {
                visit(end - 1, runner.logits(rows.len() - 1)?);
            }
            at = end;
        }
        Ok(started.elapsed().as_secs_f64())
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let value = |name: &str| args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone());
        let number =
            |name: &str, default: usize| value(name).map_or(default, |v| v.parse().unwrap());
        let len = number("--tokens", 8192);
        let window = number("--window", 512);
        let stride = number("--stride", 2);
        assert!(window % 256 == 0 && len % 256 == 0 && window <= len && window % stride == 0);
        let mut tokens = id_list(&std::fs::read_to_string(&args[2])?);
        tokens.truncate(len + 1);
        assert!(tokens.len() == len + 1, "not enough ids");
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
        let driver = Driver::load()?;
        let cards: Vec<u32> = value("--cards").map_or_else(
            || vec![0],
            |v| v.split(',').map(|c| c.trim().parse().unwrap()).collect(),
        );
        let opened = cards
            .iter()
            .map(|&o| driver.open(o))
            .collect::<Result<Vec<_>, _>>()?;
        let mut runner = match args[3].as_str() {
            "group" => {
                let mut g =
                    TensorGroup::<Engine>::load(&opened, Path::new(&args[1]), limits, None)?;
                g.set_table_row(0, &table)?;
                Runner::Group(g)
            }
            "qwen" => {
                let mut file = GgufFile::open(&args[1])?;
                let mut e = Engine::from_gguf(&opened[0], &mut file, limits, None)?;
                e.set_table_row(0, &table)?;
                Runner::Hybrid(Box::new(e))
            }
            _ => {
                let mut file = GgufFile::open(&args[1])?;
                let mut e = DenseEngine::from_gguf(&opened[0], &mut file, limits, None)?;
                e.set_table_row(0, &table)?;
                Runner::Dense(Box::new(e))
            }
        };
        let mut exact: Vec<Vec<f32>> = Vec::new();
        runner.half(false)?;
        let t_exact = prefill(&mut runner, &tokens, len, window, stride, &mut |_, l| {
            exact.push(l)
        })?;
        runner.half(true)?;
        let (mut n, mut agree, mut kl, mut nll_e, mut nll_h, mut worst) =
            (0usize, 0usize, 0.0f64, 0.0f64, 0.0f64, 0.0f32);
        let (mut identical, mut max_kl) = (0usize, 0.0f64);
        let top = |l: &[f32]| (0..l.len()).max_by(|&i, &j| l[i].total_cmp(&l[j]));
        let t_half = prefill(&mut runner, &tokens, len, window, stride, &mut |p, h| {
            let x = &exact[(p + 1 - (len - window)) / stride - 1];
            let (lx, lh) = (log_sum_exp(x), log_sum_exp(&h));
            let next = tokens[p + 1] as usize;
            nll_e += lx - f64::from(x[next]);
            nll_h += lh - f64::from(h[next]);
            let k: f64 = x
                .iter()
                .zip(&h)
                .map(|(&u, &v)| {
                    (f64::from(u) - lx).exp() * ((f64::from(u) - lx) - (f64::from(v) - lh))
                })
                .sum();
            kl += k;
            max_kl = max_kl.max(k);
            worst = worst.max(
                x.iter()
                    .zip(&h)
                    .map(|(u, v)| (u - v).abs())
                    .fold(0.0, f32::max),
            );
            agree += usize::from(top(x) == top(&h));
            identical += usize::from(x.iter().zip(&h).all(|(u, v)| u.to_bits() == v.to_bits()));
            n += 1;
        })?;
        let nf = n as f64;
        println!(
            "{} L={len} last {n} positions (prefill exact {t_exact:.1} s, half {t_half:.1} s): top1 {:.2}% meanKL {:.4e} maxKL {max_kl:.3e} nll_exact {:.4} nll_half {:.4} dNLL {:+.4} max|dlogit| {worst:.3} bit-identical rows {identical}/{n}",
            args[3],
            100.0 * agree as f64 / nf,
            kl / nf,
            nll_e / nf,
            nll_h / nf,
            (nll_h - nll_e) / nf,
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
