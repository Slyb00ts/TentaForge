// =============================================================================
// File: exchange_quality.rs
// Description: Teacher-forced quality of a tensor group's 16-bit exchange against the exact f32 exchange, on real text.
//              Two groups of the model are loaded on the same cards (the exchange carrying f32 for one,
//              `--wire` for the other), both on the half-probability prompt attention. A real token sequence is
//              prefilled in chunks of 256 up to `--tokens` on both; the last `--window` positions are fed in chunks of
//              `--stride` and the logits after every chunk compared (the prompt exchange), then `--decode` further
//              positions are fed one token at a time (the decode exchange, one row, through the recorded decode graph
//              with `--graphs`). Top-1 agreement, KL(exact || wire) in nats, the negative log-likelihood of the text's
//              real next token under each (dNLL = wire - exact), the largest logit difference, non-finite rows.
//              Diagnostic harness, not the serving path.
// Example: cargo run --release -p tenta-backend-nvidia --example exchange_quality -- <gguf> <ids.json> --cards 0,1,2,3 --wire bf16 [--tokens 8192] [--window 512] [--decode 256] [--graphs]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, path::Path};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, StepRow},
        tp::{ExchangeWire, TensorGroup},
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

    #[derive(Default)]
    struct Tally {
        n: usize,
        agree: usize,
        kl: f64,
        max_kl: f64,
        nll_exact: f64,
        nll_wire: f64,
        worst: f32,
        identical: usize,
        non_finite: usize,
    }

    impl Tally {
        fn add(&mut self, exact: &[f32], wire: &[f32], next: usize) {
            self.n += 1;
            if wire.iter().any(|v| !v.is_finite()) {
                self.non_finite += 1;
                return;
            }
            let (lx, lw) = (log_sum_exp(exact), log_sum_exp(wire));
            self.nll_exact += lx - f64::from(exact[next]);
            self.nll_wire += lw - f64::from(wire[next]);
            let k: f64 = exact
                .iter()
                .zip(wire)
                .map(|(&u, &v)| {
                    (f64::from(u) - lx).exp() * ((f64::from(u) - lx) - (f64::from(v) - lw))
                })
                .sum();
            self.kl += k;
            self.max_kl = self.max_kl.max(k);
            self.worst = self.worst.max(
                exact
                    .iter()
                    .zip(wire)
                    .map(|(u, v)| (u - v).abs())
                    .fold(0.0, f32::max),
            );
            let top = |l: &[f32]| (0..l.len()).max_by(|&i, &j| l[i].total_cmp(&l[j]));
            self.agree += usize::from(top(exact) == top(wire));
            self.identical += usize::from(
                exact
                    .iter()
                    .zip(wire)
                    .all(|(u, v)| u.to_bits() == v.to_bits()),
            );
        }

        fn report(&self, label: &str) {
            let counted = (self.n - self.non_finite).max(1) as f64;
            println!(
                "{label}: {} rows, top1 {:.2}% meanKL {:.4e} maxKL {:.3e} nll_exact {:.4} nll_wire {:.4} dNLL {:+.4} max|dlogit| {:.3} bit-identical {} non-finite {}",
                self.n,
                100.0 * self.agree as f64 / counted,
                self.kl / counted,
                self.max_kl,
                self.nll_exact / counted,
                self.nll_wire / counted,
                (self.nll_wire - self.nll_exact) / counted,
                self.worst,
                self.identical,
                self.non_finite,
            );
        }
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let value = |name: &str| args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone());
        let number =
            |name: &str, default: usize| value(name).map_or(default, |v| v.parse().unwrap());
        let len = number("--tokens", 8192);
        let window = number("--window", 512);
        let stride = number("--stride", 2);
        let decode = number("--decode", 256);
        let wire = value("--wire").unwrap_or_else(|| "bf16".to_owned());
        assert!(window % 256 == 0 && len % 256 == 0 && window <= len && window % stride == 0);
        let mut tokens = id_list(&std::fs::read_to_string(&args[2])?);
        tokens.truncate(len + decode + 1);
        assert!(tokens.len() == len + decode + 1, "not enough ids");
        let max_blocks = (len + decode + 1).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize) + 1;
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
            || vec![0, 1],
            |v| v.split(',').map(|c| c.trim().parse().unwrap()).collect(),
        );
        let opened = cards
            .iter()
            .map(|&o| driver.open(o))
            .collect::<Result<Vec<_>, _>>()?;
        let load = |wire: &str| -> R<TensorGroup<Engine>> {
            let wanted = match wire {
                "f32" | "exact" => ExchangeWire::F32,
                "f16" => ExchangeWire::F16,
                _ => ExchangeWire::Bf16,
            };
            let mut g = TensorGroup::<Engine>::load_carrying(
                &opened,
                Path::new(&args[1]),
                limits,
                None,
                Some(wanted),
            )?;
            g.set_table_row(0, &table)?;
            g.set_half_prompt_attention(true)?;
            Ok(g)
        };
        let mut exact = load("f32")?;
        let mut narrow = load(&wire)?;
        let feed = |exact: &mut TensorGroup<Engine>,
                    narrow: &mut TensorGroup<Engine>,
                    rows: &[StepRow],
                    read: bool,
                    prompt: bool|
         -> R<Option<(Vec<f32>, Vec<f32>)>> {
            for g in [&mut *exact, &mut *narrow] {
                if prompt {
                    g.step_prompt(rows, rows.len(), !read)?;
                } else {
                    g.step(rows, 1)?;
                }
            }
            if read {
                let last = rows.len() - 1;
                Ok(Some((exact.logits(last)?, narrow.logits(last)?)))
            } else {
                Ok(None)
            }
        };
        let label = wire.clone();
        let mut prompt = Tally::default();
        let keep_from = len - window;
        let mut at = 0;
        while at < len {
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
            if let Some((x, w)) = feed(&mut exact, &mut narrow, &rows, at >= keep_from, true)? {
                prompt.add(&x, &w, tokens[end] as usize);
            }
            at = end;
        }
        prompt.report(&format!("{label} prompt L={len} (last {window} positions)"));
        if decode > 0 {
            if args.iter().any(|a| a == "--graphs") {
                for g in [&mut exact, &mut narrow] {
                    g.record_decode_graphs(1)?;
                }
            }
            let mut tally = Tally::default();
            for p in len..len + decode {
                let rows = [StepRow {
                    slot: 0,
                    token: tokens[p],
                    position: p as u32,
                }];
                if let Some((x, w)) = feed(&mut exact, &mut narrow, &rows, true, false)? {
                    tally.add(&x, &w, tokens[p + 1] as usize);
                }
            }
            tally.report(&format!("{label} decode L={len}+{decode} one row"));
        }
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
