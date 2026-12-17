// =============================================================================
// File: tp_exchange_agreement.rs
// Description: Diagnostic: how a 16-bit exchange of a tensor group (`--wire bf16|f16`, default bf16) agrees with the
//              exact f32 exchange. Two groups of the model are loaded on the same cards, the exact one and the BF16
//              one. Each of `--seats` seats decodes its own greedy continuation of a short seed on the exact group
//              (all seats a step, the served decode shape), and the BF16 group is fed the same tokens. Each row's
//              greedy pick is compared, and every tenth step the whole row (max and mean |dlogit|, the exact top-1/2
//              margin where they disagree). Then the same sequences as one prompt pass each, packed up to
//              `--pass` rows, compared at sampled rows.
// Example: cargo run --release -p tenta-backend-nvidia --example tp_exchange_agreement -- <gguf> --cards 0,1,2,3 [--seats 32] [--steps 300] [--pass 1024]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, path::Path};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, MixedRun, StepRow},
        tp::{ExchangeWire, TensorGroup},
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    /// The top token and its margin over the second.
    fn top2(l: &[f32]) -> (usize, f32) {
        let (mut a, mut b) = (0usize, usize::MAX);
        for (i, v) in l.iter().enumerate().skip(1) {
            if *v > l[a] {
                b = a;
                a = i;
            } else if b == usize::MAX || *v > l[b] {
                b = i;
            }
        }
        (a, l[a] - l[b])
    }

    #[derive(Default)]
    struct Tally {
        rows: usize,
        agree: usize,
        compared_rows: usize,
        worst: f32,
        sum_mean: f64,
        margins: Vec<f32>,
    }

    impl Tally {
        fn rows(&mut self, exact: &[Vec<f32>], other: &[Vec<f32>]) {
            for (x, y) in exact.iter().zip(other) {
                let (ex, margin) = top2(x);
                let (ey, _) = top2(y);
                let mut worst = 0f32;
                let mut sum = 0f64;
                for (p, q) in x.iter().zip(y) {
                    let d = (p - q).abs();
                    worst = worst.max(d);
                    sum += f64::from(d);
                }
                self.worst = self.worst.max(worst);
                self.sum_mean += sum / x.len() as f64;
                self.compared_rows += 1;
                if ex != ey {
                    self.margins.push(margin);
                }
            }
        }

        fn report(&self, what: &str) {
            println!(
                "{what}: top-1 {} of {} rows agree ({:.3} %); over {} whole rows max |dlogit| {:.4}, mean {:.5}; \
                 exact top-1/2 margins where they disagree: {:?}",
                self.agree,
                self.rows,
                100.0 * self.agree as f64 / self.rows.max(1) as f64,
                self.compared_rows,
                self.worst,
                self.sum_mean / self.compared_rows.max(1) as f64,
                self.margins
                    .iter()
                    .map(|m| (m * 1e3).round() / 1e3)
                    .collect::<Vec<_>>()
            );
        }
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let value = |name: &str| args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone());
        let flag = |name: &str, d: usize| value(name).map_or(d, |v| v.parse().unwrap());
        let (seats, steps, pass) = (
            flag("--seats", 32),
            flag("--steps", 300),
            flag("--pass", 1024),
        );
        let cards: Vec<u32> = value("--cards").map_or_else(
            || vec![0, 1, 2, 3],
            |v| v.split(',').map(|c| c.trim().parse().unwrap()).collect(),
        );
        let driver = Driver::load()?;
        let opened = cards
            .iter()
            .map(|&o| driver.open(o))
            .collect::<Result<Vec<_>, _>>()?;
        let length = 3 + steps;
        let max_blocks = (length + 1).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * max_blocks,
            max_blocks,
            max_rows: pass.max(seats),
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let path = Path::new(&args[1]);
        let narrow = args
            .windows(2)
            .find(|w| w[0] == "--wire")
            .map_or("bf16", |w| w[1].as_str())
            .to_owned();
        let load = |wire: &str| -> R<TensorGroup<Engine>> {
            let wanted = match wire {
                "f32" | "exact" => ExchangeWire::F32,
                "f16" => ExchangeWire::F16,
                _ => ExchangeWire::Bf16,
            };
            let mut group =
                TensorGroup::<Engine>::load_carrying(&opened, path, limits, None, Some(wanted))?;
            for seat in 0..seats {
                let row: Vec<u32> = (0..max_blocks as u32)
                    .map(|b| (seat * max_blocks) as u32 + b)
                    .collect();
                group.set_table_row(seat, &row)?;
            }
            Ok(group)
        };
        let mut exact = load("f32")?;
        let mut bf16 = load(&narrow)?;
        // decode: the exact group writes every seat's greedy continuation, the BF16 group is fed it
        let mut ids: Vec<Vec<u32>> = (0..seats as u32)
            .map(|s| vec![1, 2000 + 997 * s, 3000 + 131 * s])
            .collect();
        for group in [&mut exact, &mut bf16] {
            for seat in 0..seats {
                group.reset_slot(seat)?;
            }
            let seeds: Vec<Vec<u32>> = ids.iter().map(|s| s[..2].to_vec()).collect();
            let runs: Vec<MixedRun<'_>> = seeds
                .iter()
                .enumerate()
                .map(|(s, tokens)| MixedRun {
                    slot: s as u32,
                    first: 0,
                    tokens,
                    decode: false,
                })
                .collect();
            group.step_runs(&runs, &[])?;
        }
        let mut decode = Tally::default();
        for step in 0..=steps {
            let position = 2 + step;
            let rows: Vec<StepRow> = (0..seats)
                .map(|s| StepRow {
                    slot: s as u32,
                    token: ids[s][position],
                    position: position as u32,
                })
                .collect();
            exact.step(&rows, 1)?;
            bf16.step(&rows, 1)?;
            let picks_exact = exact.greedy_picks(seats)?;
            let picks_bf16 = bf16.greedy_picks(seats)?;
            decode.rows += seats;
            decode.agree += picks_exact
                .iter()
                .zip(&picks_bf16)
                .filter(|(a, b)| a[0] == b[0])
                .count();
            if step % 10 == 0 {
                let whole = |g: &TensorGroup<Engine>| -> R<Vec<Vec<f32>>> {
                    (0..seats).map(|s| Ok(g.logits(s)?)).collect()
                };
                decode.rows(&whole(&exact)?, &whole(&bf16)?);
            }
            if step < steps {
                for (s, pick) in picks_exact.iter().enumerate() {
                    ids[s].push(tenta_device::plugin::repr::GreedyPickRepr::of_words(*pick).chosen().ok_or("a row holds no number above negative infinity, so it selects no token")?);
                }
            }
        }
        decode.report(&format!("decode, {seats} rows a step, {steps} steps"));
        // the prompt pass: every sequence again from position zero, packed into passes of up to `pass` rows, head rows
        // sampled across them (at most the logit rows)
        let mut prompt = Tally::default();
        let per_pass = (pass / length).max(1);
        for first_seat in (0..seats).step_by(per_pass) {
            let group_seats: Vec<usize> =
                (first_seat..(first_seat + per_pass).min(seats)).collect();
            let rows_total = group_seats.len() * length;
            let stride = rows_total.div_ceil(64).max(1);
            let heads: Vec<u32> = (0..rows_total).step_by(stride).map(|r| r as u32).collect();
            let mut answers = Vec::new();
            let mut picks = Vec::new();
            for group in [&mut exact, &mut bf16] {
                for &seat in &group_seats {
                    group.reset_slot(seat)?;
                }
                let runs: Vec<MixedRun<'_>> = group_seats
                    .iter()
                    .map(|&s| MixedRun {
                        slot: s as u32,
                        first: 0,
                        tokens: &ids[s][..length],
                        decode: false,
                    })
                    .collect();
                group.step_runs(&runs, &heads)?;
                let rows: Vec<Vec<f32>> = (0..heads.len())
                    .map(|j| group.logits(j))
                    .collect::<Result<_, _>>()?;
                picks.push(rows.iter().map(|r| top2(r).0).collect::<Vec<_>>());
                answers.push(rows);
            }
            prompt.rows += heads.len();
            prompt.agree += picks[0]
                .iter()
                .zip(&picks[1])
                .filter(|(a, b)| a == b)
                .count();
            prompt.rows(&answers[0], &answers[1]);
        }
        prompt.report(&format!("prompt passes of up to {pass} rows"));
        Ok(())
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    real::main()
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {
    eprintln!("tp_exchange_agreement runs on CUDA cards (Linux or Windows)");
}
