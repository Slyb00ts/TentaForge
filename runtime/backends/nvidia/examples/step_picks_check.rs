// =============================================================================
// File: step_picks_check.rs
// Description: Diagnostic: a tensor group's decode step with the greedy picks made behind it in one call
//              (`TensorGroup::<Engine>::step_picks`) answers the same picks and the same logits rows, bit for bit, as the
//              step followed by `greedy_picks`. Two groups of the model are loaded on the same cards and fed the
//              same greedy continuation of a short seed, `--seats` rows a step.
// Example: cargo run --release -p tenta-backend-nvidia --example step_picks_check -- <gguf> --cards 0,1,2,3 [--seats 1] [--steps 64]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, path::Path};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, MixedRun, StepRow},
        tp::TensorGroup,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let value = |name: &str| args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone());
        let flag = |name: &str, d: usize| value(name).map_or(d, |v| v.parse().unwrap());
        let (seats, steps) = (flag("--seats", 1), flag("--steps", 64));
        let cards: Vec<u32> = value("--cards").map_or_else(
            || vec![0, 1, 2, 3],
            |v| v.split(',').map(|c| c.trim().parse().unwrap()).collect(),
        );
        let driver = Driver::load()?;
        let opened = cards
            .iter()
            .map(|&o| driver.open(o))
            .collect::<Result<Vec<_>, _>>()?;
        let max_blocks = (3 + steps + 1).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * max_blocks,
            max_blocks,
            max_rows: seats.max(64),
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let path = Path::new(&args[1]);
        let load = || -> R<TensorGroup<Engine>> {
            let mut group = TensorGroup::<Engine>::load(&opened, path, limits, None)?;
            for seat in 0..seats {
                let row: Vec<u32> = (0..max_blocks as u32)
                    .map(|b| (seat * max_blocks) as u32 + b)
                    .collect();
                group.set_table_row(seat, &row)?;
            }
            Ok(group)
        };
        let mut apart = load()?;
        let mut fused = load()?;
        let seeds: Vec<Vec<u32>> = (0..seats as u32)
            .map(|s| vec![1, 2000 + 997 * s, 3000 + 131 * s])
            .collect();
        for group in [&mut apart, &mut fused] {
            for seat in 0..seats {
                group.reset_slot(seat)?;
            }
            let runs: Vec<MixedRun<'_>> = seeds
                .iter()
                .enumerate()
                .map(|(s, tokens)| MixedRun {
                    slot: s as u32,
                    first: 0,
                    tokens: &tokens[..2],
                    decode: false,
                })
                .collect();
            group.step_runs(&runs, &[])?;
        }
        let mut tokens: Vec<u32> = seeds.iter().map(|s| s[2]).collect();
        let (mut picks_equal, mut logits_equal) = (0usize, 0usize);
        for step in 0..steps {
            let rows: Vec<StepRow> = (0..seats)
                .map(|s| StepRow {
                    slot: s as u32,
                    token: tokens[s],
                    position: (2 + step) as u32,
                })
                .collect();
            apart.step(&rows, 1)?;
            let expected = apart.greedy_picks(seats)?;
            let picks = fused.step_picks(&rows)?;
            picks_equal += usize::from(picks == expected);
            for s in 0..seats {
                let (a, b) = (apart.logits(s)?, fused.logits(s)?);
                logits_equal += usize::from(
                    a.iter()
                        .map(|v| v.to_bits())
                        .eq(b.iter().map(|v| v.to_bits())),
                );
            }
            tokens = expected
                .iter()
                .map(|pick| {
                    tenta_device::plugin::repr::GreedyPickRepr::of_words(*pick)
                        .chosen()
                        .ok_or(
                            "a row holds no number above negative infinity, so it selects no token",
                        )
                })
                .collect::<Result<_, _>>()?;
        }
        println!(
            "{seats} seats, {steps} steps: picks equal {picks_equal} of {steps} steps, logits rows bit-equal {logits_equal} of {}",
            steps * seats
        );
        if picks_equal != steps || logits_equal != steps * seats {
            return Err(
                format!("{seats} seats: step_picks differs from step plus greedy_picks").into(),
            );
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
    eprintln!("step_picks_check runs on CUDA cards (Linux or Windows)");
}
