// =============================================================================
// File: logits_readback.rs
// Description: Times what the plugin's step word does after the engine step on one card (`engine::Engine`) or a
//              tensor group (`tp::TensorGroup<Engine>`): the logits rows read a row (and a rank) at a time into a `Vec` and
//              copied into per-row destinations (the old road), against `logits_into`, one page-locked copy a rank
//              straight into the destinations. Both are read after the same step and compared bit for bit. Also times
//              the ahead-of-time recording of the decode graphs (`record_decode_graphs`) and the first step of each
//              row count after it. Synthetic tokens, timing only.
// Example: cargo run --release -p tenta-backend-nvidia --example logits_readback -- <gguf> --cards 0,1 --rows 8,16,32 [--steps 24] [--context 640] [--seats 64] [--record 64]
// =============================================================================

#[cfg(target_os = "linux")]
mod real {
    use std::{env, io, path::Path, time::Instant};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, LOGITS_COPY_THREADS, StepRow},
        loader::GgufFile,
        tp::TensorGroup,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    // a test engine held once: its variants size apart is no cost
    #[allow(clippy::large_enum_variant)]
    enum Runner {
        One(Box<Engine>),
        Group(TensorGroup<Engine>),
    }

    impl Runner {
        fn step(&mut self, rows: &[StepRow], per_seat: usize, headless: bool) -> R<()> {
            match (self, headless) {
                (Self::One(engine), false) => engine.step(rows, per_seat)?,
                (Self::One(engine), true) => engine.step_headless(rows, per_seat)?,
                (Self::Group(group), false) => group.step(rows, per_seat)?,
                (Self::Group(group), true) => group.step_headless(rows, per_seat)?,
            }
            Ok(())
        }

        fn logits(&self, row: usize) -> R<Vec<f32>> {
            Ok(match self {
                Self::One(engine) => engine.logits(row)?,
                Self::Group(group) => group.logits(row)?,
            })
        }

        fn logits_into(&mut self, into: &mut [&mut [f32]]) -> R<()> {
            match self {
                Self::One(engine) => engine.logits_into(into, LOGITS_COPY_THREADS)?,
                Self::Group(group) => group.logits_into(into)?,
            }
            Ok(())
        }

        fn record(&mut self, rows: usize) -> R<usize> {
            Ok(match self {
                Self::One(engine) => engine.record_decode_graphs(rows)?,
                Self::Group(group) => group.record_decode_graphs(rows)?,
            })
        }

        fn set_table_row(&mut self, slot: usize, row: &[u32]) -> R<()> {
            match self {
                Self::One(engine) => engine.set_table_row(slot, row)?,
                Self::Group(group) => group.set_table_row(slot, row)?,
            }
            Ok(())
        }
    }

    fn list(value: &str) -> R<Vec<usize>> {
        Ok(value
            .split(',')
            .map(|s| s.trim().parse())
            .collect::<Result<_, _>>()?)
    }

    fn mean(values: &[f64]) -> f64 {
        values.iter().sum::<f64>() / values.len().max(1) as f64
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let path = args
            .get(1)
            .ok_or_else(|| io::Error::other("a GGUF path first"))?;
        let (mut cards, mut row_counts, mut steps, mut context, mut record, mut seats) = (
            vec![0usize],
            vec![8usize, 16, 32],
            24usize,
            0usize,
            0usize,
            0usize,
        );
        let mut it = args[2..].iter();
        while let Some(flag) = it.next() {
            let value = it
                .next()
                .ok_or_else(|| io::Error::other(format!("{flag} needs a value")))?;
            match flag.as_str() {
                "--cards" => cards = list(value)?,
                "--rows" => row_counts = list(value)?,
                "--steps" => steps = value.parse()?,
                "--context" => context = value.parse()?,
                "--record" => record = value.parse()?,
                "--seats" => seats = value.parse()?,
                other => return Err(format!("unknown argument {other}").into()),
            }
        }
        let seats = row_counts.iter().copied().max().unwrap_or(1).max(seats);
        let reach = context + steps + 8;
        let max_blocks = reach.div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        // the served engine's step limits: 256 rows a pass, at most 64 rows of logits
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * max_blocks,
            max_blocks,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let driver = Driver::load()?;
        let opened = cards
            .iter()
            .map(|&o| driver.open(o as u32))
            .collect::<Result<Vec<_>, _>>()?;
        let started = Instant::now();
        let mut runner = if opened.len() == 1 {
            let mut file = GgufFile::open(path)?;
            Runner::One(Box::new(Engine::from_gguf(
                &opened[0], &mut file, limits, None,
            )?))
        } else {
            Runner::Group(TensorGroup::<Engine>::load(
                &opened,
                Path::new(path),
                limits,
                None,
            )?)
        };
        for slot in 0..seats {
            let row: Vec<u32> = (0..max_blocks)
                .map(|b| (slot * max_blocks + b) as u32)
                .collect();
            runner.set_table_row(slot, &row)?;
        }
        println!(
            "logits_readback cards={cards:?} seats={seats} resident {:.1}s",
            started.elapsed().as_secs_f64()
        );
        if record > 0 {
            let at = Instant::now();
            let recorded = runner.record(record)?;
            println!(
                "recorded the decode graphs of {recorded} row counts ahead in {:.0} ms",
                at.elapsed().as_secs_f64() * 1e3
            );
        }
        if context > 0 {
            let at = Instant::now();
            for slot in 0..seats {
                let mut position = 0;
                while position < context {
                    let chunk = (context - position).min(256);
                    let rows: Vec<StepRow> = (position..position + chunk)
                        .map(|p| StepRow {
                            slot: slot as u32,
                            token: (p % 1000) as u32 + 100,
                            position: p as u32,
                        })
                        .collect();
                    runner.step(&rows, chunk, true)?;
                    position += chunk;
                }
            }
            println!(
                "prefilled {seats} seats to {context} positions in {:.1} s",
                at.elapsed().as_secs_f64()
            );
        }
        let width = Engine::shape_of(&GgufFile::open(path)?)?.vocabulary as usize;
        for &rows_n in &row_counts {
            let mut destinations = vec![vec![0f32; width]; rows_n];
            let mut fresh = vec![vec![0f32; width]; rows_n];
            let (mut engine, mut old, mut new) = (Vec::new(), Vec::new(), Vec::new());
            let mut first = 0f64;
            let mut same = true;
            for step in 0..steps {
                let position = context + step;
                let rows: Vec<StepRow> = (0..rows_n)
                    .map(|slot| StepRow {
                        slot: slot as u32,
                        token: ((slot * 7 + step * 13) % 5000) as u32 + 100,
                        position: position as u32,
                    })
                    .collect();
                let at = Instant::now();
                runner.step(&rows, 1, false)?;
                let stepped = at.elapsed().as_secs_f64() * 1e3;
                // the old road: a row (and a rank) at a time, into one `Vec`, then into the destinations
                let at = Instant::now();
                let mut all = Vec::with_capacity(rows_n * width);
                for row in 0..rows_n {
                    all.extend(runner.logits(row)?);
                }
                for (row, answer) in destinations.iter_mut().zip(all.chunks_exact(width)) {
                    row.copy_from_slice(answer);
                }
                let chained = at.elapsed().as_secs_f64() * 1e3;
                let at = Instant::now();
                let mut into: Vec<&mut [f32]> = fresh.iter_mut().map(Vec::as_mut_slice).collect();
                runner.logits_into(&mut into)?;
                let direct = at.elapsed().as_secs_f64() * 1e3;
                same &= destinations.iter().zip(&fresh).all(|(a, b)| {
                    a.iter()
                        .zip(b.iter())
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                });
                if step == 0 {
                    first = stepped;
                }
                // the first steps carry module loads and, without the recording ahead, the graph's recording
                if step >= 3 {
                    engine.push(stepped);
                    old.push(chained);
                    new.push(direct);
                }
            }
            println!(
                "rows={rows_n} positions {context}..{}: engine step {:.2} ms (first {first:.2}), old readback + copy {:.2} ms, logits_into {:.2} ms, bit-identical {same} (mean of {})",
                context + steps,
                mean(&engine),
                mean(&old),
                mean(&new),
                engine.len()
            );
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    real::main()
}

/// This instrument drives an NVIDIA card through the Linux driver layer.
#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("this instrument needs Linux and an NVIDIA card");
}
