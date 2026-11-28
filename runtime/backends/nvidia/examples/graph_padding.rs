// =============================================================================
// File: graph_padding.rs
// Description: Padded decode graphs on one card. `identity`: the whole model's logits and greedy tokens of a decode
//              step of every row count from 1 to 32, recorded exactly (a graph a count) against the same steps padded
//              to the counts given (`--counts`), compared bit for bit (`--kv-e4m3 on`: the E4M3 cache). `timing`:
//              the step time of `m` rows padded to `M` for every `M` from 1 to 32 and `m` from `M - window` to `M` (`m == M` is the exact step), every
//              seat at one position. `update`: the host time of a `cuGraphExecUpdate` turning the graph of one
//              count into another's (pairs in `--counts`).
// Example: cargo run --release -p tenta-backend-nvidia --example graph_padding -- <gguf> identity --counts 32
//          [--kv-e4m3 on]
//          cargo run --release -p tenta-backend-nvidia --example graph_padding -- <gguf> timing --window 8 --position 600
// =============================================================================

#[cfg(target_os = "linux")]
mod real {
    use std::{env, io, time::Instant};

    use tenta_backend_nvidia::{
        driver::Driver,
        emitter::kernels::recurrence::StateFormat,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, GgufSource, StepRow},
        loader::GgufFile,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    /// One decode step's answers: every row's logits as bits, and the greedy tokens.
    type Answers = (Vec<Vec<u32>>, Vec<u32>);

    const SEATS: usize = 32;
    const PROMPT: u32 = 8;

    fn limits(max_blocks: usize, pool_blocks: usize) -> EngineLimits {
        EngineLimits {
            seats: SEATS,
            pool_blocks,
            max_blocks,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        }
    }

    fn open(path: &str, max_blocks: usize, pool_blocks: usize) -> R<Engine> {
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let mut file = GgufFile::open(path)?;
        Ok(Engine::from_gguf(
            &card,
            &mut file,
            limits(max_blocks, pool_blocks),
            None,
        )?)
    }

    /// The engine of `path` on card 0 with the E4M3 key/value cache or the f16 one.
    fn open_kv(path: &str, blocks: usize, kv_e4m3: bool) -> R<Engine> {
        let card = Driver::load()?.open(0)?;
        let mut file = GgufFile::open(path)?;
        let shape = Engine::shape_of(&file)?;
        Ok(Engine::from_source_in_kv(
            &card,
            &shape,
            &mut GgufSource(&mut file),
            limits(blocks, SEATS * blocks),
            None,
            StateFormat::F32,
            kv_e4m3,
        )?)
    }

    /// The greedy token of a logits row: the largest, the lowest index among equals.
    fn greedy(row: &[f32]) -> u32 {
        let mut best = 0;
        for (i, v) in row.iter().enumerate() {
            if *v > row[best] {
                best = i;
            }
        }
        best as u32
    }

    /// Every decode step's logits rows (as bits) and greedy tokens, `M` rows at step `M`.
    fn decode_answers(engine: &mut Engine, blocks: usize) -> R<Vec<Answers>> {
        for slot in 0..SEATS {
            let row: Vec<u32> = (0..blocks).map(|b| (slot * blocks + b) as u32).collect();
            engine.set_table_row(slot, &row)?;
            let prompt: Vec<StepRow> = (0..PROMPT)
                .map(|p| StepRow {
                    slot: slot as u32,
                    token: 1000 + (slot as u32 * 131 + p * 17) % 4000,
                    position: p,
                })
                .collect();
            engine.step(&prompt, prompt.len())?;
        }
        let mut position = [PROMPT; SEATS];
        let mut answers = Vec::new();
        for rows in 1..=SEATS {
            let step: Vec<StepRow> = (0..rows)
                .map(|slot| StepRow {
                    slot: slot as u32,
                    token: 200 + (slot as u32 * 7 + position[slot] * 13) % 3000,
                    position: position[slot],
                })
                .collect();
            engine.step(&step, 1)?;
            let rows_logits = (0..rows)
                .map(|row| engine.logits(row))
                .collect::<Result<Vec<Vec<f32>>, _>>()?;
            let tokens = rows_logits.iter().map(|row| greedy(row)).collect();
            let bits = rows_logits
                .iter()
                .map(|row| row.iter().map(|v| v.to_bits()).collect())
                .collect();
            answers.push((bits, tokens));
            for p in position.iter_mut().take(rows) {
                *p += 1;
            }
        }
        Ok(answers)
    }

    fn counts_of(text: &str) -> R<Vec<u32>> {
        Ok(text
            .split(',')
            .map(|c| c.trim().parse())
            .collect::<Result<_, _>>()?)
    }

    fn identity(path: &str, counts: &[u32], kv_e4m3: bool) -> R<()> {
        let blocks = (PROMPT as usize + SEATS).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let every: Vec<u32> = (1..=SEATS as u32).collect();
        let exact = {
            let mut engine = open_kv(path, blocks, kv_e4m3)?;
            engine.set_graph_counts(&every)?;
            decode_answers(&mut engine, blocks)?
        };
        let mut engine = open_kv(path, blocks, kv_e4m3)?;
        engine.set_graph_counts(counts)?;
        let padded = decode_answers(&mut engine, blocks)?;
        let mut all = true;
        for (rows, (a, b)) in exact.iter().zip(&padded).enumerate() {
            let same_logits = a.0 == b.0;
            let same_tokens = a.1 == b.1;
            all &= same_logits && same_tokens;
            println!(
                "rows={} logits_identical={same_logits} greedy_identical={same_tokens} greedy={:?}",
                rows + 1,
                b.1
            );
        }
        println!("identity kv_e4m3={kv_e4m3} counts={counts:?} all_identical={all}");
        if !all {
            return Err("a padded decode step differs from the exact one".into());
        }
        Ok(())
    }

    fn timing(path: &str, window: u32, position: u32, steps: u32) -> R<()> {
        // every seat reads the same blocks: the timing needs the context's length, not its seats' own keys
        let blocks = (position as usize + 1).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let mut engine = open(path, blocks, blocks)?;
        let row: Vec<u32> = (0..blocks as u32).collect();
        for slot in 0..SEATS {
            engine.set_table_row(slot, &row)?;
        }
        for top in 1..=SEATS as u32 {
            engine.set_graph_counts(&[top])?;
            engine.record_decode_graphs(top as usize)?;
            for rows in top.saturating_sub(window).max(1)..=top {
                let step: Vec<StepRow> = (0..rows)
                    .map(|slot| StepRow {
                        slot,
                        token: 1000 + slot,
                        position,
                    })
                    .collect();
                for _ in 0..3 {
                    engine.step(&step, 1)?;
                }
                let started = Instant::now();
                for _ in 0..steps {
                    engine.step(&step, 1)?;
                }
                let ms = started.elapsed().as_secs_f64() * 1e3 / f64::from(steps);
                println!("padded_to={top} rows={rows} step_ms={ms:.3}");
            }
        }
        Ok(())
    }

    /// The host time of one `cuGraphExecUpdate` of the decode graph of each pair of `counts` (`from,to,from,to..`).
    fn update(path: &str, counts: &[u32]) -> R<()> {
        let mut engine = open(path, 4, SEATS * 4)?;
        for slot in 0..SEATS {
            let row: Vec<u32> = (0..4).map(|b| (slot * 4 + b) as u32).collect();
            engine.set_table_row(slot, &row)?;
        }
        for pair in counts.chunks(2) {
            let [from, to] = pair else { break };
            match engine.graph_update_time(*from, *to, 41) {
                Ok(span) => println!(
                    "update from={from} to={to} median_us={:.1}",
                    span.as_secs_f64() * 1e6
                ),
                Err(error) => println!("update from={from} to={to} refused: {error}"),
            }
        }
        Ok(())
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let (path, mode) = match (args.get(1), args.get(2)) {
            (Some(path), Some(mode)) => (path.clone(), mode.clone()),
            _ => return Err(io::Error::other("a GGUF path and a mode (identity, timing)").into()),
        };
        let (mut counts, mut window, mut position, mut steps) = (vec![32], 8, 600, 15);
        let mut kv_e4m3 = false;
        let mut it = args[3..].iter();
        while let Some(flag) = it.next() {
            let value = it
                .next()
                .ok_or_else(|| io::Error::other(format!("{flag} needs a value")))?;
            match flag.as_str() {
                "--counts" => counts = counts_of(value)?,
                "--window" => window = value.parse()?,
                "--position" => position = value.parse()?,
                "--steps" => steps = value.parse()?,
                "--kv-e4m3" => kv_e4m3 = value == "on",
                other => return Err(format!("unknown argument {other}").into()),
            }
        }
        match mode.as_str() {
            "identity" => identity(&path, &counts, kv_e4m3),
            "timing" => timing(&path, window, position, steps),
            "update" => update(&path, &counts),
            other => Err(format!("unknown mode {other}").into()),
        }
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
