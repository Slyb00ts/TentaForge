// =============================================================================
// File: batch_step.rs
// Description: Row invariance of the whole Qwen 3.8 decode step through `engine::Engine`: several sequences (different
//              prompts and lengths) are run alone, then together as rows of one step (each row its own seat: recurrent
//              state, KV blocks, position), then together in reverse row order; the logits of
//              every sequence's last token must be identical bit for bit in all runs.
// Example: cargo run --release -p tenta-backend-nvidia --example batch_step -- <gguf> <tokens a,b,..> [--seqs 4] [--len 40] [--chunk 8] [--layers N]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, io, time::Instant};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, StepRow},
        loader::GgufFile,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let base: Vec<u32> = args[2]
            .split(',')
            .map(|s| s.trim().parse())
            .collect::<Result<_, _>>()?;
        let (mut seqs, mut len, mut layers_limit, mut chunk) = (4usize, 40usize, None, 8usize);
        let mut it = args[3..].iter();
        while let Some(flag) = it.next() {
            let value = it
                .next()
                .ok_or_else(|| io::Error::other(format!("{flag} needs a value")))?;
            match flag.as_str() {
                "--seqs" => seqs = value.parse()?,
                "--len" => len = value.parse()?,
                "--layers" => layers_limit = Some(value.parse()?),
                "--chunk" => chunk = value.parse()?,
                other => return Err(format!("unknown argument {other}").into()),
            }
        }
        // Sequence i is the base prompt from token 5 i on, `len - 3 i` tokens long: different content and lengths.
        let sequences: Vec<Vec<u32>> = (0..seqs)
            .map(|i| base[5 * i..5 * i + len - 3 * i].to_vec())
            .collect();
        let started = Instant::now();
        let mut file = GgufFile::open(&args[1])?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let max_blocks = (sequences.iter().map(Vec::len).max().unwrap_or(1) + 1)
            .div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let limits = EngineLimits {
            seats: seqs,
            pool_blocks: seqs * max_blocks,
            max_blocks,
            max_rows: seqs * chunk,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = if env::var("ENGINE_KV_E4M3").is_ok_and(|v| v == "1") {
            // the E4M3 key/value cache: the same checks must hold over it
            let shape = Engine::shape_of(&file)?;
            tenta_backend_nvidia::engine::Engine::from_source_in_kv(
                &card,
                &shape,
                &mut tenta_backend_nvidia::engine::GgufSource(&mut file),
                limits,
                layers_limit,
                tenta_backend_nvidia::emitter::kernels::recurrence::StateFormat::F32,
                true,
            )?
        } else {
            Engine::from_gguf(&card, &mut file, limits, layers_limit)?
        };
        // Seat i owns pool blocks i * max_blocks ..: the host's block table, here the identity.
        for slot in 0..seqs {
            let row: Vec<u32> = (0..max_blocks)
                .map(|b| (slot * max_blocks + b) as u32)
                .collect();
            engine.set_table_row(slot, &row)?;
        }
        println!(
            "batch_step sequences={seqs} lengths={:?}, weights resident {:.1}s",
            sequences.iter().map(Vec::len).collect::<Vec<_>>(),
            started.elapsed().as_secs_f64()
        );

        let mut solo: Vec<Vec<f32>> = Vec::new();
        let t_solo = Instant::now();
        for (i, sequence) in sequences.iter().enumerate() {
            engine.reset_slot(i)?;
            for (p, &token) in sequence.iter().enumerate() {
                engine.step(
                    &[StepRow {
                        slot: i as u32,
                        token,
                        position: p as u32,
                    }],
                    1,
                )?;
            }
            solo.push(engine.logits(0)?);
        }
        println!("solo runs: {:.1}s", t_solo.elapsed().as_secs_f64());
        let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        for (label, reversed) in [("batched", false), ("batched_reversed", true)] {
            for i in 0..seqs {
                engine.reset_slot(i)?;
            }
            let mut got: Vec<Option<Vec<f32>>> = vec![None; seqs];
            let steps = sequences.iter().map(Vec::len).max().unwrap_or(0);
            let t = Instant::now();
            for step in 0..steps {
                let mut rows: Vec<StepRow> = (0..seqs)
                    .filter(|&i| step < sequences[i].len())
                    .map(|i| StepRow {
                        slot: i as u32,
                        token: sequences[i][step],
                        position: step as u32,
                    })
                    .collect();
                if reversed {
                    rows.reverse();
                }
                engine.step(&rows, 1)?;
                for (r, row) in rows.iter().enumerate() {
                    if step + 1 == sequences[row.slot as usize].len() {
                        got[row.slot as usize] = Some(engine.logits(r)?);
                    }
                }
            }
            let differing = (0..seqs)
                .filter(|&i| !got[i].as_ref().is_some_and(|g| same(g, &solo[i])))
                .count();
            println!(
                "{label}: {:.1}s; sequences whose last logits differ from the solo run: {differing} of {seqs}",
                t.elapsed().as_secs_f64()
            );
            if differing != 0 {
                return Err(format!(
                    "{label}: {differing} of {seqs} sequences differ from the solo run"
                )
                .into());
            }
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
