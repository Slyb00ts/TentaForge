// =============================================================================
// File: delta_group_quality.rs
// Description: The prompt delta rule's group form against today's token-serial chain on real text, teacher forced (the
//              FLA design note's quality measurement, after the 3090's `delta_chunked_quality` of 2026-10-31): the
//              hybrid engine prefills one prompt of `--tokens` ids in chunks of `--chunk`, and at every chunk's last row
//              the logits are kept, on four roads: today's chain over an `f32` state (the reference), today's chain over
//              an f16 state (today's one-card default, the yardstick), the group form over an f16 state (the one-card
//              road) and the group form over an `f32` state (the TF32 road). Each road is compared with the reference:
//              mean KL(reference || road), next-token NLL, top-1 agreement and the largest logit difference.
//              Diagnostic harness, not the serving path.
// Example: cargo run --release -p tenta-backend-nvidia --features nvidia --example delta_group_quality -- <gguf> <ids> [--tokens 8192] [--chunk 256]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, time::Instant};

    use tenta_backend_nvidia::{
        driver::Driver,
        emitter::kernels::recurrence::StateFormat,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, GgufSource, StepRow},
        loader::GgufFile,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;
    /// Each chunk's last position and its logits.
    type Ends = Vec<(usize, Vec<f32>)>;

    /// The ids of `text`: every number in it, in order (a comma-separated line or JSON lists of ids).
    fn ids_of(text: &str) -> Vec<u32> {
        text.split(|c: char| !c.is_ascii_digit())
            .filter(|t| !t.is_empty())
            .filter_map(|t| t.parse().ok())
            .collect()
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

    /// One road's distance from the reference: mean KL, the road's and the reference's next-token NLL, top-1
    /// agreement and the largest logit difference.
    fn compare(reference: &Ends, road: &Ends, tokens: &[u32]) -> (f64, f64, f64, usize, f32) {
        let (mut nll_ref, mut nll_road, mut kl, mut worst, mut agree) = (0.0, 0.0, 0.0, 0.0f32, 0);
        let top = |l: &[f32]| (0..l.len()).max_by(|&i, &j| l[i].total_cmp(&l[j]));
        for ((position, a), (_, b)) in reference.iter().zip(road) {
            let next = tokens[position + 1] as usize;
            let (la, lb) = (log_sum_exp(a), log_sum_exp(b));
            nll_ref += la - f64::from(a[next]);
            nll_road += lb - f64::from(b[next]);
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
        let n = reference.len() as f64;
        (kl / n, nll_ref / n, nll_road / n, agree, worst)
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        if args.len() < 3 {
            return Err("delta_group_quality <gguf> <ids> [--tokens n] [--chunk n]".into());
        }
        let flag = |name: &str, default: usize| -> R<usize> {
            Ok(args
                .windows(2)
                .find(|w| w[0] == name)
                .map_or(Ok(default), |w| w[1].parse())?)
        };
        let (wanted, chunk) = (flag("--tokens", 8192)?, flag("--chunk", 256)?);
        let mut tokens = ids_of(&std::fs::read_to_string(&args[2])?);
        tokens.truncate(wanted + 1);
        let prompt = &tokens[..tokens.len() - 1];
        let max_blocks = tokens.len().div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize) + 32;
        let limits = EngineLimits {
            seats: 1,
            pool_blocks: max_blocks,
            max_blocks,
            max_rows: chunk,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let card = Driver::load()?.open(0)?;
        // (state, today's chain) for each road, the reference first
        let roads = [
            (
                "today's chain, f32 state (reference)",
                StateFormat::F32,
                true,
            ),
            (
                "today's chain, f16 state (today's one-card default)",
                StateFormat::F16,
                true,
            ),
            (
                "group form, f16 state (the one-card road)",
                StateFormat::F16,
                false,
            ),
            (
                "group form, f32 state (the TF32 road)",
                StateFormat::F32,
                false,
            ),
        ];
        let mut results: Vec<(&str, Ends, f64)> = Vec::new();
        for format in [StateFormat::F32, StateFormat::F16] {
            let mut file = GgufFile::open(&args[1])?;
            let shape = Engine::shape_of(&file)?;
            let mut engine = Engine::from_source_in(
                &card,
                &shape,
                &mut GgufSource(&mut file),
                limits,
                None,
                format,
            )?;
            engine.set_table_row(0, &(0..max_blocks as u32).collect::<Vec<_>>())?;
            for (name, road_format, chain) in roads {
                if road_format != format {
                    continue;
                }
                engine.set_prompt_delta_chain(chain)?;
                let (ends, seconds) = prefill(&mut engine, prompt, chunk)?;
                eprintln!("{name}: prefill {seconds:.2} s");
                results.push((name, ends, seconds));
            }
        }
        let reference = results
            .iter()
            .find(|(name, ..)| name.contains("reference"))
            .map(|(_, ends, _)| ends.clone())
            .ok_or("no reference")?;
        println!(
            "{} prompt tokens in chunks of {chunk}, {} chunk ends, against today's chain over an f32 state:",
            prompt.len(),
            reference.len()
        );
        println!(
            "| road | mean KL | next-token NLL (reference) | NLL (road) | top-1 | largest logit difference |"
        );
        println!("|---|---|---|---|---|---|");
        for (name, _, _) in roads {
            let (_, ends, _) = results.iter().find(|(n, ..)| *n == name).ok_or("a road")?;
            let (kl, nll_ref, nll_road, agree, worst) = compare(&reference, ends, &tokens);
            println!(
                "| {name} | {kl:.5} | {nll_ref:.4} | {nll_road:.4} | {agree}/{} | {worst:.3} |",
                reference.len()
            );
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
