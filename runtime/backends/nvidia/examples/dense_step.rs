// =============================================================================
// File: dense_step.rs
// Description: The dense llama engine (`dense::DenseEngine`) on Bielik: each named prompt of a prompt-id file
//              prefilled in chunks and greedily decoded, printing every token with its top-1 and top-2 logits and
//              the step times, against AMD's tokens when given; `--bench` times decode steps of several rows at a
//              context and prompt passes in chunks; `--reference` then compares the last logits of prompt prefixes
//              with the CPU whole-model reference, after the card is given back. Diagnostic harness, not the
//              serving path.
// Example: cargo run --release -p tenta-backend-nvidia --example dense_step -- <gguf> <ids.json> [--prompt long] [--steps 16] [--chunk 128] [--amd amd.json] [--reference 16,40] [--bench]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, io, time::Instant};

    use tenta_backend_nvidia::{
        dense::DenseEngine,
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, EngineLimits, StepRow},
        loader::GgufFile,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    /// The numbers of the first `[...]` after `"key"` in `text` (a flat list; nested brackets are skipped).
    fn numbers_after(text: &str, key: &str) -> Option<Vec<f64>> {
        let at = text.find(&format!("\"{key}\""))?;
        let rest = &text[at..];
        let open = rest.find('[')?;
        let mut depth = 0;
        let mut end = open;
        for (i, c) in rest[open..].char_indices() {
            match c {
                '[' => depth += 1,
                ']' => {
                    depth -= 1;
                    if depth == 0 {
                        end = open + i;
                        break;
                    }
                }
                _ => {}
            }
        }
        Some(
            rest[open..end]
                .split(|c: char| c == ',' || c == '[' || c == ']' || c.is_whitespace())
                .filter(|s| !s.is_empty())
                .filter_map(|s| s.parse().ok())
                .collect(),
        )
    }

    fn top2(logits: &[f32]) -> (u32, f32, f32) {
        let (mut best, mut second) = (0usize, f32::NEG_INFINITY);
        for (i, &v) in logits.iter().enumerate() {
            if v > logits[best] {
                second = logits[best];
                best = i;
            } else if i != best && v > second {
                second = v;
            }
        }
        (best as u32, logits[best], second)
    }

    struct Run {
        tokens: Vec<u32>,
        tops: Vec<(f32, f32)>,
        ttft_ms: f64,
        step_ms: Vec<f64>,
    }

    /// Prefills `prompt` on seat 0 in chunks of `chunk` and decodes `steps` greedy tokens after the first.
    fn run(engine: &mut DenseEngine, prompt: &[u32], chunk: usize, steps: usize) -> R<Run> {
        let started = Instant::now();
        let mut done = 0;
        let mut last = 0;
        while done < prompt.len() {
            let take = chunk.min(prompt.len() - done);
            let rows: Vec<StepRow> = (0..take)
                .map(|t| StepRow {
                    slot: 0,
                    token: prompt[done + t],
                    position: (done + t) as u32,
                })
                .collect();
            engine.step_prompt(&rows, take)?;
            done += take;
            last = take;
        }
        let mut token = engine.greedy(1)?[0];
        let ttft_ms = started.elapsed().as_secs_f64() * 1e3;
        let first = engine.logits(last - 1)?;
        let (best, t1, t2) = top2(&first);
        assert_eq!(best, token, "the card's greedy pick is the host's");
        let mut out = Run {
            tokens: vec![token],
            tops: vec![(t1, t2)],
            ttft_ms,
            step_ms: Vec::new(),
        };
        for s in 0..steps {
            let t = Instant::now();
            engine.step(
                &[StepRow {
                    slot: 0,
                    token,
                    position: (prompt.len() + s) as u32,
                }],
                1,
            )?;
            token = engine.greedy(1)?[0];
            out.step_ms.push(t.elapsed().as_secs_f64() * 1e3);
            let (best, t1, t2) = top2(&engine.logits(0)?);
            assert_eq!(best, token, "the card's greedy pick is the host's");
            out.tokens.push(token);
            out.tops.push((t1, t2));
        }
        Ok(out)
    }

    /// The card's last logits of each prefix first; then the card is given back (the CPU reference runs for a long
    /// time and holds no GPU process), and each prefix runs through the reference.
    fn reference(
        gguf: &str,
        mut engine: DenseEngine,
        card: std::sync::Arc<tenta_backend_nvidia::driver::Card>,
        prompt: &[u32],
        counts: &[usize],
    ) -> R<()> {
        let mut on_card = Vec::new();
        for &count in counts {
            let rows: Vec<StepRow> = (0..count)
                .map(|t| StepRow {
                    slot: 0,
                    token: prompt[t],
                    position: t as u32,
                })
                .collect();
            engine.step(&rows, count)?;
            on_card.push(engine.logits(count - 1)?);
        }
        drop(engine);
        drop(card);
        let model = tenta_reference::gguf::ReferenceGguf::open(gguf)?;
        let shape = tenta_reference::bielik::BielikShape::read(&model)?;
        let registry = tenta_quant::NumericRegistry::with_standard_formats()?;
        let storage = |alias: &str| -> R<tenta_quant::RegisteredSemanticRef> {
            let id = tenta_quant::standard_alias(&registry, alias)?;
            Ok(tenta_quant::RegisteredSemanticRef::of(
                registry.resolve(&id)?,
            )?)
        };
        let (q4, q6) = (storage("gguf-q4-k")?, storage("gguf-q6-k")?);
        for (&count, card) in counts.iter().zip(&on_card) {
            let tokens = &prompt[..count];
            let mut budget = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
                blocks: u64::MAX,
                input_bytes: u64::MAX,
                output_elements: u64::MAX,
            });
            let indices: Vec<usize> = tokens.iter().map(|&t| t as usize).collect();
            let t = Instant::now();
            let cpu = tenta_reference::bielik::whole_model_logits(
                &model,
                &shape,
                &indices,
                &|_, _| {},
                (&registry, &q4, &q6),
                &mut budget,
            )?;
            let cpu_s = t.elapsed().as_secs_f64();
            let top5 = |l: &[f32]| {
                let mut order: Vec<usize> = (0..l.len()).collect();
                order.sort_by(|&a, &b| l[b].total_cmp(&l[a]).then(a.cmp(&b)));
                order.truncate(5);
                order
            };
            let (c5, r5) = (top5(card), top5(&cpu));
            let range = cpu.iter().fold(0f32, |m, v| m.max(v.abs()));
            let max_abs = card
                .iter()
                .zip(&cpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let top_rel = r5
                .iter()
                .map(|&i| ((card[i] - cpu[i]) / cpu[i]).abs())
                .fold(0f32, f32::max);
            println!(
                "reference prompt={count} cpu_s={cpu_s:.1} top1_agree={} max_abs={max_abs:.4} max_abs/max|ref|={:.5} \
                 max_rel_top5={top_rel:.5}\n  card top5 {:?}\n  cpu  top5 {:?}",
                c5[0] == r5[0],
                max_abs / range,
                c5.iter().map(|&i| (i, card[i])).collect::<Vec<_>>(),
                r5.iter().map(|&i| (i, cpu[i])).collect::<Vec<_>>(),
            );
        }
        Ok(())
    }

    fn bench(
        engine: &mut DenseEngine,
        prompt: &[u32],
        rows_list: &[usize],
        context: usize,
    ) -> R<()> {
        for chunk in [128usize, 256] {
            let mut best = f64::MAX;
            for _ in 0..3 {
                best = best.min(run(engine, prompt, chunk, 0)?.ttft_ms);
            }
            println!(
                "prompt pass: {} tokens in chunks of {chunk}: TTFT {best:.1} ms, {:.0} prompt tokens/s",
                prompt.len(),
                prompt.len() as f64 / best * 1e3
            );
        }
        let seats = rows_list.iter().copied().max().unwrap_or(1);
        let context_tokens = &prompt[..context.min(prompt.len())];
        for seat in 0..seats {
            for (c, piece) in context_tokens.chunks(256).enumerate() {
                let rows: Vec<StepRow> = piece
                    .iter()
                    .enumerate()
                    .map(|(t, &token)| StepRow {
                        slot: seat as u32,
                        token,
                        position: (c * 256 + t) as u32,
                    })
                    .collect();
                engine.step(&rows, rows.len())?;
            }
        }
        let start = context_tokens.len();
        for &rows in rows_list {
            let mut tokens = vec![context_tokens[start - 1]; rows];
            let mut times = Vec::new();
            for s in 0..23 {
                let step: Vec<StepRow> = (0..rows)
                    .map(|i| StepRow {
                        slot: i as u32,
                        token: tokens[i],
                        position: (start + s) as u32,
                    })
                    .collect();
                let t = Instant::now();
                engine.step(&step, 1)?;
                tokens = engine.greedy(rows)?;
                if s >= 3 {
                    times.push(t.elapsed().as_secs_f64() * 1e3);
                }
            }
            times.sort_by(f64::total_cmp);
            let median = times[times.len() / 2];
            println!(
                "decode: {rows} rows at context {start}: {median:.2} ms/step (median of {}), {:.1} tokens/s",
                times.len(),
                rows as f64 / median * 1e3
            );
        }
        Ok(())
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        if args.len() < 3 {
            return Err("dense_step <gguf> <ids.json> [flags]".into());
        }
        let ids_text = std::fs::read_to_string(&args[2])?;
        let (mut names, mut steps, mut chunk) = (Vec::new(), 16usize, 128usize);
        let (mut amd, mut references, mut bench_mode, mut layers) = (None, Vec::new(), false, None);
        let mut rows_list = vec![1usize, 8, 16, 32];
        let mut context = 400usize;
        let mut it = args[3..].iter();
        while let Some(flag) = it.next() {
            if flag == "--bench" {
                bench_mode = true;
                continue;
            }
            let value = it
                .next()
                .ok_or_else(|| io::Error::other(format!("{flag} needs a value")))?;
            match flag.as_str() {
                "--prompt" => names.push(value.clone()),
                "--steps" => steps = value.parse()?,
                "--chunk" => chunk = value.parse()?,
                "--amd" => amd = Some(std::fs::read_to_string(value)?),
                "--layers" => layers = Some(value.parse()?),
                "--context" => context = value.parse()?,
                "--rows" => {
                    rows_list = value.split(',').map(str::parse).collect::<Result<_, _>>()?;
                }
                "--reference" => {
                    references = value.split(',').map(str::parse).collect::<Result<_, _>>()?;
                }
                other => return Err(format!("unknown argument {other}").into()),
            }
        }
        if names.is_empty() {
            names = vec!["short".into(), "medium".into(), "long".into()];
        }
        let prompts: Vec<(String, Vec<u32>)> = names
            .iter()
            .map(|n| {
                let ids = numbers_after(&ids_text, n)
                    .ok_or_else(|| format!("no prompt {n} in {}", args[2]))?;
                Ok((n.clone(), ids.into_iter().map(|v| v as u32).collect()))
            })
            .collect::<Result<_, String>>()?;
        let longest = prompts.iter().map(|(_, p)| p.len()).max().unwrap_or(1);
        let max_blocks = (longest + steps + 1)
            .max(context + 32)
            .div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let seats = rows_list.iter().copied().max().unwrap_or(1);
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * max_blocks,
            max_blocks,
            max_rows: chunk.max(256).max(seats),
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let started = Instant::now();
        let mut file = GgufFile::open(&args[1])?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let mut engine = DenseEngine::from_gguf(&card, &mut file, limits, layers)?;
        if std::env::var("DENSE_STEP_KV_E4M3").is_ok_and(|v| v == "1") {
            engine.set_kv_e4m3()?;
        }
        if std::env::var("DENSE_STEP_HALF").is_ok_and(|v| v == "1") {
            engine.set_half_prompt_attention(true)?;
        }
        for slot in 0..seats {
            let row: Vec<u32> = (0..max_blocks)
                .map(|b| (slot * max_blocks + b) as u32)
                .collect();
            engine.set_table_row(slot, &row)?;
        }
        println!(
            "dense_step {:?}, limits {limits:?}, weights resident {:.1}s",
            engine.shape(),
            started.elapsed().as_secs_f64()
        );
        for (name, prompt) in &prompts {
            let out = run(&mut engine, prompt, chunk, steps)?;
            let mut times = out.step_ms.clone();
            times.sort_by(f64::total_cmp);
            println!(
                "{name}: {} prompt tokens, chunks of {chunk}, TTFT {:.1} ms, decode {:.2} ms/step (median, with the host's logits read)",
                prompt.len(),
                out.ttft_ms,
                times.get(times.len() / 2).copied().unwrap_or(0.0)
            );
            println!("  tokens {:?}", out.tokens);
            for (s, (t, (a, b))) in out.tokens.iter().zip(&out.tops).enumerate() {
                println!(
                    "  step {s:2}: token {t:6} top1 {a:8.3} top2 {b:8.3} margin {:.3}",
                    a - b
                );
            }
            if let Some(amd) = &amd {
                let at = amd
                    .find(&format!("\"{name}\""))
                    .ok_or("no such prompt in the AMD file")?;
                let section = &amd[at..];
                let theirs: Vec<u32> = numbers_after(section, "tokens")
                    .ok_or("no AMD tokens")?
                    .into_iter()
                    .map(|v| v as u32)
                    .collect();
                let tops = numbers_after(section, "top1_top2").ok_or("no AMD logits")?;
                match out.tokens.iter().zip(&theirs).position(|(a, b)| a != b) {
                    None => println!(
                        "  AMD: all {} tokens equal",
                        out.tokens.len().min(theirs.len())
                    ),
                    Some(s) => println!(
                        "  AMD: first difference at step {s}: ours {} (margin {:.3}), AMD {} (margin {:.3})",
                        out.tokens[s],
                        out.tops[s].0 - out.tops[s].1,
                        theirs[s],
                        tops[2 * s] - tops[2 * s + 1]
                    ),
                }
                let worst = (0..out.tops.len().min(tops.len() / 2))
                    .map(|s| (out.tops[s].0 - tops[2 * s] as f32).abs())
                    .fold(0f32, f32::max);
                println!("  AMD: largest top-1 logit difference over the steps {worst:.3}");
            }
        }
        let base = prompts
            .iter()
            .max_by_key(|(_, p)| p.len())
            .ok_or("a prompt")?
            .1
            .clone();
        if bench_mode {
            bench(&mut engine, &base, &rows_list, context)?;
        }
        if !references.is_empty() {
            reference(&args[1], engine, card, &base, &references)?;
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
