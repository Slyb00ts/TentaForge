// =============================================================================
// File: replica_ladder.rs
// Description: A throwaway harness, not the serving path: N independent replicas of the Qwen 3.8 engine (one per card, one
//              thread each) serve a burst of C requests split evenly across them, with real prompts (token ids built from the
//              shared 2k-token documents) and greedy decoding of a fixed number of tokens. A replica prefills its requests one
//              chunk at a time (prefill first), then decodes all of them together, one row a request. Prints, for every
//              burst size of the ladder, what `scale_cell.py` prints for a served model: wall time, tokens a second over the
//              whole burst and over the window where nearly every request decodes, and the time to first token and the gap
//              between tokens at p50, p95 and p99. `--dump f` writes, for every request of the first burst, the logits of
//              its first generated token (the last prefill row) and its generated token ids; `--compare f` reads such a
//              file and reports how many requests match bit for bit.
// Example: cargo run --release -p tenta-backend-nvidia --example replica_ladder -- <gguf> <prompts.json> --cards 0,1,3,4 --ladder 1,8,16,32,64 --new 320
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{
        env, fs, io,
        sync::{Arc, Barrier, mpsc},
        thread,
        time::Instant,
    };

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, StepRow},
        loader::GgufFile,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    /// What one request did: the second (since the burst began) of each token it produced.
    struct Outcome {
        tokens: Vec<f64>,
        prompt: usize,
        request: usize,
        /// The logits of the last prefill row, and the generated token ids.
        first_logits: Vec<f32>,
        ids: Vec<u32>,
    }

    fn percentile(values: &[f64], share: f64) -> Option<f64> {
        let mut sorted: Vec<f64> = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        if sorted.is_empty() {
            return None;
        }
        let rank = ((share * (sorted.len() - 1) as f64).round() as usize).min(sorted.len() - 1);
        Some(sorted[rank])
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let prompts: Vec<Vec<u32>> = serde_free_ids(&fs::read_to_string(&args[2])?)?;
        let (mut cards, mut ladder, mut new_tokens, mut chunk) =
            (vec![0u32], vec![1usize], 320usize, 128usize);
        let (mut dump, mut compare) = (None::<String>, None::<String>);
        let mut it = args[3..].iter();
        while let Some(flag) = it.next() {
            let value = it
                .next()
                .ok_or_else(|| io::Error::other(format!("{flag} needs a value")))?;
            match flag.as_str() {
                "--cards" => {
                    cards = value
                        .split(',')
                        .map(|s| s.trim().parse())
                        .collect::<Result<_, _>>()?
                }
                "--ladder" => {
                    ladder = value
                        .split(',')
                        .map(|s| s.trim().parse())
                        .collect::<Result<_, _>>()?
                }
                "--new" => new_tokens = value.parse()?,
                "--chunk" => chunk = value.parse()?,
                "--dump" => dump = Some(value.clone()),
                "--compare" => compare = Some(value.clone()),
                other => return Err(format!("unknown argument {other}").into()),
            }
        }
        let replicas = cards.len();
        let largest = *ladder.iter().max().unwrap_or(&1);
        let seats = largest.div_ceil(replicas);
        let longest = prompts.iter().map(Vec::len).max().unwrap_or(1) + new_tokens + 1;
        let max_blocks = longest.div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let barrier = Arc::new(Barrier::new(replicas));
        let (send, receive) = mpsc::channel::<(usize, usize, Vec<Outcome>)>();
        let ladder_for_threads = ladder.clone();
        let prompts = Arc::new(prompts);
        let driver = Driver::load()?;
        let opened = cards
            .iter()
            .map(|&o| driver.open(o))
            .collect::<Result<Vec<_>, _>>()?;
        let gguf = args[1].clone();
        let started = Instant::now();
        thread::scope(|scope| -> R<()> {
            for (replica, card) in opened.iter().enumerate() {
                let (send, barrier, prompts, ladder) = (
                    send.clone(),
                    Arc::clone(&barrier),
                    Arc::clone(&prompts),
                    ladder_for_threads.clone(),
                );
                let gguf = gguf.clone();
                let (dump, compare) = (dump.clone(), compare.clone());
                scope.spawn(move || {
                    let work = || -> R<()> {
                        let mut file = GgufFile::open(&gguf)?;
                        let limits = EngineLimits {
                            seats,
                            pool_blocks: seats * max_blocks,
                            max_blocks,
                            max_rows: seats.max(chunk),
                            verify_lanes: 0,
                            state_pages: 0,
                            attention_accumulate: None,
                        };
                        let mut engine = Engine::from_gguf(card, &mut file, limits, None)?;
                        for slot in 0..seats {
                            let row: Vec<u32> = (0..max_blocks as u32)
                                .map(|b| (slot * max_blocks) as u32 + b)
                                .collect();
                            engine.set_table_row(slot, &row)?;
                        }
                        for (level_index, &level) in ladder.iter().enumerate() {
                            // requests replica, replica + N, ... of the burst
                            let mine: Vec<usize> = (replica..level).step_by(replicas).collect();
                            barrier.wait();
                            let t0 = Instant::now();
                            let mut outcomes: Vec<Outcome> = mine
                                .iter()
                                .map(|&r| Outcome {
                                    tokens: Vec::new(),
                                    prompt: prompts[r % prompts.len()].len(),
                                    request: r,
                                    first_logits: Vec::new(),
                                    ids: Vec::new(),
                                })
                                .collect();
                            let mut next_token: Vec<u32> = vec![0; mine.len()];
                            let mut position: Vec<usize> = vec![0; mine.len()];
                            for slot in 0..mine.len() {
                                engine.reset_slot(slot)?;
                            }
                            // prefill first: each request in chunks, then it decodes with the rest
                            for (i, &r) in mine.iter().enumerate() {
                                let ids = &prompts[r % prompts.len()];
                                let (mut at, mut last) = (0, 1);
                                while at < ids.len() {
                                    let end = (at + chunk).min(ids.len());
                                    let rows: Vec<StepRow> = (at..end)
                                        .map(|p| StepRow {
                                            slot: i as u32,
                                            token: ids[p],
                                            position: p as u32,
                                        })
                                        .collect();
                                    engine.step(&rows, rows.len())?;
                                    last = rows.len();
                                    at = end;
                                }
                                position[i] = ids.len();
                                // the prompt's head row, read through the pick's definition: a row with no
                                // candidate selects no token, and the harness refuses it
                                next_token[i] = tenta_device::plugin::repr::GreedyPickRepr::of_row(
                                    &engine.logits(last - 1)?,
                                )
                                .chosen()
                                .ok_or("a row holds no number above negative infinity, so it selects no token")?;
                                outcomes[i].tokens.push(t0.elapsed().as_secs_f64());
                                if dump.is_some() || compare.is_some() {
                                    outcomes[i].first_logits = engine.logits(last - 1)?;
                                }
                                outcomes[i].ids.push(next_token[i]);
                            }
                            // decode: every request that still owes tokens, one row each
                            loop {
                                let live: Vec<usize> = (0..mine.len())
                                    .filter(|&i| outcomes[i].tokens.len() < new_tokens)
                                    .collect();
                                if live.is_empty() {
                                    break;
                                }
                                let rows: Vec<StepRow> = live
                                    .iter()
                                    .map(|&i| StepRow {
                                        slot: i as u32,
                                        token: next_token[i],
                                        position: position[i] as u32,
                                    })
                                    .collect();
                                engine.step(&rows, 1)?;
                                let picked = engine
                                    .greedy_picks(rows.len())?
                                    .into_iter()
                                    .map(|pick| {
                                        tenta_device::plugin::repr::GreedyPickRepr::of_words(pick)
                                            .chosen()
                                            .ok_or("a row holds no number above negative infinity, so it selects no token")
                                    })
                                    .collect::<Result<Vec<u32>, _>>()?;
                                let now = t0.elapsed().as_secs_f64();
                                for (k, &i) in live.iter().enumerate() {
                                    position[i] += 1;
                                    next_token[i] = picked[k];
                                    outcomes[i].tokens.push(now);
                                    outcomes[i].ids.push(picked[k]);
                                }
                            }
                            send.send((level_index, replica, outcomes))
                                .map_err(|e| e.to_string())?;
                        }
                        Ok(())
                    };
                    if let Err(error) = work() {
                        eprintln!("replica {replica}: {error}");
                        std::process::exit(1);
                    }
                });
            }
            drop(send);
            let mut per_level: Vec<Vec<Outcome>> = ladder.iter().map(|_| Vec::new()).collect();
            for (level_index, _replica, outcomes) in receive {
                per_level[level_index].extend(outcomes);
            }
            for (level_index, outcomes) in per_level.iter().enumerate() {
                report(ladder[level_index], replicas, outcomes);
            }
            if let Some(first) = per_level.first_mut() {
                first.sort_by_key(|o| o.request);
                check(first, dump.as_deref(), compare.as_deref())?;
            }
            Ok(())
        })?;
        eprintln!("total {:.1}s", started.elapsed().as_secs_f64());
        Ok(())
    }

    /// One request's record: its index, the logits count and logits, the token count and ids, all little-endian.
    fn record(o: &Outcome) -> Vec<u8> {
        let mut bytes = Vec::new();
        for word in [o.request, o.first_logits.len()] {
            bytes.extend_from_slice(&(word as u64).to_le_bytes());
        }
        bytes.extend(o.first_logits.iter().flat_map(|v| v.to_le_bytes()));
        bytes.extend_from_slice(&(o.ids.len() as u64).to_le_bytes());
        bytes.extend(o.ids.iter().flat_map(|v| v.to_le_bytes()));
        bytes
    }

    fn check(outcomes: &[Outcome], dump: Option<&str>, compare: Option<&str>) -> R<()> {
        let records: Vec<Vec<u8>> = outcomes.iter().map(record).collect();
        if let Some(o) = outcomes.first() {
            eprintln!("request {} ids {:?}", o.request, o.ids);
        }
        if let Some(path) = dump {
            let mut bytes = (records.len() as u64).to_le_bytes().to_vec();
            for r in &records {
                bytes.extend_from_slice(&(r.len() as u64).to_le_bytes());
                bytes.extend_from_slice(r);
            }
            fs::write(path, bytes)?;
            eprintln!("dumped {} requests to {path}", records.len());
        }
        if let Some(path) = compare {
            let bytes = fs::read(path)?;
            let word = |at: usize| -> R<usize> {
                Ok(
                    u64::from_le_bytes(bytes.get(at..at + 8).ok_or("short file")?.try_into()?)
                        as usize,
                )
            };
            let (count, mut at, mut same) = (word(0)?, 8, 0);
            for r in records.iter().take(count) {
                let len = word(at)?;
                same += usize::from(bytes.get(at + 8..at + 8 + len) == Some(&r[..]));
                at += 8 + len;
            }
            eprintln!(
                "compared with {path}: {same} of {} requests bit-identical (logits of the first token and every id; file holds {count})",
                records.len()
            );
        }
        Ok(())
    }

    fn report(level: usize, replicas: usize, outcomes: &[Outcome]) {
        let wall = outcomes
            .iter()
            .filter_map(|o| o.tokens.last())
            .fold(0.0f64, |a, &b| a.max(b));
        let generated: usize = outcomes.iter().map(|o| o.tokens.len()).sum();
        let ttft: Vec<f64> = outcomes.iter().map(|o| o.tokens[0]).collect();
        let mut gaps = Vec::new();
        for o in outcomes {
            gaps.extend(o.tokens.windows(2).map(|w| w[1] - w[0]));
        }
        let mut starts: Vec<f64> = outcomes.iter().map(|o| o.tokens[0]).collect();
        let mut ends: Vec<f64> = outcomes.iter().map(|o| *o.tokens.last().unwrap()).collect();
        starts.sort_by(f64::total_cmp);
        ends.sort_by(f64::total_cmp);
        let (mut begin, mut end) = (
            starts[((0.9 * starts.len() as f64) as usize).min(starts.len() - 1)],
            ends[(0.1 * ends.len() as f64) as usize],
        );
        if end - begin < 1.0 {
            begin = starts[0];
            end = *ends.last().unwrap();
        }
        let in_window: usize = outcomes
            .iter()
            .map(|o| o.tokens.iter().filter(|&&t| t >= begin && t <= end).count())
            .sum();
        let decode_tps = if end > begin {
            in_window as f64 / (end - begin)
        } else {
            f64::NAN
        };
        let prompt_total: usize = outcomes.iter().map(|o| o.prompt).sum();
        println!(
            "{{\"clients\": {level}, \"replicas\": {replicas}, \"generated\": {generated}, \"prompt_tokens\": {prompt_total}, \"wall\": {wall:.2}, \"output_tps\": {:.1}, \"decode_tps\": {decode_tps:.1}, \"ttft_p50\": {:.2}, \"ttft_p95\": {:.2}, \"ttft_p99\": {:.2}, \"gap_p50\": {:.4}, \"gap_p95\": {:.4}, \"gap_p99\": {:.4}}}",
            generated as f64 / wall,
            percentile(&ttft, 0.5).unwrap_or(f64::NAN),
            percentile(&ttft, 0.95).unwrap_or(f64::NAN),
            percentile(&ttft, 0.99).unwrap_or(f64::NAN),
            percentile(&gaps, 0.5).unwrap_or(f64::NAN),
            percentile(&gaps, 0.95).unwrap_or(f64::NAN),
            percentile(&gaps, 0.99).unwrap_or(f64::NAN),
        );
    }

    /// `[[1,2,3],[4,5]]` without a JSON library: lists of unsigned integers.
    fn serde_free_ids(text: &str) -> R<Vec<Vec<u32>>> {
        let mut lists = Vec::new();
        let mut current: Option<Vec<u32>> = None;
        let mut number = String::new();
        // simple state machine over depth
        let mut depth = 0;
        for ch in text.chars() {
            match ch {
                '[' => {
                    depth += 1;
                    if depth == 2 {
                        current = Some(Vec::new());
                    }
                }
                ']' => {
                    if !number.is_empty() {
                        current
                            .as_mut()
                            .ok_or("number outside a list")?
                            .push(number.parse()?);
                        number.clear();
                    }
                    if depth == 2 {
                        lists.push(current.take().ok_or("list")?);
                    }
                    depth -= 1;
                }
                ',' => {
                    if !number.is_empty() {
                        current
                            .as_mut()
                            .ok_or("number outside a list")?
                            .push(number.parse()?);
                        number.clear();
                    }
                }
                c if c.is_ascii_digit() => number.push(c),
                _ => {}
            }
        }
        Ok(lists)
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
