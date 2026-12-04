// =============================================================================
// File: tp-hybrid-decode.rs
// Description: Decodes a hybrid model on one card and on a tensor-parallel group (ADR-0048,
//              option B; ADR-0049 slice S24-6), the same prompts and the same greedy rule, and
//              compares the tokens and the bits of the first row of logits.
// Example: TP_RANKS=3 TP_EMULATE=1 cargo run --release \
//              -p tenta-backend-amd --features amd --example tp-hybrid-decode -- \
//              <test models>/bench/qwen38-27b-mxfp4-w4a4.gguf
// =============================================================================

//! A development example; no production path reaches it. `TP_SEATS` (default 1) streams, `TP_STEPS`
//! (default 32) batched steps, `TP_CONTEXT` (default 1024) cache positions a seat. `TP_RANKS`
//! (default 2) is the group's size: the pair on the two cards, or with `TP_EMULATE=1` every rank
//! engine on the selected card, or with `TP_EMULATE=both` the first `ceil(N/2)` ranks on
//! the first card and the rest on the second (emulation, bug-finding only, no speed claims;
//! `TF_TP_HOST_LINKS` forces chosen rank pairs through host slots). Each rank holds its shards
//! alone (`plan::resident_mixed_rank_engine`); an emulated rank places on the card what leaves
//! `TP_RANK_RESERVE` bytes (3 GiB by default) for itself and every later rank, the rest of its
//! arena in host memory. `TP_SKIP_SINGLE=1` leaves the one-card run out (its digests are then
//! not printed). Every figure but the bits is diagnostic.

use std::error::Error;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, mpsc};
use std::time::Instant;
use tenta_backend_amd::discovery::Device;
use tenta_backend_amd::kernels::chunk::{
    BatchStream, KvPoolSize, Seat, TensorMeeting, TensorPeer, WeightsOnCard,
};
use tenta_backend_amd::kernels::plan;
use tenta_backend_amd::kernels::schedule::ScheduleEngine;
use tenta_backend_amd::submit::NativeContext;
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, ResidentMetadata, ResidentMetadataContext,
    lookup_resident_profile, write_resident_tensor,
};
use tenta_serving::model::AdmittedModel;
use tenta_serving::ports::{PromptEncoder, PromptText};
use tenta_serving::producer::ManifestProducer;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const PROMPT: &str = "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n\n# The caller prints the first ten:\n";

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

/// The fill a hybrid engine's arena takes its records from: index, arena offset, destination.
type Fill = Box<dyn FnMut(u32, u64, &mut [u8]) -> std::io::Result<usize>>;

/// **A model's hybrid plan and the fill of its records**, read off the admitted file.
fn prepared(path: &std::path::Path) -> Result<(Rc<AdmittedModel>, plan::MixedPlan, Fill)> {
    let mut original = tenta_serving::producer::OriginalModelProduction::prepare(
        tenta_serving::moe_artifact::RoutedEngine::Declared,
        tenta_serving::products::ProductTable::of_backend(
            tenta_serving::graph::AMD_REALIZATION_ID,
            tenta_serving::producer::WeightBridges::NONE,
        ),
    );
    if !AdmittedModel::admit(original.admission_mut(), path) {
        return Err(original
            .refusal()
            .map_or_else(
                || "admission did not complete".to_owned(),
                |c| c.to_string(),
            )
            .into());
    }
    let model = Rc::clone(original.model().ok_or("the admitted model is absent")?);
    let snapshot = model.snapshot()?;
    let schema = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1").map_err(|r| format!("{r:?}"))?,
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .map_err(|r| format!("{r:?}"))?;
    let produced = ManifestProducer::produce(&model, &schema)?;
    let profile = lookup_resident_profile(&produced.manifest().profile)?;
    let metadata = ResidentMetadata::decode(
        produced.metadata(),
        &ResidentMetadataContext {
            profile,
            manifest: Some(produced.manifest()),
            admitted_source: &AdmittedSourceDescriptor {
                identity: snapshot.source().clone(),
                length: snapshot.source_length(),
            },
            expected_model_snapshot: snapshot.hash(),
            expected_binding_schema: &BindingSchemaExpectation {
                id: produced.manifest().binding_schema_id.clone(),
                version: produced.manifest().binding_schema_version,
                hash: produced.manifest().binding_schema_hash.clone(),
            },
        },
    )?;
    if metadata.schedule_class != 1 {
        return Err("this example runs the hybrid (mixed) engine".into());
    }
    let read = |model: &AdmittedModel,
                source: &tenta_execution_artifact::ResidentMetadataSource|
     -> Result<Vec<u8>> {
        let tensor = model.tensor(&source.name)?;
        Ok(tensor.read(0, usize::try_from(source.source_byte_length)?)?)
    };
    let mut end = 0_u64;
    for source in &metadata.sources {
        if source.destination_span == 1 {
            end = end.max(source.destination_offset + source.destination_length);
        }
    }
    let mut constants = vec![0_u8; usize::try_from(end)?];
    for source in &metadata.sources {
        if source.destination_span == 1 {
            let bytes = read(&model, source)?;
            let at = usize::try_from(source.destination_offset)?;
            let length = usize::try_from(source.destination_length)?;
            let written = write_resident_tensor(source, &bytes, &mut constants[at..at + length])?;
            if written != length {
                return Err("a constant transcode was short".into());
            }
        }
    }
    let direct_plan = plan::mixed_plan(&metadata, &constants)?;
    let reader = Rc::clone(&model);
    let fill: Fill = Box::new(move |index: u32, _offset: u64, target: &mut [u8]| {
        let source = metadata
            .sources
            .get(index as usize)
            .ok_or_else(|| std::io::Error::other("a source index left the manifest"))?;
        let bytes = read(&reader, source).map_err(|e| std::io::Error::other(e.to_string()))?;
        write_resident_tensor(source, &bytes, target)
            .map_err(|refusal| std::io::Error::other(refusal.to_string()))
    });
    Ok((model, direct_plan, fill))
}

fn argmax(row: &[f32]) -> u32 {
    let mut best = (0_u32, f32::NEG_INFINITY);
    for (index, value) in row.iter().enumerate() {
        if !value.is_nan() && *value > best.1 {
            best = (index as u32, *value);
        }
    }
    best.0
}

/// What one run records.
struct Run {
    /// The token each seat is fed at each step.
    tokens: Vec<Vec<u32>>,
    /// The first step's logits, a row a seat.
    first_rows: Vec<Vec<f32>>,
    /// The prompt's last row of logits, a row a seat.
    prompt_rows: Vec<Vec<f32>>,
    /// Milliseconds a step took.
    step_ms: Vec<f64>,
}

fn decode_run(
    engine: &mut ScheduleEngine,
    prompt: &[u32],
    seats: usize,
    steps: usize,
    context: usize,
) -> Result<Run> {
    let mut next = vec![0u32; seats];
    let mut prompt_rows = Vec::with_capacity(seats);
    let mut held = vec![0usize; seats];
    let pass = engine.model_precision().pass;
    for seat in 0..seats {
        let s = Seat::admitted(seat);
        engine.truncate_sequence(s, 0)?;
        if engine.reserve_sequence(s, context)?.is_some() {
            return Err("a seat could not be reserved".into());
        }
        engine.select_seat(s)?;
        let length = prompt.len() - 8 * seat;
        let pieces: Vec<&[u32]> = prompt[..length].chunks(pass).collect();
        let mut row = None;
        for (index, piece) in pieces.iter().enumerate() {
            let at = engine.folded_positions(s);
            let (answered, _) = engine.prefill_span(piece, at, index + 1 == pieces.len())?;
            if answered.is_some() {
                row = answered;
            }
        }
        let row = row.ok_or("the prefill decided no token")?;
        next[seat] = argmax(&row);
        prompt_rows.push(row);
        held[seat] = length;
    }
    let mut run = Run {
        tokens: Vec::new(),
        first_rows: Vec::new(),
        prompt_rows: Vec::new(),
        step_ms: Vec::new(),
    };
    for step in 0..steps {
        run.tokens.push(next.clone());
        let streams: Vec<BatchStream> = (0..seats)
            .map(|seat| BatchStream {
                position: held[seat] as u32,
                region: seat as u32,
            })
            .collect();
        let started = Instant::now();
        let (rows, _) = engine.decode_batch_logits(&next, &streams)?;
        run.step_ms.push(started.elapsed().as_secs_f64() * 1e3);
        if step == 0 {
            run.first_rows = rows.clone();
        }
        for seat in 0..seats {
            next[seat] = argmax(&rows[seat]);
            held[seat] += 1;
        }
    }
    run.prompt_rows = prompt_rows;
    Ok(run)
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.get(sorted.len() / 2).copied().unwrap_or(0.0)
}

fn digest(values: &[u32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for value in values {
        for byte in value.to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

fn bits(run: &Run) -> Vec<Vec<u32>> {
    run.first_rows
        .iter()
        .map(|row| row.iter().map(|value| value.to_bits()).collect())
        .collect()
}

fn main() -> Result<()> {
    let path = PathBuf::from(
        std::env::args()
            .nth(1)
            .ok_or("usage: tp-hybrid-decode MODEL.gguf")?,
    );
    let seats = env_usize("TP_SEATS", 1);
    let steps = env_usize("TP_STEPS", 32);
    let context = env_usize("TP_CONTEXT", 1024);
    let ranks = env_usize("TP_RANKS", 2);
    let emulated = std::env::var_os("TP_EMULATE").is_some();
    // `TP_EMULATE=both`: the ranks in two blocks, the first on the first card and the rest on the
    // second (both cards' locks), so a group whose ranks one card cannot hold runs, and the blocks
    // exchange through peer-mapped slots
    let both = std::env::var("TP_EMULATE").as_deref() == Ok("both");
    let first_block = ranks.div_ceil(2);
    if !emulated && ranks != 2 {
        return Err("TP_RANKS other than 2 runs emulated on one card (TP_EMULATE=1)".into());
    }
    let card = Device::selected();
    // The prompt is encoded by an engine-free read of the model.
    let prompt: Vec<u32> = {
        let (model, _, _) = prepared(&path)?;
        let one = model
            .encoder_without_framing()?
            .encode(&PromptText::markup(PROMPT))?;
        (0..4).flat_map(|_| one.iter().copied()).collect()
    };
    println!(
        "tp-hybrid-decode seats={seats} steps={steps} ranks={ranks} emulated={emulated} prompt_tokens={}",
        prompt.len()
    );

    // One card.
    let single = if std::env::var_os("TP_SKIP_SINGLE").is_some() {
        None
    } else {
        let run = NativeContext::with_card(card, || -> Result<Run> {
            let (_model, direct_plan, mut fill) = prepared(&path)?;
            let mut engine = plan::resident_mixed_engine(
                &direct_plan,
                seats,
                context,
                KvPoolSize::Whole,
                WeightsOnCard::Fit,
                0,
                &mut *fill,
            )?;
            decode_run(&mut engine, &prompt, seats, steps, context)
        })?;
        println!(
            "single median_step_ms={:.2} (diagnostic)",
            median(&run.step_ms[2.min(steps - 1)..])
        );
        Some(run)
    };

    // The group, one engine a thread, each holding its shards alone; cut one after another, so
    // a later rank on the card fits what the earlier ones left.
    let device_of = |rank: usize| match (emulated, rank) {
        (true, rank) if both && rank < first_block => Device::First,
        (true, _) if both => Device::Second,
        (true, _) => card,
        (false, 0) => Device::First,
        (false, _) => Device::Second,
    };
    let meeting = TensorMeeting::new(ranks);
    let (to_all, answers_in) = mpsc::channel::<TensorPeer>();
    let mut answer_out = Vec::with_capacity(ranks);
    let mut answer_in = Vec::with_capacity(ranks);
    let mut turns_out = Vec::with_capacity(ranks);
    let mut turns_in = Vec::with_capacity(ranks);
    for _ in 0..ranks {
        let (send, receive) = mpsc::channel::<Vec<TensorPeer>>();
        answer_out.push(send);
        answer_in.push(receive);
        let (send, receive) = mpsc::channel::<()>();
        turns_out.push(send);
        turns_in.push(receive);
    }
    let outcomes: Vec<std::result::Result<Run, String>> = std::thread::scope(|scope| {
        let mut turns_out = turns_out.into_iter();
        // rank 0 cuts first; each rank hands the turn to the next once its engine is cut
        let first_turn = turns_out.next();
        let handles: Vec<_> = answer_in
            .into_iter()
            .zip(turns_in)
            .enumerate()
            .map(|(rank, (receive, turn))| {
                let (path, prompt, send) = (path.clone(), prompt.clone(), to_all.clone());
                let meeting = Arc::clone(&meeting);
                let next_turn = turns_out.next();
                scope.spawn(move || {
                    NativeContext::with_card(device_of(rank), || -> Result<Run> {
                        turn.recv().map_err(|e| e.to_string())?;
                        let cut = (|| -> Result<ScheduleEngine> {
                            let (_model, direct_plan, mut fill) = prepared(&path)?;
                            let own = NativeContext::open(device_of(rank))?;
                            // an emulated rank leaves room for the working sets and caches of
                            // itself and every rank after it on the card (`TP_RANK_RESERVE`
                            // bytes each, 3 GiB by default); the rest of its arena goes to host
                            // memory
                            let weights = if emulated {
                                let reserve = env_usize("TP_RANK_RESERVE", 3 << 30) as u64;
                                let free = own.device_memory()?.available();
                                // this rank and the later ones on its card
                                let on_card = (rank..ranks)
                                    .filter(|later| device_of(*later) == device_of(rank))
                                    .count() as u64;
                                WeightsOnCard::AtMost(free.saturating_sub(reserve * on_card))
                            } else {
                                WeightsOnCard::Fit
                            };
                            Ok(plan::resident_mixed_rank_engine(
                                &direct_plan,
                                seats,
                                context,
                                KvPoolSize::Whole,
                                weights,
                                0,
                                own,
                                rank,
                                ranks,
                                &mut *fill,
                            )?)
                        })();
                        if let Some(next) = next_turn {
                            let _ = next.send(());
                        }
                        let mut engine = cut?;
                        if let Ok((placement, _)) = engine.placement() {
                            eprintln!("tp-hybrid-decode rank={rank} placement {placement:?}");
                        }
                        // every card of the group in rank order, this one's own at `rank`
                        let opened = (0..ranks)
                            .map(|other| NativeContext::open(device_of(other)))
                            .collect::<std::io::Result<Vec<_>>>()?;
                        let cards: Vec<&NativeContext> = opened.iter().collect();
                        let mine = engine.tensor_prepare(rank, &cards)?;
                        send.send(mine).map_err(|e| e.to_string())?;
                        // a rank that failed before it answered ends the collection
                        drop(send);
                        let answers = receive.recv().map_err(|e| e.to_string())?;
                        engine.tensor_connect(&answers, meeting)?;
                        // `TF_TP_EXCHANGE=one-shot|two-shot` (ADR-0049 S24-9): every rank runs the
                        // forced algorithm; unset, the exchange every group ran before (one-shot)
                        let forced = tenta_tensor_parallel::exchange::forced_algorithm(
                            std::env::var("TF_TP_EXCHANGE").ok().as_deref(),
                        )
                        .map_err(|error| error.to_string())?;
                        if let Some(algorithm) = forced {
                            let choice = tenta_tensor_parallel::exchange::ExchangeChoice::forced(
                                ranks, algorithm,
                            )
                            .map_err(|error| error.to_string())?;
                            engine.tensor_set_exchange(choice)?;
                            eprintln!("tp-hybrid-decode rank={rank} exchange={}", choice.label());
                        }
                        decode_run(&mut engine, &prompt, seats, steps, context)
                    })
                    .map_err(|error| error.to_string())
                })
            })
            .collect();
        drop(to_all);
        if let Some(first) = first_turn {
            let _ = first.send(());
        }
        let mut answers: Vec<TensorPeer> = answers_in.iter().take(ranks).collect();
        answers.sort_by_key(|answer| answer.rank);
        if answers.len() == ranks {
            for send in &answer_out {
                let _ = send.send(answers.clone());
            }
        }
        drop(answer_out);
        handles
            .into_iter()
            .enumerate()
            .map(|(rank, handle)| {
                handle
                    .join()
                    .unwrap_or_else(|_| Err(format!("rank {rank} panicked")))
            })
            .collect()
    });
    let mut runs = Vec::new();
    let mut failed = Vec::new();
    for (rank, outcome) in outcomes.into_iter().enumerate() {
        match outcome {
            Ok(run) => runs.push(run),
            Err(error) => failed.push(format!("rank {rank} failed: {error}")),
        }
    }
    if !failed.is_empty() {
        return Err(failed.join("; ").into());
    }
    let zero = &runs[0];
    println!(
        "tensor ranks={ranks} emulated={emulated} median_step_ms={:.2} (diagnostic{})",
        median(&zero.step_ms[2.min(steps - 1)..]),
        if emulated {
            ", emulation: bug-finding only, no speed claims"
        } else {
            ""
        }
    );
    // every rank holds the same residual, so every rank's head answers the same bits
    println!(
        "ranks_agree={} first_rows_bit_equal_across_ranks={}",
        runs.iter().all(|run| run.tokens == zero.tokens),
        runs.iter().all(|run| bits(run) == bits(zero))
    );
    // every rank's own digests: with the head replicated (`TF_TP_HEAD_REPLICATED`) each rank's
    // row is its own residual's, so a rank that disagrees is named
    for (rank, run) in runs.iter().enumerate() {
        let prompt_bits: Vec<u32> = run.prompt_rows[0].iter().map(|v| v.to_bits()).collect();
        println!(
            "rank={rank} prompt_row_fnv={:016x} first_row_fnv={:016x}",
            digest(&prompt_bits),
            digest(&bits(run)[0]),
        );
    }
    for seat in 0..seats {
        let tokens: Vec<u32> = zero.tokens.iter().map(|step| step[seat]).collect();
        let prompt_bits: Vec<u32> = zero.prompt_rows[seat].iter().map(|v| v.to_bits()).collect();
        let mut line = format!(
            "seat={seat} prompt_row_fnv={:016x} first_row_fnv={:016x} tokens_fnv={:016x}",
            digest(&prompt_bits),
            digest(&bits(zero)[seat]),
            digest(&tokens),
        );
        if let Some(single) = single.as_ref() {
            let diverged =
                (0..steps).find(|step| zero.tokens[*step][seat] != single.tokens[*step][seat]);
            let (mut worst, mut scale, mut differing) = (0.0f32, 0.0f32, 0_usize);
            for (a, b) in zero.first_rows[seat].iter().zip(&single.first_rows[seat]) {
                worst = worst.max((a - b).abs());
                scale = scale.max(b.abs());
                differing += usize::from(a.to_bits() != b.to_bits());
            }
            let single_tokens: Vec<u32> = single.tokens.iter().map(|step| step[seat]).collect();
            line.push_str(&format!(
                " one_card_first_row_fnv={:016x} one_card_tokens_fnv={:016x} first_divergence={diverged:?} \
                 first_row_max_abs_diff={worst:.3e} scale={scale:.3e} \
                 first_row_values_differing_from_one_card={differing}/{}",
                digest(&bits(single)[seat]),
                digest(&single_tokens),
                single.first_rows[seat].len(),
            ));
        }
        println!("{line}");
    }
    Ok(())
}
