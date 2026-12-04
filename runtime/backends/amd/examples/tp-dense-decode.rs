// =============================================================================
// File: tp-dense-decode.rs
// Description: Decodes a dense model on one card and on a tensor-parallel group (ADR-0048,
//              option B; ADR-0049 slice S24-5), the same prompts and the same greedy rule, and
//              compares the tokens, the first row of logits and the time a batched step takes.
// Example: cargo run --release -p tenta-backend-amd --features amd \
//              --example tp-dense-decode -- <test models>/bench/bielik-7b-Q4_K_M.gguf
// =============================================================================

//! A development example; no production path reaches it. `TP_SEATS` (default 1) streams, `TP_STEPS`
//! (default 32) batched steps, `TP_CONTEXT` (default 2048) cache positions a seat. `TP_RANKS`
//! (default 2) is the group's size: the pair on the two cards, or with `TP_EMULATE=1` every rank
//! engine on the first card (emulation, bug-finding only, no speed claims; `TF_TP_HOST_LINKS`
//! forces chosen rank pairs through host slots). Each rank holds its shards alone
//! (`plan::resident_dense_rank_engine`) and prints its attention layout (its key heads where the
//! group splits attention by them, ADR-0049 S24-7b), the weights it holds and its pool. Every
//! figure but the bits is diagnostic.

use std::error::Error;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, mpsc};
use std::time::Instant;
use tenta_backend_amd::discovery::Device;
use tenta_backend_amd::kernels::chunk::{
    BatchStream, CacheExtent, KvPoolSize, NativePrefillEngine, Seat, TensorMeeting, TensorPeer,
    WeightsOnCard,
};
use tenta_backend_amd::kernels::plan;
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

/// A dense engine with the model it was cut from and the records it was filled with.
struct Loaded {
    model: Rc<AdmittedModel>,
    engine: NativePrefillEngine,
}

/// The fill a dense engine's arena takes its records from: index, arena offset, destination.
type Fill = Box<dyn FnMut(u32, u64, &mut [u8]) -> std::io::Result<usize>>;

/// **A model's dense plan and the fill of its records**, read off the admitted file.
fn prepared(path: &std::path::Path) -> Result<(Rc<AdmittedModel>, plan::DensePlan, Fill)> {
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
    if metadata.schedule_class != 0 {
        return Err("this example runs the dense engine".into());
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
    let direct_plan = plan::dense_plan(&metadata, &constants)?;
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

fn open(path: &std::path::Path, seats: usize, context: usize) -> Result<Loaded> {
    let (model, direct_plan, mut fill) = prepared(path)?;
    let engine = plan::resident_dense_engine(
        &direct_plan,
        CacheExtent {
            regions: seats,
            positions: context,
            pool: KvPoolSize::Whole,
        },
        WeightsOnCard::Whole,
        0,
        &mut *fill,
    )?;
    Ok(Loaded { model, engine })
}

/// **One rank's engine of a dense group of `ranks`, cut on `device` with its shards alone**
/// (`plan::resident_dense_rank_engine`, ADR-0049 slice S24-5).
fn open_rank(
    path: &std::path::Path,
    seats: usize,
    context: usize,
    rank: usize,
    ranks: usize,
    device: Device,
) -> Result<NativePrefillEngine> {
    let (_model, direct_plan, mut fill) = prepared(path)?;
    Ok(plan::resident_dense_rank_engine(
        &direct_plan,
        CacheExtent {
            regions: seats,
            positions: context,
            pool: KvPoolSize::Whole,
        },
        WeightsOnCard::Whole,
        NativeContext::open(device)?,
        rank,
        ranks,
        &mut *fill,
    )?)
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
    /// Milliseconds a step took, decode and head.
    step_ms: Vec<f64>,
    /// Milliseconds the decode alone took, from the call to its return.
    decode_ms: Vec<f64>,
}

fn decode_run(
    engine: &mut NativePrefillEngine,
    prompt: &[u32],
    seats: usize,
    steps: usize,
    context: usize,
) -> Result<Run> {
    let mut next = vec![0u32; seats];
    let mut held = vec![0usize; seats];
    for seat in 0..seats {
        let s = Seat::admitted(seat);
        engine.truncate_sequence(s, 0)?;
        if engine.reserve_sequence(s, context)?.is_some() {
            return Err("a seat could not be reserved".into());
        }
        engine.set_sequence(s)?;
        let length = prompt.len() - 8 * seat;
        let (row, _) = engine.prefill_span(&prompt[..length], 0, true)?;
        next[seat] = argmax(&row.ok_or("the prefill decided no token")?);
        held[seat] = length;
    }
    let mut run = Run {
        tokens: Vec::new(),
        first_rows: Vec::new(),
        step_ms: Vec::new(),
        decode_ms: Vec::new(),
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
        engine.decode_batch(&next, &streams)?;
        run.decode_ms.push(started.elapsed().as_secs_f64() * 1e3);
        let rows = engine.run_output_head_batch_logits()?;
        run.step_ms.push(started.elapsed().as_secs_f64() * 1e3);
        if step == 0 {
            run.first_rows = rows.clone();
        }
        for seat in 0..seats {
            next[seat] = argmax(&rows[seat]);
            held[seat] += 1;
        }
    }
    Ok(run)
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

fn prompt_of(path: &std::path::Path, seats: usize, context: usize) -> Result<Vec<u32>> {
    // The prompt is encoded by an engine-free read of the model; the engines below are cut on their
    // own threads, and the model is not `Send`.
    let loaded = open(path, seats, context)?;
    let one = loaded
        .model
        .encoder_without_framing()?
        .encode(&PromptText::markup(PROMPT))?;
    Ok((0..6).flat_map(|_| one.iter().copied()).collect())
}

fn main() -> Result<()> {
    let path = PathBuf::from(
        std::env::args()
            .nth(1)
            .ok_or("usage: tp-dense-decode MODEL.gguf")?,
    );
    let seats = env_usize("TP_SEATS", 1);
    let steps = env_usize("TP_STEPS", 32);
    let context = env_usize("TP_CONTEXT", 2048);
    let prompt = NativeContext::with_card(Device::First, || prompt_of(&path, seats, context))?;
    println!(
        "tp-dense-decode seats={seats} steps={steps} prompt_tokens={}",
        prompt.len()
    );

    // One card.
    let single = NativeContext::with_card(Device::First, || -> Result<Run> {
        let mut loaded = open(&path, seats, context)?;
        decode_run(&mut loaded.engine, &prompt, seats, steps, context)
    })?;
    println!(
        "single median_step_ms={:.2} decode_ms={:.2}",
        median(&single.step_ms[2.min(steps - 1)..]),
        median(&single.decode_ms[2.min(steps - 1)..])
    );

    // The group, one engine a thread, each holding its shards alone.
    let ranks = env_usize("TP_RANKS", 2);
    let emulated = std::env::var_os("TP_EMULATE").is_some();
    if !emulated && ranks != 2 {
        return Err("TP_RANKS other than 2 runs emulated on one card (TP_EMULATE=1)".into());
    }
    let device_of = |rank: usize| match (emulated, rank) {
        (true, _) | (false, 0) => Device::First,
        (false, _) => Device::Second,
    };
    let meeting = TensorMeeting::new(ranks);
    let (to_all, answers_in) = mpsc::channel::<TensorPeer>();
    let mut answer_out = Vec::with_capacity(ranks);
    let mut answer_in = Vec::with_capacity(ranks);
    for _ in 0..ranks {
        let (send, receive) = mpsc::channel::<Vec<TensorPeer>>();
        answer_out.push(send);
        answer_in.push(receive);
    }
    let outcomes: Vec<std::result::Result<Run, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = answer_in
            .into_iter()
            .enumerate()
            .map(|(rank, receive)| {
                let (path, prompt, send) = (path.clone(), prompt.clone(), to_all.clone());
                let meeting = Arc::clone(&meeting);
                scope.spawn(move || {
                    NativeContext::with_card(device_of(rank), || -> Result<Run> {
                        let mut engine =
                            open_rank(&path, seats, context, rank, ranks, device_of(rank))?;
                        // every card of the group in rank order, this one's own at `rank`
                        let opened = (0..ranks)
                            .map(|other| NativeContext::open(device_of(other)))
                            .collect::<std::io::Result<Vec<_>>>()?;
                        let cards: Vec<&NativeContext> = opened.iter().collect();
                        let mine = engine.tensor_prepare(rank, &cards)?;
                        // what this rank holds and how it lays its attention out (S24-7b)
                        println!(
                            "rank={rank} attention={:?} weights_held={} pool_blocks={}",
                            engine.attention_layout(ranks),
                            engine.weight_arena_bytes(),
                            engine.kv_pool().blocks()
                        );
                        send.send(mine).map_err(|e| e.to_string())?;
                        // a rank that failed before it answered ends the collection: no rank keeps
                        // a sender while it waits
                        drop(send);
                        let answers = receive.recv().map_err(|e| e.to_string())?;
                        engine.tensor_connect(&answers, meeting)?;
                        decode_run(&mut engine, &prompt, seats, steps, context)
                    })
                    .map_err(|error| error.to_string())
                })
            })
            .collect();
        drop(to_all);
        // every answer, in rank order, to every rank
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
    for (rank, outcome) in outcomes.into_iter().enumerate() {
        match outcome {
            Ok(run) => runs.push(run),
            Err(error) => return Err(format!("rank {rank} failed: {error}").into()),
        }
    }
    let zero = &runs[0];
    println!(
        "tensor ranks={ranks} emulated={emulated} median_step_ms={:.2} decode_ms={:.2} (diagnostic)",
        median(&zero.step_ms[2.min(steps - 1)..]),
        median(&zero.decode_ms[2.min(steps - 1)..]),
    );
    // every rank holds the same residual, so every rank's head answers the same bits
    let bits = |run: &Run| -> Vec<Vec<u32>> {
        run.first_rows
            .iter()
            .map(|row| row.iter().map(|value| value.to_bits()).collect())
            .collect()
    };
    println!(
        "ranks_agree={} first_rows_bit_equal_across_ranks={}",
        runs.iter().all(|run| run.tokens == zero.tokens),
        runs.iter().all(|run| bits(run) == bits(zero))
    );
    let digest = |values: &[u32]| {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for value in values {
            for byte in value.to_le_bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        hash
    };
    for seat in 0..seats {
        let diverged =
            (0..steps).find(|step| zero.tokens[*step][seat] != single.tokens[*step][seat]);
        let (mut worst, mut scale, mut differing) = (0.0f32, 0.0f32, 0_usize);
        for (a, b) in zero.first_rows[seat].iter().zip(&single.first_rows[seat]) {
            worst = worst.max((a - b).abs());
            scale = scale.max(b.abs());
            differing += usize::from(a.to_bits() != b.to_bits());
        }
        let tokens: Vec<u32> = zero.tokens.iter().map(|step| step[seat]).collect();
        println!(
            "seat={seat} first_divergence={diverged:?} first_row_max_abs_diff={worst:.3e} \
             scale={scale:.3e} first_row_values_differing_from_one_card={differing}/{} \
             first_row_fnv={:016x} one_card_first_row_fnv={:016x} tokens_fnv={:016x}",
            single.first_rows[seat].len(),
            digest(&bits(zero)[seat]),
            digest(&bits(&single)[seat]),
            digest(&tokens),
        );
    }
    Ok(())
}
