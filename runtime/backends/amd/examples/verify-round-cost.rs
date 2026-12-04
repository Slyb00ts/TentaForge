// =============================================================================
// File: verify-round-cost.rs
// Description: Prices the device side of one speculative round on the hybrid engine beside
//              several seats: a plain batched step, verify passes of k rows a seat, and the
//              commits that follow them, one seat a call and all seats in one call (TF-P02-021,
//              eight clients). With TENTA_QWEN_TIMING=1 every section also prints its per-program
//              breakdown (each dispatch then submits on its own, so totals are diagnostic).
// Example: cargo run --release -p tenta-backend-amd --features amd,conformance \
//              --example verify-round-cost -- <test models>/bench/qwen38-27b-Q4_K_M.gguf
// =============================================================================

//! A development example; no production path reaches it. Times are device-inclusive wall clock.

use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;
use tenta_backend_amd::kernels::chunk::{
    BatchStream, CacheExtent, KvPoolSize, NativePrefillEngine, Seat, WeightsOnCard,
};
use tenta_backend_amd::kernels::plan;
use tenta_backend_amd::kernels::schedule::{ScheduleEngine, VerifyRun};
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, ResidentMetadata, ResidentMetadataContext,
    lookup_resident_profile, write_resident_tensor,
};
use tenta_serving::model::AdmittedModel;
use tenta_serving::ports::{PromptEncoder, PromptText};
use tenta_serving::producer::ManifestProducer;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Seats priced together: eight, or `TF_VERIFY_SEATS` (one seat at a long context).
fn seats_from_env() -> usize {
    std::env::var("TF_VERIFY_SEATS")
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|value| *value >= 1)
        .unwrap_or(8)
}
const PROMPT: &str = "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n\n\ndef factorial(n):\n    \"\"\"Return n factorial.\"\"\"\n    if n < 2:\n        return 1\n    return n * factorial(n - 1)\n\n\ndef main():\n    for value in range(10):\n        print(value, fibonacci(value), factorial(value))\n";

fn context() -> usize {
    std::env::var("TF_VERIFY_CONTEXT")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(2048)
}

enum Engine {
    #[allow(dead_code)]
    Dense(Box<NativePrefillEngine>),
    Mixed(Box<ScheduleEngine>),
}

fn argmax(row: &[f32]) -> u32 {
    let mut best = 0;
    for (index, value) in row.iter().enumerate() {
        if *value > row[best] {
            best = index;
        }
    }
    best as u32
}

fn open(path: &std::path::Path) -> Result<(std::rc::Rc<AdmittedModel>, Engine)> {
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
    let model = std::rc::Rc::clone(original.model().ok_or("the admitted model is absent")?);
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
    let read = |source: &tenta_execution_artifact::ResidentMetadataSource| -> Result<Vec<u8>> {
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
            let bytes = read(source)?;
            let at = usize::try_from(source.destination_offset)?;
            let length = usize::try_from(source.destination_length)?;
            let written = write_resident_tensor(source, &bytes, &mut constants[at..at + length])?;
            if written != length {
                return Err("a constant transcode was short".into());
            }
        }
    }
    let mut fill = |index: u32, _offset: u64, target: &mut [u8]| -> std::io::Result<usize> {
        let source = metadata
            .sources
            .get(index as usize)
            .ok_or_else(|| std::io::Error::other("a source index left the manifest"))?;
        let bytes = read(source).map_err(|e| std::io::Error::other(e.to_string()))?;
        write_resident_tensor(source, &bytes, target)
            .map_err(|refusal| std::io::Error::other(refusal.to_string()))
    };
    let engine = match metadata.schedule_class {
        0 => {
            let direct_plan = plan::dense_plan(&metadata, &constants)?;
            Engine::Dense(Box::new(plan::resident_dense_engine(
                &direct_plan,
                CacheExtent {
                    regions: seats_from_env(),
                    positions: context(),
                    pool: KvPoolSize::Whole,
                },
                WeightsOnCard::Whole,
                0,
                &mut fill,
            )?))
        }
        1 => {
            let direct_plan = plan::mixed_plan(&metadata, &constants)?;
            Engine::Mixed(Box::new(plan::resident_mixed_engine(
                &direct_plan,
                seats_from_env(),
                context(),
                KvPoolSize::Whole,
                WeightsOnCard::Fit,
                0,
                &mut fill,
            )?))
        }
        other => return Err(format!("schedule class {other} has no engine").into()),
    };
    Ok((model, engine))
}

fn main() -> Result<()> {
    let path = PathBuf::from(
        std::env::args()
            .nth(1)
            .ok_or("usage: verify-round-cost MODEL.gguf")?,
    );
    let seats = seats_from_env();
    let (model, engine) = open(&path)?;
    let Engine::Mixed(mut engine) = engine else {
        return Err("this example prices the hybrid engine".into());
    };
    let repeat: usize = std::env::var("TF_VERIFY_REPEAT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    let one = model
        .encoder_without_framing()?
        .encode(&PromptText::markup(PROMPT))?;
    let prompt: Vec<u32> = (0..repeat).flat_map(|_| one.iter().copied()).collect();
    let timing = std::env::var_os("TENTA_QWEN_TIMING").is_some();
    let mut next = vec![0u32; seats];
    let mut held = vec![0usize; seats];
    for seat in 0..seats {
        let s = Seat::admitted(seat);
        engine.truncate_sequence(s, 0)?;
        if engine.reserve_sequence(s, context())?.is_some() {
            return Err("a seat could not be reserved".into());
        }
        engine.select_seat(s)?;
        // Each seat a little further on, as served requests are.
        let length = prompt.len() - 8 * seat;
        let (row, _) = engine.prefill_span(&prompt[..length], 0, true)?;
        next[seat] = argmax(&row.ok_or("no row")?);
        held[seat] = length;
    }
    println!("round-cost prompt_positions={} seats={seats}", prompt.len());
    let trials = 12;
    // Plain batched steps.
    let plain =
        |engine: &mut ScheduleEngine, next: &mut Vec<u32>, held: &mut Vec<usize>| -> Result<f64> {
            let streams: Vec<BatchStream> = (0..seats)
                .map(|seat| BatchStream {
                    position: held[seat] as u32,
                    region: seat as u32,
                })
                .collect();
            let started = Instant::now();
            let (rows, _) = engine.decode_batch_logits(next, &streams)?;
            let elapsed = started.elapsed().as_secs_f64() * 1e3;
            for seat in 0..seats {
                next[seat] = argmax(&rows[seat]);
                held[seat] += 1;
            }
            Ok(elapsed)
        };
    for _ in 0..4 {
        plain(&mut engine, &mut next, &mut held)?;
    }
    engine.clear_timing();
    let mut total = 0.0;
    for _ in 0..trials {
        total += plain(&mut engine, &mut next, &mut held)?;
    }
    println!(
        "round-cost kind=plain rows={seats} pass_ms={:.2}",
        total / trials as f64
    );
    if timing {
        engine.report_timing();
    }
    for k in [2usize, 4, 8] {
        for batched_commit in [false, true] {
            engine.clear_timing();
            let (mut pass, mut commit, mut read) = (0.0, 0.0, 0.0);
            for trial in 0..trials + 2 {
                // Every seat drafts k - 1 tokens that repeat its next token; the commit keeps
                // what a greedy walk keeps, so positions move as served.
                let tokens: Vec<Vec<u32>> = (0..seats).map(|seat| vec![next[seat]; k]).collect();
                let runs: Vec<VerifyRun<'_>> = (0..seats)
                    .map(|seat| VerifyRun {
                        seat: Seat::admitted(seat),
                        first: held[seat],
                        tokens: &tokens[seat],
                    })
                    .collect();
                let vocabulary = engine.vocabulary();
                let mut rows = vec![vec![0.0f32; vocabulary]; seats * k];
                let started = Instant::now();
                {
                    let mut destinations: Vec<&mut [f32]> =
                        rows.iter_mut().map(Vec::as_mut_slice).collect();
                    engine.verify_rows(&runs, &mut destinations)?;
                }
                let verified = started.elapsed().as_secs_f64() * 1e3;
                // One pass and its commit priced on their own, program by program.
                let alone = timing && batched_commit && trial == trials + 1;
                if alone {
                    println!("round-cost alone=pass rows_per_seat={k}");
                    engine.report_timing();
                    engine.clear_timing();
                }
                let started = Instant::now();
                let mut kept = Vec::with_capacity(seats);
                for seat in 0..seats {
                    let mut keep = 1;
                    while keep < k && argmax(&rows[seat * k + keep - 1]) == tokens[seat][keep] {
                        keep += 1;
                    }
                    kept.push(keep);
                }
                let walked = started.elapsed().as_secs_f64() * 1e3;
                let started = Instant::now();
                if batched_commit {
                    let commits: Vec<(Seat, usize)> = (0..seats)
                        .map(|seat| (Seat::admitted(seat), kept[seat]))
                        .collect();
                    engine.commit_verified(&commits)?;
                } else {
                    for (seat, keep) in kept.iter().enumerate() {
                        engine.commit_verified(&[(Seat::admitted(seat), *keep)])?;
                    }
                }
                let committed = started.elapsed().as_secs_f64() * 1e3;
                if alone {
                    println!("round-cost alone=commit rows_per_seat={k}");
                    engine.report_timing();
                    engine.clear_timing();
                }
                for seat in 0..seats {
                    next[seat] = argmax(&rows[seat * k + kept[seat] - 1]);
                    held[seat] += kept[seat];
                }
                if trial >= 2 {
                    pass += verified;
                    commit += committed;
                    read += walked;
                }
            }
            println!(
                "round-cost kind=verify rows_per_seat={k} rows={} commit={} pass_ms={:.2} host_walk_ms={:.2} commit_ms={:.2}",
                seats * k,
                if batched_commit {
                    "one-call"
                } else {
                    "per-seat"
                },
                pass / trials as f64,
                read / trials as f64,
                commit / trials as f64
            );
            if timing {
                engine.report_timing();
            }
        }
    }
    Ok(())
}
