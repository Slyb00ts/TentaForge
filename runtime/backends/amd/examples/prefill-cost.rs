// =============================================================================
// File: prefill-cost.rs
// Description: Prices one prompt's prefill on the hybrid engine (TF-P02-095 S11): wall time of a
//              whole prompt from position zero, and with TENTA_QWEN_TIMING=1 the per-program
//              breakdown (each dispatch then submits on its own, so its total is diagnostic). It
//              prints a hash of the last row's logit bits, so two builds can be compared bit for bit.
// Example: TF_PREFILL_TOKENS=8192 cargo run --release -p tenta-backend-amd \
//              --features amd,conformance --example prefill-cost -- MODEL.gguf prompt.txt
// =============================================================================

//! A development example; no production path reaches it. Times are device-inclusive wall clock.

use std::error::Error;
use std::path::PathBuf;
use tenta_backend_amd::kernels::chunk::{
    CacheExtent, KvPoolSize, NativePrefillEngine, Seat, WeightsOnCard,
};
use tenta_backend_amd::kernels::plan;
use tenta_backend_amd::kernels::schedule::ScheduleEngine;
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, ResidentMetadata, ResidentMetadataContext,
    lookup_resident_profile, write_resident_tensor,
};
use tenta_serving::model::AdmittedModel;
use tenta_serving::ports::{PromptEncoder, PromptText};
use tenta_serving::producer::ManifestProducer;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const SEATS: usize = 1;

fn tokens_wanted() -> usize {
    std::env::var("TF_PREFILL_TOKENS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(8192)
}

fn context() -> usize {
    (tokens_wanted() + 512).next_multiple_of(256)
}

enum Engine {
    Dense(Box<NativePrefillEngine>),
    Mixed(Box<ScheduleEngine>),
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
                    regions: SEATS,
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
                SEATS,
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
    let mut args = std::env::args().skip(1);
    let path = PathBuf::from(
        args.next()
            .ok_or("usage: prefill-cost MODEL.gguf PROMPT.txt")?,
    );
    let text = std::fs::read_to_string(
        args.next()
            .ok_or("usage: prefill-cost MODEL.gguf PROMPT.txt")?,
    )?;
    let (model, engine) = open(&path)?;
    // **`TF_PREFILL_LENGTHS=16,32,...`** (TF-P02-100): the median milliseconds of one prompt of
    // each length from position zero, in the engine's own passes, on either engine.
    if let Ok(lengths) = std::env::var("TF_PREFILL_LENGTHS") {
        let encoded = model
            .encoder_without_framing()?
            .encode(&PromptText::markup(&text))?;
        let trials: usize = std::env::var("TF_PREFILL_TRIALS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(5);
        let mut engine = engine;
        let seat = Seat::admitted(0);
        for n in lengths
            .split(',')
            .filter_map(|word| word.trim().parse::<usize>().ok())
        {
            let prompt: Vec<u32> = encoded.iter().copied().cycle().take(n).collect();
            let mut times = Vec::new();
            for _ in 0..trials {
                let started = std::time::Instant::now();
                match &mut engine {
                    Engine::Dense(engine) => {
                        engine.truncate_sequence(seat, 0)?;
                        if engine.reserve_sequence(seat, context())?.is_some() {
                            return Err("the seat could not be reserved".into());
                        }
                        engine.set_sequence(seat)?;
                        let started = std::time::Instant::now();
                        engine.prefill_span(&prompt, 0, true)?;
                        times.push(started.elapsed().as_secs_f64() * 1e3);
                    }
                    Engine::Mixed(engine) => {
                        engine.truncate_sequence(seat, 0)?;
                        if engine.reserve_sequence(seat, context())?.is_some() {
                            return Err("the seat could not be reserved".into());
                        }
                        engine.select_seat(seat)?;
                        let started = std::time::Instant::now();
                        engine.prefill_span(&prompt, 0, true)?;
                        times.push(started.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let _ = started;
            }
            times.sort_by(f64::total_cmp);
            let median = times[times.len() / 2];
            println!(
                "prefill-cost tokens={n} median_ms={median:.1} tok_s={:.0}",
                n as f64 / median * 1e3
            );
        }
        return Ok(());
    }
    let Engine::Mixed(mut engine) = engine else {
        return Err("this example prices the hybrid engine".into());
    };
    let encoded = model
        .encoder_without_framing()?
        .encode(&PromptText::markup(&text))?;
    let wanted = tokens_wanted();
    let prompt: Vec<u32> = encoded.iter().copied().cycle().take(wanted).collect();
    let timing = std::env::var_os("TENTA_QWEN_TIMING").is_some();
    let trials: usize = std::env::var("TF_PREFILL_TRIALS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(2);
    let piece: Option<usize> = std::env::var("TF_PREFILL_PIECE")
        .ok()
        .and_then(|value| value.parse().ok());
    let seat = Seat::admitted(0);
    for trial in 0..trials {
        engine.truncate_sequence(seat, 0)?;
        if engine.reserve_sequence(seat, context())?.is_some() {
            return Err("the seat could not be reserved".into());
        }
        engine.select_seat(seat)?;
        engine.clear_timing();
        // `TF_PREFILL_PIECE=256` cuts the prompt as `tenta serve` does: one call a chunk, each
        // answering its last row, which is what the plugin's step word asks of every chunk.
        let (row, elapsed) = match piece {
            Some(piece) => {
                let started = std::time::Instant::now();
                let mut row = None;
                for (index, chunk) in prompt.chunks(piece).enumerate() {
                    row = engine.prefill_span(chunk, index * piece, true)?.0;
                }
                (row, started.elapsed())
            }
            None => engine.prefill_span(&prompt, 0, true)?,
        };
        let row = row.ok_or("no row")?;
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for value in &row {
            for byte in value.to_bits().to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
        }
        let mut best = 0;
        for (index, value) in row.iter().enumerate() {
            if *value > row[best] {
                best = index;
            }
        }
        println!(
            "prefill-cost trial={trial} tokens={} ms={:.1} tok_s={:.0} next={best} logits_fnv={hash:016x} timed={timing}",
            prompt.len(),
            elapsed.as_secs_f64() * 1e3,
            prompt.len() as f64 / elapsed.as_secs_f64(),
        );
    }
    if timing {
        engine.report_timing();
    }
    // **Teacher-forced agreement** (TF-P02-095 S18): `TF_PREFILL_AGREEMENT=DIR` prefills the prompt
    // once more and then steps `TF_PREFILL_FOLLOW_STEPS` tokens one at a time — the tokens in
    // `DIR/follow.txt` when it exists (another mode's greedy run), its own greedy ones otherwise —
    // and writes every row's logits (`DIR/logits-<mode>.f32`, the prompt's last row first) and the
    // tokens it fed (`DIR/tokens-<mode>.txt`), `<mode>` from `TF_PREFILL_AGREEMENT_MODE`.
    if let Some(directory) = std::env::var_os("TF_PREFILL_AGREEMENT") {
        let directory = PathBuf::from(directory);
        let mode = std::env::var("TF_PREFILL_AGREEMENT_MODE").unwrap_or_else(|_| "run".to_owned());
        let steps: usize = std::env::var("TF_PREFILL_FOLLOW_STEPS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(64);
        let follow: Option<Vec<u32>> = std::fs::read_to_string(directory.join("follow.txt"))
            .ok()
            .map(|text| {
                text.split_whitespace()
                    .filter_map(|word| word.parse().ok())
                    .collect()
            });
        engine.truncate_sequence(seat, 0)?;
        if engine.reserve_sequence(seat, context() + steps)?.is_some() {
            return Err("the seat could not be reserved".into());
        }
        engine.select_seat(seat)?;
        let mut row = engine.prefill_span(&prompt, 0, true)?.0.ok_or("no row")?;
        let mut logits: Vec<u8> = Vec::new();
        let mut fed = Vec::new();
        for step in 0..=steps {
            for value in &row {
                logits.extend_from_slice(&value.to_le_bytes());
            }
            if step == steps {
                break;
            }
            let mut best = 0;
            for (index, value) in row.iter().enumerate() {
                if *value > row[best] {
                    best = index;
                }
            }
            let token = follow
                .as_ref()
                .and_then(|tokens| tokens.get(step).copied())
                .unwrap_or(best as u32);
            fed.push(token.to_string());
            row = engine
                .prefill_span(&[token], prompt.len() + step, true)?
                .0
                .ok_or("no row")?;
        }
        std::fs::write(directory.join(format!("logits-{mode}.f32")), &logits)?;
        std::fs::write(directory.join(format!("tokens-{mode}.txt")), fed.join(" "))?;
        println!(
            "prefill-cost agreement mode={mode} rows={} vocabulary={}",
            steps + 1,
            row.len()
        );
    }
    Ok(())
}
