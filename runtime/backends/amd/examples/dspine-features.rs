// =============================================================================
// File: dspine-features.rs
// Description: Dumps the target's captured residual features at the DSpine drafter's target layers
//              (TF-P02-104 S2, first card step): a prompt and the target's own greedy answer fed one
//              pass at a time on one card, every position's features after layers 1, 16, 31, 46 and
//              61 and every token written to a directory the CPU reference
//              (`tenta-reference --example dspine-acceptance`) drafts over for an acceptance figure.
// Example: cargo run --release -p tenta-backend-amd --features amd,conformance --example dspine-features -- \
//              <test models>/bench/qwen38-27b-mxfp4-w4a4.gguf prompt.ids 384 <test models>/a49/dspine/p1 \
//              <test models>/drafter-cache/incoai-qwen3.8-27b-dflash2-fp8 \
//              <test models>/drafter-cache/tencent-qwen3.8-27b-dspine-b16
// =============================================================================

//! A development example; no production path reaches it. Diagnostic figures, not gate results.
//!
//! **How the features are captured.** The engine captures the target's residuals inside its own
//! passes for an attached DFlash drafter, at the drafter's target layers, and the drafter's trace
//! keeps the last pass's rows in host memory. No DSpine draft pass exists on the card yet, so the
//! DFlash 2 drafter (`incoai-qwen3.8-27b-dflash2-fp8`) is attached as the carrier of the capture
//! with its target layers replaced by DSpine's: its own context projection and drafts are then
//! meaningless and never read; the captured rows are the target's. Each prompt chunk is one pass
//! of at most the trace's rows (`prefill_span`), and each answer token one ordinary decode step
//! (`decode_logits`: the per-token delta rule, a 16-row tile with one real row, of which only the
//! real leading row is written) — the steps whose capture the drafter reads in serving — so the
//! dump holds every position once.
//!
//! **The prompt** is a file of token ids (decimal, separated by commas or white space), fed as they
//! are: the rendered chat the serving ladder sends, so the dump's prompt is the served one.
//!
//! **What is written** (`DIRECTORY`): `features.f32`, little-endian, `positions × target layers ×
//! hidden` (each position's target layers side by side, in `target_layer_ids` order);
//! `tokens.u32`, every token fed (prompt then answer) and the target's last pick, so it holds one
//! token more than the positions; `meta.txt`, the counts and the files read.
//!
//! The figures are one card's residuals; a pair's differ from them by its exchange's rounding.

use std::error::Error;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use tenta_backend_amd::kernels::chunk::{KvPoolSize, Seat, WeightsOnCard};
use tenta_backend_amd::kernels::plan;
use tenta_backend_amd::kernels::schedule::ScheduleEngine;
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, ResidentMetadata, ResidentMetadataContext,
    lookup_resident_profile, write_resident_tensor,
};
use tenta_serving::model::AdmittedModel;
use tenta_serving::producer::ManifestProducer;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const SEATS: usize = 1;
/// The Qwen 3.8 end-of-turn and end-of-text ids: the answer stops at either.
const STOPS: [u32; 2] = [248_044, 248_046];

fn argmax(row: &[f32]) -> u32 {
    let mut best = (0_u32, f32::NEG_INFINITY);
    for (index, value) in row.iter().enumerate() {
        if !value.is_nan() && *value > best.1 {
            best = (index as u32, *value);
        }
    }
    best.0
}

fn open(path: &Path, context: usize) -> Result<(std::rc::Rc<AdmittedModel>, ScheduleEngine)> {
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
            write_resident_tensor(source, &bytes, &mut constants[at..at + length])?;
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
    if metadata.schedule_class != 1 {
        return Err("the capture runs inside the mixed engine".into());
    }
    let direct_plan = plan::mixed_plan(&metadata, &constants)?;
    let engine = plan::resident_mixed_engine(
        &direct_plan,
        SEATS,
        context,
        KvPoolSize::Whole,
        WeightsOnCard::Fit,
        0,
        &mut fill,
    )?;
    Ok((model, engine))
}

/// How a pass is fed: a prompt chunk (the chunked delta rule, whose chunks start on its 16-token
/// grid) or one decode step (the per-token form), as the serving loop feeds them.
#[derive(Clone, Copy)]
enum Feed {
    Prompt,
    Step,
}

/// Feeds `tokens` at `base` as one pass and appends its captured rows to `out`; answers the
/// target's pick after the last token.
fn feed(
    engine: &mut ScheduleEngine,
    tokens: &[u32],
    base: usize,
    how: Feed,
    out: &mut impl Write,
) -> Result<u32> {
    let row = match how {
        Feed::Prompt => engine
            .prefill_span(tokens, base, true)?
            .0
            .ok_or("the pass decided no token")?,
        Feed::Step => {
            let [token] = tokens else {
                return Err("a decode step feeds one token".into());
            };
            engine.decode_logits(*token, base)?.0
        }
    };
    let pick = argmax(&row);
    let shape = engine.dflash_shape().ok_or("no drafter")?.clone();
    let d = shape.model_dim;
    let trace = engine
        .drafter()
        .and_then(tenta_backend_amd::kernels::drafter::Drafter::dflash)
        .ok_or("no drafter")?
        .trace()
        .ok_or("no trace")?;
    // A pass narrower than its tile is padded past its real rows (a one-row pass is a 16-row
    // tile): the pass's own tokens are its first rows, the rest are padding nobody reads.
    if trace.append_rows < tokens.len() || trace.append_rows > trace.append_capacity {
        return Err(format!(
            "the traced pass holds {} rows (capacity {}) of a {}-token pass",
            trace.append_rows,
            trace.append_capacity,
            tokens.len()
        )
        .into());
    }
    let layers = shape.target_layers.len();
    let all = trace
        .features
        .read_f32(0, layers * trace.append_capacity * d)?;
    let mut bytes = Vec::with_capacity(tokens.len() * layers * d * 4);
    for row in 0..tokens.len() {
        for layer in 0..layers {
            let at = (layer * trace.append_capacity + row) * d;
            for value in &all[at..at + d] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    out.write_all(&bytes)?;
    Ok(pick)
}

fn main() -> Result<()> {
    let usage =
        "usage: dspine-features MODEL PROMPT_IDS ANSWER_TOKENS DIRECTORY DFLASH2_DIR DSPINE_DIR";
    let mut arguments = std::env::args().skip(1);
    let mut next = || arguments.next().ok_or(usage);
    let model_path = PathBuf::from(next()?);
    let prompt_path = PathBuf::from(next()?);
    let answer: usize = next()?.parse()?;
    let directory = PathBuf::from(next()?);
    let carrier = PathBuf::from(next()?);
    let dspine = PathBuf::from(next()?);
    std::fs::create_dir_all(&directory)?;

    let layers =
        tenta_model_formats::read_dspine_config(&std::fs::read(dspine.join("config.json"))?)?
            .base
            .target_layer_ids;
    let prompt: Vec<u32> = std::fs::read_to_string(&prompt_path)?
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|part| !part.is_empty())
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()?;
    if prompt.is_empty() {
        return Err("the prompt file holds no token id".into());
    }

    let started = Instant::now();
    // The context: the prompt and the answer, rounded up to a whole pass of slack.
    let (_model, mut engine) = open(&model_path, 1 << 15)?;
    if prompt.len() + answer + 1 > 1 << 15 {
        return Err("the prompt and the answer pass the 32,768-position context".into());
    }
    let config = std::fs::read(carrier.join("config.json"))?;
    let weights = std::fs::read(carrier.join("model.safetensors"))?;
    let mut image = tenta_serving::dflash::DFlashImage::convert_published(&config, &weights, 16)?;
    drop(weights);
    if image.shape.target_layers.len() != layers.len() {
        return Err("the carrier drafter captures another number of target layers".into());
    }
    image.shape.target_layers = layers.clone();
    engine.attach_dflash_image(image.shape.clone(), &image.bytes)?;
    drop(image);
    if !engine.trace_drafter()? {
        return Err("no drafter is attached".into());
    }
    let chunk = engine
        .drafter()
        .and_then(tenta_backend_amd::kernels::drafter::Drafter::dflash)
        .ok_or("no drafter")?
        .trace()
        .ok_or("no trace")?
        .append_capacity;
    println!(
        "dspine-features target={} prompt={} chunk={chunk} layers={layers:?} loaded_s={:.1}",
        model_path.display(),
        prompt.len(),
        started.elapsed().as_secs_f64()
    );

    let seat = Seat::admitted(0);
    engine.truncate_sequence(seat, 0)?;
    if engine.reserve_sequence(seat, 1 << 15)?.is_some() {
        return Err("the seat could not be reserved".into());
    }
    engine.select_seat(seat)?;
    let mut out = std::io::BufWriter::new(std::fs::File::create(directory.join("features.f32"))?);
    let started = Instant::now();
    let mut pick = 0;
    for (index, part) in prompt.chunks(chunk).enumerate() {
        pick = feed(&mut engine, part, index * chunk, Feed::Prompt, &mut out)?;
    }
    let prompt_s = started.elapsed().as_secs_f64();
    let mut tokens = prompt.clone();
    let started = Instant::now();
    for _ in 0..answer {
        if STOPS.contains(&pick) {
            break;
        }
        let position = tokens.len();
        tokens.push(pick);
        pick = feed(&mut engine, &[pick], position, Feed::Step, &mut out)?;
    }
    out.flush()?;
    let positions = tokens.len();
    tokens.push(pick);
    let words: Vec<u8> = tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect();
    std::fs::write(directory.join("tokens.u32"), words)?;
    let meta = format!(
        "model={}\nprompt_file={}\nprompt_tokens={}\npositions={positions}\ntokens={}\nhidden={}\n\
         target_layers={}\nprompt_s={prompt_s:.1}\nanswer_s={:.1}\n",
        model_path.display(),
        prompt_path.display(),
        prompt.len(),
        tokens.len(),
        engine.dflash_shape().ok_or("no drafter")?.model_dim,
        layers
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(","),
        started.elapsed().as_secs_f64(),
    );
    std::fs::write(directory.join("meta.txt"), &meta)?;
    print!("{meta}");
    Ok(())
}
