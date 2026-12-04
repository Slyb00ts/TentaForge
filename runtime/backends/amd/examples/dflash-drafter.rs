// =============================================================================
// File: dflash-drafter.rs
// Description: Runs the DFlash drafter beside its target on the card (TF-P02-021): greedy
//              generation of one prompt with speculation through the drafter and group 22's
//              verify and commit, against the same generation one ordinary step a token; reports
//              whether the tokens are identical, the acceptance, and the time of each. Either
//              export: Mirai's lalamo speculator or a DFlash 2 FP8 drafter (TF-P02-095).
//              DFLASH_TRACE=<dir> instead dumps one traced prefill and draft for the numerical
//              oracle `evidence/TF-P02-095/dflash2/scripts/dflash2_oracle.py`.
// Example: TENTA_DFLASH_DIR=/path/to/drafter cargo run --release \
//              -p tenta-backend-amd --features amd,conformance --example dflash-drafter -- \
//              <test models>/bench/qwen38-27b-Q4_K_M.gguf prompt.txt 300
// =============================================================================

//! A development example; no production path reaches it. Diagnostic figures, not gate results.

use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;
use tenta_backend_amd::kernels::chunk::{KvPoolSize, Seat, WeightsOnCard};
use tenta_backend_amd::kernels::dflash::DraftRequest;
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

const CONTEXT: usize = 4096;
const SEATS: usize = 8;

fn argmax(row: &[f32]) -> u32 {
    let mut best = (0_u32, f32::NEG_INFINITY);
    for (index, value) in row.iter().enumerate() {
        if !value.is_nan() && *value > best.1 {
            best = (index as u32, *value);
        }
    }
    best.0
}

fn open(path: &std::path::Path) -> Result<(std::rc::Rc<AdmittedModel>, ScheduleEngine)> {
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
        return Err("the drafter runs beside the mixed engine".into());
    }
    let direct_plan = plan::mixed_plan(&metadata, &constants)?;
    let engine = plan::resident_mixed_engine(
        &direct_plan,
        SEATS,
        CONTEXT,
        KvPoolSize::Whole,
        WeightsOnCard::Fit,
        0,
        &mut fill,
    )?;
    Ok((model, engine))
}

fn reset(engine: &mut ScheduleEngine, seat: usize) -> Result<()> {
    let seat = Seat::admitted(seat);
    engine.truncate_sequence(seat, 0)?;
    if engine.reserve_sequence(seat, CONTEXT)?.is_some() {
        return Err("a seat could not be reserved".into());
    }
    Ok(())
}

fn prefill(engine: &mut ScheduleEngine, seat: usize, tokens: &[u32]) -> Result<u32> {
    engine.select_seat(Seat::admitted(seat))?;
    let (row, _) = engine.prefill_span(tokens, 0, true)?;
    Ok(argmax(&row.ok_or("the prefill decided no token")?))
}

fn main() -> Result<()> {
    let mut arguments = std::env::args().skip(1);
    let path = PathBuf::from(
        arguments
            .next()
            .ok_or("usage: dflash-drafter MODEL PROMPT N")?,
    );
    let prompt_path = PathBuf::from(arguments.next().ok_or("a prompt file")?);
    let answer: usize = arguments.next().map_or(Ok(300), |text| text.parse())?;
    let drafter_directory =
        PathBuf::from(std::env::var("TENTA_DFLASH_DIR").map_err(|_| "TENTA_DFLASH_DIR")?);

    let started = Instant::now();
    let (model, mut engine) = open(&path)?;
    println!(
        "dflash target={} loaded_s={:.1}",
        path.display(),
        started.elapsed().as_secs_f64()
    );
    let started = Instant::now();
    let config = std::fs::read(drafter_directory.join("config.json"))?;
    let weights = std::fs::read(drafter_directory.join("model.safetensors"))?;
    let image = tenta_serving::dflash::DFlashImage::convert_published(&config, &weights, 16)?;
    let proposals_per_block = image.shape.block_size - 1;
    drop(weights);
    engine.attach_dflash_image(image.shape.clone(), &image.bytes)?;
    println!(
        "dflash drafter bytes={} converted_and_attached_s={:.1}",
        image.bytes.len(),
        started.elapsed().as_secs_f64()
    );
    drop(image);

    let text = std::fs::read_to_string(&prompt_path)?;
    if let Ok(directory) = std::env::var("DFLASH_TRACE") {
        return trace(&model, &mut engine, &text, std::path::Path::new(&directory));
    }
    // **Several seats drafted in one pass answer what each drafted alone does**: the same prompt
    // on every seat, one batched draft, then each seat alone.
    if let Ok(width) = std::env::var("DFLASH_SEATS") {
        let width: usize = width.parse()?;
        let chat = format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            text.trim_end()
        );
        let prompt = model
            .encoder_without_framing()?
            .encode(&PromptText::markup(&chat))?;
        let mut anchors = Vec::new();
        for seat in 0..width {
            reset(&mut engine, seat)?;
            anchors.push(prefill(&mut engine, seat, &prompt[..prompt.len() - seat])?);
        }
        let requests: Vec<DraftRequest> = (0..width)
            .map(|seat| DraftRequest {
                seat,
                position: prompt.len() - seat,
                anchor: anchors[seat],
            })
            .collect();
        let tick = Instant::now();
        let want: usize =
            std::env::var("DFLASH_WANT").map_or(Ok(proposals_per_block), |text| text.parse())?;
        let together = engine.draft(&requests, want)?;
        let together_ms = tick.elapsed().as_secs_f64() * 1e3;
        let tick = Instant::now();
        let mut alone = Vec::new();
        for request in &requests {
            let mut drafted = engine
                .draft(std::slice::from_ref(request), proposals_per_block)?
                .remove(0);
            drafted.truncate(want);
            alone.push(drafted);
        }
        let alone_ms = tick.elapsed().as_secs_f64() * 1e3;
        println!(
            "dflash seats={width} batched_equal={} together_ms={together_ms:.2} alone_ms={alone_ms:.2}",
            together == alone
        );
        for (seat, (a, b)) in together.iter().zip(&alone).enumerate() {
            println!("dflash seat={seat} together={a:?} alone={b:?}");
        }
        return Ok(());
    }
    let chat = format!(
        "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        text.trim_end()
    );
    let prompt = model
        .encoder_without_framing()?
        .encode(&PromptText::markup(&chat))?;
    println!(
        "dflash prompt_tokens={} first={:?}",
        prompt.len(),
        &prompt[..prompt.len().min(4)]
    );
    let vocabulary = engine.vocabulary();

    // The reference: one ordinary step a token, on seat 1.
    reset(&mut engine, 1)?;
    let mut token = prefill(&mut engine, 1, &prompt)?;
    let mut plain = vec![token];
    let started = Instant::now();
    for step in 0..answer - 1 {
        engine.select_seat(Seat::admitted(1))?;
        let (row, _) = engine.decode_logits(token, prompt.len() + step)?;
        token = argmax(&row);
        plain.push(token);
    }
    let plain_seconds = started.elapsed().as_secs_f64();

    // Speculation through the drafter, on seat 0.
    reset(&mut engine, 0)?;
    let mut anchor = prefill(&mut engine, 0, &prompt)?;
    let mut produced = vec![anchor];
    let mut position = prompt.len();
    let (mut steps, mut drafted, mut accepted, mut draft_seconds, mut verify_seconds) =
        (0_usize, 0_usize, 0_usize, 0.0_f64, 0.0_f64);
    let mut lengths = Vec::new();
    let started = Instant::now();
    engine.clear_timing();
    while produced.len() < answer {
        let room = answer - produced.len();
        let tick = Instant::now();
        let proposals = engine.draft(
            &[DraftRequest {
                seat: 0,
                position,
                anchor,
            }],
            proposals_per_block,
        )?;
        draft_seconds += tick.elapsed().as_secs_f64();
        let mut draft = proposals[0].clone();
        draft.truncate(room.saturating_sub(1).min(proposals_per_block));
        let mut tokens = vec![anchor];
        tokens.extend_from_slice(&draft);
        let mut rows: Vec<Vec<f32>> = vec![vec![0.0; vocabulary]; tokens.len()];
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        let tick = Instant::now();
        engine.verify_rows(
            &[VerifyRun {
                seat: Seat::admitted(0),
                first: position,
                tokens: &tokens,
            }],
            &mut views,
        )?;
        verify_seconds += tick.elapsed().as_secs_f64();
        let mut kept = 0;
        let correction = loop {
            let best = argmax(&rows[kept]);
            if kept < draft.len() && draft[kept] == best {
                kept += 1;
                continue;
            }
            break best;
        };
        engine.commit_verified(&[(Seat::admitted(0), kept + 1)])?;
        produced.extend_from_slice(&draft[..kept]);
        produced.push(correction);
        position += kept + 1;
        anchor = correction;
        steps += 1;
        drafted += draft.len();
        accepted += kept;
        lengths.push(kept);
    }
    produced.truncate(answer);
    let speculative_seconds = started.elapsed().as_secs_f64();
    // `TENTA_QWEN_TIMING=1`: the speculative loop's dispatches, each priced on its own.
    engine.report_timing();
    let identical = produced == plain[..produced.len()];
    println!(
        "dflash answer_tokens={} identical={identical} steps={steps} drafted={drafted} \
         accepted={accepted} mean_accepted={:.2} tokens_per_step={:.2}",
        produced.len(),
        accepted as f64 / steps.max(1) as f64,
        produced.len() as f64 / steps.max(1) as f64
    );
    println!(
        "dflash plain_tok_s={:.1} dflash_tok_s={:.1} draft_ms={:.2} verify_ms={:.2}",
        (answer - 1) as f64 / plain_seconds,
        produced.len() as f64 / speculative_seconds,
        draft_seconds * 1e3 / steps.max(1) as f64,
        verify_seconds * 1e3 / steps.max(1) as f64
    );
    let mut histogram = [0_usize; 16];
    for length in &lengths {
        histogram[(*length).min(15)] += 1;
    }
    println!("dflash accepted_histogram={histogram:?}");
    if !identical {
        let first = produced
            .iter()
            .zip(&plain)
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        println!("dflash first_difference={first}");
    }
    let mut bytes = Vec::new();
    for token in &produced {
        bytes.extend_from_slice(&model.token_bytes(*token)?);
    }
    println!(
        "dflash answer_begin\n{}\ndflash answer_end",
        String::from_utf8_lossy(&bytes)
    );
    Ok(())
}

fn write_f32(path: &std::path::Path, values: &[f32]) -> Result<()> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    std::fs::write(path, bytes)?;
    Ok(())
}

fn read_trace(buffer: &tenta_backend_amd::memory::MemoryBuffer, count: usize) -> Result<Vec<f32>> {
    Ok(buffer.read_f32(0, count)?)
}

/// **One traced prefill and draft, for the numerical oracle** (TF-P02-095): the first tokens of
/// the prompt prefilled in one pass on seat 0 (so the trace holds every context position's
/// captured features), then one draft. Writes every traced buffer as little-endian `f32`, the
/// selector's candidates and projected rows, and `meta.txt` with the positions and the proposals.
fn trace(
    model: &AdmittedModel,
    engine: &mut ScheduleEngine,
    text: &str,
    directory: &std::path::Path,
) -> Result<()> {
    std::fs::create_dir_all(directory)?;
    if !engine.trace_drafter()? {
        return Err("no drafter is attached".into());
    }
    let chat = format!(
        "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        text.trim_end()
    );
    let mut prompt = model
        .encoder_without_framing()?
        .encode(&PromptText::markup(&chat))?;
    let length: usize =
        std::env::var("DFLASH_TRACE_TOKENS").map_or(Ok(128), |text| text.parse())?;
    prompt.truncate(length);
    reset(engine, 0)?;
    let anchor = prefill(engine, 0, &prompt)?;
    let shape = engine.dflash_shape().ok_or("no drafter")?.clone();
    let d = shape.model_dim;
    let drafter = engine
        .drafter()
        .and_then(tenta_backend_amd::kernels::drafter::Drafter::dflash)
        .ok_or("no drafter")?;
    let trace = drafter.trace().ok_or("no trace")?;
    let rows = trace.append_rows;
    let append_capacity = trace.append_capacity;
    if rows != prompt.len() {
        return Err(format!(
            "the traced pass holds {rows} rows of a {}-token prompt; prefill it in one pass",
            prompt.len()
        )
        .into());
    }
    let mut features = Vec::new();
    for index in 0..shape.target_layers.len() {
        let all = read_trace(&trace.features, (index + 1) * append_capacity * d)?;
        features.extend_from_slice(&all[index * append_capacity * d..][..rows * d]);
    }
    write_f32(&directory.join("features.f32"), &features)?;
    write_f32(
        &directory.join("context.f32"),
        &read_trace(&trace.context, rows * d)?,
    )?;
    let mut keys = Vec::new();
    let mut values = Vec::new();
    let row = shape.kv_width();
    let all_keys = read_trace(&trace.keys, shape.layers * append_capacity * row)?;
    let all_values = read_trace(&trace.values, shape.layers * append_capacity * row)?;
    for layer in 0..shape.layers {
        keys.extend_from_slice(&all_keys[layer * append_capacity * row..][..rows * row]);
        values.extend_from_slice(&all_values[layer * append_capacity * row..][..rows * row]);
    }
    write_f32(&directory.join("keys.f32"), &keys)?;
    write_f32(&directory.join("values.f32"), &values)?;

    let want = shape.block_size - 1;
    let proposals = engine.draft(
        &[DraftRequest {
            seat: 0,
            position: prompt.len(),
            anchor,
        }],
        want,
    )?;
    let drafter = engine
        .drafter()
        .and_then(tenta_backend_amd::kernels::drafter::Drafter::dflash)
        .ok_or("no drafter")?;
    let trace = drafter.trace().ok_or("no trace")?;
    let draft_rows = trace.draft_rows;
    let draft_capacity = trace.draft_capacity;
    let block = read_trace(&trace.block, (2 * shape.layers + 2) * draft_capacity * d)?;
    let mut stages = Vec::new();
    for stage in 0..2 * shape.layers + 2 {
        stages.extend_from_slice(&block[stage * draft_capacity * d..][..shape.block_size * d]);
    }
    write_f32(&directory.join("block.f32"), &stages)?;
    let vocabulary = shape.vocabulary as usize;
    write_f32(
        &directory.join("logits.f32"),
        &read_trace(&trace.logits, want * vocabulary)?,
    )?;
    if let Some((indices, top, hidden)) = drafter.selector_rows(want)? {
        let words: Vec<u8> = indices.iter().flat_map(|word| word.to_le_bytes()).collect();
        std::fs::write(directory.join("top_indices.u32"), words)?;
        write_f32(&directory.join("top_values.f32"), &top)?;
        write_f32(&directory.join("selector_hidden.f32"), &hidden)?;
    }
    let meta = format!(
        "context_rows={rows}\nposition={}\nanchor={anchor}\nmask={}\nblock={}\ndraft_rows={draft_rows}\n\
         want={want}\nproposals={}\nprompt={}\n",
        prompt.len(),
        shape.mask_token,
        shape.block_size,
        proposals[0]
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(","),
        prompt
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(","),
    );
    std::fs::write(directory.join("meta.txt"), &meta)?;
    println!(
        "dflash trace={} {}",
        directory.display(),
        meta.replace('\n', " ")
    );
    Ok(())
}
