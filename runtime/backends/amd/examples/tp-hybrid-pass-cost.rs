// =============================================================================
// File: tp-hybrid-pass-cost.rs
// Description: Prices a batched decode step of a hybrid model at fixed widths on one card and on two
//              cards tensor-parallel (ADR-0048), the same seats and tokens, so a width's cost is a
//              number and not a mix of whatever a serving run happened to carry.
// Example: cargo run --release -p tenta-backend-amd --features amd \
//              --example tp-hybrid-pass-cost -- <test models>/bench/qwen38-27b-Q4_K_M.gguf
// =============================================================================

//! A development example; no production path reaches it. `TP_WIDTHS` (default `8,16,24,32`) are the
//! seat counts of the steps priced, `TP_STEPS` (default 12) the steps a width runs, `TP_CONTEXT`
//! (default 256) the positions a seat holds, `TP_MODE` (`both`, `single` or `tensor`). The tokens fed
//! are fixed: this prices a step, it does not decode text. Answers are not compared here
//! (`plugin-speculative-verify-conformance` and the frozen tokens do that).

use std::error::Error;
use std::path::PathBuf;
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

const PROMPT: &str = "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n";

/// `TP_VERIFY=k`: price verify passes of `k` rows on one seat instead of batched steps.
fn verify_rows() -> Option<usize> {
    std::env::var("TP_VERIFY")
        .ok()
        .and_then(|value| value.parse().ok())
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn open(
    path: &std::path::Path,
    seats: usize,
    context: usize,
) -> Result<(std::rc::Rc<AdmittedModel>, Box<ScheduleEngine>)> {
    open_on(path, seats, context, None)
}

/// [`open`], or as rank `rank` of a tensor-parallel pair on `pair` (cut as the plugin cuts it).
fn open_on(
    path: &std::path::Path,
    seats: usize,
    context: usize,
    pair: Option<(NativeContext, usize)>,
) -> Result<(std::rc::Rc<AdmittedModel>, Box<ScheduleEngine>)> {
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
    if metadata.schedule_class != 1 {
        return Err("this example runs the hybrid (mixed) engine".into());
    }
    let direct_plan = plan::mixed_plan(&metadata, &constants)?;
    let engine = Box::new(match pair {
        Some((card, rank)) => plan::resident_mixed_rank_engine(
            &direct_plan,
            seats,
            context,
            KvPoolSize::Whole,
            WeightsOnCard::Fit,
            0,
            card,
            rank,
            2,
            &mut fill,
        )?,
        None => plan::resident_mixed_engine(
            &direct_plan,
            seats,
            context,
            KvPoolSize::Whole,
            WeightsOnCard::Fit,
            0,
            &mut fill,
        )?,
    });
    Ok((model, engine))
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

/// Prices every width on one engine: `(width, median ms)`.
fn price(
    engine: &mut ScheduleEngine,
    prompt: &[u32],
    widths: &[usize],
    steps: usize,
    context: usize,
) -> Result<Vec<(usize, f64)>> {
    let widest = widths.iter().copied().max().unwrap_or(1);
    let mut held = vec![0usize; widest];
    for (seat, position) in held.iter_mut().enumerate() {
        let s = Seat::admitted(seat);
        engine.truncate_sequence(s, 0)?;
        if engine.reserve_sequence(s, context)?.is_some() {
            return Err("a seat could not be reserved".into());
        }
        engine.select_seat(s)?;
        let length = prompt.len() - seat % 4;
        engine.prefill_span(&prompt[..length], 0, true)?;
        *position = length;
    }
    let mut out = Vec::new();
    for &width in widths {
        let mut times = Vec::new();
        for step in 0..steps {
            let tokens: Vec<u32> = (0..width)
                .map(|seat| prompt[(seat + step) % prompt.len()])
                .collect();
            let streams: Vec<BatchStream> = (0..width)
                .map(|seat| BatchStream {
                    position: held[seat] as u32,
                    region: seat as u32,
                })
                .collect();
            let started = Instant::now();
            engine.decode_batch_logits(&tokens, &streams)?;
            times.push(started.elapsed().as_secs_f64() * 1e3);
            for position in held.iter_mut().take(width) {
                *position += 1;
            }
        }
        out.push((width, median(&times[2.min(steps - 1)..])));
    }
    Ok(out)
}

/// **A verify pass of `k` rows on each of `TP_VERIFY_SEATS` seats (default one) and its commit, as
/// a speculative round runs them** (TF-P02-095 S12, `TP_VERIFY=k`; several seats since TF-P02-127):
/// each seat holds `context` positions of the prompt, every step verifies `k` tokens a seat and
/// keeps them all. Answers `(median verify ms, median commit ms)`. Every card of a pair runs the
/// same words, as the plugin's group runs them; only `answers` (the first card) reads rows back.
fn price_verify(
    engine: &mut ScheduleEngine,
    prompt: &[u32],
    k: usize,
    steps: usize,
    context: usize,
    answers: bool,
) -> Result<(f64, f64)> {
    use tenta_backend_amd::kernels::schedule::{RowAnswer, VerifyRun};
    let seats = env_usize("TP_VERIFY_SEATS", 1).max(1);
    let filled: Vec<u32> = (0..context)
        .map(|index| prompt[index % prompt.len()])
        .collect();
    for index in 0..seats {
        let seat = Seat::admitted(index);
        engine.truncate_sequence(seat, 0)?;
        if engine
            .reserve_sequence(seat, context + steps * k + 16)?
            .is_some()
        {
            return Err("the seat could not be reserved".into());
        }
        engine.select_seat(seat)?;
        for chunk in filled.chunks(engine.model_precision().pass) {
            let at = engine.folded_positions(seat);
            engine.prefill_span(chunk, at, false)?;
        }
    }
    // the stamps' report (the word `stamps`) is the verify passes' alone, the first one's dropped;
    // one card of a pair restarts them for both
    if answers {
        tenta_backend_amd::kernels::restart_gpu_stamps();
    }
    let vocabulary = engine.vocabulary();
    // **The serving road answers picks** (ABI 33 `verify_greedy`): with the word `picks` after the
    // model, the first card scans each row on the card and copies 16 bytes a row, as a served verify
    // does; otherwise every row is copied out, a vocabulary of `f32` a row (TF-P02-104 S4: a row
    // copied is about a megabyte, which a served round never pays)
    let picks = std::env::args().skip(2).any(|word| word == "picks");
    let answered = if answers { k * seats } else { 0 };
    let mut rows = vec![vec![0.0f32; vocabulary]; if picks { 0 } else { answered }];
    let mut picked = vec![
        tenta_device::plugin::repr::GreedyPickRepr::default();
        if picks { answered } else { 0 }
    ];
    let (mut verify, mut commit) = (Vec::new(), Vec::new());
    for step in 0..steps {
        let tokens: Vec<Vec<u32>> = (0..seats)
            .map(|seat| {
                (0..k)
                    .map(|index| prompt[(step + index + seat) % prompt.len()])
                    .collect()
            })
            .collect();
        let runs: Vec<VerifyRun<'_>> = (0..seats)
            .map(|index| {
                let seat = Seat::admitted(index);
                VerifyRun {
                    seat,
                    first: engine.folded_positions(seat),
                    tokens: &tokens[index],
                }
            })
            .collect();
        let mut views: Vec<RowAnswer<'_>> = if picks {
            picked.iter_mut().map(RowAnswer::Pick).collect()
        } else {
            rows.iter_mut()
                .map(|row| RowAnswer::Row(row.as_mut_slice()))
                .collect()
        };
        let started = Instant::now();
        engine.verify_answers(&runs, &mut views)?;
        verify.push(started.elapsed().as_secs_f64() * 1e3);
        let commits: Vec<_> = (0..seats).map(|index| (Seat::admitted(index), k)).collect();
        let started = Instant::now();
        engine.commit_verified(&commits)?;
        commit.push(started.elapsed().as_secs_f64() * 1e3);
    }
    let skip = 2.min(steps - 1);
    Ok((median(&verify[skip..]), median(&commit[skip..])))
}

/// What [`force_compare`] answers: rows, top-1 agreements, mean cosine, least cosine, and rows
/// identical bit for bit.
type Agreement = (usize, usize, f64, f64, usize);

/// **`TP_FORCE=<prompt text file>`: the lossy decode mode's agreement with the exact path**
/// (TF-P02-095 S19). The prompt's text, inside the model's chat turn markers, is prefilled, and the
/// tokens of `TP_FORCE_ANSWER` (a text the exact path answered it with) are teacher-forced through
/// verify passes of eight rows, as a speculative round runs them (`TP_FORCE_K=k` rows a seat
/// instead, one to 32, and `TP_FORCE_SEATS=n` seats a pass, TF-P02-131: one row for single steps,
/// eight seats of eight for the widest verify pass). With `TP_FORCE_WRITE=<file>`
/// (run on the exact path) every row is written to the file; with `TP_FORCE_READ=<file>` (a lossy
/// mode) every row is compared with the exact one: the top-1 agreement and the cosine of the two
/// rows of logits, and (TF-P02-095 S22) whether every logit of the row has the exact row's bits.
/// Only the first card of a pair answers rows, so only it reports. Answers `(rows, top-1
/// agreements, mean cosine, least cosine, rows identical bit for bit)`.
fn force_compare(
    engine: &mut ScheduleEngine,
    prompt: &[u32],
    answer: &[u32],
    answers: bool,
) -> Result<Option<Agreement>> {
    use std::io::{Read, Write};
    use tenta_backend_amd::kernels::schedule::VerifyRun;
    let k = env_usize("TP_FORCE_K", 8).clamp(1, 32);
    // `TP_FORCE_SEATS=n` (TF-P02-131): n seats forced through the same prompt and answer, every
    // pass `n x k` rows (TP_VERIFY_SEATS must hold them), each seat's rows held to the reference
    let seats: Vec<Seat> = (0..env_usize("TP_FORCE_SEATS", 1).max(1))
        .map(Seat::admitted)
        .collect();
    let vocabulary = engine.vocabulary();
    for &seat in &seats {
        engine.truncate_sequence(seat, 0)?;
        if engine
            .reserve_sequence(seat, prompt.len() + answer.len() + 32)?
            .is_some()
        {
            return Err("the seat could not be reserved".into());
        }
        engine.select_seat(seat)?;
        let pieces = prompt.chunks(engine.model_precision().pass);
        let last = pieces.len() - 1;
        for (index, chunk) in pieces.enumerate() {
            let at = engine.folded_positions(seat);
            engine.prefill_span(chunk, at, index == last)?;
        }
    }
    let argmax = |row: &[f32]| {
        row.iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |best, (at, value)| {
                if *value > best.1 { (at, *value) } else { best }
            })
            .0
    };
    let writing = std::env::var("TP_FORCE_WRITE").ok();
    let mut file = match (&writing, answers) {
        (Some(path), true) => Some(std::fs::File::create(path)?),
        _ => None,
    };
    let mut exact = Vec::new();
    if writing.is_none() && answers {
        std::fs::File::open(std::env::var("TP_FORCE_READ")?)?.read_to_end(&mut exact)?;
    }
    let row_of = |index: usize| -> Vec<f32> {
        exact[index * vocabulary * 4..(index + 1) * vocabulary * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect()
    };
    let (mut compared, mut agreed, mut cosines, mut least) = (0usize, 0usize, 0f64, 1f64);
    let mut identical = 0usize;
    let mut rows = vec![vec![0.0f32; vocabulary]; k * seats.len()];
    let mut index = 0;
    // a reference holds the rows its own passes answered: compare no row past them
    // (both cards of a pair walk the same passes, so the card that reads no rows counts them too)
    let limit = match std::env::var("TP_FORCE_READ")
        .ok()
        .filter(|_| writing.is_none())
    {
        Some(path) => {
            let bytes = usize::try_from(std::fs::metadata(path)?.len())?;
            answer.len().min(bytes / (vocabulary * 4))
        }
        None => answer.len(),
    };
    while index + k <= limit {
        let mut views: Vec<&mut [f32]> = if answers {
            rows.iter_mut().map(Vec::as_mut_slice).collect()
        } else {
            Vec::new()
        };
        let runs: Vec<VerifyRun> = seats
            .iter()
            .map(|&seat| VerifyRun {
                seat,
                first: engine.folded_positions(seat),
                tokens: &answer[index..index + k],
            })
            .collect();
        engine.verify_rows(&runs, &mut views)?;
        let commits: Vec<(Seat, usize)> = seats.iter().map(|&seat| (seat, k)).collect();
        engine.commit_verified(&commits)?;
        for (at, row) in rows.iter().enumerate().filter(|_| answers) {
            // the seat's own row of the answer, in run order
            let offset = at % k;
            if let Some(file) = file.as_mut() {
                if at >= k {
                    continue;
                }
                for value in row {
                    file.write_all(&value.to_le_bytes())?;
                }
                continue;
            }
            let reference = row_of(index + offset);
            let (mut dot, mut a, mut b) = (0f64, 0f64, 0f64);
            for (x, y) in reference.iter().zip(row) {
                dot += f64::from(*x) * f64::from(*y);
                a += f64::from(*x) * f64::from(*x);
                b += f64::from(*y) * f64::from(*y);
            }
            let cosine = dot / (a.sqrt() * b.sqrt()).max(1e-30);
            compared += 1;
            agreed += usize::from(argmax(&reference) == argmax(row));
            identical += usize::from(
                reference
                    .iter()
                    .zip(row)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
            );
            cosines += cosine;
            least = least.min(cosine);
        }
        index += k;
    }
    Ok((answers && writing.is_none()).then(|| {
        (
            compared,
            agreed,
            cosines / compared.max(1) as f64,
            least,
            identical,
        )
    }))
}

/// `TP_PREFILL=n[,m,...]`: price prompts of `n` (then `m`, ...) tokens on one seat instead
/// (TF-P02-095 S13; a list since TF-P02-100, one load for every length).
fn prefill_lengths() -> Vec<usize> {
    std::env::var("TP_PREFILL")
        .unwrap_or_default()
        .split(',')
        .filter_map(|word| word.trim().parse().ok())
        .collect()
}

/// The longest prompt `TP_PREFILL` names, if it names any.
fn prefill_tokens() -> Option<usize> {
    prefill_lengths().into_iter().max()
}

/// **A prompt of `n` tokens on one seat, in the passes the serving road cuts** (`chunk_tokens`), from
/// position zero each time: answers the median milliseconds a prompt takes.
fn price_prefill(
    engine: &mut ScheduleEngine,
    prompt: &[u32],
    n: usize,
    steps: usize,
) -> Result<f64> {
    let seat = Seat::admitted(0);
    let filled: Vec<u32> = (0..n).map(|index| prompt[index % prompt.len()]).collect();
    let mut times = Vec::new();
    for _ in 0..steps {
        engine.truncate_sequence(seat, 0)?;
        if engine.reserve_sequence(seat, n + 16)?.is_some() {
            return Err("the seat could not be reserved".into());
        }
        engine.select_seat(seat)?;
        let started = Instant::now();
        let piece = engine.model_precision().pass;
        let chunks = filled.chunks(piece).count();
        for (index, chunk) in filled.chunks(piece).enumerate() {
            let at = engine.folded_positions(seat);
            engine.prefill_span(chunk, at, index + 1 == chunks)?;
        }
        times.push(started.elapsed().as_secs_f64() * 1e3);
    }
    Ok(median(&times[1.min(steps - 1)..]))
}

fn prompt_of(path: &std::path::Path) -> Result<Vec<u32>> {
    let (model, _) = open(path, 1, 64)?;
    let one = model
        .encoder_without_framing()?
        .encode(&PromptText::markup(PROMPT))?;
    Ok((0..2).flat_map(|_| one.iter().copied()).collect())
}

fn main() -> Result<()> {
    let path = PathBuf::from(
        std::env::args()
            .nth(1)
            .ok_or("usage: tp-hybrid-pass-cost MODEL.gguf [picks] [stamps]")?,
    );
    // **`stamps`: the device stamps of every runner** (`--diagnostics gpu-stamps` in `tenta`), turned
    // on before any card opens
    if std::env::args().skip(2).any(|word| word == "stamps") {
        tenta_backend_amd::diagnostics::gpu_stamps();
    }
    // `TP_TOKENIZE=<text file>` (S20): prints the file's token ids (no framing) and stops; no card
    // is opened. The ids feed the serving diagnostic `TF_FORCE_TOKENS`.
    if let Ok(file) = std::env::var("TP_TOKENIZE") {
        let mut original = tenta_serving::producer::OriginalModelProduction::prepare(
            tenta_serving::moe_artifact::RoutedEngine::Declared,
            tenta_serving::products::ProductTable::of_backend(
                tenta_serving::graph::AMD_REALIZATION_ID,
                tenta_serving::producer::WeightBridges::NONE,
            ),
        );
        if !AdmittedModel::admit(original.admission_mut(), &path) {
            return Err("admission did not complete".into());
        }
        let model = original.model().ok_or("the admitted model is absent")?;
        let ids = model
            .encoder_without_framing()?
            .encode(&PromptText::markup(&std::fs::read_to_string(file)?))?;
        let words: Vec<String> = ids.iter().map(u32::to_string).collect();
        println!("{}", words.join(" "));
        return Ok(());
    }
    let widths: Vec<usize> = std::env::var("TP_WIDTHS")
        .unwrap_or_else(|_| "8,16,24,32".to_owned())
        .split(',')
        .filter_map(|word| word.trim().parse().ok())
        .collect();
    let steps = env_usize("TP_STEPS", 12);
    let context = env_usize("TP_CONTEXT", 256).max(prefill_tokens().unwrap_or(0))
        + steps * widths.len()
        + steps * verify_rows().unwrap_or(0)
        + 24;
    let mode = std::env::var("TP_MODE").unwrap_or_else(|_| "both".to_owned());
    let widest = widths
        .iter()
        .copied()
        .max()
        .unwrap_or(1)
        .max(env_usize("TP_VERIFY_SEATS", 1));
    let prompt = NativeContext::with_card(
        if mode == "single" {
            Device::selected()
        } else {
            Device::First
        },
        || prompt_of(&path),
    )?;
    println!(
        "tp-hybrid-pass-cost widths={widths:?} steps={steps} prompt_tokens={}",
        prompt.len()
    );
    // `TP_FORCE=<text file>` (S19): the agreement harness over that prompt and its answer
    let forced_prompt: Option<(Vec<u32>, Vec<u32>)> = match std::env::var("TP_FORCE") {
        Ok(file) => {
            let text = format!(
                "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                std::fs::read_to_string(&file)?
            );
            let answer = std::fs::read_to_string(std::env::var("TP_FORCE_ANSWER")?)?;
            let ids =
                NativeContext::with_card(Device::First, || -> Result<(Vec<u32>, Vec<u32>)> {
                    let (model, _) = open(&path, 1, 64)?;
                    let encoder = model.encoder_without_framing()?;
                    Ok((
                        encoder.encode(&PromptText::markup(&text))?,
                        encoder.encode(&PromptText::markup(&answer))?,
                    ))
                })?;
            println!(
                "tp-hybrid-pass-cost force prompt={file} prompt_tokens={} answer_tokens={}",
                ids.0.len(),
                ids.1.len()
            );
            Some(ids)
        }
        Err(_) => None,
    };

    if mode != "tensor" {
        let card = Device::selected();
        let single = NativeContext::with_card(card, || -> Result<Vec<(usize, f64)>> {
            let (_model, mut engine) = open(&path, widest, context)?;
            if prefill_tokens().is_some() {
                for n in prefill_lengths() {
                    let ms = price_prefill(&mut engine, &prompt, n, steps)?;
                    println!(
                        "single prefill_tokens={n} median_ms={ms:.1} tokens_per_s={:.0}",
                        n as f64 / ms * 1e3
                    );
                }
                return Ok(Vec::new());
            }
            if let Some(k) = verify_rows() {
                let (verify, commit) = price_verify(
                    &mut engine,
                    &prompt,
                    k,
                    steps,
                    env_usize("TP_CONTEXT", 256),
                    true,
                )?;
                println!(
                    "single verify_rows={k} median_verify_ms={verify:.2} median_commit_ms={commit:.2}"
                );
                return Ok(Vec::new());
            }
            price(&mut engine, &prompt, &widths, steps, context)
        })?;
        for (width, ms) in &single {
            println!("single width={width} median_step_ms={ms:.2}");
        }
    }
    if mode == "single" {
        return Ok(());
    }
    let meeting = TensorMeeting::new(2);
    let (to_second, from_first) = mpsc::channel::<TensorPeer>();
    let (to_first, from_second) = mpsc::channel::<TensorPeer>();
    let outcomes: Vec<std::result::Result<Vec<(usize, f64)>, String>> = std::thread::scope(
        |scope| {
            let spawn = |rank: usize,
                         device: Device,
                         other: Device,
                         send: mpsc::Sender<TensorPeer>,
                         receive: mpsc::Receiver<TensorPeer>,
                         meeting: Arc<TensorMeeting>| {
                let path = path.clone();
                let prompt = prompt.clone();
                let widths = widths.clone();
                let forced_prompt = forced_prompt.clone();
                scope.spawn(move || {
                    NativeContext::with_card(device, || -> Result<Vec<(usize, f64)>> {
                        let (_model, mut engine) =
                            open_on(
                                &path,
                                widest,
                                context,
                                Some((NativeContext::open(device)?, rank)),
                            )?;
                        // every card of the pair in rank order, this one's own at `rank`
                        let (own, peer) = (NativeContext::open(device)?, NativeContext::open(other)?);
                        let cards = if rank == 0 { [&own, &peer] } else { [&peer, &own] };
                        let mine = engine.tensor_prepare(rank, &cards)?;
                        send.send(mine.clone()).map_err(|e| e.to_string())?;
                        let theirs = receive.recv().map_err(|e| e.to_string())?;
                        let answers = if rank == 0 { [mine, theirs] } else { [theirs, mine] };
                        engine.tensor_connect(&answers, meeting)?;
                        // the lossy decode mode's verify head (S19) reads the copy a drafter's
                        // attach would build
                        if std::env::var_os("TF_DECODE_FP8").is_some() {
                            engine.build_draft_head(0)?;
                        }
                        if prefill_tokens().is_some() {
                            for n in prefill_lengths() {
                                let ms = price_prefill(&mut engine, &prompt, n, steps)?;
                                println!(
                                    "tensor rank={rank} prefill_tokens={n} median_ms={ms:.1} \
                                     tokens_per_s={:.0}",
                                    n as f64 / ms * 1e3
                                );
                            }
                            return Ok(Vec::new());
                        }
                        if let Some((forced, answer)) = forced_prompt.as_ref() {
                            if let Some((compared, agreed, mean, least, identical)) =
                                force_compare(&mut engine, forced, answer, rank == 0)?
                            {
                                println!(
                                    "tensor force rows={compared} top1_agree={agreed} \
                                     top1_share={:.4} mean_cosine={mean:.6} least_cosine={least:.6} \
                                     identical={identical}",
                                    agreed as f64 / compared.max(1) as f64
                                );
                            }
                            return Ok(Vec::new());
                        }
                        if let Some(k) = verify_rows() {
                            let (verify, commit) = price_verify(
                                &mut engine,
                                &prompt,
                                k,
                                steps,
                                env_usize("TP_CONTEXT", 256),
                                rank == 0,
                            )?;
                            println!(
                                "tensor rank={rank} verify_rows={k} median_verify_ms={verify:.2} \
                                 median_commit_ms={commit:.2}"
                            );
                            return Ok(Vec::new());
                        }
                        price(&mut engine, &prompt, &widths, steps, context)
                    })
                    .map_err(|error| error.to_string())
                })
            };
            let first = spawn(
                0,
                Device::First,
                Device::Second,
                to_second,
                from_second,
                Arc::clone(&meeting),
            );
            let second = spawn(
                1,
                Device::Second,
                Device::First,
                to_first,
                from_first,
                Arc::clone(&meeting),
            );
            vec![
                first
                    .join()
                    .unwrap_or_else(|_| Err("rank 0 panicked".into())),
                second
                    .join()
                    .unwrap_or_else(|_| Err("rank 1 panicked".into())),
            ]
        },
    );
    for (rank, outcome) in outcomes.into_iter().enumerate() {
        match outcome {
            Ok(times) => {
                for (width, ms) in times {
                    println!("tensor rank={rank} width={width} median_step_ms={ms:.2}");
                }
            }
            Err(error) => return Err(format!("rank {rank} failed: {error}").into()),
        }
    }
    Ok(())
}
