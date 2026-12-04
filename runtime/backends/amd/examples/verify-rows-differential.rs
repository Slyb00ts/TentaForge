// =============================================================================
// File: verify-rows-differential.rs
// Description: Compares, bit for bit, the logits rows of one seat stepped one token at a time with
//              the rows the same tokens answer through another road on another seat: a batched
//              step beside a second seat, or the speculative verify pass (group 22).
// Example: cargo run --release -p tenta-backend-amd --features amd,conformance \
//              --example verify-rows-differential -- <test models>/bench/Qwen3.5-0.8B-Q4_K_M.gguf
// =============================================================================

//! A development example; no production path reaches it. Every comparison is of `f32` bits, not
//! of a tolerance: speculation may change how much work a step does, never which row it answers.

use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;
use tenta_backend_amd::kernels::chunk::{
    BatchStream, CacheExtent, KvPoolSize, NativePrefillEngine, Seat, WeightsOnCard,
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

/// Positions every seat reserves: 1,024, or `TF_VERIFY_CONTEXT` for the long-position pricing.
fn context() -> usize {
    std::env::var("TF_VERIFY_CONTEXT")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(1024)
}
const SEATS: usize = 36;

/// Seats the engine is cut for: [`SEATS`], or `TF_VERIFY_ENGINE_SEATS` (the verify road alone needs
/// fourteen, which a long prompt of a large model can afford).
fn engine_seats() -> usize {
    std::env::var("TF_VERIFY_ENGINE_SEATS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(SEATS)
}
const PROMPT: &str = "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n\n\ndef factorial(n):\n    \"\"\"Return n factorial.\"\"\"\n    if n < 2:\n        return 1\n    return n * factorial(n - 1)\n\n\ndef main():\n    for value in range(10):\n        print(value, fibonacci(value), factorial(value))\n";

enum Engine {
    Dense(Box<NativePrefillEngine>),
    Mixed(Box<ScheduleEngine>),
}

impl Engine {
    fn reset(&mut self, seat: usize) -> Result<()> {
        let seat = Seat::admitted(seat);
        let short = match self {
            Self::Dense(engine) => {
                engine.truncate_sequence(seat, 0)?;
                engine.reserve_sequence(seat, context())?
            }
            Self::Mixed(engine) => {
                engine.truncate_sequence(seat, 0)?;
                engine.reserve_sequence(seat, context())?
            }
        };
        if short.is_some() {
            return Err(format!("seat {} could not be reserved", seat.index()).into());
        }
        Ok(())
    }

    fn prefill(&mut self, seat: usize, tokens: &[u32]) -> Result<Vec<f32>> {
        let seat = Seat::admitted(seat);
        let (row, _) = match self {
            Self::Dense(engine) => {
                engine.set_sequence(seat)?;
                engine.prefill_span(tokens, 0, true)?
            }
            Self::Mixed(engine) => {
                engine.select_seat(seat)?;
                engine.prefill_span(tokens, 0, true)?
            }
        };
        Ok(row.ok_or("the prefill decided no token")?)
    }

    fn single(&mut self, seat: usize, token: u32, position: usize) -> Result<Vec<f32>> {
        let seat = Seat::admitted(seat);
        let (row, _) = match self {
            Self::Dense(engine) => {
                engine.set_sequence(seat)?;
                engine.decode_logits(token, u32::try_from(position)?)?
            }
            Self::Mixed(engine) => {
                engine.select_seat(seat)?;
                engine.decode_logits(token, position)?
            }
        };
        Ok(row)
    }

    fn batched(&mut self, steps: &[(usize, u32, usize)]) -> Result<Vec<Vec<f32>>> {
        let tokens: Vec<u32> = steps.iter().map(|step| step.1).collect();
        let streams: Vec<BatchStream> = steps
            .iter()
            .map(|(seat, _, position)| {
                Ok(BatchStream {
                    position: u32::try_from(*position)?,
                    region: u32::try_from(*seat)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(match self {
            Self::Dense(engine) => {
                engine.decode_batch(&tokens, &streams)?;
                engine.run_output_head_batch_logits()?
            }
            Self::Mixed(engine) => engine.decode_batch_logits(&tokens, &streams)?.0,
        })
    }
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

/// How many entries of two rows differ in their bits, and the largest difference.
fn differ(a: &[f32], b: &[f32]) -> (usize, f32) {
    let mut count = 0;
    let mut worst = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        if x.to_bits() != y.to_bits() {
            count += 1;
            worst = worst.max((x - y).abs());
        }
    }
    (count, worst)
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
                    regions: engine_seats(),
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
                engine_seats(),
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
            .ok_or("usage: verify-rows-differential MODEL.gguf")?,
    );
    let started = Instant::now();
    let (model, mut engine) = open(&path)?;
    println!(
        "verify-rows model={} loaded_s={:.1}",
        path.display(),
        started.elapsed().as_secs_f64()
    );
    // `TF_VERIFY_PROMPT_REPEAT=N`: the prompt N times over, so the verify rows reach past the
    // single-slice attention (a reach of 8,192 and more cuts a head into slices, TF-P02-095 S12).
    let repeat: usize = std::env::var("TF_VERIFY_PROMPT_REPEAT")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(1);
    let prompt = model
        .encoder_without_framing()?
        .encode(&PromptText::markup(&PROMPT.repeat(repeat.max(1))))?;
    let steps = 16;
    for seat in 0..3 {
        engine.reset(seat)?;
    }
    let mut rows = Vec::new();
    for seat in 0..3 {
        rows.push(engine.prefill(seat, &prompt)?);
    }
    let (prefill_differs, _) = differ(&rows[0], &rows[1]);
    println!(
        "verify-rows prompt={} prefill_rows_differ={prefill_differs}",
        prompt.len()
    );
    // The chain on seat zero, one token a step.
    let mut token = argmax(&rows[0]);
    let mut chain = Vec::new();
    let mut single = Vec::new();
    for step in 0..steps {
        let position = prompt.len() + step;
        chain.push(token);
        let row = engine.single(0, token, position)?;
        token = argmax(&row);
        single.push(row);
    }
    println!("verify-rows chain={:?}", &chain[..chain.len().min(12)]);
    // A digest of every single-step row's bits, for comparing two builds of the engine.
    let digest = single
        .iter()
        .flatten()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, value| {
            (hash ^ u64::from(value.to_bits())).wrapping_mul(0x0000_0100_0000_01b3)
        });
    println!("verify-rows single_rows_digest={digest:016x}");
    // `TF_VERIFY_ROAD_ONLY=1`: the verify road alone, against the single steps above.
    if std::env::var_os("TF_VERIFY_ROAD_ONLY").is_some() {
        if let Engine::Mixed(mixed) = &mut engine {
            verify_road(mixed, &prompt, &chain, &single)?;
        }
        return Ok(());
    }
    // The single step's own price, at this point of the sequence.
    {
        let mut token = chain[0];
        // Warm the board's clock first: its first steps run cold.
        for step in 0..32 {
            let row = engine.single(2, token, prompt.len() + step)?;
            token = argmax(&row);
        }
        let started = Instant::now();
        for step in 32..160 {
            let row = engine.single(2, token, prompt.len() + step)?;
            token = argmax(&row);
        }
        println!(
            "verify-rows single_step_ms={:.3}",
            started.elapsed().as_secs_f64() * 1e3 / 128.0
        );
        engine.reset(2)?;
        engine.prefill(2, &prompt)?;
        let started = Instant::now();
        let mut token = chain[0];
        for step in 0..16 {
            let rows = engine.batched(&[(2, token, prompt.len() + step)])?;
            token = argmax(&rows[0]);
        }
        println!(
            "verify-rows batched_one_step_ms={:.3}",
            started.elapsed().as_secs_f64() * 1e3 / 16.0
        );
        engine.reset(2)?;
        engine.prefill(2, &prompt)?;
    }
    // The same tokens on seat one inside batches of every width class: two seats, a tile of
    // thirty-two and the wide tile.
    let mut first_width: Option<Vec<Vec<f32>>> = None;
    for width in [2usize, 20, 35] {
        let mut equal = true;
        let mut against_two = true;
        let mut mine = Vec::new();
        for seat in 1..=width {
            engine.reset(seat)?;
            engine.prefill(seat, &prompt)?;
        }
        for (step, row) in single.iter().enumerate() {
            let position = prompt.len() + step;
            let steps: Vec<(usize, u32, usize)> = (1..=width)
                .map(|seat| (seat, chain[step], position))
                .collect();
            let rows = engine.batched(&steps)?;
            if let Some(reference) = &first_width {
                let (count, _) = differ(&reference[step], &rows[0]);
                against_two &= count == 0;
            }
            mine.push(rows[0].clone());
            for (index, batched) in rows.iter().enumerate() {
                let (count, _) = differ(row, batched);
                if count != 0 {
                    equal = false;
                    println!("verify-rows width={width} step={step} row={index} differing={count}");
                }
            }
        }
        println!(
            "verify-rows road=batched width={width} bit_identical={equal} \
             same_as_width_two={against_two}"
        );
        if first_width.is_none() {
            first_width = Some(mine);
        }
    }
    if let Engine::Mixed(mixed) = &mut engine {
        verify_road(mixed, &prompt, &chain, &single)?;
    }
    if let Engine::Dense(dense) = &mut engine {
        dense_verify_pricing(dense, &prompt, &chain)?;
    }
    // The same tokens on seat one, each step batched beside seat two.
    for seat in 1..3 {
        engine.reset(seat)?;
        engine.prefill(seat, &prompt)?;
    }
    let mut all_equal = true;
    for (step, row) in single.iter().enumerate() {
        let position = prompt.len() + step;
        let rows = engine.batched(&[(1, chain[step], position), (2, chain[step], position)])?;
        let (count, worst) = differ(row, &rows[0]);
        let (twin, _) = differ(&rows[0], &rows[1]);
        all_equal &= count == 0;
        println!(
            "verify-rows road=batched2 step={step} token={} differing={count} worst={worst:e} \
             twin_differing={twin}",
            chain[step]
        );
    }
    println!("verify-rows road=batched2 bit_identical={all_equal}");
    Ok(())
}

/// **The verify pass against the single steps**: one run, then three runs of different lengths in
/// one pass, each committed to a different length, and the step after each commit.
fn verify_road(
    mixed: &mut ScheduleEngine,
    prompt: &[u32],
    chain: &[u32],
    single: &[Vec<f32>],
) -> Result<()> {
    use tenta_backend_amd::kernels::schedule::VerifyRun;
    let first = prompt.len();
    let vocabulary = single[0].len();
    let mut equal = true;
    let mut check = |label: &str, got: &[f32], want: &[f32]| {
        let (count, worst) = differ(want, got);
        if count != 0 {
            equal = false;
        }
        println!("verify-rows road=verify {label} differing={count} worst={worst:e}");
    };
    for seat in 1..=4 {
        let seat = Seat::admitted(seat);
        mixed.truncate_sequence(seat, 0)?;
        mixed.reserve_sequence(seat, context())?;
        mixed.select_seat(seat)?;
        mixed.prefill_span(prompt, 0, true)?;
    }
    // One run of eight on seat one, kept to five, then the next step.
    let mut rows = vec![vec![0.0f32; vocabulary]; 8];
    {
        let mut destinations: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        let elapsed = mixed.verify_rows(
            &[VerifyRun {
                seat: Seat::admitted(1),
                first,
                tokens: &chain[..8],
            }],
            &mut destinations,
        )?;
        println!(
            "verify-rows verify_rows8_ms={:.3}",
            elapsed.as_secs_f64() * 1e3
        );
    }
    for (index, row) in rows.iter().enumerate() {
        check(&format!("run=one row={index}"), row, &single[index]);
    }
    mixed.commit_verified(&[(Seat::admitted(1), 5)])?;
    mixed.select_seat(Seat::admitted(1))?;
    let (after, _) = mixed.decode_logits(chain[5], first + 5)?;
    check("run=one after_commit_kept=5", &after, &single[5]);
    // Three runs in one pass: eight on seat two, a plain step on seat three, five on seat four.
    let lengths = [(2usize, 8usize, 8usize), (3, 1, 1), (4, 5, 3)];
    let total: usize = lengths.iter().map(|(_, length, _)| length).sum();
    let mut rows = vec![vec![0.0f32; vocabulary]; total];
    {
        let runs: Vec<VerifyRun<'_>> = lengths
            .iter()
            .map(|(seat, length, _)| VerifyRun {
                seat: Seat::admitted(*seat),
                first,
                tokens: &chain[..*length],
            })
            .collect();
        let mut destinations: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        let elapsed = mixed.verify_rows(&runs, &mut destinations)?;
        println!(
            "verify-rows verify_rows14_ms={:.3}",
            elapsed.as_secs_f64() * 1e3
        );
    }
    let mut at = 0;
    for (seat, length, _) in lengths {
        for (index, want) in single.iter().enumerate().take(length) {
            check(&format!("runs seat={seat} row={index}"), &rows[at], want);
            at += 1;
        }
    }
    let commits: Vec<(Seat, usize)> = lengths
        .iter()
        .map(|(seat, _, kept)| (Seat::admitted(*seat), *kept))
        .collect();
    mixed.commit_verified(&commits)?;
    let next: Vec<u32> = lengths.iter().map(|(_, _, kept)| chain[*kept]).collect();
    let streams: Vec<BatchStream> = lengths
        .iter()
        .map(|(seat, _, kept)| BatchStream {
            position: (first + kept) as u32,
            region: *seat as u32,
        })
        .collect();
    let (after, _) = mixed.decode_batch_logits(&next, &streams)?;
    for ((seat, _, kept), row) in lengths.iter().zip(&after) {
        check(
            &format!("runs seat={seat} after_commit_kept={kept}"),
            row,
            &single[*kept],
        );
    }
    // `TF_VERIFY_FIRST_SEATS=1`: the two sections above alone, on seats one to four, which a long
    // prompt of a large model has room for.
    if std::env::var_os("TF_VERIFY_FIRST_SEATS").is_some() {
        println!("verify-rows road=verify bit_identical={equal}");
        return Ok(());
    }
    // **Two passes while the first still waits** (review H1): seat five verifies eight tokens of
    // the chain, seat six five *other* tokens in a pass of its own, then five keeps four and six
    // keeps three. Each commit must replay its own saved inputs: seat five's next step is the
    // single step's row, and seat six's is the row seat seven reaches stepping six's tokens one at
    // a time. With one shared area, five would replay six's inputs.
    let other: Vec<u32> = [3usize, 1, 4, 0, 2].iter().map(|&at| chain[at]).collect();
    for seat in 5..=7 {
        let seat = Seat::admitted(seat);
        mixed.truncate_sequence(seat, 0)?;
        mixed.reserve_sequence(seat, context())?;
        mixed.select_seat(seat)?;
        mixed.prefill_span(prompt, 0, true)?;
    }
    for (seat, tokens) in [(5usize, &chain[..8]), (6, &other[..])] {
        let mut rows = vec![vec![0.0f32; vocabulary]; tokens.len()];
        let mut destinations: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        mixed.verify_rows(
            &[VerifyRun {
                seat: Seat::admitted(seat),
                first,
                tokens,
            }],
            &mut destinations,
        )?;
        if seat == 5 {
            for (index, row) in rows.iter().enumerate() {
                check(
                    &format!("interleaved seat=5 row={index}"),
                    row,
                    &single[index],
                );
            }
        }
    }
    mixed.commit_verified(&[(Seat::admitted(5), 4)])?;
    mixed.commit_verified(&[(Seat::admitted(6), 3)])?;
    mixed.select_seat(Seat::admitted(5))?;
    let (after, _) = mixed.decode_logits(chain[4], first + 4)?;
    check("interleaved seat=5 after_commit_kept=4", &after, &single[4]);
    mixed.select_seat(Seat::admitted(7))?;
    let mut reference = Vec::new();
    for (step, token) in other.iter().take(4).enumerate() {
        reference = mixed.decode_logits(*token, first + step)?.0;
    }
    mixed.select_seat(Seat::admitted(6))?;
    let (after, _) = mixed.decode_logits(other[3], first + 3)?;
    check("interleaved seat=6 after_commit_kept=3", &after, &reference);
    // **One commit call for several seats, kept lengths shared** (TF-P02-021, eight clients):
    // seats eight to thirteen verify the same run of eight in one pass and keep 5, 5, 3, 5, 8 and
    // 8, so one group of three replays folded in one dispatch pair a layer beside a group of one,
    // and the two seats that keep their whole run take their shadow as their state. Each seat's
    // next step must be the single step's row at its kept position; then the two that took their
    // shadow step once, verify again and keep three, which walks the other half as their shadow.
    let kept = [(8usize, 5usize), (9, 5), (10, 3), (11, 5), (12, 8), (13, 8)];
    for (seat, _) in kept {
        let seat = Seat::admitted(seat);
        mixed.truncate_sequence(seat, 0)?;
        mixed.reserve_sequence(seat, context())?;
        mixed.select_seat(seat)?;
        mixed.prefill_span(prompt, 0, true)?;
    }
    {
        let mut rows = vec![vec![0.0f32; vocabulary]; 8 * kept.len()];
        let runs: Vec<VerifyRun<'_>> = kept
            .iter()
            .map(|(seat, _)| VerifyRun {
                seat: Seat::admitted(*seat),
                first,
                tokens: &chain[..8],
            })
            .collect();
        let mut destinations: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        mixed.verify_rows(&runs, &mut destinations)?;
        drop(destinations);
        for (index, (seat, _)) in kept.iter().enumerate() {
            for step in 0..8 {
                check(
                    &format!("folded verify seat={seat} row={step}"),
                    &rows[index * 8 + step],
                    &single[step],
                );
            }
        }
    }
    let commits: Vec<(Seat, usize)> = kept
        .iter()
        .map(|(seat, keep)| (Seat::admitted(*seat), *keep))
        .collect();
    mixed.commit_verified(&commits)?;
    let next: Vec<u32> = kept.iter().map(|(_, keep)| chain[*keep]).collect();
    let streams: Vec<BatchStream> = kept
        .iter()
        .map(|(seat, keep)| BatchStream {
            position: (first + keep) as u32,
            region: *seat as u32,
        })
        .collect();
    let (after, _) = mixed.decode_batch_logits(&next, &streams)?;
    for ((seat, keep), row) in kept.iter().zip(&after) {
        check(
            &format!("folded commit seat={seat} after_commit_kept={keep}"),
            row,
            &single[*keep],
        );
    }
    {
        let again = [12usize, 13];
        let mut rows = vec![vec![0.0f32; vocabulary]; 7 * again.len()];
        let runs: Vec<VerifyRun<'_>> = again
            .iter()
            .map(|seat| VerifyRun {
                seat: Seat::admitted(*seat),
                first: first + 9,
                tokens: &chain[9..16],
            })
            .collect();
        let mut destinations: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        mixed.verify_rows(&runs, &mut destinations)?;
        drop(destinations);
        for (index, seat) in again.iter().enumerate() {
            for step in 0..7 {
                check(
                    &format!("adopted shadow seat={seat} second_run row={step}"),
                    &rows[index * 7 + step],
                    &single[9 + step],
                );
            }
        }
        let commits: Vec<(Seat, usize)> = again
            .iter()
            .map(|seat| (Seat::admitted(*seat), 3))
            .collect();
        mixed.commit_verified(&commits)?;
        let next: Vec<u32> = again.iter().map(|_| chain[12]).collect();
        let streams: Vec<BatchStream> = again
            .iter()
            .map(|seat| BatchStream {
                position: (first + 12) as u32,
                region: *seat as u32,
            })
            .collect();
        let (after, _) = mixed.decode_batch_logits(&next, &streams)?;
        for (seat, row) in again.iter().zip(&after) {
            check(
                &format!("adopted shadow seat={seat} after_second_commit_kept=12"),
                row,
                &single[12],
            );
        }
    }
    println!("verify-rows road=verify bit_identical={equal}");
    Ok(())
}

/// **What a dense verify pass costs beside other seats**: a plain batched step of `seats` seats,
/// one seat's run of eight, and `seats` runs of eight in one pass, each seat at a position of its
/// own (`TF_VERIFY_SEATS`, default 8). Times are device-inclusive wall clock, the mean of 16.
fn dense_verify_pricing(
    dense: &mut NativePrefillEngine,
    prompt: &[u32],
    chain: &[u32],
) -> Result<()> {
    let seats: usize = std::env::var("TF_VERIFY_SEATS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(8);
    let run: usize = std::env::var("TF_VERIFY_RUN")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(8);
    let mut firsts = Vec::new();
    for seat in 1..=seats {
        let handle = Seat::admitted(seat);
        dense.truncate_sequence(handle, 0)?;
        dense.reserve_sequence(handle, context())?;
        dense.set_sequence(handle)?;
        // Each seat stands at a position of its own: the prompt (repeated `TF_VERIFY_REPEAT`
        // times, to reach long positions) plus `seat` chain tokens.
        let repeat: usize = std::env::var("TF_VERIFY_REPEAT")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(1);
        let mut tokens = prompt.repeat(repeat);
        tokens.extend_from_slice(&chain[..seat % chain.len()]);
        dense.prefill_span(&tokens, 0, true)?;
        firsts.push(tokens.len());
    }
    let plain = |dense: &mut NativePrefillEngine| -> Result<()> {
        let tokens: Vec<u32> = (0..seats).map(|_| chain[0]).collect();
        let streams: Vec<BatchStream> = firsts
            .iter()
            .enumerate()
            .map(|(index, first)| BatchStream {
                position: *first as u32,
                region: (index + 1) as u32,
            })
            .collect();
        dense.decode_batch(&tokens, &streams)?;
        dense.run_output_head_batch_logits()?;
        for (index, first) in firsts.iter().enumerate() {
            dense.truncate_sequence(Seat::admitted(index + 1), *first)?;
        }
        Ok(())
    };
    let verify = |dense: &mut NativePrefillEngine, count: usize| -> Result<()> {
        let mut tokens = Vec::new();
        let mut streams = Vec::new();
        for (index, first) in firsts.iter().enumerate().take(count) {
            for step in 0..run {
                tokens.push(chain[step % chain.len()]);
                streams.push(BatchStream {
                    position: (first + step) as u32,
                    region: (index + 1) as u32,
                });
            }
        }
        dense.verify_rows(&tokens, &streams)?;
        dense.run_output_head_batch_logits()?;
        for (index, first) in firsts.iter().enumerate().take(count) {
            dense.truncate_sequence(Seat::admitted(index + 1), *first)?;
        }
        Ok(())
    };
    let time = |label: &str,
                dense: &mut NativePrefillEngine,
                body: &dyn Fn(&mut NativePrefillEngine) -> Result<()>|
     -> Result<()> {
        for _ in 0..4 {
            body(dense)?;
        }
        let started = Instant::now();
        for _ in 0..16 {
            body(dense)?;
        }
        println!(
            "verify-rows dense {label} ms={:.3}",
            started.elapsed().as_secs_f64() * 1e3 / 16.0
        );
        Ok(())
    };
    // **Every row of the many-seat pass is the single step's own, bit for bit.**
    {
        let mut tokens = Vec::new();
        let mut streams = Vec::new();
        for (index, first) in firsts.iter().enumerate() {
            for step in 0..run {
                tokens.push(chain[step % chain.len()]);
                streams.push(BatchStream {
                    position: (first + step) as u32,
                    region: (index + 1) as u32,
                });
            }
        }
        dense.verify_rows(&tokens, &streams)?;
        let rows = dense.run_output_head_batch_logits()?;
        let mut equal = true;
        for (index, first) in firsts.iter().enumerate() {
            let handle = Seat::admitted(index + 1);
            dense.truncate_sequence(handle, *first)?;
            dense.set_sequence(handle)?;
            for step in 0..run {
                let (single, _) =
                    dense.decode_logits(chain[step % chain.len()], u32::try_from(first + step)?)?;
                let (count, _) = differ(&single, &rows[index * run + step]);
                equal &= count == 0;
            }
            dense.truncate_sequence(handle, *first)?;
        }
        println!("verify-rows dense road=verify seats={seats} run={run} bit_identical={equal}");
    }
    time(&format!("plain_batch seats={seats}"), dense, &plain)?;
    time(&format!("verify seats=1 run={run}"), dense, &|dense| {
        verify(dense, 1)
    })?;
    time(
        &format!("verify seats={seats} run={run}"),
        dense,
        &|dense| verify(dense, seats),
    )?;
    Ok(())
}
