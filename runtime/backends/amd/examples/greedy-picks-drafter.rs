// =============================================================================
// File: greedy-picks-drafter.rs
// Description: Holds the mixed engine's greedy pick records (ADR-0063, ABI 32/33 group 33) to the rows they stand for
//              with the DFlash drafter attached: twin seats hold the same prompts, one twin of each pair steps and
//              verifies answering rows and the other answering a mix of picks and rows; every pick must be
//              `GreedyPickRepr::of_row` of its twin's row and every row its twin's bit for bit, round after round,
//              across batched steps, lone steps and verify passes whose drafts run ahead on the card before the
//              records are read (the AMD twin of the NVIDIA `dflash_picks_check`).
// Example: TENTA_DFLASH_DIR=<test models>/drafter-cache/incoai-qwen3.8-27b-dflash2-fp8 \
//              cargo run --release -p tenta-backend-amd --features amd,conformance --example greedy-picks-drafter -- \
//              <test models>/bench/qwen38-27b-Q4_K_M.gguf 24
// =============================================================================

//! A development instrument; no production path reaches it. It prints `greedy-picks-drafter verdict=pass` or
//! fails with the first record that differs.

use std::error::Error;
use std::path::PathBuf;
use tenta_backend_amd::kernels::chunk::{BatchStream, KvPoolSize, Seat, WeightsOnCard};
use tenta_backend_amd::kernels::dflash::DraftRequest;
use tenta_backend_amd::kernels::plan;
use tenta_backend_amd::kernels::schedule::{RowAnswer, ScheduleEngine, VerifyRun};
use tenta_device::plugin::repr::GreedyPickRepr;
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
/// Twin pairs: seat `i` answers rows, seat `PAIRS + i` picks and rows.
const PAIRS: usize = 3;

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

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

/// Whether answer `index` of round `round` is a pick: a mix that changes from round to round.
fn picked(round: usize, index: usize) -> bool {
    (round + index) % 3 != 1
}

/// Holds the twin's answers to the reference rows: a pick to the row's `of_row`, a row bit for bit.
fn hold(
    round: usize,
    what: &str,
    reference: &[Vec<f32>],
    rows: &[Vec<f32>],
    picks: &[GreedyPickRepr],
    flags: &[bool],
) -> Result<usize> {
    let (mut row_at, mut pick_at, mut held) = (0, 0, 0);
    for (index, (want, flag)) in reference.iter().zip(flags).enumerate() {
        if *flag {
            let expected = GreedyPickRepr::of_row(want);
            let got = picks[pick_at];
            pick_at += 1;
            if got != expected {
                return Err(format!(
                    "round {round} {what} answer {index}: record {got:?} is not the row's {expected:?}"
                )
                .into());
            }
        } else {
            if bits(&rows[row_at]) != bits(want) {
                return Err(format!("round {round} {what} answer {index}: the row differs").into());
            }
            row_at += 1;
        }
        held += 1;
    }
    Ok(held)
}

fn main() -> Result<()> {
    let mut arguments = std::env::args().skip(1);
    let path = PathBuf::from(
        arguments
            .next()
            .ok_or("usage: greedy-picks-drafter MODEL [ROUNDS]")?,
    );
    let rounds: usize = arguments.next().map_or(Ok(24), |text| text.parse())?;
    let drafter_directory =
        PathBuf::from(std::env::var("TENTA_DFLASH_DIR").map_err(|_| "TENTA_DFLASH_DIR")?);
    let (model, mut engine) = open(&path)?;
    let config = std::fs::read(drafter_directory.join("config.json"))?;
    let weights = std::fs::read(drafter_directory.join("model.safetensors"))?;
    let image = tenta_serving::dflash::DFlashImage::convert_published(&config, &weights, 16)?;
    let proposals = (image.shape.block_size - 1).min(7);
    drop(weights);
    engine.attach_dflash_image(image.shape.clone(), &image.bytes)?;
    drop(image);
    let vocabulary = engine.vocabulary();
    let encoder = model.encoder_without_framing()?;
    let questions = [
        "Explain in two sentences why the sky is blue at noon and red at sunset.",
        "Write a short poem about a lighthouse keeper who counts the waves every night.",
        "List three differences between a compiler and an interpreter, briefly.",
    ];
    let mut anchors = vec![0_u32; PAIRS];
    let mut positions = [0_usize; PAIRS];
    for (pair, question) in questions.iter().enumerate().take(PAIRS) {
        let chat = format!(
            "<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        let prompt = encoder.encode(&PromptText::markup(&chat))?;
        let mut rows = Vec::new();
        for seat in [pair, PAIRS + pair] {
            reset(&mut engine, seat)?;
            engine.select_seat(Seat::admitted(seat))?;
            let (row, _) = engine.prefill_span(&prompt, 0, true)?;
            rows.push(row.ok_or("the prefill decided no row")?);
        }
        if bits(&rows[0]) != bits(&rows[1]) {
            return Err("the twins' prompts answer different rows".into());
        }
        anchors[pair] = GreedyPickRepr::of_row(&rows[0])
            .chosen()
            .ok_or("a row holds no number above negative infinity, so it selects no token")?;
        positions[pair] = prompt.len();
    }
    let (mut held, mut picks_held, mut verifies, mut steps) = (0_usize, 0_usize, 0_usize, 0_usize);
    for round in 0..rounds {
        match round % 3 {
            // a batched step of every pair
            0 => {
                let streams = |offset: usize| -> Vec<BatchStream> {
                    (0..PAIRS)
                        .map(|pair| BatchStream {
                            position: positions[pair] as u32,
                            region: (offset + pair) as u32,
                        })
                        .collect()
                };
                let mut reference = vec![vec![0.0_f32; vocabulary]; PAIRS];
                {
                    let mut views: Vec<&mut [f32]> =
                        reference.iter_mut().map(Vec::as_mut_slice).collect();
                    engine.decode_batch_logits_rows(&anchors, &streams(0), &mut views)?;
                }
                let flags: Vec<bool> = (0..PAIRS).map(|index| picked(round, index)).collect();
                let picks_wanted = flags.iter().filter(|flag| **flag).count();
                let mut rows = vec![vec![0.0_f32; vocabulary]; PAIRS - picks_wanted];
                let mut picks = vec![GreedyPickRepr::default(); picks_wanted];
                {
                    let mut row_views = rows.iter_mut();
                    let mut pick_views = picks.iter_mut();
                    let mut answers: Vec<RowAnswer<'_>> = flags
                        .iter()
                        .map(|flag| {
                            if *flag {
                                RowAnswer::Pick(pick_views.next().expect("a pick"))
                            } else {
                                RowAnswer::Row(row_views.next().expect("a row"))
                            }
                        })
                        .collect();
                    engine.decode_batch_answers(&anchors, &streams(PAIRS), &mut answers)?;
                }
                held += hold(round, "step", &reference, &rows, &picks, &flags)?;
                picks_held += picks_wanted;
                for pair in 0..PAIRS {
                    anchors[pair] = GreedyPickRepr::of_row(&reference[pair]).chosen().ok_or(
                        "a row holds no number above negative infinity, so it selects no token",
                    )?;
                    positions[pair] += 1;
                }
                steps += 1;
            }
            // a lone step of one pair: the pick made where the batch's rows are
            1 => {
                let pair = round % PAIRS;
                let mut reference = vec![0.0_f32; vocabulary];
                engine.select_seat(Seat::admitted(pair))?;
                engine.decode_logits_into(anchors[pair], positions[pair], &mut reference)?;
                let mut pick = GreedyPickRepr::default();
                engine.select_seat(Seat::admitted(PAIRS + pair))?;
                engine.decode_pick(anchors[pair], positions[pair], &mut pick)?;
                held += hold(
                    round,
                    "lone step",
                    std::slice::from_ref(&reference),
                    &[],
                    &[pick],
                    &[true],
                )?;
                picks_held += 1;
                anchors[pair] = pick.chosen().ok_or(
                    "a row holds no number above negative infinity, so it selects no token",
                )?;
                positions[pair] += 1;
                // the other pairs stay where they stand
                steps += 1;
            }
            // a verify pass of every pair over the drafter's proposals, which then runs ahead
            _ => {
                let requests: Vec<DraftRequest> = (0..PAIRS)
                    .map(|pair| DraftRequest {
                        seat: PAIRS + pair,
                        position: positions[pair],
                        anchor: anchors[pair],
                    })
                    .collect();
                let drafted = engine.draft(&requests, proposals)?;
                let runs: Vec<Vec<u32>> = (0..PAIRS)
                    .map(|pair| {
                        let mut tokens = vec![anchors[pair]];
                        tokens.extend_from_slice(&drafted[pair]);
                        tokens
                    })
                    .collect();
                let total: usize = runs.iter().map(Vec::len).sum();
                let verify = |offset: usize| -> Vec<VerifyRun<'_>> {
                    (0..PAIRS)
                        .map(|pair| VerifyRun {
                            seat: Seat::admitted(offset + pair),
                            first: positions[pair],
                            tokens: &runs[pair],
                        })
                        .collect()
                };
                let mut reference = vec![vec![0.0_f32; vocabulary]; total];
                {
                    let mut views: Vec<&mut [f32]> =
                        reference.iter_mut().map(Vec::as_mut_slice).collect();
                    engine.verify_rows(&verify(0), &mut views)?;
                }
                // a flag a run, as the word takes it
                let flags: Vec<bool> = (0..PAIRS)
                    .flat_map(|pair| std::iter::repeat_n(picked(round, pair), runs[pair].len()))
                    .collect();
                let picks_wanted = flags.iter().filter(|flag| **flag).count();
                let mut rows = vec![vec![0.0_f32; vocabulary]; total - picks_wanted];
                let mut picks = vec![GreedyPickRepr::default(); picks_wanted];
                {
                    let mut row_views = rows.iter_mut();
                    let mut pick_views = picks.iter_mut();
                    let mut answers: Vec<RowAnswer<'_>> = flags
                        .iter()
                        .map(|flag| {
                            if *flag {
                                RowAnswer::Pick(pick_views.next().expect("a pick"))
                            } else {
                                RowAnswer::Row(row_views.next().expect("a row"))
                            }
                        })
                        .collect();
                    engine.verify_answers(&verify(PAIRS), &mut answers)?;
                }
                held += hold(round, "verify", &reference, &rows, &picks, &flags)?;
                picks_held += picks_wanted;
                // each pair keeps the drafted tokens its rows confirm, and the correction
                let mut commits = Vec::new();
                let mut at = 0;
                for pair in 0..PAIRS {
                    let run = &runs[pair];
                    let mut kept = 0;
                    let correction = loop {
                        let best = GreedyPickRepr::of_row(&reference[at + kept])
                            .chosen()
                            .ok_or("a row holds no number above negative infinity, so it selects no token")?;
                        if kept + 1 < run.len() && run[kept + 1] == best {
                            kept += 1;
                            continue;
                        }
                        break best;
                    };
                    at += run.len();
                    commits.push((Seat::admitted(pair), kept + 1));
                    commits.push((Seat::admitted(PAIRS + pair), kept + 1));
                    positions[pair] += kept + 1;
                    anchors[pair] = correction;
                }
                engine.commit_verified(&commits)?;
                verifies += 1;
            }
        }
    }
    println!(
        "greedy-picks-drafter rounds={rounds} steps={steps} verifies={verifies} answers_held={held} \
         picks_held={picks_held} verdict=pass"
    );
    Ok(())
}
