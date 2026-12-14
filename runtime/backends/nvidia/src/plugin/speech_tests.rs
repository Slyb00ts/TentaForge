// =============================================================================
// File: speech_tests.rs
// Description: The Whisper engine behind the seat words of a served model (ABI 31 group 32, ADR-0060): a real base model's JFK
//              clip through `encode_features` and the ordinary prompt and step words, the refusals the amendment names, two
//              seats that do not read each other's region, and the release that gives a seat back. Hardware, run by hand.
// Example: cargo test --release -p tenta-backend-nvidia --lib speech_tests -- --ignored --nocapture
// =============================================================================

// `as_chunks` is newer than the workspace's rustc.
#![allow(clippy::chunks_exact_to_as_chunks)]

use super::model_load::shape_repr;
use super::placement;
use super::serving::{NvidiaSpeechRegion, ServedModel, StepEngine};
use super::span::NvidiaResidentEngine;
use crate::driver::Driver;
use crate::engine::EngineError;
use crate::engine::StepRow;
use crate::whisper::{NvidiaWhisperEngine, NvidiaWhisperShape, WhisperMatrix, WhisperTensors};
use std::path::PathBuf;
use tenta_model_formats::{
    WhisperGgmlConstruction, WhisperGgmlInput, WhisperGgmlLimits, WhisperGgmlOutcome,
};

const PROMPT: [u32; 4] = [50258, 50259, 50359, 50363];
const JFK_TOKENS: [u32; 26] = [
    400, 370, 452, 7177, 6280, 11, 1029, 406, 437, 428, 1941, 393, 360, 337, 291, 11, 1029, 437,
    291, 393, 360, 337, 428, 1941, 13, 50257,
];
const END_OF_TEXT: u32 = 50257;

struct Source<'a> {
    metadata: &'a tenta_execution_artifact::ResidentMetadata,
    weights: &'a [u8],
    constants: &'a [u8],
}

impl Source<'_> {
    fn find(
        &self,
        name: &str,
    ) -> Result<(&tenta_execution_artifact::ResidentMetadataSource, &[u8]), EngineError> {
        let source = self
            .metadata
            .sources
            .iter()
            .find(|s| s.name == name)
            .ok_or_else(|| EngineError(format!("no tensor {name}")))?;
        let span = if source.destination_span == 0 {
            self.weights
        } else {
            self.constants
        };
        let at = source.destination_offset as usize;
        Ok((source, &span[at..at + source.destination_length as usize]))
    }
}

impl WhisperTensors for Source<'_> {
    fn matrix(&mut self, name: &str) -> Result<WhisperMatrix, EngineError> {
        let (source, bytes) = self.find(name)?;
        let dims = &source.source_dimensions;
        Ok(WhisperMatrix {
            rows: *dims.last().expect("dimensions") as usize,
            columns: dims[..dims.len() - 1].iter().product::<u64>() as usize,
            bytes: bytes.to_vec(),
        })
    }

    fn vector(&mut self, name: &str) -> Result<Vec<u8>, EngineError> {
        Ok(self.find(name)?.1.to_vec())
    }
}

fn gunzip(path: &std::path::Path) -> Vec<u8> {
    let bytes = std::fs::read(path).expect("the gzip file");
    let flags = bytes[3];
    let mut at = 10;
    if flags & 4 != 0 {
        at += 2 + usize::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]));
    }
    for flag in [8, 16] {
        if flags & flag != 0 {
            at += bytes[at..]
                .iter()
                .position(|b| *b == 0)
                .expect("terminated")
                + 1;
        }
    }
    if flags & 2 != 0 {
        at += 2;
    }
    miniz_oxide::inflate::decompress_to_vec(&bytes[at..bytes.len() - 8]).expect("inflated")
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .fold(
            (0usize, f32::MIN),
            |best, (i, v)| if *v > best.1 { (i, *v) } else { best },
        )
        .0 as u32
}

/// The greedy decode of seat `slot` from the prompt, at most `limit` tokens, ending at the end of text.
fn transcribe(served: &mut ServedModel<NvidiaResidentEngine>, slot: u32, limit: usize) -> Vec<u32> {
    let row = served.row_bytes();
    let mut token = argmax(&served.prefill(slot, 0, &PROMPT, row).expect("the prompt"));
    let mut tokens = vec![token];
    while token != END_OF_TEXT && tokens.len() < limit {
        let at = (PROMPT.len() + tokens.len() - 1) as u64;
        token = argmax(
            &served
                .prefill(slot, at, &[token], row)
                .expect("a continuation"),
        );
        tokens.push(token);
    }
    tokens
}

fn base_artifact() -> (
    tenta_serving::whisper_artifact::WhisperArtifact,
    Vec<u8>,
    PathBuf,
) {
    let path = std::env::var_os("TF_WHISPER_GGML").map_or_else(
        || PathBuf::from(tenta_test_models::path("whisper/ggml-base.bin")),
        PathBuf::from,
    );
    artifact_at(path)
}

/// The resident artifact of the GGML file at `path`, its bytes and the path.
fn artifact_at(
    path: PathBuf,
) -> (
    tenta_serving::whisper_artifact::WhisperArtifact,
    Vec<u8>,
    PathBuf,
) {
    let mut construction = WhisperGgmlConstruction::<std::fs::File>::holding(
        WhisperGgmlInput::Path { path: path.clone() },
        WhisperGgmlLimits::default(),
    );
    construction.read().expect("the reader completes");
    let WhisperGgmlOutcome::Ready(ready) = construction.into_ready() else {
        panic!("the reader did not complete");
    };
    let binding = tenta_execution_artifact::BindingSchemaExpectation {
        id: "decode-v1".to_owned(),
        version: 1,
        hash: tenta_core_types::ContentHash::new(
            tenta_core_types::SchemaId::new("binding-schema", 1).expect("schema"),
            [3; 32],
        ),
    };
    let mut file = std::fs::File::open(&path).expect("the file");
    let artifact =
        tenta_serving::whisper_artifact::whisper_artifact(ready.source(), &mut file, &binding)
            .expect("the artifact");
    let bytes = std::fs::read(&path).expect("the file");
    (artifact, bytes, path)
}

/// **Whisper base transcribes the JFK clip through the served model's speech words.**
///
/// **Mutation.** Address the cross region by seat zero whatever the seat: the second seat's answer follows the first's.
/// Skip the seat bookkeeping in `drop_cross`: the re-encode after the drop is refused.
#[test]
#[ignore = "reads the Whisper base file and the retained JFK mel window (hardware)"]
fn whisper_base_transcribes_the_jfk_clip_through_the_speech_words() {
    let (artifact, bytes, _path) = base_artifact();
    let evidence = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../evidence/TF-P02-081");
    let spans = &artifact.manifest.spans;
    let mut weights = vec![0u8; spans[0].length as usize];
    let mut constants = vec![0u8; spans[1].length as usize];
    for source in &artifact.metadata.sources {
        let from = source.source_byte_offset as usize;
        let payload = &bytes[from..from + source.source_byte_length as usize];
        let to = source.destination_offset as usize;
        let span = if source.destination_span == 0 {
            &mut weights
        } else {
            &mut constants
        };
        span[to..to + payload.len()].copy_from_slice(payload);
    }
    let speech = artifact.metadata.speech.as_ref().expect("speech block");
    let width = |value: u32| value as usize;
    let shape = NvidiaWhisperShape {
        vocabulary: width(speech.vocabulary),
        audio_context: width(speech.audio_context),
        audio_state: width(speech.audio_state),
        audio_heads: width(speech.audio_heads),
        audio_layers: width(speech.audio_layers),
        text_context: width(speech.text_context),
        text_state: width(speech.text_state),
        text_heads: width(speech.text_heads),
        text_layers: width(speech.text_layers),
        mel_bins: width(speech.mel_bins),
    };
    let bins = speech.mel_bins;
    let driver = Driver::load().expect("the driver");
    let card = driver.open(0).expect("a card");
    let repr = shape_repr(&artifact.metadata.shape);
    assert!(
        placement::is_speech(&repr),
        "the speech shape is recognised"
    );
    let engine_shape = placement::engine_shape(&repr).expect("a placement shape");
    let limits = placement::engine_limits_rows(
        2,
        shape.text_context as u64,
        64,
        placement::PACKED_PROMPT_ROWS,
        None,
    )
    .expect("limits");
    // what the build takes of the card, by the audit's reading, and what the card's ledger backs before it
    let (taken_before, backed_before) = (card.audit_before(), card.ledger().backed());
    let engine = NvidiaWhisperEngine::from_tensors(
        &card,
        shape,
        &mut Source {
            metadata: &artifact.metadata,
            weights: &weights,
            constants: &constants,
        },
        limits.seats,
        limits.max_rows,
    )
    .expect("the engine");
    // **the engine's weights and step buffers are accounts of the card's ledger** (ADR-0069 step 2a): the ledger
    // backs what the build counted, each class rounded to its granule, and on a card that shares the host's memory
    // (where the reading is the process's own card memory) the build took that much of the card, within the memory
    // contract's unattributed bound; on a discrete card the fall also holds the kernels' modules and is printed only
    let (weights_held, steps_held) = engine.held_on_card_bytes();
    let backed = card.ledger().backed() - backed_before;
    let counted = weights_held + steps_held;
    let seat_caches = engine.seat_caches_bytes();
    eprintln!(
        "whisper held weights={weights_held} steps={steps_held} seat_caches={seat_caches} counted={counted} \
         ledger_backed={backed}",
    );
    assert!(weights_held > 0 && seat_caches > 0 && seat_caches < steps_held);
    assert!(
        backed >= counted && backed - counted < 2 * crate::driver::CLASS_GRANULE,
        "the ledger backs {backed} bytes for {counted} counted"
    );
    crate::engine::held::check_count_against_the_card(&card, taken_before, counted);
    let mut served = ServedModel::new(
        NvidiaResidentEngine::Whisper(Box::new(engine)),
        &engine_shape,
        &limits,
    )
    .expect("a served model");
    let f32s = |b: &[u8]| -> Vec<f32> {
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let mel = f32s(&gunzip(
        &evidence.join("hf-reference-readiness-20261008/jfk-11s-logmel-f32le.bin.gz"),
    ));

    // the region a seat holds, as the ABI answers it
    let region = served.cross_region();
    assert_eq!(
        (
            region.needs_cross,
            region.bins,
            region.frames,
            region.cross_positions
        ),
        (1, bins, 3000, 1500)
    );
    assert_eq!(
        region.bytes,
        shape.cross_region_bytes() + shape.self_cache_bytes(shape.text_context),
        "the seat's bytes are its cross region and its self cache"
    );
    let _: Option<NvidiaSpeechRegion> = served.engine().speech_region();

    // a decode on a seat with no region is refused, and so is a window of another shape
    let row = served.row_bytes();
    assert!(
        served.prefill(0, 0, &PROMPT, row).is_err(),
        "no region, no decode"
    );
    assert!(
        served.encode_features(0, bins + 1, 3000, &mel).is_err(),
        "a window of the wrong shape"
    );
    assert!(served.encode_features(0, bins, 2999, &mel).is_err());
    assert!(
        served.encode_features(5, bins, 3000, &mel).is_err(),
        "a seat outside the workspace"
    );

    // seat 0 holds the clip, seat 1 a window shifted by two seconds
    assert_eq!(
        served
            .encode_features(0, bins, 3000, &mel)
            .expect("encoded"),
        1500
    );
    assert!(
        served.encode_features(0, bins, 3000, &mel).is_err(),
        "a seat that holds a region is refused"
    );
    let b = bins as usize;
    let mut shifted = vec![mel[b * 3000 - 1]; b * 3000];
    for bin in 0..b {
        shifted[bin * 3000..bin * 3000 + 2800]
            .copy_from_slice(&mel[bin * 3000 + 200..bin * 3000 + 3000]);
    }
    assert_eq!(
        served
            .encode_features(1, bins, 3000, &shifted)
            .expect("encoded"),
        1500
    );

    let first = transcribe(&mut served, 0, 40);
    assert_eq!(first, JFK_TOKENS, "seat 0 answers the oracle's tokens");
    let other = transcribe(&mut served, 1, 40);
    assert_ne!(other, first, "seat 1 reads its own region");
    println!("seat 1 (shifted window): {other:?}");

    // **a decode row is the same bits alone and beside another seat's row, in either order** (the solo-versus-N rule
    // of the family): each seat steps again a token it already holds at its position, alone, then the two in one step
    {
        assert!(other.len() > 2, "seat 1 decoded at least three tokens");
        let at = |tokens: &[u32], slot: u32, index: usize| StepRow {
            slot,
            token: tokens[index],
            position: (PROMPT.len() + index) as u32,
        };
        let (row0, row1) = (at(&first, 0, 3), at(&other, 1, 2));
        let engine = served.engine_mut();
        let mut bits = |rows: &[StepRow]| -> Vec<Vec<u32>> {
            engine.step(rows, 1).expect("a decode step");
            (0..rows.len())
                .map(|row| {
                    let logits = engine.logits(row).expect("the row's logits");
                    logits.iter().map(|value| value.to_bits()).collect()
                })
                .collect()
        };
        let alone0 = bits(&[row0]).remove(0);
        let alone1 = bits(&[row1]).remove(0);
        assert_ne!(alone0, alone1, "the two seats answer different rows");
        let together = bits(&[row0, row1]);
        assert!(
            together[0] == alone0 && together[1] == alone1,
            "a row beside another seat's is not its bits alone"
        );
        let reversed = bits(&[row1, row0]);
        assert!(
            reversed[0] == alone1 && reversed[1] == alone0,
            "a row's bits depend on its place in the step"
        );
    }
    assert!(
        served.encode_features(0, bins, 3000, &mel).is_err(),
        "a seat that holds positions is refused"
    );

    // the release gives the seat back whole; the other seat is untouched
    served.drop_cross(0).expect("dropped");
    assert!(
        served.prefill(0, 0, &PROMPT, row).is_err(),
        "no region after the drop"
    );
    assert_eq!(
        served
            .encode_features(0, bins, 3000, &mel)
            .expect("re-encoded"),
        1500
    );
    assert_eq!(
        transcribe(&mut served, 0, 40),
        JFK_TOKENS,
        "the same window answers the same tokens"
    );
    served.release_seat(1).expect("released");
    assert!(
        served.prefill(1, 0, &PROMPT, row).is_err(),
        "a released seat holds no region"
    );
}

/// **A Whisper load goes through the whole resident path**: the manifest is admitted against the profile and the shape
/// (the speech shape as a placement shape), every chunk the host's producer yields is written and verified, the seal
/// decodes the metadata, and the engine built from the sealed arena transcribes the clip as the engine built from the
/// file does; the capability row names code 2 and schedule class 2.
///
/// **Mutation.** Leave the profile out of `PROFILE_NAMES` or code 2 out of the computed destinations: the admission is
/// refused; read the planes at the wrong offset: the tokens are not the oracle's.
#[test]
#[ignore = "reads the Whisper base file and the retained JFK mel window (hardware)"]
fn a_whisper_load_is_admitted_written_sealed_and_its_arena_runs() {
    use super::model_load::{
        NvidiaModelLoad, admit_manifest, capability_row, computed_profile, shape_repr,
    };
    use super::span::seal_engine;
    use crate::engine::EngineLimits;
    use tenta_device::plugin::repr::{
        ContentHashRepr, ModelSnapshotRepr, ProfileRefRepr, SecurityEnvelope,
    };

    let (artifact, bytes, _path) = base_artifact();
    let evidence = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../evidence/TF-P02-081");
    let repr =
        |hash: &tenta_core_types::ContentHash| ContentHashRepr::of(hash).expect("a wire hash");
    let profile = tenta_serving::whisper_artifact::whisper_profile().expect("the profile");
    let reference = ProfileRefRepr::new(
        profile.name,
        profile.version,
        repr(&profile.body_hash),
        repr(&profile.schema_ref),
    )
    .expect("a reference");
    let hash = |byte: u8| {
        repr(&tenta_core_types::ContentHash::new(
            tenta_core_types::SchemaId::new("model-pin", 1).expect("a domain"),
            [byte; 32],
        ))
    };
    let snapshot = ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: repr(&artifact.admitted.identity),
        source_artifact_length: artifact.admitted.length,
        profile: reference,
        shape_hash: hash(1),
        shape: shape_repr(&artifact.metadata.shape),
        pinned_model_hash: hash(2),
        pinned_processors_hash: hash(3),
        pinned_configuration_hash: hash(4),
        snapshot_hash: repr(&artifact.metadata.model_snapshot_hash),
    };
    // the profile is one this backend computes, its row names the half-precision code and the speech schedule class
    computed_profile(&reference).expect("a computed profile");
    let row = capability_row(&reference).expect("a capability row");
    assert!(row.advertises(0) && row.advertises(2));
    assert_eq!(row.supported_schedule_classes, 1 << 2);

    let manifest_bytes = artifact.manifest.encode().expect("encoded");
    let address = repr(&artifact.manifest.content_address().expect("an address"));
    let admitted = admit_manifest(&manifest_bytes, address, &snapshot).expect("admitted");
    let arena = vec![0_u8; admitted.arena_bytes as usize];
    let mut load = NvidiaModelLoad::begin(
        1,
        SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        },
        1,
        2,
        &snapshot,
        admitted,
        arena,
    )
    .expect("a load");
    artifact
        .for_each_chunk(&bytes, |component, offset, chunk, hash| {
            load.write_chunk(component, offset, chunk, repr(&hash))
                .expect("a chunk the manifest declares");
            Ok(())
        })
        .expect("the artifact's chunks");
    let sealed = load.seal().expect("sealed");

    let driver = Driver::load().expect("the driver");
    let card = driver.open(0).expect("a card");
    let repr_shape = shape_repr(&artifact.metadata.shape);
    let engine_shape = placement::engine_shape(&repr_shape).expect("a placement shape");
    let limits: EngineLimits =
        placement::engine_limits_rows(1, 448, 64, placement::PACKED_PROMPT_ROWS, None)
            .expect("limits");
    let engine = seal_engine(
        &card,
        None,
        &sealed,
        limits,
        crate::emitter::kernels::recurrence::StateFormat::F32,
        false,
        (false, None, 0, false),
        None,
        None,
        crate::encoder::EncoderAttention::Half,
    )
    .expect("an engine from the sealed arena");
    assert!(matches!(engine, NvidiaResidentEngine::Whisper(_)));
    let mut served = ServedModel::new(engine, &engine_shape, &limits).expect("a served model");
    let f32s = |b: &[u8]| -> Vec<f32> {
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let mel = f32s(&gunzip(
        &evidence.join("hf-reference-readiness-20261008/jfk-11s-logmel-f32le.bin.gz"),
    ));
    let bins = artifact.metadata.speech.as_ref().expect("speech").mel_bins;
    assert_eq!(
        served
            .encode_features(0, bins, 3000, &mel)
            .expect("encoded"),
        1500
    );
    assert_eq!(transcribe(&mut served, 0, 40), JFK_TOKENS);
}

/// **The card makes the greedy picks of a Whisper step** (ABI 32 `step_greedy` over the served engine): after the prompt, a
/// decode step's pick is the lowest index holding the largest value of the row the engine answers, its count of
/// candidates and its value bits are the row's, `step_picks` answers the same pick as `step` then `greedy_picks`, and a
/// prompt chunk makes none.
///
/// **Mutation.** Read the logits at another stride than the head wrote them (a row after the first picks from the wrong
/// floats); route `greedy_picks` to the default `None`: no pick.
#[test]
#[ignore = "reads the Whisper base file and the retained JFK mel window (hardware)"]
fn the_card_makes_the_greedy_picks_of_a_whisper_step() {
    let (artifact, bytes, _path) = base_artifact();
    let evidence = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../evidence/TF-P02-081");
    let spans = &artifact.manifest.spans;
    let mut weights = vec![0u8; spans[0].length as usize];
    let mut constants = vec![0u8; spans[1].length as usize];
    for source in &artifact.metadata.sources {
        let from = source.source_byte_offset as usize;
        let payload = &bytes[from..from + source.source_byte_length as usize];
        let to = source.destination_offset as usize;
        let span = if source.destination_span == 0 {
            &mut weights
        } else {
            &mut constants
        };
        span[to..to + payload.len()].copy_from_slice(payload);
    }
    let speech = artifact.metadata.speech.as_ref().expect("speech block");
    let width = |value: u32| value as usize;
    let shape = NvidiaWhisperShape {
        vocabulary: width(speech.vocabulary),
        audio_context: width(speech.audio_context),
        audio_state: width(speech.audio_state),
        audio_heads: width(speech.audio_heads),
        audio_layers: width(speech.audio_layers),
        text_context: width(speech.text_context),
        text_state: width(speech.text_state),
        text_heads: width(speech.text_heads),
        text_layers: width(speech.text_layers),
        mel_bins: width(speech.mel_bins),
    };
    let bins = speech.mel_bins;
    let driver = Driver::load().expect("the driver");
    let card = driver.open(0).expect("a card");
    let engine = NvidiaWhisperEngine::from_tensors(
        &card,
        shape,
        &mut Source {
            metadata: &artifact.metadata,
            weights: &weights,
            constants: &constants,
        },
        3,
        8,
    )
    .expect("the engine");
    let mut engine = NvidiaResidentEngine::Whisper(Box::new(engine));
    let mel: Vec<f32> =
        gunzip(&evidence.join("hf-reference-readiness-20261008/jfk-11s-logmel-f32le.bin.gz"))
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
    for slot in 0..3 {
        StepEngine::encode_features(&mut engine, slot, bins as usize, 3000, &mel).expect("encoded");
    }
    let row = |slot: u32, token: u32, position: u32| StepRow {
        slot,
        token,
        position,
    };
    let prompt: Vec<StepRow> = PROMPT
        .iter()
        .enumerate()
        .map(|(i, t)| row(0, *t, i as u32))
        .collect();
    StepEngine::step(&mut engine, &prompt, PROMPT.len()).expect("the prompt");
    assert!(
        StepEngine::greedy_picks(&mut engine, 1).is_err(),
        "a prompt chunk makes no pick"
    );
    let first = argmax(&StepEngine::logits(&engine, PROMPT.len() - 1).expect("logits"));
    assert_eq!(first, JFK_TOKENS[0]);
    for slot in 1..3 {
        let rows: Vec<StepRow> = PROMPT
            .iter()
            .enumerate()
            .map(|(i, t)| row(slot, *t, i as u32))
            .collect();
        StepEngine::step(&mut engine, &rows, PROMPT.len()).expect("the prompt");
    }
    // three seats at once, each at the position after the prompt
    let rows: Vec<StepRow> = (0..3)
        .map(|slot| row(slot, first, PROMPT.len() as u32))
        .collect();
    let picks = StepEngine::step_picks(&mut engine, &rows)
        .expect("a step")
        .expect("the card makes the picks");
    assert_eq!(picks.len(), 3);
    for (r, pick) in picks.iter().enumerate() {
        let logits = StepEngine::logits(&engine, r).expect("logits");
        let token = argmax(&logits);
        let best = logits[token as usize];
        assert_eq!(
            pick[0], token,
            "row {r}: the pick is the largest value's lowest index"
        );
        assert_eq!(
            pick[2],
            best.to_bits(),
            "row {r}: the pick carries the value"
        );
        assert_eq!(
            pick[1] as usize,
            logits.iter().filter(|v| **v > f32::NEG_INFINITY).count(),
            "row {r}: the candidates are the values above negative infinity"
        );
    }
    assert_eq!(
        StepEngine::greedy_picks(&mut engine, 3).expect("picks"),
        Some(picks),
        "the picks of the same step are the same"
    );
    // the rows in one copy are the rows one at a time
    let mut bulk = vec![vec![0f32; shape.vocabulary]; 3];
    let mut destinations: Vec<&mut [f32]> = bulk.iter_mut().map(Vec::as_mut_slice).collect();
    StepEngine::logits_into(&mut engine, &mut destinations).expect("one copy");
    for (r, row) in bulk.iter().enumerate() {
        assert_eq!(
            row.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            StepEngine::logits(&engine, r)
                .expect("logits")
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "row {r}"
        );
    }
}

/// A served Whisper model of two seats over the GGML file `relative` of the test models, with its log-mel bins and its
/// vocabulary's width.
fn served_at(
    card: &std::sync::Arc<crate::driver::Card>,
    relative: &str,
) -> (ServedModel<NvidiaResidentEngine>, u32, usize) {
    let (artifact, bytes, _path) = artifact_at(PathBuf::from(tenta_test_models::path(relative)));
    let spans = &artifact.manifest.spans;
    let mut weights = vec![0u8; spans[0].length as usize];
    let mut constants = vec![0u8; spans[1].length as usize];
    for source in &artifact.metadata.sources {
        let from = source.source_byte_offset as usize;
        let payload = &bytes[from..from + source.source_byte_length as usize];
        let to = source.destination_offset as usize;
        let span = if source.destination_span == 0 {
            &mut weights
        } else {
            &mut constants
        };
        span[to..to + payload.len()].copy_from_slice(payload);
    }
    let speech = artifact.metadata.speech.as_ref().expect("speech block");
    let width = |value: u32| value as usize;
    let shape = NvidiaWhisperShape {
        vocabulary: width(speech.vocabulary),
        audio_context: width(speech.audio_context),
        audio_state: width(speech.audio_state),
        audio_heads: width(speech.audio_heads),
        audio_layers: width(speech.audio_layers),
        text_context: width(speech.text_context),
        text_state: width(speech.text_state),
        text_heads: width(speech.text_heads),
        text_layers: width(speech.text_layers),
        mel_bins: width(speech.mel_bins),
    };
    let (bins, vocabulary) = (speech.mel_bins, shape.vocabulary);
    let repr = shape_repr(&artifact.metadata.shape);
    let engine_shape = placement::engine_shape(&repr).expect("a placement shape");
    let limits = placement::engine_limits_rows(
        2,
        shape.text_context as u64,
        64,
        placement::PACKED_PROMPT_ROWS,
        None,
    )
    .expect("limits");
    let engine = NvidiaWhisperEngine::from_tensors(
        card,
        shape,
        &mut Source {
            metadata: &artifact.metadata,
            weights: &weights,
            constants: &constants,
        },
        limits.seats,
        limits.max_rows,
    )
    .expect("the engine");
    let served = ServedModel::new(
        NvidiaResidentEngine::Whisper(Box::new(engine)),
        &engine_shape,
        &limits,
    )
    .expect("a served model");
    (served, bins, vocabulary)
}

/// The first window of the 16 kHz recording at `path` from `skip` samples on, as `bins` log-mel bins: the host's front
/// end, the samples with 30 s of zeros appended.
fn first_window(path: &std::path::Path, skip: usize, bins: u32) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let mut samples =
        tenta_audio::to_16k_mono(&bytes, &tenta_audio::Limits::default()).expect("a WAVE file");
    samples.drain(..skip);
    samples.resize(samples.len() + 30 * 16_000, 0.0);
    let bank = tenta_audio::mel::MelBank::new(bins as usize).expect("a mel bank");
    tenta_audio::mel::Spectrogram::compute(&bank, &samples).window(0)
}

/// What a seat answered over a greedy decode: after the prompt and after every token fed, the pick and the row's bits.
type Decoded = Vec<(u32, Vec<u32>)>;

fn picked(row: &[f32]) -> (u32, Vec<u32>) {
    (
        argmax(row),
        row.iter().map(|value| value.to_bits()).collect(),
    )
}

/// **The one-seat road and the loop answer the same rows** for the model at `relative`: two seats hold two windows
/// (the JFK clip, and the clip from its third second on), and each is decoded greedily for up to 40 tokens three ways from the same prompt chunk.
/// The one-seat road (`run --audio`, `SeatBackend`) feeds every token as a prompt chunk of one (the `execute` word,
/// `ServedModel::prefill`); the loop (`ExecutorSpeechModel::stream`) feeds it as a step of the `step_rows` word
/// (`ServedModel::decode_rows`, called here through `decode_batched`), a step of one when one piece is seated and beside
/// the other seat's step when two are. Every row of every step has the same bits on the three roads, so the token ids
/// are the same.
fn the_roads_answer_the_same_rows(relative: &str) {
    use tenta_device::plugin::repr::BatchedStepRepr;
    const STEPS: usize = 40;
    let driver = Driver::load().expect("the driver");
    let card = driver.open(0).expect("a card");
    let (mut served, bins, vocabulary) = served_at(&card, relative);
    let layout = tenta_whisper::TokenLayout::from_vocab_size(vocabulary).expect("a vocabulary");
    let prompt = layout
        .start_sequence(Some("en"), tenta_whisper::Task::Transcribe, false)
        .expect("a start sequence");
    // seat 0 holds the JFK clip, seat 1 the same clip from its third second on
    let recording = PathBuf::from(tenta_test_models::path(
        "whisper-reference-20261008/samples/jfk.wav",
    ));
    for (slot, skip) in [0, 2 * 16_000].into_iter().enumerate() {
        let mel = first_window(&recording, skip, bins);
        assert_eq!(
            served
                .encode_features(slot as u32, bins, 3000, &mel)
                .expect("encoded"),
            1500
        );
    }
    let row = served.row_bytes();
    let at = |index: usize| (prompt.len() + index) as u64;
    let step = |slot: u32, token: u32, position: u64| BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot,
        token,
        position,
    };

    // the one-seat road: every token a prompt chunk of one
    let mut one_seat: Vec<Decoded> = Vec::new();
    for slot in 0..2u32 {
        let mut decoded = vec![picked(
            &served.prefill(slot, 0, &prompt, row).expect("the prompt"),
        )];
        while decoded.len() <= STEPS && decoded[decoded.len() - 1].0 != layout.eot {
            let token = decoded[decoded.len() - 1].0;
            let answered = served
                .prefill(slot, at(decoded.len() - 1), &[token], row)
                .expect("a chunk of one");
            decoded.push(picked(&answered));
        }
        one_seat.push(decoded);
    }
    assert!(
        one_seat[0].len() > 8 && one_seat[1].len() > 8,
        "both windows decode to speech"
    );
    assert_ne!(
        one_seat[0].iter().map(|d| d.0).collect::<Vec<_>>(),
        one_seat[1].iter().map(|d| d.0).collect::<Vec<_>>(),
        "the two seats hold different windows"
    );

    // the loop with one piece seated: every token a batched step of one
    let mut alone: Vec<Decoded> = Vec::new();
    for slot in 0..2u32 {
        served.truncate_seat(slot, 0).expect("emptied");
        let mut decoded = vec![picked(
            &served.prefill(slot, 0, &prompt, row).expect("the prompt"),
        )];
        while decoded.len() <= STEPS && decoded[decoded.len() - 1].0 != layout.eot {
            let token = decoded[decoded.len() - 1].0;
            let answered = served
                .decode_batched(
                    &[step(slot, token, at(decoded.len() - 1))],
                    &mut [0u8; 1],
                    row,
                )
                .expect("a step of one");
            decoded.push(picked(&answered));
        }
        alone.push(decoded);
    }

    // the loop with both seated: the two seats' tokens in one batched step while both decode
    let mut together: Vec<Decoded> = Vec::new();
    for slot in 0..2u32 {
        served.truncate_seat(slot, 0).expect("emptied");
        together.push(vec![picked(
            &served.prefill(slot, 0, &prompt, row).expect("the prompt"),
        )]);
    }
    loop {
        let live: Vec<u32> = (0..2u32)
            .filter(|slot| {
                let decoded = &together[*slot as usize];
                decoded.len() <= STEPS && decoded[decoded.len() - 1].0 != layout.eot
            })
            .collect();
        if live.is_empty() {
            break;
        }
        let steps: Vec<BatchedStepRepr> = live
            .iter()
            .map(|slot| {
                let decoded = &together[*slot as usize];
                step(*slot, decoded[decoded.len() - 1].0, at(decoded.len() - 1))
            })
            .collect();
        let answered = served
            .decode_batched(&steps, &mut vec![0u8; steps.len()], row * steps.len())
            .expect("a batched step");
        for (slot, logits) in live.iter().zip(answered.chunks_exact(vocabulary)) {
            together[*slot as usize].push(picked(logits));
        }
    }

    for slot in 0..2 {
        let ids = |decoded: &Decoded| decoded.iter().map(|d| d.0).collect::<Vec<_>>();
        assert_eq!(
            ids(&alone[slot]),
            ids(&one_seat[slot]),
            "seat {slot}: token ids, a step of one"
        );
        assert_eq!(
            ids(&together[slot]),
            ids(&one_seat[slot]),
            "seat {slot}: token ids, a step of two"
        );
        for (index, ((a, b), c)) in one_seat[slot]
            .iter()
            .zip(&alone[slot])
            .zip(&together[slot])
            .enumerate()
        {
            assert!(
                a.1 == b.1,
                "seat {slot}, row {index}: a batched step of one is not the chunk of one's bits"
            );
            assert!(
                a.1 == c.1,
                "seat {slot}, row {index}: a batched step of two is not the chunk of one's bits"
            );
        }
        eprintln!(
            "{relative} seat {slot}: {} rows, the same bits on the three roads; ids {:?}",
            one_seat[slot].len(),
            &ids(&one_seat[slot])[..8]
        );
    }
}

/// **Large-v3-turbo: the one-seat road and the loop answer the same rows** ([`the_roads_answer_the_same_rows`]).
///
/// **Mutation.** Answer a batched step's rows in another order than its steps (`ServedModel::decode_batched`): a seat's
/// rows in a step of two are the other seat's.
#[test]
#[ignore = "reads Whisper large-v3-turbo and jfk.wav (hardware)"]
fn the_one_seat_road_and_the_loop_answer_the_same_rows_on_large_v3_turbo() {
    the_roads_answer_the_same_rows("whisper/ggml-large-v3-turbo.bin");
}

/// **Small: the one-seat road and the loop answer the same rows** ([`the_roads_answer_the_same_rows`]).
#[test]
#[ignore = "reads Whisper small and jfk.wav (hardware)"]
fn the_one_seat_road_and_the_loop_answer_the_same_rows_on_small() {
    the_roads_answer_the_same_rows("whisper/ggml-small.bin");
}
