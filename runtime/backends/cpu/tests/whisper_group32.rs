// =============================================================================
// File: whisper_group32.rs
// Description: A real Whisper base model loaded through the one resident path and run through ABI 31 group 32 and the step word on the CPU backend, through the in-process adapter: the JFK clip's greedy tokens, two seats, the refusals, the placement figures, and the whole clip through the host's window and decoding loops with its real-time factor.
// Example: cargo test --release -p tenta-backend-cpu --test whisper_group32 -- --ignored --nocapture
// =============================================================================

//! **The Whisper profile on the CPU, end to end.** The pinned GGML file is read by the original
//! reader, made one resident artifact (`tenta_serving::whisper_artifact`), written through the
//! model-load words chunk by chunk (`WhisperArtifact::for_each_chunk`), sealed, bound, and run:
//! `encode_features` on a seat, the decoder through `execute` with the seat step payload on the
//! same seat. The checks mirror the Metal backend's `whisper_group32` test.

use std::path::PathBuf;
use tenta_backend_cpu::{CpuWorld, host, hosting};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_device::plugin::api::{BindInfoRepr, ExecuteInfoRepr};
use tenta_device::plugin::conformance::{self, ConformanceWorld};
use tenta_device::plugin::error::PluginResult;
use tenta_device::plugin::hosting::{BackendAdapter, ExecutionBuffers, InProcessAdapter};
use tenta_device::plugin::hosting::{SourceParentInstallReply, TrustedModelTransport};
use tenta_device::plugin::repr::{
    ArtifactRepr, ContentHashRepr, DeviceHandle, ExecutableHandle, ExecutionBufferRepr,
    FeatureWindowInput, ModelHandle, ModelLoadContextRepr, ModelShapeRepr, ModelSnapshotRepr,
    ProfileRefRepr, STEP_PAYLOAD_SEAT_MAGIC, SeatContextRepr, SliceRepr, SourceOperationContext,
    SourceParentEndpoint, SourceParentReply, SourceParentRequest, WorkspaceHandle,
    WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;
use tenta_execution_artifact::BindingSchemaExpectation;
use tenta_model_formats::{
    WhisperGgmlConstruction, WhisperGgmlInput, WhisperGgmlLimits, WhisperGgmlOutcome,
};
use tenta_serving::whisper_artifact::{WhisperArtifact, whisper_artifact, whisper_profile};

/// The decoder's prompt for English transcription without timestamps, and what the whisper.cpp
/// oracle answers for the JFK clip (`evidence/TF-P02-081/reference-readiness-20261008`).
const PROMPT: [u32; 4] = [50258, 50259, 50359, 50363];
const JFK_TOKENS: [u32; 26] = [
    400, 370, 452, 7177, 6280, 11, 1029, 406, 437, 428, 1941, 393, 360, 337, 291, 11, 1029, 437,
    291, 393, 360, 337, 428, 1941, 13, 50257,
];
const END_OF_TEXT: u32 = 50257;
const JFK_TEXT: &str = " And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.";

fn path(variable: &str, default: &str) -> PathBuf {
    std::env::var_os(variable).map_or_else(|| PathBuf::from(default), PathBuf::from)
}

fn hash(domain: &str, byte: u8) -> ContentHash {
    ContentHash::new(SchemaId::new(domain, 1).expect("a domain"), [byte; 32])
}

/// The pinned base file's artifact and bytes.
fn artifact_of(file: &std::path::Path) -> (WhisperArtifact, Vec<u8>) {
    let mut construction = WhisperGgmlConstruction::<std::fs::File>::holding(
        WhisperGgmlInput::Path {
            path: file.to_path_buf(),
        },
        WhisperGgmlLimits::default(),
    );
    construction.read().expect("the reader completes");
    let WhisperGgmlOutcome::Ready(ready) = construction.into_ready() else {
        panic!("the reader did not complete");
    };
    let binding = BindingSchemaExpectation {
        id: "decode-v1".to_owned(),
        version: 1,
        hash: tenta_plan::BindingSchema::seal(
            tenta_plan::BindingSchemaId::new("decode-v1").expect("an id"),
            tenta_plan::BindingSchemaVersion::new(1),
            Vec::new(),
            Vec::new(),
        )
        .expect("a schema")
        .canonical_hash()
        .clone(),
    };
    let mut handle = std::fs::File::open(file).expect("the file");
    let artifact = whisper_artifact(ready.source(), &mut handle, &binding).expect("the artifact");
    (artifact, std::fs::read(file).expect("the bytes"))
}

fn snapshot_of(artifact: &WhisperArtifact) -> ModelSnapshotRepr {
    let profile = whisper_profile().expect("the profile");
    let shape = &artifact.metadata.shape;
    let repr = |value: &ContentHash| ContentHashRepr::of(value).expect("a hash");
    ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: repr(&artifact.admitted.identity),
        source_artifact_length: artifact.admitted.length,
        profile: ProfileRefRepr::new(
            profile.name,
            profile.version,
            repr(&profile.body_hash),
            repr(&profile.schema_ref),
        )
        .expect("a profile"),
        shape_hash: repr(&hash("model-shape", 1)),
        shape: ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: shape.layers as u64,
            hidden: shape.hidden as u64,
            feed_forward: shape.feed_forward as u64,
            query_heads: shape.query_heads as u64,
            kv_heads: shape.kv_heads as u64,
            head_dim: shape.head_dim as u64,
            kv_elements: shape.kv_elements as u64,
            rotary_dim: shape.rotary_dim as u64,
            rope_base_bits: shape.rope_base.to_bits(),
            epsilon_bits: shape.epsilon.to_bits(),
            context: shape.context as u64,
            vocabulary: shape.vocabulary as u64,
            recurrence_present: 0,
            recurrence_reserved: 0,
            gdp: [0; 4],
            recurrence_state: 0,
            recurrence_key_heads: 0,
            recurrence_value_heads: 0,
            recurrence_conv_kernel: 0,
            recurrence_full_attention_interval: 0,
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
            kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
            suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        },
        pinned_model_hash: repr(&hash("model-pin", 2)),
        pinned_processors_hash: repr(&hash("processors-pin", 3)),
        pinned_configuration_hash: repr(&hash("configuration-pin", 4)),
        snapshot_hash: repr(&artifact.metadata.model_snapshot_hash),
    }
}

extern "C" fn no_source_authority(
    _context: *mut core::ffi::c_void,
    _request: *const SourceParentRequest,
    _reply: *mut SourceParentReply,
) -> Status {
    Status::INVALID
}

/// One Whisper model resident on the CPU, bound, with the buffers a step reads and writes.
struct Speech {
    adapter: InProcessAdapter,
    world: ConformanceWorld,
    device: DeviceHandle,
    executable: ExecutableHandle,
    model: ModelHandle,
    workspace: WorkspaceHandle,
    input: u64,
    output: u64,
    row_bytes: usize,
    intent: u64,
}

impl Speech {
    /// **Loads the artifact through the model-load words over `seats` seats** and binds an
    /// executable to it, as the host's serving executor binds one (an input and an output buffer).
    fn open(artifact: &WhisperArtifact, file: &[u8], seats: u32) -> Self {
        let cpu = CpuWorld::fixed();
        let mut adapter = hosting::in_process_adapter(1).expect("an adapter");
        let backend = adapter.create(cpu.create_info(1)).expect("the backend");
        let device = adapter
            .open_device(backend, cpu.physical_device, cpu.security)
            .expect("the device");
        let installation = SourceOperationContext {
            struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: 91,
            parent_incarnation: 1,
            row_id: 0,
            row_incarnation: 0,
            transport_incarnation: adapter.generation(),
            operation_nonce: 0,
        };
        static PARENT: u8 = 1;
        let endpoint = SourceParentEndpoint {
            struct_size: std::mem::size_of::<SourceParentEndpoint>(),
            revision: 1,
            reserved: 0,
            context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
            callback: Some(no_source_authority),
        };
        let mut installed = None;
        adapter
            .install_source_parent(device, &endpoint, &installation, &mut installed)
            .expect("installed");
        assert!(matches!(
            installed,
            Some(SourceParentInstallReply::Returned(Status::OK))
        ));
        let context = ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security: cpu.security,
            device_incarnation: device.generation(),
            source_operation: SourceOperationContext {
                row_id: 1,
                row_incarnation: 1,
                operation_nonce: 1,
                ..installation
            },
        };
        let snapshot = snapshot_of(artifact);
        let capability = adapter
            .get_model_load_capability(device, snapshot.profile, &context.source_operation)
            .expect("the Whisper profile's capability row");
        for tensor in &artifact.manifest.tensors {
            assert!(capability.advertises(tensor.encoding), "{}", tensor.name);
        }
        assert_eq!(capability.supported_schedule_classes, 1 << 2);
        let policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
            pool_reserved: 0,
            pool_value: 0,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats,
            seats_reserved: 0,
            selected_context: artifact.metadata.shape.context as u64,
            prefill_chunk_tokens: 64,
        };
        let address =
            ContentHashRepr::of(&artifact.manifest.content_address().expect("an address"))
                .expect("a hash");
        let mut reply = None;
        let pair = adapter
            .begin_model_load(
                device,
                &context,
                &artifact.manifest.encode().expect("encoded"),
                address,
                &snapshot,
                &policy,
                &mut reply,
            )
            .expect("begun");
        artifact
            .for_each_chunk(file, |component, offset, bytes, chunk| {
                adapter
                    .write_model_chunk(
                        pair.load,
                        &context,
                        component,
                        offset,
                        bytes,
                        ContentHashRepr::of(&chunk).expect("a hash"),
                    )
                    .expect("a chunk written");
                Ok(())
            })
            .expect("the artifact's chunks");
        let model = adapter
            .seal_model(pair.load, pair.workspace, &context)
            .expect("sealed");
        let executable = adapter
            .compile_region(device, &ArtifactRepr::NULL)
            .expect("a resident executable");
        let row_bytes = artifact.metadata.shape.vocabulary * 4;
        let input = adapter.alloc(device, 24 + 4 * 448).expect("an input");
        let output = adapter.alloc(device, row_bytes as u64).expect("an output");
        let buffers = [
            ExecutionBufferRepr::new(input, 0, 24 + 4 * 448, 0, ExecutionBufferRepr::ACCESS_READ),
            ExecutionBufferRepr::new(
                output,
                0,
                row_bytes as u64,
                1,
                ExecutionBufferRepr::ACCESS_WRITE,
            ),
        ];
        let info = BindInfoRepr {
            struct_size: std::mem::size_of::<BindInfoRepr>(),
            constraint_profile: ProfileRefRepr::new(
                "decoder",
                1,
                ContentHashRepr::ZERO,
                ContentHashRepr::ZERO,
            )
            .expect("the decoder profile"),
            carries_exact_requirement: 0,
            security: cpu.security,
            allocations: SliceRepr::empty(),
        };
        adapter.bind(executable, &info, &buffers).expect("bound");
        let mut speech = Self {
            adapter,
            world: ConformanceWorld {
                security: cpu.security,
                ..ConformanceWorld::fixed()
            },
            device,
            executable,
            model,
            workspace: pair.workspace,
            input,
            output,
            row_bytes,
            intent: 1,
        };
        let seat = speech.seat(0);
        speech
            .adapter
            .bind_model(executable, &seat)
            .expect("the executable bound to its model");
        speech
    }

    fn seat(&self, slot: u32) -> SeatContextRepr {
        SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: self.world.security,
            device_incarnation: self.device.generation(),
            model: self.model,
            workspace: self.workspace,
            slot,
            reserved: 0,
        }
    }

    fn encode(&mut self, slot: u32, bins: u32, mel: &[f32]) -> PluginResult<u64> {
        let seat = self.seat(slot);
        self.adapter.encode_features(
            self.executable,
            &seat,
            &FeatureWindowInput::mel(bins, 3000, mel),
        )
    }

    /// **One step through `execute`**: `tokens` at `first` on `slot`, the last token's row back.
    fn step(&mut self, slot: u32, first: u64, tokens: &[u32]) -> PluginResult<Vec<f32>> {
        let mut payload = Vec::new();
        payload.extend_from_slice(&STEP_PAYLOAD_SEAT_MAGIC.to_le_bytes());
        payload.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
        payload.extend_from_slice(&first.to_le_bytes());
        payload.extend_from_slice(&slot.to_le_bytes());
        payload.extend_from_slice(&0_u32.to_le_bytes());
        for token in tokens {
            payload.extend_from_slice(&token.to_le_bytes());
        }
        let event = self
            .adapter
            .copy_from_host(self.device, self.input, 0, &payload)?;
        self.adapter.wait_event(event, u64::MAX)?;
        self.intent += 1;
        let info = ExecuteInfoRepr {
            struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
            identity: conformance::identity_for(&self.world, self.intent),
            exact_preconditions: SliceRepr::empty(),
            publication_contracts: SliceRepr::empty(),
            inputs: SliceRepr::empty(),
            outputs: SliceRepr::empty(),
        };
        let inputs = [ExecutionBufferRepr::new(
            self.input,
            0,
            payload.len() as u64,
            0,
            ExecutionBufferRepr::ACCESS_READ,
        )];
        let outputs = [ExecutionBufferRepr::new(
            self.output,
            0,
            self.row_bytes as u64,
            1,
            ExecutionBufferRepr::ACCESS_WRITE,
        )];
        let result = self.adapter.execute(
            self.executable,
            &info,
            &[conformance::requirement_for(2)],
            &[conformance::region_address()],
            &[],
            ExecutionBuffers::new(&inputs, &outputs),
        )?;
        self.adapter.wait_event(result.event, u64::MAX)?;
        let mut row = vec![0_u8; self.row_bytes];
        let event = self
            .adapter
            .copy_to_host(self.device, self.output, 0, &mut row)?;
        self.adapter.wait_event(event, u64::MAX)?;
        Ok(row
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect())
    }

    /// The greedy decode of `slot` from the prompt, at most `limit` tokens, ending at the end of text.
    fn transcribe(&mut self, slot: u32, limit: usize) -> Vec<u32> {
        let argmax = |row: &[f32]| {
            row.iter()
                .enumerate()
                .fold((0, f32::NEG_INFINITY), |best, (index, value)| {
                    if *value > best.1 {
                        (index, *value)
                    } else {
                        best
                    }
                })
                .0 as u32
        };
        let mut token = argmax(&self.step(slot, 0, &PROMPT).expect("the prompt"));
        let mut tokens = vec![token];
        while token != END_OF_TEXT && tokens.len() < limit {
            let at = (PROMPT.len() + tokens.len() - 1) as u64;
            token = argmax(&self.step(slot, at, &[token]).expect("a step"));
            tokens.push(token);
        }
        tokens
    }
}

/// The JFK clip's samples, their spectrogram over the audio with 30 s of silence appended, and the
/// first 30 s window of it, as the host loop cuts it.
fn jfk_window() -> (Vec<f32>, tenta_audio::mel::Spectrogram, Vec<f32>) {
    let bytes = std::fs::read(path(
        "TF_WHISPER_JFK",
        tenta_test_models::path("whisper-reference-20261008/samples/jfk.wav"),
    ))
    .expect("the JFK clip");
    let samples = tenta_audio::to_16k_mono(&bytes, &tenta_audio::wav::Limits::default())
        .expect("the samples");
    let mut padded = samples.clone();
    padded.extend(std::iter::repeat_n(0.0, tenta_audio::mel::WINDOW_SAMPLES));
    let bank = tenta_audio::mel::MelBank::new(80).expect("the mel bank");
    let spectrogram = tenta_audio::mel::Spectrogram::compute(&bank, &padded);
    // the padded audio's own log-mel past the clip, as the host's window loop feeds it
    let window = spectrogram.window(0);
    (samples, spectrogram, window)
}

/// **Whisper base transcribes the JFK clip through the CPU plugin's words**, with every check the
/// Metal test makes: the region and placement figures, a decode before a window and a window of
/// the wrong shape refused, a second encode on a held region refused, a second seat with its own
/// region answering differently while seat 0 is untouched, and `drop_cross` then a re-encode
/// giving the same answer.
#[test]
#[ignore = "reads the 148 MB Whisper base GGML file and the JFK clip (seconds)"]
fn whisper_base_transcribes_the_jfk_clip_through_group_32() {
    let _lock = host::plugin_lock();
    host::reset();
    let (artifact, file) = artifact_of(&path(
        "TF_WHISPER_GGML",
        tenta_test_models::path("whisper-readiness-20261008/ggerganov__whisper.cpp/ggml-base.bin"),
    ));
    let (_, _, mel) = jfk_window();
    let speech_block = artifact.metadata.speech.clone().expect("speech");
    let bins = speech_block.mel_bins;
    let mut speech = Speech::open(&artifact, &file, 2);

    let region = speech
        .adapter
        .get_cross_region(&speech.seat(0))
        .expect("the region");
    assert_eq!(
        (
            region.needs_cross,
            region.bins,
            region.frames,
            region.cross_positions
        ),
        (1, bins, 3000, 1500)
    );
    let (cross, own) = speech_block.seat_bytes();
    assert_eq!(region.bytes, cross);
    assert_eq!(cross, 6 * 2 * 1500 * 512 * 2);
    let seat = speech.seat(0);
    let ledger = speech
        .adapter
        .get_placement_ledger(&seat)
        .expect("the ledger");
    assert_eq!(
        ledger.cache,
        2 * (cross + own),
        "two seats' regions and caches"
    );

    // A decode before any window, and a window of the wrong shape, are refused before any work.
    assert!(speech.step(0, 0, &PROMPT).is_err());
    assert!(speech.encode(0, bins + 1, &mel).is_err());

    let started = std::time::Instant::now();
    assert_eq!(speech.encode(0, bins, &mel).expect("encoded"), 1500);
    eprintln!("encode_features: {:?}", started.elapsed());
    // A seat holding a region takes no second window.
    assert!(speech.encode(0, bins, &mel).is_err());

    let started = std::time::Instant::now();
    let tokens = speech.transcribe(0, 40);
    eprintln!("{} tokens in {:?}", tokens.len(), started.elapsed());
    assert_eq!(tokens, JFK_TOKENS);

    // The second seat has its own region: a window shifted by a second answers differently while
    // the first seat's cache and region are untouched.
    let mut shifted = vec![0.0_f32; mel.len()];
    for (from, to) in mel
        .as_chunks::<3000>()
        .0
        .iter()
        .zip(shifted.as_chunks_mut::<3000>().0.iter_mut())
    {
        to[..2900].copy_from_slice(&from[100..]);
        to[2900..].fill(from[2999]);
    }
    assert_eq!(speech.encode(1, bins, &shifted).expect("encoded"), 1500);
    let second = speech.transcribe(1, 40);
    assert_ne!(second, tokens, "a different window answers differently");
    assert!(second.len() > 4, "the second seat decoded: {second:?}");
    assert_eq!(
        speech.transcribe(0, 40),
        tokens,
        "seat 0 is untouched by seat 1"
    );

    // The release gives the region back: a decode is refused, a new window gives the same answer.
    let seat = speech.seat(0);
    speech.adapter.drop_cross(&seat).expect("released");
    assert!(speech.step(0, 0, &PROMPT).is_err());
    assert_eq!(speech.encode(0, bins, &mel).expect("encoded"), 1500);
    assert_eq!(speech.transcribe(0, 40), tokens);
    host::reset();
}

/// The host's loops over the plugin words: `encode` is `drop_cross` then `encode_features`, `feed`
/// steps through `execute` up to each asked row (a prompt's chunks answer the whole prompt's bits).
struct PluginSpeech<'a> {
    speech: &'a mut Speech,
    held: u64,
    encode_seconds: f64,
    decode_seconds: f64,
}

impl tenta_whisper::transcribe::SpeechBackend for PluginSpeech<'_> {
    type Error = tenta_device::plugin::error::PluginRefusal;

    fn encode(&mut self, mel: &[f32]) -> PluginResult<()> {
        let started = std::time::Instant::now();
        let seat = self.speech.seat(0);
        self.speech.adapter.drop_cross(&seat)?;
        self.speech.encode(0, 80, mel)?;
        self.held = 0;
        self.encode_seconds += started.elapsed().as_secs_f64();
        Ok(())
    }

    fn reset_decoder(&mut self) -> PluginResult<()> {
        self.held = 0;
        Ok(())
    }

    fn feed(&mut self, tokens: &[u32], rows: &[usize]) -> PluginResult<Vec<Vec<f32>>> {
        let started = std::time::Instant::now();
        let mut answers = Vec::new();
        let mut from = 0;
        for &row in rows {
            let chunk = &tokens[from..=row];
            answers.push(self.speech.step(0, self.held, chunk)?);
            self.held += chunk.len() as u64;
            from = row + 1;
        }
        if from < tokens.len() {
            self.speech.step(0, self.held, &tokens[from..])?;
            self.held += (tokens.len() - from) as u64;
        }
        self.decode_seconds += started.elapsed().as_secs_f64();
        Ok(answers)
    }
}

struct ByteText(Vec<Vec<u8>>);

impl tenta_whisper::transcribe::TextCodec for ByteText {
    fn decode(&self, tokens: &[u32]) -> String {
        let bytes: Vec<u8> = tokens
            .iter()
            .filter_map(|token| self.0.get(*token as usize))
            .flatten()
            .copied()
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn compressed_len(&self, bytes: &[u8]) -> usize {
        miniz_oxide::deflate::compress_to_vec_zlib(bytes, 6).len()
    }
}

/// **The JFK clip through the host's window and decoding loops over the CPU plugin's words**, the
/// oracle's tokens and text, with the real-time factor of the whole path (load excluded).
#[test]
#[ignore = "reads the 148 MB Whisper base GGML file and the JFK clip (seconds)"]
fn the_jfk_clip_transcribes_through_the_host_loops_on_the_plugin() {
    let _lock = host::plugin_lock();
    host::reset();
    let (artifact, file) = artifact_of(&path(
        "TF_WHISPER_GGML",
        tenta_test_models::path("whisper-readiness-20261008/ggerganov__whisper.cpp/ggml-base.bin"),
    ));
    let vocabulary = artifact
        .metadata
        .speech
        .as_ref()
        .expect("speech")
        .vocabulary_entries
        .clone();
    let mut speech = Speech::open(&artifact, &file, 1);
    let started = std::time::Instant::now();
    let (samples, spectrogram, _) = jfk_window();
    let mel_seconds = started.elapsed().as_secs_f64();
    let layout = tenta_whisper::TokenLayout::from_vocab_size(artifact.metadata.shape.vocabulary)
        .expect("the layout");
    let mut options =
        tenta_whisper::transcribe::TranscribeOptions::defaults(&layout, vec![220, layout.eot]);
    options.language = Some("en".to_owned());
    options.timestamps = false;
    let mut backend = PluginSpeech {
        speech: &mut speech,
        held: 0,
        encode_seconds: 0.0,
        decode_seconds: 0.0,
    };
    let started = std::time::Instant::now();
    let transcript = tenta_whisper::transcribe::transcribe(
        &mut backend,
        &ByteText(vocabulary),
        &layout,
        &spectrogram,
        samples.len() / 160,
        &options,
        &mut || 0.5,
    )
    .expect("the transcript");
    let whole = started.elapsed().as_secs_f64() + mel_seconds;
    let tokens: Vec<u32> = transcript
        .segments
        .iter()
        .flat_map(|segment| segment.tokens.iter().copied())
        .collect();
    println!("transcript: {:?}", transcript.text());
    println!(
        "mel {mel_seconds:.3} s, encode_features {:.3} s, decoder {:.3} s, whole {whole:.3} s for {:.1} s of audio: real-time factor {:.3}",
        backend.encode_seconds,
        backend.decode_seconds,
        samples.len() as f64 / 16_000.0,
        whole / (samples.len() as f64 / 16_000.0)
    );
    assert_eq!(tokens, JFK_TOKENS[..25]);
    assert_eq!(transcript.text(), JFK_TEXT);

    // **With timestamps, the route's mode, whisper.cpp's 27 tokens exactly** (`-bs 1 -bo 1`, its
    // default with timestamps on; `evidence/TF-P02-118/reference-tokens-20261027.json`).
    options.timestamps = true;
    let mut backend = PluginSpeech {
        speech: backend.speech,
        held: 0,
        encode_seconds: 0.0,
        decode_seconds: 0.0,
    };
    let transcript = tenta_whisper::transcribe::transcribe(
        &mut backend,
        &ByteText(
            artifact
                .metadata
                .speech
                .as_ref()
                .expect("speech")
                .vocabulary_entries
                .clone(),
        ),
        &layout,
        &spectrogram,
        samples.len() / 160,
        &options,
        &mut || 0.5,
    )
    .expect("the timestamped transcript");
    let tokens: Vec<u32> = transcript
        .segments
        .iter()
        .flat_map(|segment| segment.tokens.iter().copied())
        .collect();
    let whisper_cpp: [u32; 27] = [
        50364, 400, 370, 452, 7177, 6280, 11, 1029, 406, 437, 428, 1941, 393, 360, 337, 291, 11,
        1029, 437, 291, 393, 360, 337, 428, 1941, 13, 50914,
    ];
    assert_eq!(tokens, whisper_cpp, "whisper.cpp's timestamped tokens");
    assert_eq!(transcript.text(), JFK_TEXT);
    host::reset();
}

/// The top `count` tokens of a row, with their log-probabilities.
fn top(row: &[f32], count: usize) -> Vec<(u32, f32)> {
    let normaliser = tenta_whisper::filters::log_sum_exp(row);
    let mut ranked: Vec<(u32, f32)> = row
        .iter()
        .enumerate()
        .map(|(index, value)| (index as u32, value - normaliser))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(count);
    ranked
}

/// **A diagnostic, by hand**: for the clip `TF_WHISPER_CLIP` (or the mel window `TF_WHISPER_MEL_IN`,
/// `80 x 3000` little-endian `f32`), the language probabilities at the start token and the greedy
/// decode at temperature zero under the host's filters (language `TF_WHISPER_LANGUAGE`, default
/// `pl`; timestamps on and off), every step's top five log-probabilities, written as JSON to
/// `TF_WHISPER_OUT` (raw captures belong under the main checkout's `evidence/TF-P02-118/raw/`); the
/// window's mel is written beside it. `TF_WHISPER_PAD=zero` zeroes the log-mel past the clip, as
/// openai/whisper's `transcribe` does; the default is the padded audio's own, as the host serves it.
#[test]
#[ignore = "a diagnostic over a named clip, run by hand"]
fn diagnose_a_clip() {
    let _lock = host::plugin_lock();
    host::reset();
    let (artifact, file) = artifact_of(&path(
        "TF_WHISPER_GGML",
        tenta_test_models::path("whisper-readiness-20261008/ggerganov__whisper.cpp/ggml-base.bin"),
    ));
    let speech_block = artifact.metadata.speech.clone().expect("speech");
    let bins = speech_block.mel_bins as usize;
    let out = PathBuf::from(
        std::env::var_os("TF_WHISPER_OUT").expect("TF_WHISPER_OUT names where the diagnosis goes"),
    );
    let mel = if let Some(external) = std::env::var_os("TF_WHISPER_MEL_IN") {
        std::fs::read(external)
            .expect("the mel")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect::<Vec<f32>>()
    } else {
        let bytes = std::fs::read(path(
            "TF_WHISPER_CLIP",
            tenta_test_models::path("share/test_mowa.wav"),
        ))
        .expect("the clip");
        let samples = tenta_audio::to_16k_mono(&bytes, &tenta_audio::wav::Limits::default())
            .expect("the samples");
        let mut padded = samples.clone();
        padded.extend(std::iter::repeat_n(0.0, tenta_audio::mel::WINDOW_SAMPLES));
        let bank = tenta_audio::mel::MelBank::new(bins).expect("the mel bank");
        let spectrogram = tenta_audio::mel::Spectrogram::compute(&bank, &padded);
        let mut window = spectrogram.window(0);
        if std::env::var("TF_WHISPER_PAD").as_deref() == Ok("zero") {
            let content = (samples.len() / 160).min(3000);
            for row in window.as_chunks_mut::<3000>().0.iter_mut() {
                row[content..].fill(0.0);
            }
        }
        window
    };
    let mel_bytes: Vec<u8> = mel.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(out.with_extension("mel.f32le"), &mel_bytes).expect("the mel written");
    let layout = tenta_whisper::TokenLayout::from_vocab_size(artifact.metadata.shape.vocabulary)
        .expect("the layout");
    let mut speech = Speech::open(&artifact, &file, 1);
    speech.encode(0, bins as u32, &mel).expect("encoded");
    let start = speech.step(0, 0, &[layout.sot]).expect("the start row");
    let (_, probabilities) =
        tenta_whisper::decision::detect_language(&start, &layout).expect("languages");
    let mut languages: Vec<(String, f32)> = probabilities
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            layout
                .language_code(layout.language_tokens().start + i as u32)
                .map(|code| (code.to_owned(), *p))
        })
        .collect();
    languages.sort_by(|a, b| b.1.total_cmp(&a.1));
    languages.truncate(8);
    let language = std::env::var("TF_WHISPER_LANGUAGE").unwrap_or_else(|_| "pl".to_owned());
    let vocabulary = speech_block.vocabulary_entries.clone();
    let space = vocabulary
        .iter()
        .position(|e| e.as_slice() == b" ")
        .map(|i| i as u32);
    let mut blank: Vec<u32> = space.into_iter().collect();
    blank.push(layout.eot);
    let mut suppress = tenta_whisper::filters::always_suppressed(&layout);
    if std::env::var_os("TF_WHISPER_NON_SPEECH").is_some() {
        suppress.extend(tenta_whisper::filters::non_speech_tokens(&vocabulary));
    }
    let mut decodes = Vec::new();
    for timestamps in [true, false] {
        let prompt = layout
            .start_sequence(Some(&language), tenta_whisper::Task::Transcribe, timestamps)
            .expect("the prompt");
        let filters =
            tenta_whisper::filters::Filters::new(&layout, &suppress, &blank, timestamps, Some(50));
        let mut row = speech.step(0, 0, &prompt).expect("the prompt row");
        let mut sampled: Vec<u32> = Vec::new();
        let mut steps = Vec::new();
        while sampled.len() < 60 {
            let raw = top(&row, 5);
            filters.apply(&mut row, &sampled);
            let (token, logprob) = tenta_whisper::decision::greedy(&row).expect("a token");
            steps.push(serde_free_step(token, logprob, &raw));
            if token == layout.eot {
                break;
            }
            sampled.push(token);
            let at = (prompt.len() + sampled.len() - 1) as u64;
            row = speech.step(0, at, &[token]).expect("a step");
        }
        let words: Vec<u8> = sampled
            .iter()
            .filter(|t| **t < layout.eot)
            .filter_map(|t| vocabulary.get(*t as usize))
            .flatten()
            .copied()
            .collect();
        decodes.push(format!(
            "{{\"timestamps\":{timestamps},\"prompt\":{prompt:?},\"tokens\":{sampled:?},\"text\":{:?},\"steps\":[{}]}}",
            String::from_utf8_lossy(&words),
            steps.join(",")
        ));
    }
    let json = format!(
        "{{\"language_probabilities\":[{}],\"language\":{language:?},\"decodes\":[{}]}}",
        languages
            .iter()
            .map(|(code, p)| format!("[{code:?},{p}]"))
            .collect::<Vec<_>>()
            .join(","),
        decodes.join(",")
    );
    std::fs::write(&out, &json).expect("the diagnosis written");
    println!("{json}");
    host::reset();
}

fn serde_free_step(token: u32, logprob: f32, raw: &[(u32, f32)]) -> String {
    format!(
        "{{\"token\":{token},\"logprob\":{logprob},\"raw_top5\":[{}]}}",
        raw.iter()
            .map(|(t, l)| format!("[{t},{l}]"))
            .collect::<Vec<_>>()
            .join(",")
    )
}
