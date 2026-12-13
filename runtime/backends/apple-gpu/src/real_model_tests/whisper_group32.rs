// =============================================================================
// File: whisper_group32.rs
// Description: A real Whisper base model loaded through the one resident path and run through group 32 and the seat words on Metal: the JFK clip's greedy tokens, two seats, the refusals.
// Example: cargo test --release -p tenta-backend-apple-gpu whisper_base_transcribes -- --ignored
// =============================================================================

//! **The Whisper profile on Metal, end to end.** The GGML file is read by the original reader, made
//! one resident artifact (`tenta_serving::whisper_artifact`), written through the model-load words
//! chunk by chunk, sealed, bound, and then run: `encode_features` on a seat, the decoder through
//! `execute` on the same seat. The engine reads the sealed arena in place.

use super::*;
use tenta_execution_artifact::BindingSchemaExpectation;
use tenta_model_formats::{
    WhisperGgmlConstruction, WhisperGgmlInput, WhisperGgmlLimits, WhisperGgmlOutcome,
};
use tenta_serving::whisper_artifact::{WhisperArtifact, whisper_artifact};

/// The decoder's prompt for the English transcription without timestamps, and what the oracle
/// answers for the JFK clip.
const PROMPT: [u32; 4] = [50258, 50259, 50359, 50363];
const JFK_TOKENS: [u32; 26] = [
    400, 370, 452, 7177, 6280, 11, 1029, 406, 437, 428, 1941, 393, 360, 337, 291, 11, 1029, 437,
    291, 393, 360, 337, 428, 1941, 13, 50257,
];
const END_OF_TEXT: u32 = 50257;

fn variable(name: &str) -> PathBuf {
    PathBuf::from(tenta_test_models::path(""))
        .join("whisper")
        .join(name)
}

/// The mel window the file holds: `bins x 3000` little-endian floats.
fn mel_of(path: &std::path::Path) -> Vec<f32> {
    std::fs::read(path)
        .expect("the mel")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// A whisper artifact and the file it reads.
fn artifact_of(path: &std::path::Path) -> (WhisperArtifact, Vec<u8>) {
    let mut construction = WhisperGgmlConstruction::<std::fs::File>::holding(
        WhisperGgmlInput::Path {
            path: path.to_path_buf(),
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
    let mut file = std::fs::File::open(path).expect("the file");
    let artifact = whisper_artifact(ready.source(), &mut file, &binding).expect("the artifact");
    (artifact, std::fs::read(path).expect("the bytes"))
}

fn snapshot_of(artifact: &WhisperArtifact) -> ModelSnapshotRepr {
    artifact.load_snapshot().expect("the snapshot")
}

/// **Writes the artifact through the model-load words**, chunk by chunk as the host produces them.
fn upload(
    adapter: &mut InProcessAdapter,
    load: tenta_device::plugin::repr::ModelLoadHandle,
    context: &ModelLoadContextRepr,
    artifact: &WhisperArtifact,
    file: &[u8],
) {
    artifact
        .for_each_chunk(file, |component, offset, bytes, hash| {
            adapter
                .write_model_chunk(
                    load,
                    context,
                    component,
                    offset,
                    bytes,
                    ContentHashRepr::of(&hash).expect("a hash"),
                )
                .expect("a chunk written");
            Ok(())
        })
        .expect("the artifact's chunks");
}

impl Stepping {
    /// **Loads a Whisper file as a resident model over `seats` seats** and binds an executable to
    /// it, as the host will.
    /// `budget`: a `POOL_ONE_BUDGET` workspace of `seats` ids under that many bytes, its plan naming
    /// the one-budget accounting (ABI 50); `None` the whole pool.
    fn open_whisper(
        artifact: &WhisperArtifact,
        file: &[u8],
        seats: u32,
        budget: Option<u64>,
    ) -> Self {
        let snapshot = snapshot_of(artifact);
        let manifest_bytes = artifact.manifest.encode().expect("encoded");
        let artifact_hash =
            ContentHashRepr::of(&artifact.manifest.content_address().expect("an address"))
                .expect("a hash");
        let admitted =
            hosting::register(&mut AdapterRegistry::new(), &plugin::tables()).expect("registered");
        let mut adapter = hosting::in_process_adapter(admitted.generation()).expect("an adapter");
        let backend = adapter
            .create(BackendCreateInfo {
                struct_size: std::mem::size_of::<BackendCreateInfo>(),
                abi_version: PLUGIN_ABI_VERSION,
                generation: u32::try_from(adapter.generation()).expect("small"),
                security: LOAD_ENVELOPE,
            })
            .expect("created");
        let physical = hosting::default_physical_device().expect("a device");
        let device = adapter
            .open_device(backend, physical, LOAD_ENVELOPE)
            .expect("opened");
        static PARENT: u8 = 1;
        let endpoint = SourceParentEndpoint {
            struct_size: std::mem::size_of::<SourceParentEndpoint>(),
            revision: 1,
            reserved: 0,
            context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
            callback: Some(source_parent),
        };
        let installation = SourceOperationContext {
            row_id: 0,
            row_incarnation: 0,
            operation_nonce: 0,
            ..source_context(1)
        };
        let mut install_reply: Option<SourceParentInstallReply> = None;
        adapter
            .install_source_parent(device, &endpoint, &installation, &mut install_reply)
            .expect("installed");
        let policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: if budget.is_some() {
                WorkspacePolicyRepr::POOL_ONE_BUDGET
            } else {
                WorkspacePolicyRepr::POOL_WHOLE
            },
            pool_reserved: 0,
            pool_value: budget.unwrap_or(0),
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats,
            seats_reserved: 0,
            selected_context: artifact.metadata.shape.context as u64,
            prefill_chunk_tokens: 64,
        };
        let context = ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security: LOAD_ENVELOPE,
            device_incarnation: device.generation(),
            source_operation: source_context(4),
        };
        let mut reply: Option<SourceModelBeginReply> = None;
        let pair = adapter
            .begin_model_load(
                device,
                &context,
                &manifest_bytes,
                artifact_hash,
                &snapshot,
                &policy,
                &mut reply,
            )
            .expect("begun");
        if budget.is_some() {
            let plan = [tenta_device::plugin::repr::PrecisionRoleRepr::request(
                tenta_device::plugin::repr::precision_role::POOL_ACCOUNTING,
                tenta_device::plugin::repr::PrecisionRoleRepr::REQUIRED,
                tenta_device::plugin::repr::PrecisionRoleRepr::NATIVE,
                [1, 0, 0, 0],
            )];
            let mut answers = [tenta_device::plugin::repr::PrecisionRoleRepr::UNWRITTEN];
            adapter
                .set_precision_plan(pair.load, &context, &plan, &mut answers)
                .expect("the one-budget accounting");
        }
        upload(&mut adapter, pair.load, &context, artifact, file);
        let sealed = adapter
            .seal_model(pair.load, pair.workspace, &context)
            .expect("sealed");
        let executable = adapter
            .compile_region(device, &ArtifactRepr::NULL)
            .expect("a region from no artifact");
        let world = ConformanceWorld {
            security: LOAD_ENVELOPE,
            ..ConformanceWorld::fixed()
        };
        let row_bytes = artifact.metadata.shape.vocabulary * 4;
        // an id bound is no count of rows a pass writes: 64 rows, a call's most
        let seats = seats.min(64);
        let input = adapter
            .alloc(device, (STEP_PAYLOAD_SEAT_HEADER_BYTES + 4 * 1024) as u64)
            .expect("an input");
        let output = adapter
            .alloc(device, (row_bytes * seats as usize) as u64)
            .expect("an output");
        let windows = [ExecutionBufferRepr::new(
            output,
            0,
            (row_bytes * seats as usize) as u64,
            1,
            ExecutionBufferRepr::ACCESS_WRITE,
        )];
        adapter
            .bind(executable, &conformance::bind_info(&world), &windows)
            .expect("bound");
        let mut stepping = Self {
            adapter,
            backend,
            device,
            executable,
            world,
            input,
            output,
            row_bytes,
            shape: snapshot.shape,
            model: sealed,
            workspace: pair.workspace,
            load: pair.load,
            context,
            ledger: None,
            plan_answers: Vec::new(),
        };
        let seat = stepping.seat(0);
        stepping
            .adapter
            .bind_model(stepping.executable, &seat)
            .expect("the executable bound to the model");
        stepping
    }

    /// One window of `mel` encoded into `slot`'s cross region.
    fn encode_window(&mut self, slot: u32, bins: u32, mel: &[f32]) -> PluginResult<u64> {
        let seat = self.seat(slot);
        self.adapter.encode_features(
            self.executable,
            &seat,
            &tenta_device::plugin::repr::FeatureWindowInput::mel(bins, 3000, mel),
        )
    }

    /// The greedy decode of `slot` from the prompt, at most `limit` tokens, ending at the end of text.
    fn transcribe(&mut self, slot: u32, intent: u64, limit: usize) -> Vec<u32> {
        let (event, mut token, _) = self.seat_row(slot, 0, &PROMPT, intent).expect("the prompt");
        self.adapter.wait_event(event, u64::MAX).expect("waited");
        let mut tokens = vec![token];
        while token != END_OF_TEXT && tokens.len() < limit {
            let (event, next, _) = self
                .seat_row(
                    slot,
                    (PROMPT.len() + tokens.len() - 1) as u64,
                    &[token],
                    intent + tokens.len() as u64,
                )
                .expect("a continuation");
            self.adapter.wait_event(event, u64::MAX).expect("waited");
            tokens.push(next);
            token = next;
        }
        tokens
    }
}

/// **Whisper base transcribes the JFK clip through the plugin's words.** The model is loaded and
/// sealed through the resident path, the executable bound, the clip's window encoded into seat 0
/// through group 32 and the decoder run through `execute`: the oracle's tokens. The refusals the
/// amendment names are checked on the way: a decode on a seat with no region, an encode on a seat
/// that holds one, a second seat that has its own region and its own answer, a window of the wrong
/// shape, and the release that gives the seat back. A seat's region and cache exist from its first
/// window on, not from the load.
///
/// **Mutation.** Read the wrong seat's cross buffers in the decoder: the second seat's tokens (a
/// different, shifted window) follow the first's. Skip the pool bookkeeping in `drop_cross`: the
/// re-encode after the drop is refused.
#[test]
#[ignore = "reads the Whisper base file and the retained mel window"]
fn whisper_base_transcribes_the_jfk_clip_through_group_32() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE.lock().unwrap_or_else(|p| p.into_inner());
    executor::reset();
    let (artifact, file) = artifact_of(&variable("ggml-base.bin"));
    let mel = mel_of(&variable("jfk-mel.f32"));
    let bins = artifact.metadata.speech.as_ref().expect("speech").mel_bins;
    let mut stepping = Stepping::open_whisper(&artifact, &file, 2, None);

    let region = stepping
        .adapter
        .get_cross_region(&stepping.seat(0))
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
    assert_eq!(region.bytes, 6 * 2 * 1500 * 512 * 2);
    // ADR-0013 amendment, section 2: a seat's placement bytes are its cross region and its self
    // cache, in the seat's figures and in the ledger alike.
    let (cross, own) = artifact
        .metadata
        .speech
        .as_ref()
        .expect("speech")
        .seat_bytes();
    assert_eq!(region.bytes, cross);
    let seat = stepping.seat(0);
    let ledger = executor::backend()
        .get_placement_ledger(&seat)
        .expect("the ledger");
    // No seat holds its region and cache before a pass needs them (the memory plan's S1a).
    assert_eq!(
        ledger.cache, 0,
        "no seat's region or cache before its first window"
    );
    ledger.admit(0).expect("a ledger that adds up");

    // A decode before any window is refused by name.
    assert!(stepping.seat_row(0, 0, &PROMPT, 100).is_err());
    // A window of the wrong shape is refused before anything runs.
    assert!(stepping.encode_window(0, bins + 1, &mel).is_err());

    let started = std::time::Instant::now();
    assert_eq!(
        stepping.encode_window(0, bins, &mel).expect("encoded"),
        1500
    );
    eprintln!("encode_features: {:?}", started.elapsed());
    let ledger = executor::backend()
        .get_placement_ledger(&seat)
        .expect("the ledger");
    assert_eq!(
        ledger.cache,
        cross + own,
        "the first seat's region and cache"
    );
    // A seat that holds a region takes no second window.
    assert!(stepping.encode_window(0, bins, &mel).is_err());

    let started = std::time::Instant::now();
    let tokens = stepping.transcribe(0, 1000, 40);
    eprintln!("{} tokens in {:?}", tokens.len(), started.elapsed());
    assert_eq!(tokens, JFK_TOKENS);

    // The second seat has its own region: a window shifted by a second answers differently while
    // the first seat's cache and region are untouched.
    let mut shifted = vec![0.0_f32; mel.len()];
    let frames = 3000;
    for bin in 0..bins as usize {
        let (row, out) = (
            &mel[bin * frames..(bin + 1) * frames],
            &mut shifted[bin * frames..(bin + 1) * frames],
        );
        out[..frames - 100].copy_from_slice(&row[100..]);
        out[frames - 100..].fill(row[frames - 1]);
    }
    assert_eq!(
        stepping.encode_window(1, bins, &shifted).expect("encoded"),
        1500
    );
    let second = stepping.transcribe(1, 2000, 40);
    assert_ne!(second, tokens, "a different window answers differently");
    assert!(second.len() > 4, "the second seat decoded: {second:?}");
    let again = stepping.transcribe(0, 3000, 40);
    assert_eq!(again, tokens, "seat 0 is untouched by seat 1");

    // The release gives the seat back: a new window, the same answer.
    let seat = stepping.seat(0);
    stepping.adapter.drop_cross(&seat).expect("released");
    assert!(stepping.seat_row(0, 0, &PROMPT, 4000).is_err());
    assert_eq!(
        stepping.encode_window(0, bins, &mel).expect("encoded"),
        1500
    );
    assert_eq!(stepping.transcribe(0, 5000, 40), tokens);
}

/// **Whisper's seats are records of one budget** (ABI 50, `POOL_ONE_BUDGET`): 1,024 ids of Whisper
/// base under a budget of two and a half seats' cross and self caches. The records follow
/// `records_under_one_budget` (charged at the window that makes a seat's buffers, never at an acquire; a
/// third refused `BUSY` with nothing taken, the same asked again; a retire giving one back); a seat a word
/// took implicitly is charged at its first window and refused there, with nothing taken, while the
/// budget is out; the JFK clip on a charged seat answers the oracle's tokens,
/// and what the device allocated stays within what the budget charges.
///
/// With the device reading nothing free (the guard: macOS compresses rather than refuses), a fresh
/// seat's window is refused `BUSY` before anything is made and the budget shrinks to what is mapped;
/// the next window, the device giving, takes the memory back.
///
/// **Mutation.** Charge the record at `acquire_seat`, keep it past `retire_seat`, let a window through
/// uncharged, or keep a refused window's record: a figure moves and this fails.
#[test]
#[ignore = "reads the Whisper base file and the retained mel window"]
fn whisper_base_seats_are_records_of_one_budget() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE.lock().unwrap_or_else(|p| p.into_inner());
    executor::reset();
    let (artifact, file) = artifact_of(&variable("ggml-base.bin"));
    let mel = mel_of(&variable("jfk-mel.f32"));
    let bins = artifact.metadata.speech.as_ref().expect("speech").mel_bins;
    let page = crate::platform::page_bytes().expect("a page");
    // every decoder layer's cross keys and values (1,500 x 512 halves) and self keys and values
    // (448 x 512 halves), each in whole pages
    let paged = |bytes: u64| bytes.next_multiple_of(page);
    let record = 6 * (2 * paged(1500 * 512 * 2) + 2 * paged(448 * 512 * 2));
    let p = 2 * record + record / 2;
    let mut stepping = Stepping::open_whisper(&artifact, &file, 1024, Some(p));
    records_under_one_budget(&mut stepping, record, p, &mut |stepping, seat| {
        stepping.encode_window(seat, bins, &mel).map(|_| ())
    });
    let model = stepping.seat(0).model.0.raw;
    let allocated = || {
        executor::backend()
            .with_engine(model, |engine, _, _| engine.allocated_request_bytes())
            .expect("an engine")
    };
    // the clip on seat 0: its first window charges its record, and its buffers are exactly that record
    assert_eq!(
        stepping.encode_window(0, bins, &mel).expect("encoded"),
        1500
    );
    assert_eq!(allocated(), record, "a seat's buffers are its record");
    let tokens = stepping.transcribe(0, 7_000, 64);
    assert_eq!(&tokens[..], &JFK_TOKENS[..]);
    budget_within(model, "a transcription");
    assert_eq!(
        stepping.encode_window(1, bins, &mel).expect("encoded"),
        1500
    );
    // seat 5, which no acquire took, is refused at its first window while two records are charged:
    // a shortfall (`BUSY`), nothing taken
    let refused = stepping
        .encode_window(5, bins, &mel)
        .expect_err("no room for a third record");
    assert!(
        matches!(
            refused,
            tenta_device::plugin::error::PluginRefusal::PluginRefused {
                status: tenta_device::plugin::status::Status::BUSY,
                ..
            }
        ),
        "{refused:?}"
    );
    assert_eq!(budget_within(model, "a refused window").records, 2 * record);
    assert_eq!(allocated(), 2 * record, "a refused window makes no buffer");
    // a released seat (group 15, as the host ends a request) gives its buffers and record back
    stepping
        .adapter
        .release_seat(&stepping.seat(0))
        .expect("seat 0 released");
    assert_eq!(budget_within(model, "a released seat").records, record);
    assert_eq!(allocated(), record);
    // **the guard**: with the device reading nothing free, seat 6's first window is refused `BUSY`
    // before anything is taken or made, and the budget shrinks to what is mapped
    {
        let _nothing_free = crate::device::refusals::refuse_from(usize::MAX, 0);
        let refusal = stepping
            .encode_window(6, bins, &mel)
            .expect_err("a window past what the device can give");
        assert!(
            matches!(
                refusal,
                tenta_device::plugin::error::PluginRefusal::PluginRefused {
                    status: tenta_device::plugin::status::Status::BUSY,
                    ..
                }
            ),
            "{refusal:?}"
        );
        let now = budget_within(model, "a guarded window");
        assert_eq!(now.records, record, "the guarded seat took nothing");
        assert_eq!(now.p_effective, now.mapped, "{now:?}");
        assert_eq!(allocated(), record, "nothing made");
    }
    // seat 5 is charged at its first window and retired: its record comes back
    assert_eq!(
        stepping.encode_window(5, bins, &mel).expect("encoded"),
        1500
    );
    assert_eq!(budget_within(model, "an implicit seat").records, 2 * record);
    for seat in [5, 1] {
        stepping
            .adapter
            .retire_seat(&stepping.seat(seat))
            .expect("retired");
    }
    assert_eq!(budget_within(model, "everything given back").records, 0);
    assert_eq!(allocated(), 0);
}
