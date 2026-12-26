// =============================================================================
// File: whisper_resident_tests.rs
// Description: The CPU's resident Whisper words on a small seeded model loaded through the shared begin/write/seal path: the step's admission (invalidated executables, released models, missing preconditions), a released workspace giving its seats back, and a claimed seat answering BUSY.
// Example: cargo test -p tenta-backend-cpu whisper_resident
// =============================================================================

use super::*;
use crate::encoder_load::{begin, release, seal, write};
use crate::host;
use crate::whisper_engine::WhisperStorage;
use crate::whisper_engine::tests::{SMALL, seeded_tensors, seeded_window};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_device::plugin::api::BindInfoRepr;
use tenta_device::plugin::repr::{
    ContentHashRepr, ModelHandle, ModelShapeRepr, ProfileRefRepr, SliceRepr, WorkspaceHandle,
};
use tenta_device::plugin::status::Status;
use tenta_execution_artifact::{
    BindingSchemaExpectation, ResidentMetadataContext, SpeechMetadata, WEIGHT_FORM_FP16,
    WhisperSourceSpan, chunk_leaves, whisper_manifest, whisper_resident_metadata,
};
use tenta_serving::whisper_artifact::{WhisperArtifact, whisper_profile};

fn hash(domain: &str, byte: u8) -> ContentHash {
    ContentHash::new(SchemaId::of_source(domain).expect("schema"), [byte; 32])
}

/// The small seeded model as a GGML-like file and its `whisper-encoder-decoder` artifact.
fn small_artifact() -> (WhisperArtifact, Vec<u8>) {
    artifact_of(&SMALL)
}

/// A seeded model of `shape` as a GGML-like file and its `whisper-encoder-decoder` artifact.
fn artifact_of(shape: &crate::whisper_engine::WhisperShape) -> (WhisperArtifact, Vec<u8>) {
    let mut tensors = seeded_tensors(shape, 17);
    let mel: Vec<u8> = (0..201 * shape.mel_bins)
        .flat_map(|i| (i as f32 * 1e-3).to_le_bytes())
        .collect();
    tensors.0.insert(
        "mel_filters".to_owned(),
        (vec![201, shape.mel_bins], WhisperStorage::F32, mel),
    );
    let mut file = vec![0_u8; 64];
    let mut spans = Vec::new();
    let mut names: Vec<&String> = tensors.0.keys().collect();
    names.sort();
    for name in names {
        let (dimensions, storage, bytes) = &tensors.0[name];
        spans.push(WhisperSourceSpan {
            name: name.clone(),
            offset: file.len() as u64,
            length: bytes.len() as u64,
            dimensions: dimensions.iter().map(|d| *d as u64).collect(),
            encoding: if *storage == WhisperStorage::F32 {
                0
            } else {
                2
            },
            content_hash: ContentHash::new(
                SchemaId::of_source("tentaforge-model-source").expect("schema"),
                sha2::Digest::finalize(sha2::Digest::chain_update(sha2::Sha256::default(), bytes))
                    .into(),
            ),
        });
        file.extend_from_slice(bytes);
    }
    let width = |v: usize| v as u32;
    let speech = SpeechMetadata {
        mel_bins: width(shape.mel_bins),
        audio_context: width(shape.audio_context),
        audio_state: width(shape.audio_state),
        audio_heads: width(shape.audio_heads),
        audio_layers: width(shape.audio_layers),
        text_context: width(shape.text_context),
        text_state: width(shape.text_state),
        text_heads: width(shape.text_heads),
        text_layers: width(shape.text_layers),
        vocabulary: width(shape.vocabulary),
        weight_form: WEIGHT_FORM_FP16,
        vocabulary_entries: Vec::new(),
    };
    let admitted = tenta_execution_artifact::AdmittedSourceDescriptor {
        identity: hash("whisper-ggml-artifact", 4),
        length: file.len() as u64,
    };
    let snapshot = hash("model-snapshot", 5);
    let metadata = whisper_resident_metadata(speech, snapshot.clone(), &admitted.identity, &spans)
        .expect("the metadata");
    let binding: BindingSchemaExpectation =
        crate::encoder_load::decoder_binding().expect("the decoder binding");
    let profile = whisper_profile().expect("the profile");
    let metadata_bytes = metadata
        .encode(&ResidentMetadataContext {
            profile,
            manifest: None,
            admitted_source: &admitted,
            expected_model_snapshot: &snapshot,
            expected_binding_schema: &binding,
        })
        .expect("encoded");
    let leaves = metadata
        .sources
        .iter()
        .map(|source| {
            let at = source.source_byte_offset as usize;
            chunk_leaves(&file[at..at + source.source_byte_length as usize])
        })
        .collect();
    let manifest = whisper_manifest(&metadata, &metadata_bytes, profile, &binding, leaves)
        .expect("the manifest");
    (
        WhisperArtifact {
            admitted,
            metadata,
            metadata_bytes,
            manifest,
        },
        file,
    )
}

struct Loaded {
    context: tenta_device::plugin::repr::ModelLoadContextRepr,
    device: tenta_device::plugin::repr::DeviceHandle,
    model: ModelHandle,
    workspace: WorkspaceHandle,
    executable: ExecutableHandle,
    input: u64,
    output: u64,
}

impl Loaded {
    fn seat(&self, slot: u32) -> SeatContextRepr {
        SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: self.context.security,
            device_incarnation: self.context.device_incarnation,
            model: self.model,
            workspace: self.workspace,
            slot,
            reserved: 0,
        }
    }
}

/// Begins, writes and seals the small artifact on the global backend, and binds an executable.
fn load() -> Loaded {
    load_with(WorkspacePolicyRepr::POOL_WHOLE, 0, 2, &[]).expect("sealed")
}

/// [`load`] with a workspace of `seats` ids under the pool kind `kind` (`value` its value) and the
/// precision plan `plan` set between the begin and the first chunk (none when empty): the seal's
/// refusal is answered, every other step is expected to hold.
fn load_with(
    kind: u32,
    value: u64,
    seats: u32,
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
) -> Result<Loaded, CpuResidentError> {
    let (mut backend, fixture, pair, vocabulary) = written(kind, value, seats, plan)?;
    let model = seal(&mut backend, pair.load, pair.workspace, &fixture.context)?;
    bound(backend, fixture, pair, model, vocabulary)
}

/// The small artifact begun under [`load_with`]'s workspace and written whole, not sealed: the backend's guard, the
/// fixture, the begin's pair and the model's vocabulary.
fn written(
    kind: u32,
    value: u64,
    seats: u32,
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
) -> Result<
    (
        std::sync::MutexGuard<'static, CpuBackend>,
        crate::encoder_load::tests::CpuResidentFixture,
        tenta_device::plugin::repr::ModelLoadWorkspacePairRepr,
        usize,
    ),
    CpuResidentError,
> {
    written_of(&SMALL, kind, value, seats, plan)
}

/// [`written`] for a seeded model of `shape`.
fn written_of(
    model: &crate::whisper_engine::WhisperShape,
    kind: u32,
    value: u64,
    seats: u32,
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
) -> Result<
    (
        std::sync::MutexGuard<'static, CpuBackend>,
        crate::encoder_load::tests::CpuResidentFixture,
        tenta_device::plugin::repr::ModelLoadWorkspacePairRepr,
        usize,
    ),
    CpuResidentError,
> {
    let (artifact, file) = artifact_of(model);
    written_artifact(&artifact, &file, kind, value, seats, plan)
}

/// [`written`] for `artifact` read from `file` (a seeded model's, or a real release's).
fn written_artifact(
    artifact: &WhisperArtifact,
    file: &[u8],
    kind: u32,
    value: u64,
    seats: u32,
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
) -> Result<
    (
        std::sync::MutexGuard<'static, CpuBackend>,
        crate::encoder_load::tests::CpuResidentFixture,
        tenta_device::plugin::repr::ModelLoadWorkspacePairRepr,
        usize,
    ),
    CpuResidentError,
> {
    begun_artifact(artifact, file, (kind, value, seats), plan, true)
}

/// [`written_artifact`]'s begin, its plan and, where `whole`, every chunk (none otherwise: a begun load nothing was written to).
fn begun_artifact(
    artifact: &WhisperArtifact,
    file: &[u8],
    (kind, value, seats): (u32, u64, u32),
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    whole: bool,
) -> Result<
    (
        std::sync::MutexGuard<'static, CpuBackend>,
        crate::encoder_load::tests::CpuResidentFixture,
        tenta_device::plugin::repr::ModelLoadWorkspacePairRepr,
        usize,
    ),
    CpuResidentError,
> {
    let mut backend = crate::executor::backend();
    let fixture = crate::encoder_load::tests::fixture(&mut backend);
    let profile = whisper_profile().expect("the profile");
    let shape = &artifact.metadata.shape;
    let repr = |value: &ContentHash| ContentHashRepr::of(value).expect("hash");
    let snapshot = ModelSnapshotRepr {
        source_artifact_hash: repr(&artifact.admitted.identity),
        source_artifact_length: artifact.admitted.length,
        profile: ProfileRefRepr::new(
            profile.name,
            profile.version,
            repr(&profile.body_hash),
            repr(&profile.schema_ref),
        )
        .expect("profile"),
        shape: ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: shape.layers as u64,
            hidden: shape.hidden as u64,
            feed_forward: shape.feed_forward as u64,
            query_heads: shape.query_heads as u64,
            kv_heads: shape.kv_heads as u64,
            head_dim: shape.head_dim as u64,
            kv_elements: shape.kv_elements as u64,
            rotary_dim: 0,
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
        snapshot_hash: repr(&artifact.metadata.model_snapshot_hash),
        ..fixture.snapshot
    };
    let policy = WorkspacePolicyRepr {
        seats,
        selected_context: shape.context as u64,
        pool_kind: kind,
        pool_value: value,
        ..fixture.policy
    };
    let pair = begin(
        &mut backend,
        fixture.device,
        &fixture.context,
        &snapshot,
        &policy,
        &repr(&artifact.manifest.content_address().expect("address")),
        &artifact.manifest.encode().expect("manifest"),
    )
    .expect("begun");
    if !plan.is_empty() {
        crate::encoder_load::set_precision_plan(&mut backend, pair.load, &fixture.context, plan)?;
    }
    if !whole {
        return Ok((backend, fixture, pair, shape.vocabulary));
    }
    artifact
        .for_each_chunk(file, |component, offset, bytes, chunk| {
            write(
                &mut backend,
                pair.load,
                &fixture.context,
                component,
                offset,
                bytes,
                &repr(&chunk),
            )
            .expect("a chunk");
            Ok(())
        })
        .expect("chunks");
    Ok((backend, fixture, pair, shape.vocabulary))
}

/// A sealed load's executable compiled and bound with its buffers, as [`load_with`] answers it.
fn bound(
    mut backend: std::sync::MutexGuard<'static, CpuBackend>,
    fixture: crate::encoder_load::tests::CpuResidentFixture,
    pair: tenta_device::plugin::repr::ModelLoadWorkspacePairRepr,
    model: ModelHandle,
    vocabulary: usize,
) -> Result<Loaded, CpuResidentError> {
    let executable =
        crate::encoder_runtime::compile(&mut backend, fixture.device).expect("compiled");
    let input = backend.alloc(fixture.device, 24 + 4 * 16).expect("input");
    let output = backend
        .alloc(fixture.device, (vocabulary * 4) as u64)
        .expect("output");
    let buffers = [
        ExecutionBufferRepr::new(input, 0, 24 + 4 * 16, 0, ExecutionBufferRepr::ACCESS_READ),
        ExecutionBufferRepr::new(
            output,
            0,
            (vocabulary * 4) as u64,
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
        .expect("decoder profile"),
        carries_exact_requirement: 0,
        security: fixture.context.security,
        allocations: SliceRepr::empty(),
    };
    crate::encoder_runtime::bind(&mut backend, executable, &info, &buffers).expect("bound");
    let loaded = Loaded {
        context: fixture.context,
        device: fixture.device,
        model,
        workspace: pair.workspace,
        executable,
        input,
        output,
    };
    crate::encoder_runtime::bind_model(&mut backend, executable, &loaded.seat(0))
        .expect("bound to the model");
    Ok(loaded)
}

/// One TFS2 step through the resident execute, with or without preconditions.
fn step(
    loaded: &Loaded,
    slot: u32,
    first: u64,
    tokens: &[u32],
    preconditions: bool,
) -> Result<ExecuteResultRepr, CpuResidentError> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&STEP_PAYLOAD_SEAT_MAGIC.to_le_bytes());
    payload.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    payload.extend_from_slice(&first.to_le_bytes());
    payload.extend_from_slice(&slot.to_le_bytes());
    payload.extend_from_slice(&0_u32.to_le_bytes());
    for token in tokens {
        payload.extend_from_slice(&token.to_le_bytes());
    }
    crate::executor::backend()
        .copy_from_host(loaded.device, loaded.input, 0, &payload)
        .expect("the payload");
    let world = tenta_device::plugin::conformance::ConformanceWorld {
        security: loaded.context.security,
        ..tenta_device::plugin::conformance::ConformanceWorld::fixed()
    };
    let requirement = [tenta_device::plugin::conformance::requirement_for(2)];
    execute(
        loaded.executable,
        &tenta_device::plugin::conformance::identity_for(&world, 9),
        if preconditions { &requirement } else { &[] },
        usize::from(preconditions),
        &[ExecutionBufferRepr::new(
            loaded.input,
            0,
            payload.len() as u64,
            0,
            ExecutionBufferRepr::ACCESS_READ,
        )],
        &[ExecutionBufferRepr::new(
            loaded.output,
            0,
            (SMALL.vocabulary * 4) as u64,
            1,
            ExecutionBufferRepr::ACCESS_WRITE,
        )],
    )
}

fn window() -> FeatureWindowInput<'static> {
    let values: &'static [f32] = Box::leak(seeded_window(&SMALL, 3).into_boxed_slice());
    FeatureWindowInput::mel(SMALL.mel_bins as u32, SMALL.frames() as u32, values)
}

/// **The step is admitted as every execute is**: it runs on a region with preconditions, and is
/// refused without them, on an invalidated executable, and on a released model.
#[test]
fn the_speech_step_is_admitted_as_every_execute_is() {
    let _lock = host::plugin_lock();
    host::reset();
    let loaded = load();
    let seat = loaded.seat(0);
    assert_eq!(
        encode_features(loaded.executable, &seat, &window()).expect("encoded"),
        6
    );
    assert!(
        step(&loaded, 0, 0, &[1, 2], true)
            .expect("a step")
            .output_bytes_written
            > 0
    );
    assert!(
        step(&loaded, 0, 0, &[1, 2], false).is_err(),
        "no preconditions"
    );
    // a released model takes no further step, though the executable still names it
    release(
        &mut crate::executor::backend(),
        loaded.model.0.raw,
        &loaded.context,
        false,
        loaded.model.generation(),
    )
    .expect("the model released");
    assert!(
        step(&loaded, 0, 0, &[1, 2], true).is_err(),
        "a released model"
    );
    host::reset();

    let loaded = load();
    let seat = loaded.seat(0);
    encode_features(loaded.executable, &seat, &window()).expect("encoded");
    crate::executor::backend()
        .residents_mut()
        .executables
        .get_mut(&loaded.executable.0.raw)
        .expect("the executable")
        .invalidated = true;
    assert!(
        step(&loaded, 0, 0, &[1], true).is_err(),
        "an invalidated executable"
    );
    host::reset();
}

/// **A released workspace gives its speech seats back with their charge**, and a claimed seat
/// answers `BUSY` to every word until it is put back.
#[test]
fn a_released_workspace_gives_its_seats_back_and_a_claimed_seat_is_busy() {
    let _lock = host::plugin_lock();
    host::reset();
    let loaded = load();
    let raw = *crate::executor::backend()
        .residents()
        .models
        .get(&loaded.model.0.raw)
        .expect("the load");
    {
        let mut backend = crate::executor::backend();
        let held = claim(&mut backend, raw, 1).expect("claimed");
        assert!(matches!(
            claim(&mut backend, raw, 1),
            Err(ref refused) if refused.status() == Status::BUSY
        ));
        assert!(matches!(
            clear(
                &mut backend,
                &loaded.seat(1),
                GroupFunction::TruncateSeat,
                0
            ),
            Err(ref refused) if refused.status() == Status::BUSY
        ));
        assert!(
            release(
                &mut backend,
                loaded.workspace.0.raw,
                &loaded.context,
                true,
                loaded.workspace.generation()
            )
            .is_err(),
            "a claimed seat holds the workspace"
        );
        restore(&mut backend, held);
    }
    let before = crate::executor::backend().resident_memory_observation();
    release(
        &mut crate::executor::backend(),
        loaded.workspace.0.raw,
        &loaded.context,
        true,
        loaded.workspace.generation(),
    )
    .expect("the workspace released");
    // the executable still names the model, so the load stays with its seats until it is unloaded
    {
        let mut backend = crate::executor::backend();
        assert!(!backend.residents().loads[&raw].speech_seats.is_empty());
        backend
            .residents_mut()
            .executables
            .remove(&loaded.executable.0.raw);
        crate::encoder_load::collect_released(&mut backend).expect("collected");
    }
    let backend = crate::executor::backend();
    let row = &backend.residents().loads[&raw];
    assert!(
        row.speech_seats.is_empty(),
        "the seats went with the workspace"
    );
    assert_eq!(row.workspace_backed, 0);
    let after = backend.resident_memory_observation();
    assert!(
        after.0 < before.0 && after.1 < before.1,
        "{before:?} -> {after:?}"
    );
    drop(backend);
    host::reset();
}

/// **A sealed Whisper holds its constants once** (the memory contract's C1.1 and C5,
/// `evidence/TF-P02-104/cpu-working-set-parts-20261116.md`, "The constants held once"): the seal copies every `f32` vector
/// out of the constants span, then gives the span and its coverage map back; the model's charge loses the span's charge
/// (reserved and backed) and the coverage map's share of its bookkeeping promise (reserved, never backed), and gains the
/// copied vectors' (backed against that promise), the arena's charge is the
/// weights span alone, and the CPU's ledger moves by exactly those figures beside the seats the seal makes; the sealed model
/// then encodes and steps, so nothing reads the span after the seal.
///
/// **Mutation caught:** the span kept (its buffer, or its coverage map), its charge not given back to the ledger (the ledger's
/// reservation does not fall by it), given back twice, the copied vectors not charged, or a word that still reads the span.
#[test]
fn a_sealed_whisper_holds_its_constants_once() {
    let _lock = host::plugin_lock();
    host::reset();
    let (mut backend, fixture, pair, vocabulary) =
        written(WorkspacePolicyRepr::POOL_WHOLE, 0, 2, &[]).expect("written");
    let raw = pair.load.0.raw;
    let page = crate::placement::page_bytes();
    let row = &backend.residents().loads[&raw];
    let span = row.constants.len() as u64;
    assert!(span > 0, "the small model carries constants");
    let weights = row
        .manifest
        .spans
        .iter()
        .find(|s| s.ordinal == 0)
        .expect("span 0")
        .length;
    let before = (
        row.model_reserved,
        row.model_backed,
        row.arena_charge,
        backend.resident_memory_observation(),
    );
    assert_eq!(
        before.2,
        charge(weights, page).expect("a charge") + charge(span, page).expect("a charge")
    );
    let model = seal(&mut backend, pair.load, pair.workspace, &fixture.context).expect("sealed");
    let row = &backend.residents().loads[&raw];
    assert_eq!(
        (row.constants.capacity(), row.constant_written_capacity()),
        (0, 0),
        "the constants span and its coverage map are given back at the seal"
    );
    let share = crate::encoder_load::coverage_share(span, page);
    assert!(share > 0, "the coverage map holds whole pages");
    let span = charge(span, page).expect("a charge");
    let copied = charge(
        row.whisper.as_ref().expect("a Whisper").copied_bytes(),
        page,
    )
    .expect("a charge");
    assert!(copied > 0, "the vectors are copied out of the span");
    assert_eq!(
        row.model_reserved,
        before.0 - span - share,
        "the span's reservation and the coverage map's share of the bookkeeping promise go back"
    );
    assert_eq!(
        row.model_backed,
        before.1 - span + copied,
        "the model holds the weights arena and the copied vectors"
    );
    assert_eq!(row.arena_charge, charge(weights, page).expect("a charge"));
    let after = backend.resident_memory_observation();
    assert_eq!(
        after,
        (
            before.3.0 - span - share,
            before.3.1 - span + copied + row.workspace_backed
        ),
        "the ledger moves by the span given back, the vectors copied and the seats made"
    );
    let loaded = bound(backend, fixture, pair, model, vocabulary).expect("bound");
    let seat = loaded.seat(0);
    assert_eq!(
        encode_features(loaded.executable, &seat, &window()).expect("encoded"),
        6
    );
    assert!(
        step(&loaded, 0, 0, &[1, 2], true)
            .expect("a step")
            .output_bytes_written
            > 0
    );
    host::reset();
}

/// **A seeded model whose encoder builds 8-bit planes**: a state of one whole 256-column step (the small model's 32 builds
/// none), one layer a stack.
const PLANED: crate::whisper_engine::WhisperShape = crate::whisper_engine::WhisperShape {
    audio_state: 256,
    audio_heads: 4,
    audio_layers: 1,
    text_state: 256,
    text_heads: 4,
    text_layers: 1,
    ..SMALL
};

/// The plan that keeps the encoder in `f32` (no 8-bit plane is built).
fn exact_plan() -> [tenta_device::plugin::repr::PrecisionRoleRepr; 1] {
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    [Role::request(
        role::PROMPT_ACTIVATION,
        Role::PREFERRED,
        crate::precision::F32_ROW_MAJOR,
        [0; 4],
    )]
}

/// **A Whisper load holds its encoder's 8-bit planes with the model** (the memory contract's C1.1, as the text encoders'
/// prepared Q8 tiles: `evidence/TF-P02-104/cpu-working-set-parts-20261116.md`, "Whisper's planes held with the model"): the
/// begin promises them with the model's charge (`prepared_charge`) and the workspace holds the seats alone; the seal builds
/// exactly what was promised and backs it with the model, beside the weights and the copied vectors, the ledger moving by
/// exactly that; the placement ledger counts them in its `weights` and its `working` is the seats'; a released workspace
/// gives back its seats and leaves the planes the model still holds; the model then encodes and steps.
///
/// **Mutation caught:** the planes promised with the workspace (its reservation, or the seats' backing, moves by them), not
/// backed with the model, backed twice, or left out of the ledger's reservation.
#[test]
fn a_whisper_holds_its_8_bit_planes_with_the_model() {
    let _lock = host::plugin_lock();
    host::reset();
    let page = crate::placement::page_bytes();
    let (mut backend, fixture, pair, vocabulary) =
        written_of(&PLANED, WorkspacePolicyRepr::POOL_WHOLE, 0, 2, &[]).expect("written");
    let raw = pair.load.0.raw;
    let row = &backend.residents().loads[&raw];
    let g = ManifestGeometry::of(&row.manifest).expect("a geometry");
    let planes = charge(encoder_plane_bytes(&g), page).expect("a charge");
    assert!(
        planes > 0,
        "a state of whole 256-column steps builds planes"
    );
    let seats = workspace_charge(&g, row.positions as u64, 2, page).expect("the seats");
    assert_eq!(
        (row.prepared_charge, row.prepared_wanted),
        (planes, planes),
        "the planes are promised whole with the model's charge"
    );
    assert_eq!(
        row.workspace_reserved, seats,
        "the workspace holds the seats alone"
    );
    let span = row.constants.len() as u64;
    let (span, share) = (
        charge(span, page).expect("a charge"),
        crate::encoder_load::coverage_share(span, page),
    );
    let model_reserved = row.model_reserved;
    let before = backend.resident_memory_observation();
    let model = seal(&mut backend, pair.load, pair.workspace, &fixture.context).expect("sealed");
    let row = &backend.residents().loads[&raw];
    let whisper = row.whisper.as_ref().expect("a Whisper");
    assert_eq!(
        charge(whisper.int_bytes(), page).expect("a charge"),
        planes,
        "the seal builds what the begin promised"
    );
    let copied = charge(whisper.copied_bytes(), page).expect("a charge");
    assert_eq!(row.prepared_charge, planes);
    assert_eq!(
        row.model_reserved,
        model_reserved - span - share,
        "the model keeps the planes' promise (only the constants go back)"
    );
    assert_eq!(
        row.model_backed,
        row.arena_charge + copied + planes,
        "the model backs its weights, its copied vectors and its planes"
    );
    assert_eq!(
        row.workspace_backed, seats,
        "the workspace backs its seats alone"
    );
    assert_eq!(
        backend.resident_memory_observation(),
        (
            before.0 - span - share,
            before.1 - span + copied + planes + seats
        ),
        "the ledger moves by the constants given back, the vectors copied, the planes and the seats"
    );
    let loaded = bound(backend, fixture, pair, model, vocabulary).expect("bound");
    let ledger = crate::encoder_runtime::ledger(&crate::executor::backend(), &loaded.seat(0))
        .expect("the ledger");
    {
        let backend = crate::executor::backend();
        let row = &backend.residents().loads[&raw];
        assert_eq!(
            (ledger.weights, ledger.cache + ledger.working),
            (row.model_backed, row.workspace_backed),
            "the placement ledger counts the planes in the model's weights, none in its working set"
        );
    }
    assert_eq!(
        encode_features(loaded.executable, &loaded.seat(0), &window()).expect("encoded"),
        6
    );
    assert!(
        step(&loaded, 0, 0, &[1, 2], true)
            .expect("a step")
            .output_bytes_written
            > 0
    );
    // the workspace released first gives back its seats; the planes are the model's, which still holds them
    let before = crate::executor::backend().resident_memory_observation();
    release(
        &mut crate::executor::backend(),
        loaded.workspace.0.raw,
        &loaded.context,
        true,
        loaded.workspace.generation(),
    )
    .expect("the workspace released");
    {
        let mut backend = crate::executor::backend();
        backend
            .residents_mut()
            .executables
            .remove(&loaded.executable.0.raw);
        crate::encoder_load::collect_released(&mut backend).expect("collected");
        let row = &backend.residents().loads[&raw];
        assert_eq!(row.prepared_charge, planes);
        assert!(
            row.model_backed >= planes,
            "the model still holds its planes"
        );
        assert_eq!(
            backend.resident_memory_observation(),
            (before.0 - seats, before.1 - seats),
            "the workspace gives back its seats alone"
        );
    }
    host::reset();
}

/// **A plan that keeps the encoder in `f32` gives the planes' promise back at the seal**: the begin cannot know the plan's
/// compute mode before its plan, so it promises the planes with the model; the exact seal builds none, and the model's
/// reservation and the ledger fall by exactly their charge, the model backing nothing for them.
///
/// **Mutation caught:** the promise kept (the reservation does not fall), given back twice, or the planes still built.
#[test]
fn an_exact_whisper_seal_gives_the_planes_promise_back() {
    let _lock = host::plugin_lock();
    host::reset();
    let page = crate::placement::page_bytes();
    let (mut backend, fixture, pair, _) = written_of(
        &PLANED,
        WorkspacePolicyRepr::POOL_WHOLE,
        0,
        2,
        &exact_plan(),
    )
    .expect("written");
    let raw = pair.load.0.raw;
    let row = &backend.residents().loads[&raw];
    let planes = row.prepared_charge;
    assert!(planes > 0);
    let span = row.constants.len() as u64;
    let gone =
        charge(span, page).expect("a charge") + crate::encoder_load::coverage_share(span, page);
    let (model_reserved, model_backed) = (row.model_reserved, row.model_backed);
    let before = backend.resident_memory_observation();
    seal(&mut backend, pair.load, pair.workspace, &fixture.context).expect("sealed");
    let row = &backend.residents().loads[&raw];
    let whisper = row.whisper.as_ref().expect("a Whisper");
    assert_eq!(whisper.int_bytes(), 0, "the exact encoder builds no plane");
    let copied = charge(whisper.copied_bytes(), page).expect("a charge");
    assert_eq!(row.prepared_charge, 0);
    assert_eq!(
        row.model_reserved,
        model_reserved - gone - planes,
        "the planes' promise goes back with the constants"
    );
    assert_eq!(
        row.model_backed,
        model_backed - charge(span, page).expect("a charge") + copied
    );
    let after = backend.resident_memory_observation();
    assert_eq!(
        after.0,
        before.0 - gone - planes,
        "the ledger's reservation falls by the planes' promise"
    );
    drop(backend);
    host::reset();
}

/// **Under one budget a Whisper load holds its weights, its copied vectors and its planes with the model and the id tables
/// with the workspace, nothing else** (the memory contract's C6 through the real begin and seal): with `P` one seat's record,
/// the ledger's model backing and workspace reservation add to the weights span, the copied vectors, the planes and the id
/// tables exactly, and no seat is made.
///
/// **Mutation caught:** the planes back in the workspace's reservation, a seat reserved at the begin, or the planes not backed.
#[test]
fn under_one_budget_a_whisper_holds_its_planes_with_the_model_and_no_seat() {
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let _lock = host::plugin_lock();
    host::reset();
    let page = crate::placement::page_bytes();
    let accounting = [Role::request(
        role::POOL_ACCOUNTING,
        Role::REQUIRED,
        Role::NATIVE,
        [1, 0, 0, 0],
    )];
    let (artifact, _) = artifact_of(&PLANED);
    let g = ManifestGeometry::of(&artifact.manifest).expect("a geometry");
    let seat = workspace_charge(&g, PLANED.text_context as u64, 1, page).expect("a seat");
    let ids = 4;
    let (mut backend, fixture, pair, _) = written_of(
        &PLANED,
        WorkspacePolicyRepr::POOL_ONE_BUDGET,
        seat,
        ids,
        &accounting,
    )
    .expect("written");
    let raw = pair.load.0.raw;
    let tables = crate::whisper_resident::id_tables(u64::from(ids), page).expect("the tables");
    assert_eq!(backend.residents().loads[&raw].workspace_reserved, tables);
    seal(&mut backend, pair.load, pair.workspace, &fixture.context).expect("sealed");
    let row = &backend.residents().loads[&raw];
    let weights = charge(
        row.manifest
            .spans
            .iter()
            .find(|span| span.ordinal == 0)
            .expect("span 0")
            .length,
        page,
    )
    .expect("a charge");
    let copied = charge(
        row.whisper.as_ref().expect("a Whisper").copied_bytes(),
        page,
    )
    .expect("a charge");
    let planes = charge(encoder_plane_bytes(&g), page).expect("a charge");
    assert_eq!(row.workspace_backed, 0, "no seat made at the seal (C2.2)");
    assert_eq!(row.prepared_charge, planes);
    let held = row.model_backed + row.workspace_reserved;
    let parts = weights + copied + planes + tables;
    println!(
        "tenta-cpu memory_parts whisper-seeded weights={} weights_prepared={planes} code={tables} held={held} gap={}",
        weights + copied,
        i128::from(held) - i128::from(parts)
    );
    assert_eq!(held, parts, "gap 0");
    drop(backend);
    host::reset();
}

/// **The working-set word beside a Whisper manifest answers what its begin reserves, to the byte** (ABI 57 and 58): the
/// seeded model (no release the shape's table names, so the shape alone prices it as an encoder) begun and sealed under a
/// pool of seats (two seats, each its region, cache and working buffers) and under one budget (the id-bound tables); the
/// word (`plugin::planned_working_set` beside the decoded manifest and the metadata it names) answers the load's workspace
/// reservation, and its `device_weight_bytes` the model charge the sealed load holds (`model_reserved` less the encoder's
/// 8-bit planes, a second layout of the weights).
///
/// **Mutation caught:** the word pricing Whisper from the shape, a seat's region, cache or working buffers priced and not
/// reserved (or the reverse), a seat priced under one budget, or the planes counted as weights.
#[test]
fn the_working_set_word_beside_the_manifest_is_what_a_whisper_begin_reserves() {
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let _lock = host::plugin_lock();
    let page = crate::placement::page_bytes();
    let accounting = [Role::request(
        role::POOL_ACCOUNTING,
        Role::REQUIRED,
        Role::NATIVE,
        [1, 0, 0, 0],
    )];
    let (artifact, file) = small_artifact();
    let encoded = artifact.manifest.encode().expect("encoded");
    let manifest = tenta_execution_artifact::ExecutionManifest::decode(&encoded).expect("decoded");
    let metadata = tenta_execution_artifact::ResidentMetadata::decode_named(
        &artifact.metadata_bytes,
        &manifest,
    )
    .expect("the metadata the manifest names");
    let g = ManifestGeometry::of(&manifest).expect("a geometry");
    let positions = artifact.metadata.shape.context as u64;
    let seat = workspace_charge(&g, positions, 1, page).expect("a seat");
    for (kind, value, seats, plan, mode) in [
        (
            WorkspacePolicyRepr::POOL_WHOLE,
            0,
            2,
            &[][..],
            crate::placement::PoolMode::Seats,
        ),
        (
            WorkspacePolicyRepr::POOL_ONE_BUDGET,
            seat,
            4,
            &accounting[..],
            crate::placement::PoolMode::OneBudget,
        ),
    ] {
        host::reset();
        let (mut backend, fixture, pair, _) =
            written_artifact(&artifact, &file, kind, value, seats, plan).expect("written");
        seal(&mut backend, pair.load, pair.workspace, &fixture.context).expect("sealed");
        let row = &backend.residents().loads[&pair.load.0.raw];
        let shape = row.snapshot.shape;
        let priced = crate::plugin::planned_working_set(
            (mode, crate::encoder_int::Compute::of_load(None)),
            &shape,
            Some(crate::plugin::Manifested {
                manifest: &manifest,
                encoded: encoded.len() as u64,
                metadata: Some(&metadata),
            }),
            (u64::from(seats), positions),
            page,
        )
        .expect("the word's answer");
        assert_eq!(
            (priced.bytes, priced.budgeted),
            (row.workspace_reserved, row.workspace_reserved),
            "{mode:?}: the begin's workspace reservation"
        );
        assert_eq!(
            priced.device_weight_bytes,
            row.model_reserved - row.prepared_charge,
            "{mode:?}: the model charge the sealed load holds"
        );
        priced.admit().expect("a report the host admits");
        drop(backend);
    }
    host::reset();
}

/// **The ledger's figures before a begun load**: what it holds now less what the load's record says it reserved and backed
/// (so the fixture's own device holdings are not counted), and the page a retired load's acknowledgement keeps reserved.
fn before_the_load(backend: &CpuBackend, raw: u64) -> ((u64, u64), u64) {
    let row = &backend.residents().loads[&raw];
    let now = backend.resident_memory_observation();
    let ack = charge(
        std::mem::size_of::<crate::encoder_load::CpuResidentAck>() as u64,
        crate::placement::page_bytes(),
    )
    .expect("a charge");
    (
        (
            now.0 - row.model_reserved - row.workspace_reserved,
            now.1 - row.model_backed - row.workspace_backed,
        ),
        ack,
    )
}

/// **A Whisper model released before its workspace takes its planes with it, and the workspace then gives back the rest**:
/// on the seeded model with planes, the model's release gives back its backing (the weights, the copied vectors and the
/// planes) while the seats stay backed, and the workspace's release then returns the ledger to its figures before the load,
/// but for the retired load's acknowledgement page (reserved, never backed).
///
/// **Mutation caught:** the planes' charge left behind by the model's release, or given back twice.
#[test]
fn a_whisper_model_released_before_its_workspace_gives_every_byte_back() {
    let _lock = host::plugin_lock();
    host::reset();
    let (mut backend, fixture, pair, _) =
        written_of(&PLANED, WorkspacePolicyRepr::POOL_WHOLE, 0, 2, &[]).expect("written");
    let raw = pair.load.0.raw;
    let (start, ack) = before_the_load(&backend, raw);
    let model = seal(&mut backend, pair.load, pair.workspace, &fixture.context).expect("sealed");
    let (planes, seats) = {
        let row = &backend.residents().loads[&raw];
        (row.prepared_charge, row.workspace_backed)
    };
    assert!(planes > 0 && seats > 0);
    release(
        &mut backend,
        model.0.raw,
        &fixture.context,
        false,
        model.generation(),
    )
    .expect("the model released");
    let row = &backend.residents().loads[&raw];
    assert_eq!(
        row.model_backed, 0,
        "the model's backing, its planes included, went with it"
    );
    assert_eq!(
        backend.resident_memory_observation().1,
        start.1 + seats,
        "only the seats stay backed"
    );
    release(
        &mut backend,
        pair.workspace.0.raw,
        &fixture.context,
        true,
        pair.workspace.generation(),
    )
    .expect("the workspace released");
    assert!(backend.residents().retired.contains_key(&raw));
    assert_eq!(
        backend.resident_memory_observation(),
        (start.0 + ack, start.1),
        "the ledger is back where it stood before the load, less the acknowledgement's page"
    );
    drop(backend);
    host::reset();
}

/// **An aborted Whisper load gives its planes' promise back, written whole or poisoned**: a load written whole and aborted
/// before its seal, and a load whose seal was refused `INVALID` (nothing written: the refusal poisons it, giving its arena
/// back) and then aborted, each return the ledger to its figures before the load, but for the acknowledgement's page.
///
/// **Mutation caught:** the planes' promise kept outside the model's reservation (a retire that does not give it back), or
/// given back twice.
#[test]
fn an_aborted_or_poisoned_whisper_load_gives_its_planes_back() {
    let _lock = host::plugin_lock();
    for whole in [true, false] {
        host::reset();
        let (artifact, file) = artifact_of(&PLANED);
        let (mut backend, fixture, pair, _) = begun_artifact(
            &artifact,
            &file,
            (WorkspacePolicyRepr::POOL_WHOLE, 0, 2),
            &[],
            whole,
        )
        .expect("begun");
        let raw = pair.load.0.raw;
        let (start, ack) = before_the_load(&backend, raw);
        assert!(backend.residents().loads[&raw].prepared_charge > 0);
        if !whole {
            let refused = seal(&mut backend, pair.load, pair.workspace, &fixture.context)
                .expect_err("nothing written");
            assert_eq!(
                refused.status(),
                Status::INVALID,
                "an incomplete seal poisons"
            );
            assert_eq!(
                backend.residents().loads[&raw].arena_charge,
                0,
                "the poison gave the arena back"
            );
        }
        crate::encoder_load::abort(&mut backend, pair.load, pair.workspace, &fixture.context)
            .expect("aborted");
        assert_eq!(
            backend.resident_memory_observation(),
            (start.0 + ack, start.1),
            "written whole: {whole}"
        );
        drop(backend);
    }
    host::reset();
}

/// **Under one budget a seat acquired on a Whisper model with planes is a record of `P` beside them**: on the seeded model
/// with planes, with `P` two seats and a half, two seats are acquired (the workspace's reservation the id tables and the two
/// seats, the model's backing untouched by them), a third answers the exhausted `kv-blocks` pool, the seats encode and step,
/// a retired seat's record goes back, and both releases return the ledger to its figures before the load (the executable's
/// two buffers, the test's, aside).
///
/// **Mutation caught:** the planes counted in a seat's record (two seats no longer fit `P`) or in the workspace's fixed part.
#[test]
fn under_one_budget_a_seat_on_a_whisper_with_planes_is_a_record_of_p() {
    use tenta_device::plugin::repr::{
        PrecisionRoleRepr as Role, SeatAcquireRepr, precision_role as role,
    };
    let _lock = host::plugin_lock();
    host::reset();
    let page = crate::placement::page_bytes();
    let accounting = [Role::request(
        role::POOL_ACCOUNTING,
        Role::REQUIRED,
        Role::NATIVE,
        [1, 0, 0, 0],
    )];
    let (artifact, _) = artifact_of(&PLANED);
    let g = ManifestGeometry::of(&artifact.manifest).expect("a geometry");
    let seat = workspace_charge(&g, PLANED.text_context as u64, 1, page).expect("a seat");
    let planes = charge(encoder_plane_bytes(&g), page).expect("a charge");
    assert!(
        planes > seat / 2,
        "the planes would not fit beside two seats in P"
    );
    let ids = 4;
    let (backend, fixture, pair, vocabulary) = written_of(
        &PLANED,
        WorkspacePolicyRepr::POOL_ONE_BUDGET,
        2 * seat + seat / 2,
        ids,
        &accounting,
    )
    .expect("written");
    let raw = pair.load.0.raw;
    let tables = crate::whisper_resident::id_tables(u64::from(ids), page).expect("the tables");
    let mut backend = backend;
    let model = seal(&mut backend, pair.load, pair.workspace, &fixture.context).expect("sealed");
    let model_backed = backend.residents().loads[&raw].model_backed;
    let loaded = bound(backend, fixture, pair, model, vocabulary).expect("bound");
    // read once bound: the executable's two buffers are the test's, on both sides of the comparison
    let (start, ack) = before_the_load(&crate::executor::backend(), raw);
    let acquire = || {
        crate::seat_lifecycle::acquire(&mut crate::executor::backend(), &loaded.seat(0))
            .expect("acquire_seat answers")
    };
    for expected in 0..2 {
        let taken = acquire();
        assert_eq!(
            (taken.seat, taken.exhausted),
            (expected, SeatAcquireRepr::EXHAUSTED_NONE)
        );
    }
    let full = acquire();
    assert_eq!(
        (full.seat, full.exhausted),
        (SeatAcquireRepr::NO_SEAT, SeatAcquireRepr::EXHAUSTED_BLOCKS)
    );
    {
        let backend = crate::executor::backend();
        let row = &backend.residents().loads[&raw];
        assert_eq!(
            (row.workspace_reserved, row.workspace_backed),
            (tables + 2 * seat, 2 * seat),
            "the id tables and two seats' records, no plane"
        );
        assert_eq!(
            row.model_backed, model_backed,
            "the planes stay the model's"
        );
        assert_eq!(row.prepared_charge, planes);
    }
    assert_eq!(
        encode_features(loaded.executable, &loaded.seat(0), &window()).expect("encoded"),
        6
    );
    assert!(
        step(&loaded, 0, 0, &[1, 2], true)
            .expect("a step")
            .output_bytes_written
            > 0
    );
    crate::seat_lifecycle::retire(&mut crate::executor::backend(), &loaded.seat(1))
        .expect("retired");
    assert_eq!(
        crate::executor::backend().residents().loads[&raw].workspace_backed,
        seat,
        "a retired seat's record goes back"
    );
    {
        let mut backend = crate::executor::backend();
        backend
            .residents_mut()
            .executables
            .remove(&loaded.executable.0.raw);
        release(
            &mut backend,
            loaded.model.0.raw,
            &loaded.context,
            false,
            loaded.model.generation(),
        )
        .expect("the model released");
        release(
            &mut backend,
            loaded.workspace.0.raw,
            &loaded.context,
            true,
            loaded.workspace.generation(),
        )
        .expect("the workspace released");
        assert_eq!(
            backend.resident_memory_observation(),
            (start.0 + ack, start.1),
            "the ledger is back where it stood before the load"
        );
    }
    host::reset();
}

/// **The memory contract's C6 on a real Whisper release** (run by hand, ignored; `TF_WHISPER_GGML` names a whisper.cpp
/// `ggml-*.bin`, default the readiness copy of `ggml-base.bin`): the file is loaded through the real begin, write and seal
/// under one budget with `P` one seat's record; the planning word's parts (the id tables as `code`, nothing unattributed,
/// `weights_prepared` zero) beside the weights (the arena and the copied vectors) and the planes the model holds
/// (`weights_prepared`, named from the load) add to what the ledger holds exactly, gap 0; the planes' charge is the release
/// table's figure.
#[test]
#[ignore = "reads a Whisper GGML release (TF_WHISPER_GGML); seconds"]
fn a_real_whisper_releases_parts_are_what_its_ledger_holds_at_the_smallest_p() {
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let _lock = host::plugin_lock();
    host::reset();
    let page = crate::placement::page_bytes();
    let path = std::env::var_os("TF_WHISPER_GGML").map_or_else(
        || {
            std::path::PathBuf::from(tenta_test_models::path(
                "whisper-readiness-20261008/ggerganov__whisper.cpp/ggml-base.bin",
            ))
        },
        std::path::PathBuf::from,
    );
    let (artifact, file) =
        tenta_serving::whisper_artifact::artifact_from_path(&path).expect("a Whisper release");
    let g = ManifestGeometry::of(&artifact.manifest).expect("a geometry");
    let positions = artifact.metadata.shape.context as u64;
    let seat = workspace_charge(&g, positions, 1, page).expect("a seat");
    let ids = 4;
    let accounting = [Role::request(
        role::POOL_ACCOUNTING,
        Role::REQUIRED,
        Role::NATIVE,
        [1, 0, 0, 0],
    )];
    let (mut backend, fixture, pair, _) = written_artifact(
        &artifact,
        &file,
        WorkspacePolicyRepr::POOL_ONE_BUDGET,
        seat,
        ids,
        &accounting,
    )
    .expect("written");
    let raw = pair.load.0.raw;
    seal(&mut backend, pair.load, pair.workspace, &fixture.context).expect("sealed");
    let row = &backend.residents().loads[&raw];
    let shape = row.snapshot.shape;
    let planned = one_budget_working_set(&shape, u64::from(ids), positions, page)
        .expect("a release's shape")
        .expect("a figure");
    let weights = charge(
        row.manifest
            .spans
            .iter()
            .find(|span| span.ordinal == 0)
            .expect("span 0")
            .length,
        page,
    )
    .expect("a charge")
        + charge(
            row.whisper.as_ref().expect("a Whisper").copied_bytes(),
            page,
        )
        .expect("a charge");
    let release = release_geometry(&shape).expect("a release");
    assert_eq!(
        row.prepared_charge,
        charge(encoder_plane_bytes(&release), page).expect("a charge"),
        "the planes the model holds are the release table's figure"
    );
    assert_eq!(row.workspace_backed, 0, "no seat made at the seal (C2.2)");
    println!(
        "tenta-cpu whisper {} model_reserved={} model_backed={} workspace_reserved={} planes={}",
        path.display(),
        row.model_reserved,
        row.model_backed,
        row.workspace_reserved,
        row.prepared_charge
    );
    crate::working_set_parts_tests::hold_the_parts_to_the_ledger(
        &format!("whisper {}", path.display()),
        weights,
        &planned,
        crate::working_set_parts_tests::Named {
            code: crate::whisper_resident::id_tables(u64::from(ids), page).expect("the tables"),
            weights_prepared: row.prepared_charge,
            ..crate::working_set_parts_tests::Named::default()
        },
        row.model_backed + row.workspace_reserved,
    );
    drop(backend);
    host::reset();
}

/// **The begin promises the bytes the seal backs for the 8-bit encoder planes** (owner decision of 2026-11-06): the base model's geometry (80 mel bins, 512 state, 6 audio layers) gives the
/// 20,889,600 bytes the real model's planes measured (`the_integer_encoder_against_the_exact_encoder_and_the_hf_oracle`), a model whose state is not whole 256-column steps (tiny's 384)
/// quantises only the layers that are (its MLP down projection of 1,536 columns), and a state of whole steps quantises them all.
///
/// **Mutation caught:** a plane counted that the seal does not build (the seal then backs less than promised: harmless) or one built that the begin does not promise (the seal is refused
/// for exceeding its reservation).
#[test]
fn the_encoders_8_bit_planes_are_promised_as_the_seal_builds_them() {
    use crate::whisper_resident::{ManifestGeometry, encoder_plane_bytes};
    let geometry = |state: u64, layers: u64| ManifestGeometry {
        mel_bins: 80,
        audio_context: 1_500,
        audio_state: state,
        audio_layers: layers,
        text_context: 448,
        text_state: state,
        text_layers: layers,
        vocabulary: 51_865,
    };
    assert_eq!(encoder_plane_bytes(&geometry(512, 6)), 20_889_600);
    // tiny: 384 state, 4 layers: only the down projection (384 rows of 1,536 columns = 6 steps) is whole steps
    assert_eq!(encoder_plane_bytes(&geometry(384, 4)), 4 * 384 * 6 * 272);
    // large-v3: 1,280 state, 32 layers: every layer
    let large = 1_280_u64 * (3 * 1_280 / 256) * 272
        + 32 * (4 * 1_280 * (1_280 / 256) * 272
            + 4 * 1_280 * (1_280 / 256) * 272
            + 1_280 * (4 * 1_280 / 256) * 272);
    assert_eq!(encoder_plane_bytes(&geometry(1_280, 32)), large);
}

/// **Under one budget a speech seat is a record of `P`** (ABI 50, the memory plan's A15): a
/// one-budget load that set no plan is not sealed and a plain load that names the one-budget
/// accounting is refused at its plan, both `INVALID`; a one-budget load makes no seat at the seal
/// (its begin reserves the id tables, no seat: C2.2; the encoder's planes, none on this small model, are the model's); with
/// `P` two seats and a half, two seats
/// are acquired and a third answers the exhausted `kv-blocks` pool with nothing taken; a word on a
/// seat `P` cannot hold is `BUSY` with nothing made; a seat holding a cross region is not retired;
/// a retired seat's record comes back and the next word's implicit acquire takes it; the seats
/// encode and step, the ledger's cache is the live seats', and the effective plan names the role.
///
/// **Mutation caught:** the seal still making every id's seat, the record check dropped, the
/// implicit acquire skipped under one budget (the word answers `BUSY` for a seat `P` holds), or
/// the ledger's cache counted over the ids.
#[test]
#[allow(clippy::too_many_lines)]
fn under_one_budget_speech_seats_are_records_of_p() {
    use tenta_device::plugin::repr::{
        PrecisionRoleRepr as Role, SeatAcquireRepr, precision_role as role,
    };
    let _lock = host::plugin_lock();
    host::reset();
    let accounting = [Role::request(
        role::POOL_ACCOUNTING,
        Role::REQUIRED,
        Role::NATIVE,
        [1, 0, 0, 0],
    )];
    let refused = |result: Result<Loaded, CpuResidentError>| match result {
        Ok(_) => panic!("a load whose accounting is not its workspace's"),
        Err(refusal) => refusal.status(),
    };
    assert_eq!(
        refused(load_with(
            WorkspacePolicyRepr::POOL_ONE_BUDGET,
            1 << 40,
            4,
            &[]
        )),
        Status::INVALID,
        "a one-budget load that set no plan"
    );
    host::reset();
    assert_eq!(
        refused(load_with(
            WorkspacePolicyRepr::POOL_WHOLE,
            0,
            2,
            &accounting
        )),
        Status::INVALID,
        "a plain load that names the accounting"
    );
    host::reset();
    let loaded = load_with(
        WorkspacePolicyRepr::POOL_ONE_BUDGET,
        1 << 40,
        4,
        &accounting,
    )
    .expect("sealed under one budget");
    let raw = *crate::executor::backend()
        .residents()
        .models
        .get(&loaded.model.0.raw)
        .expect("the load");
    let (seat, planes, tables) = {
        let backend = crate::executor::backend();
        let row = &backend.residents().loads[&raw];
        assert!(
            row.speech_seats.iter().all(Option::is_none),
            "no seat at the seal"
        );
        let seat = seat_charges(row).expect("a seat's record");
        let tables = crate::whisper_resident::id_tables(
            u64::from(row.policy.seats),
            crate::placement::page_bytes(),
        )
        .expect("the id tables");
        assert_eq!(
            row.workspace_reserved, tables,
            "the id tables, no seat (C2.2) and no plane (the model's, C1.1)"
        );
        (seat, row.prepared_charge, tables)
    };
    // the small model's state is not whole 256-column steps: it builds no plane
    assert_eq!(planes, 0);
    assert!(seat > 0);
    crate::executor::backend()
        .residents_mut()
        .loads
        .get_mut(&raw)
        .expect("the load")
        .policy
        .pool_value = 2 * seat + seat / 2;
    // the device's budget is joined again under the new `P`, as a begin under it would join it
    crate::seat_lifecycle::rejoin_device_budget(&mut crate::executor::backend(), raw);
    let figures = || {
        let backend = crate::executor::backend();
        let row = &backend.residents().loads[&raw];
        (
            row.workspace_reserved,
            row.workspace_backed,
            backend.resident_memory_observation(),
            row.acquired.iter().filter(|live| **live).count(),
            row.speech_seats
                .iter()
                .filter(|made| made.is_some())
                .count(),
        )
    };
    let acquire = || {
        crate::seat_lifecycle::acquire(&mut crate::executor::backend(), &loaded.seat(0))
            .expect("acquire_seat answers")
    };
    let seal_backed = figures().1;
    for expected in 0..2 {
        let taken = acquire();
        assert_eq!(
            (taken.seat, taken.exhausted),
            (expected, SeatAcquireRepr::EXHAUSTED_NONE)
        );
    }
    let before = figures();
    assert_eq!(
        (before.0, before.1),
        (tables + 2 * seat, seal_backed + 2 * seat)
    );
    assert_eq!((before.3, before.4), (2, 2));
    let full = acquire();
    assert_eq!(
        (full.seat, full.exhausted),
        (SeatAcquireRepr::NO_SEAT, SeatAcquireRepr::EXHAUSTED_BLOCKS)
    );
    assert_eq!(figures(), before, "a record P cannot hold takes nothing");
    // release, truncation and drop_cross on a seat nobody acquired change nothing, even with P full:
    // they acquire no seat (only the words that compute do)
    {
        let mut backend = crate::executor::backend();
        assert_eq!(
            clear(&mut backend, &loaded.seat(3), GroupFunction::ReleaseSeat, 0).expect("released"),
            0
        );
        assert_eq!(
            clear(
                &mut backend,
                &loaded.seat(3),
                GroupFunction::TruncateSeat,
                0
            )
            .expect("cut"),
            0
        );
        assert_eq!(
            clear(
                &mut backend,
                &loaded.seat(3),
                GroupFunction::TruncateSeat,
                4
            )
            .expect_err("no positions")
            .status(),
            Status::INVALID
        );
        drop_cross(&mut backend, &loaded.seat(3)).expect("nothing to drop");
    }
    assert_eq!(
        figures(),
        before,
        "no seat acquired by a word that holds nothing"
    );
    // a word on a seat P cannot hold is BUSY with nothing made
    let busy = encode_features(loaded.executable, &loaded.seat(3), &window())
        .expect_err("no record for the seat");
    assert_eq!(busy.status(), Status::BUSY);
    assert_eq!(figures(), before);
    // the seats encode and step
    assert_eq!(
        encode_features(loaded.executable, &loaded.seat(0), &window()).expect("encoded"),
        6
    );
    assert!(
        step(&loaded, 0, 0, &[1, 2], true)
            .expect("a step")
            .output_bytes_written
            > 0
    );
    let ledger = crate::encoder_runtime::ledger(&crate::executor::backend(), &loaded.seat(0))
        .expect("the ledger");
    assert_eq!(ledger.cache + ledger.working, figures().1);
    // a seat holding a cross region is not given back; one holding nothing is, and its record returns
    assert_eq!(
        crate::seat_lifecycle::retire(&mut crate::executor::backend(), &loaded.seat(0))
            .expect_err("a seat in use")
            .status(),
        Status::BUSY
    );
    crate::seat_lifecycle::retire(&mut crate::executor::backend(), &loaded.seat(1))
        .expect("retired");
    assert_eq!(figures().1, seal_backed + seat);
    assert_eq!(
        encode_features(loaded.executable, &loaded.seat(3), &window())
            .expect("implicitly acquired"),
        6
    );
    assert_eq!((figures().3, figures().4), (2, 2));
    let effective =
        crate::encoder_load::get_precision_plan(&crate::executor::backend(), &loaded.seat(0))
            .expect("the effective plan");
    assert!(
        effective
            .iter()
            .any(|entry| entry.role == role::POOL_ACCOUNTING && entry.parameters == [1, 0, 0, 0]),
        "{effective:?}"
    );
    host::reset();
}

/// **A model's `@budget` caps its one-budget speech load through the real begin, plan and seal** (ABI 52): under a `P` of
/// a terabyte, a plan whose cap is a page short of one seat's record (`one_seat_record` read before the seal, from the
/// manifest and the window) is refused `UNSUPPORTED` by name at `set_precision_plan`; a plan capping the account at two
/// seats and a half seals, the seal puts the cap on the account (its reach is the cap in whole pages, not `P`), the
/// effective plan echoes `[1, cap, 0, 0]`, the record read before the seal is the one a made seat draws, and two seats are
/// acquired while the third answers the exhausted `kv-blocks` pool with nothing taken, `P` holding terabytes more.
///
/// **Mutation caught:** the plan's check deleted (the short plan is taken), or the seal's `cap_account` deleted (the
/// account's reach is `P` and the third seat is made).
#[test]
fn a_models_budget_caps_a_one_budget_speech_load_through_its_plan_and_seal() {
    use tenta_device::plugin::repr::{
        PrecisionRoleRepr as Role, SeatAcquireRepr, precision_role as role,
    };
    let _lock = host::plugin_lock();
    let accounting = |cap: u64| {
        [Role::request(
            role::POOL_ACCOUNTING,
            Role::REQUIRED,
            Role::NATIVE,
            [1, cap, 0, 0],
        )]
    };
    let p = 1_u64 << 40;
    let page = crate::placement::page_bytes();
    // one seat's record, as an uncapped load's made seat draws it
    host::reset();
    let seat = {
        let loaded = load_with(WorkspacePolicyRepr::POOL_ONE_BUDGET, p, 4, &accounting(0))
            .expect("sealed uncapped");
        let backend = crate::executor::backend();
        let row = &backend.residents().loads[&backend.residents().models[&loaded.model.0.raw]];
        seat_charges(row).expect("a seat's record")
    };
    assert!(seat > page);
    host::reset();
    let short = match written(
        WorkspacePolicyRepr::POOL_ONE_BUDGET,
        p,
        4,
        &accounting(seat - page),
    ) {
        Ok(_) => panic!("a cap short of one seat's record taken by the plan"),
        Err(refusal) => refusal,
    };
    assert_eq!(short.status(), Status::UNSUPPORTED, "{}", short.reason);
    assert!(short.reason.contains("@budget"), "{}", short.reason);
    host::reset();
    let cap = 2 * seat + seat / 2;
    let loaded = load_with(WorkspacePolicyRepr::POOL_ONE_BUDGET, p, 4, &accounting(cap))
        .expect("sealed under its cap");
    let raw = crate::executor::backend().residents().models[&loaded.model.0.raw];
    let mapped = || {
        let backend = crate::executor::backend();
        let row = &backend.residents().loads[&raw];
        let account = row.budget_account.as_ref().expect("an account");
        (
            account.own_mapped(),
            account.reach(),
            row.speech_seats
                .iter()
                .filter(|made| made.is_some())
                .count(),
        )
    };
    {
        let backend = crate::executor::backend();
        let row = &backend.residents().loads[&raw];
        assert_eq!(
            row.one_seat_record().expect("the record"),
            seat,
            "the record read before the seal is the one a made seat draws"
        );
        let plan = crate::encoder_load::get_precision_plan(&backend, &loaded.seat(0))
            .expect("the effective plan");
        let entry = plan
            .iter()
            .find(|entry| entry.role == role::POOL_ACCOUNTING)
            .expect("the accounting");
        assert_eq!(entry.parameters, [1, cap, 0, 0], "the cap echoed");
    }
    assert_eq!(mapped().1, cap / page * page, "the seal capped the account");
    let acquire = || {
        crate::seat_lifecycle::acquire(&mut crate::executor::backend(), &loaded.seat(0))
            .expect("acquire_seat answers")
    };
    for expected in 0..2 {
        let taken = acquire();
        assert_eq!(
            (taken.seat, taken.exhausted),
            (expected, SeatAcquireRepr::EXHAUSTED_NONE)
        );
    }
    let before = mapped();
    assert_eq!((before.0, before.2), (2 * seat, 2));
    let past = acquire();
    assert_eq!(
        (past.seat, past.exhausted),
        (SeatAcquireRepr::NO_SEAT, SeatAcquireRepr::EXHAUSTED_BLOCKS),
        "the third record passes the cap"
    );
    assert_eq!(mapped(), before, "nothing taken");
    host::reset();
}

/// **Under `pool-accounting` the planning word answers what a Whisper release's one-budget begin
/// reserves** (ABI 50): for every row of the release table, the shape the host produces from the
/// speech block (`SpeechMetadata::model_shape`) names the release, and the planning figure (the
/// id-bound tables, no seat) equals what `begin_workspace` reserves for the workspace from a manifest of that geometry under
/// `POOL_ONE_BUDGET`; a shape that is no release (the seeded test model) is not priced here. **Its parts** (ABI 51, the
/// memory contract's C6): the id-bound tables are `code`, the whole working set; the encoder's 8-bit planes are no part of it
/// but the model's (C1.1, the begin's third figure, the line's `weights_prepared`, which the planning word answers zero), and
/// the parts and the planes add to what the begin holds with `P` at the seat alone, gap 0, nothing unattributed. The room is
/// held to the model, its planes and one seat together: a page less is refused `BUSY`.
///
/// **Mutation caught:** a table row whose mel bins or layer split differs from the release (the
/// planes or the cross region move), a planning figure that counts the ids, a part dropped or
/// inflated, the planes back in the workspace or the planning figure, or the room checked without them.
/// (`the_encoders_8_bit_planes_are_promised_as_the_seal_builds_them` holds the planes' figure to what the seal builds.)
#[test]
fn a_whisper_releases_planning_figure_is_what_its_one_budget_begin_reserves() {
    let _lock = host::plugin_lock();
    host::reset();
    let fixture = crate::encoder_load::tests::fixture(&mut crate::executor::backend());
    let page = crate::placement::page_bytes();
    let shape_of = |speech: &SpeechMetadata| {
        let shape = speech.model_shape().expect("a speech shape");
        ModelShapeRepr {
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
        }
    };
    let template = fixture.manifest.tensors[0].clone();
    let tensor =
        |name: String, dimensions: Vec<u64>| tenta_execution_artifact::ManifestTensorDescriptor {
            name,
            dimensions,
            ..template.clone()
        };
    for (state, heads, layers, vocabulary, mel_bins, audio_layers) in WHISPER_RELEASES {
        let text_layers = layers - audio_layers;
        let width = |value: u64| u32::try_from(value).expect("a width");
        let speech = SpeechMetadata {
            mel_bins: width(mel_bins),
            audio_context: 1_500,
            audio_state: width(state),
            audio_heads: width(heads),
            audio_layers: width(audio_layers),
            text_context: 448,
            text_state: width(state),
            text_heads: width(heads),
            text_layers: width(text_layers),
            vocabulary: width(vocabulary),
            weight_form: WEIGHT_FORM_FP16,
            vocabulary_entries: Vec::new(),
        };
        let shape = shape_of(&speech);
        let geometry = release_geometry(&shape).expect("a release's shape names it");
        // a manifest of the release's geometry, as `ManifestGeometry::of` reads one
        let mut tensors = vec![
            tensor("encoder.positional_embedding".into(), vec![state, 1_500]),
            tensor("decoder.positional_embedding".into(), vec![state, 448]),
            tensor(
                "decoder.token_embedding.weight".into(),
                vec![state, vocabulary],
            ),
            tensor("encoder.conv1.weight".into(), vec![3, mel_bins, state]),
        ];
        tensors.extend((0..audio_layers).map(|layer| {
            tensor(
                format!("encoder.blocks.{layer}.attn_ln.weight"),
                vec![state],
            )
        }));
        tensors.extend((0..text_layers).map(|layer| {
            tensor(
                format!("decoder.blocks.{layer}.attn_ln.weight"),
                vec![state],
            )
        }));
        let manifest = ExecutionManifest {
            tensors,
            ..fixture.manifest.clone()
        };
        assert_eq!(
            ManifestGeometry::of(&manifest).expect("a geometry"),
            geometry
        );
        let snapshot = ModelSnapshotRepr {
            shape,
            ..fixture.snapshot
        };
        for seats in [1, 32] {
            let planned = one_budget_working_set(&shape, u64::from(seats), 448, page)
                .expect("a release")
                .expect("a figure");
            let policy = WorkspacePolicyRepr {
                seats,
                selected_context: 448,
                pool_kind: WorkspacePolicyRepr::POOL_ONE_BUDGET,
                pool_value: 1 << 40,
                ..fixture.policy
            };
            let (_, reserved, planes) =
                begin_workspace(&manifest, &snapshot, &policy, 0, u64::MAX, page)
                    .expect("a one-budget begin");
            assert_eq!(planned.bytes, reserved, "{state} x {layers}, {seats} ids");
            assert_eq!(
                planes,
                crate::memory_budget::charge(encoder_plane_bytes(&geometry), page)
                    .expect("a charge"),
                "the model's charge for its planes, page charged as the seal backs them"
            );
            // `P` itself must hold one seat's record, the seat alone (the planes are the model's, never a record of `P`):
            // a page short of it is refused by name
            let seat =
                crate::whisper_resident::workspace_charge(&geometry, 448, 1, page).expect("a seat");
            let tables =
                crate::whisper_resident::id_tables(u64::from(seats), page).expect("the tables");
            // the room holds the model (none here), its planes and one seat with the tables: a page less is refused
            let within = |room: u64| begin_workspace(&manifest, &snapshot, &policy, 0, room, page);
            assert_eq!(
                within(planes + seat + tables - page)
                    .expect_err("a room a page short")
                    .status(),
                Status::BUSY,
                "the planes are charged before any seat"
            );
            assert!(within(planes + seat + tables).is_ok());
            let short = |pool_value: u64| {
                begin_workspace(
                    &manifest,
                    &snapshot,
                    &WorkspacePolicyRepr {
                        pool_value,
                        ..policy
                    },
                    0,
                    u64::MAX,
                    page,
                )
            };
            let refused = short(seat - page).expect_err("P a page short");
            assert_eq!(refused.status(), Status::UNSUPPORTED);
            assert!(
                short(seat).is_ok(),
                "P of the seat alone, the planes beside it"
            );
            planned.admit().expect("a report the host admits");
            assert_eq!(planned.host_held_bytes, 0);
            // **the memory contract's C6** (ABI 51): at the smallest `P` (the seat alone) the begin holds the id-bound
            // tables, `code`, for the workspace, and the encoder's 8-bit planes with the model, a second layout of its
            // weights (`weights_prepared`), and nothing else (the model's weights are 0 in this begin)
            let (_, workspace, held_planes) = short(seat).expect("the smallest P");
            crate::working_set_parts_tests::hold_the_parts_to_the_ledger(
                &format!("whisper state={state} layers={layers} ids={seats}"),
                0,
                &planned,
                crate::working_set_parts_tests::Named {
                    code: tables,
                    weights_prepared: planes,
                    ..crate::working_set_parts_tests::Named::default()
                },
                workspace + held_planes,
            );
        }
        // no seat priced (C2.2): from one id to 1,024 the answer grows by exactly the id-bound tables
        let at = |ids: u64| {
            one_budget_working_set(&shape, ids, 448, page)
                .expect("a release")
                .expect("a figure")
                .bytes
        };
        let tables = |ids: u64| crate::whisper_resident::id_tables(ids, page).expect("the tables");
        assert!(
            one_budget_working_set(&shape, 0, 448, page)
                .expect("a release")
                .is_err(),
            "no ids is no working set"
        );
        assert_eq!(
            at(1024) - at(1),
            tables(1024) - tables(1),
            "{state} x {layers}"
        );
    }
    // the seeded test model is no release: the planning word does not price it here
    let (artifact, _) = small_artifact();
    let seeded = &artifact.metadata.shape;
    let mut shape = shape_of(&SpeechMetadata {
        mel_bins: SMALL.mel_bins as u32,
        audio_context: SMALL.audio_context as u32,
        audio_state: SMALL.audio_state as u32,
        audio_heads: SMALL.audio_heads as u32,
        audio_layers: SMALL.audio_layers as u32,
        text_context: SMALL.text_context as u32,
        text_state: SMALL.text_state as u32,
        text_heads: SMALL.text_heads as u32,
        text_layers: SMALL.text_layers as u32,
        vocabulary: SMALL.vocabulary as u32,
        weight_form: WEIGHT_FORM_FP16,
        vocabulary_entries: Vec::new(),
    });
    assert_eq!(shape.layers, seeded.layers as u64);
    assert!(release_geometry(&shape).is_none());
    // and a release's shape with a rotary is no Whisper
    shape = shape_of(&SpeechMetadata {
        mel_bins: 80,
        audio_context: 1_500,
        audio_state: 512,
        audio_heads: 8,
        audio_layers: 6,
        text_context: 448,
        text_state: 512,
        text_heads: 8,
        text_layers: 6,
        vocabulary: 51_865,
        weight_form: WEIGHT_FORM_FP16,
        vocabulary_entries: Vec::new(),
    });
    assert!(release_geometry(&shape).is_some());
    shape.rotary_dim = 64;
    assert!(release_geometry(&shape).is_none());
    host::reset();
}

/// **The release table is the GGML files' own hyperparameters** (run by hand, ignored): every
/// `ggml-*.bin` in `TF_WHISPER_GGML_DIR` (a directory of whisper.cpp model files) has a header of
/// `n_vocab, n_audio_ctx, n_audio_state, n_audio_head, n_audio_layer, n_text_ctx, n_text_state,
/// n_text_head, n_text_layer, n_mels` after the `ggml` magic, and the row the shape names is exactly
/// that geometry.
#[test]
#[ignore = "reads the whisper.cpp GGML files in TF_WHISPER_GGML_DIR"]
fn the_whisper_release_table_is_the_ggml_files_hyperparameters() {
    let directory = std::env::var_os("TF_WHISPER_GGML_DIR").expect("TF_WHISPER_GGML_DIR");
    let mut read = 0;
    for entry in std::fs::read_dir(directory).expect("the directory") {
        let path = entry.expect("an entry").path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !(name.starts_with("ggml-") && name.ends_with(".bin")) {
            continue;
        }
        let mut header = [0_u8; 44];
        std::io::Read::read_exact(
            &mut std::fs::File::open(&path).expect("the file"),
            &mut header,
        )
        .expect("a header");
        let word = |index: usize| {
            u64::from(u32::from_le_bytes(
                header[4 * index..4 * index + 4].try_into().expect("a word"),
            ))
        };
        assert_eq!(word(0), 0x6767_6d6c, "{name}: the ggml magic");
        let file = ManifestGeometry {
            vocabulary: word(1),
            audio_context: word(2),
            audio_state: word(3),
            audio_layers: word(5),
            text_context: word(6),
            text_state: word(7),
            text_layers: word(9),
            mel_bins: word(10),
        };
        let heads = word(8);
        let shape = ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: file.audio_layers + file.text_layers,
            hidden: file.text_state,
            feed_forward: 4 * file.text_state,
            query_heads: heads,
            kv_heads: heads,
            head_dim: file.text_state / heads,
            kv_elements: file.text_state,
            rotary_dim: 0,
            rope_base_bits: 0,
            epsilon_bits: WHISPER_EPSILON_BITS,
            context: file.text_context,
            vocabulary: file.vocabulary,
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
        };
        assert_eq!(release_geometry(&shape), Some(file), "{name}");
        println!("whisper-release {name} {file:?}");
        read += 1;
    }
    assert!(read > 0, "no ggml file read");
}

/// **Under a shared budget an idle speech seat gives its record back and is made again at its next word
/// with the same bits** (ABI 50, A12): a Whisper workspace alone makes its seats at `acquire_seat`, each
/// a record of `P` (C2.2); a second one-budget workspace's begin shares the device's budget and its sweep
/// gives an empty seat back, keeping the workspace's last one mapped (hysteresis); ids are then handed out alone and made by `encode_features`; a released seat (its
/// region and positions dropped, its promise zero) and one whose region `drop_cross` dropped after a cut
/// to nothing give their records back and stay acquired; the next `encode_features` and step make them
/// again and answer the same logits, bit for bit.
///
/// **Mutation caught:** a speech seat never trimmed (its record kept), the trim's emptiness check that
/// ignores the cross region, or a word that does not make a trimmed speech seat again.
#[test]
#[allow(clippy::too_many_lines)]
fn under_a_shared_budget_an_idle_speech_seat_gives_its_record_back_and_is_made_again() {
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let _lock = host::plugin_lock();
    host::reset();
    let accounting = [Role::request(
        role::POOL_ACCOUNTING,
        Role::REQUIRED,
        Role::NATIVE,
        [1, 0, 0, 0],
    )];
    let p = 1_u64 << 40;
    let first = load_with(WorkspacePolicyRepr::POOL_ONE_BUDGET, p, 4, &accounting)
        .expect("the first Whisper workspace");
    let figures = |loaded: &Loaded| {
        let backend = crate::executor::backend();
        let load = backend.residents().models[&loaded.model.0.raw];
        let row = &backend.residents().loads[&load];
        let account = row.budget_account.as_ref().expect("an account");
        (
            account.own_mapped(),
            account.shared(),
            // a spare record is a whole seat kept made (ADR-0069 step 4)
            row.speech_seats
                .iter()
                .filter(|made| made.is_some())
                .count()
                + row.spare_seats.len(),
            row.acquired.iter().filter(|live| **live).count(),
        )
    };
    let seat = {
        let backend = crate::executor::backend();
        let load = backend.residents().models[&first.model.0.raw];
        seat_charges(&backend.residents().loads[&load]).expect("a seat's record")
    };
    let acquire = |loaded: &Loaded| {
        crate::seat_lifecycle::acquire(&mut crate::executor::backend(), &loaded.seat(0))
            .expect("acquire_seat answers")
            .seat
    };
    let logits = |slot: u32| -> Vec<u8> {
        assert_eq!(
            encode_features(first.executable, &first.seat(slot), &window()).expect("encoded"),
            6
        );
        step(&first, slot, 0, &[1, 2], true).expect("a step");
        let mut row = vec![0_u8; SMALL.vocabulary * 4];
        crate::executor::backend()
            .copy_to_host(first.device, first.output, 0, &mut row)
            .expect("the logits");
        row
    };
    let release = |slot: u32| {
        clear(
            &mut crate::executor::backend(),
            &first.seat(slot),
            GroupFunction::ReleaseSeat,
            0,
        )
        .expect("released");
    };
    // alone: two seats made at acquire_seat, two records (every seat one, C2.2); a seat made at acquire answers `fresh`
    assert_eq!((acquire(&first), acquire(&first)), (0, 1));
    assert_eq!(figures(&first), (2 * seat, false, 2, 2));
    let fresh = logits(0);
    release(0);
    assert_eq!(
        figures(&first),
        (2 * seat, false, 2, 2),
        "alone, a released seat stays"
    );
    // a second workspace joins under the same `P`: its sweep gives seat 0 back and keeps the workspace's last (hysteresis)
    let _second = load_with(WorkspacePolicyRepr::POOL_ONE_BUDGET, p, 4, &accounting)
        .expect("the second Whisper workspace");
    assert_eq!(
        figures(&first),
        (seat, true, 1, 2),
        "the sweep gave seat 0 back, its id kept, and kept seat 1"
    );
    // a seat whose record went back is made again at its next word, with the bits of a seat made at acquire: from the
    // workspace's one spare record, moved and zeroed (ADR-0069 step 4; before, a second record was made beside seat 1,
    // `(2 * seat, true, 2, 2)`)
    assert_eq!(logits(0), fresh, "made again with the same bits");
    assert_eq!(figures(&first), (seat, true, 1, 2), "the spare taken");
    // a released seat gives its record back as the spare and keeps its id
    release(0);
    assert_eq!(
        figures(&first),
        (seat, true, 1, 2),
        "the released seat's record back"
    );
    assert_eq!(logits(0), fresh, "made again with the same bits");
    // a cut to nothing keeps the region, so the seat stays; dropping the region gives the record back
    clear(
        &mut crate::executor::backend(),
        &first.seat(0),
        GroupFunction::TruncateSeat,
        0,
    )
    .expect("cut");
    // (before: `2 * seat`, seat 1 kept beside it)
    assert_eq!(figures(&first).0, seat, "the cross region is held");
    drop_cross(&mut crate::executor::backend(), &first.seat(0)).expect("dropped");
    assert_eq!(
        figures(&first),
        (seat, true, 1, 2),
        "nothing held: the record back"
    );
    assert_eq!(logits(0), fresh, "made again with the same bits");
    host::reset();
}

/// Tests: two Whisper workspaces under one `P` on the device, sharing its budget; the first answered.
fn two_whisper_workspaces(p: u64) -> Loaded {
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let accounting = [Role::request(
        role::POOL_ACCOUNTING,
        Role::REQUIRED,
        Role::NATIVE,
        [1, 0, 0, 0],
    )];
    let first = load_with(WorkspacePolicyRepr::POOL_ONE_BUDGET, p, 4, &accounting)
        .expect("the first Whisper workspace");
    load_with(WorkspacePolicyRepr::POOL_ONE_BUDGET, p, 4, &accounting)
        .expect("the second Whisper workspace");
    first
}

/// Tests: `(made seats, own mapped, P_effective, device mapped, acquired)` of `loaded`'s workspace.
fn speech_figures(loaded: &Loaded) -> (usize, u64, u64, u64, usize) {
    let backend = crate::executor::backend();
    let load = backend.residents().models[&loaded.model.0.raw];
    let row = &backend.residents().loads[&load];
    let account = row.budget_account.as_ref().expect("an account");
    (
        // a spare record is a whole seat kept made (ADR-0069 step 4)
        row.speech_seats
            .iter()
            .filter(|made| made.is_some())
            .count()
            + row.spare_seats.len(),
        account.own_mapped(),
        account.p_effective(),
        account.device_mapped(),
        row.acquired.iter().filter(|live| **live).count(),
    )
}

/// Tests: an id of `loaded` acquired (alone, under a shared budget).
fn acquire_id(loaded: &Loaded) -> u32 {
    crate::seat_lifecycle::acquire(&mut crate::executor::backend(), &loaded.seat(0))
        .expect("acquire_seat answers")
        .seat
}

/// **A Whisper seat the CPU cannot allocate shrinks the device's budget to its physical room, and a promise
/// recovers it** (ABI 50, A12; one measured ledger since the ADR-0016 amendment of 2026-11-17): `P` covers the
/// whole device, so a seat whose allocation finds no memory shrinks `P_effective` to exactly the device's mapped
/// bytes plus its physical room (8 GiB here, less the ledger's unbacked promises), and once the room is back the
/// next promise (`hold_promise`) recovers the whole of `P` before anything else asks.
///
/// **Mutation caught:** the device figure bounded by anything but the physical room (a class ledger's bound past
/// the maps), or no recovery in `hold_promise`.
#[test]
fn a_whisper_seat_the_cpu_cannot_allocate_shrinks_the_whole_device_budget_and_a_promise_recovers_it()
 {
    let _lock = host::plugin_lock();
    host::reset();
    let p = 1_u64 << 40;
    let first = two_whisper_workspaces(p);
    for expected in 0..3 {
        assert_eq!(acquire_id(&first), expected);
    }
    assert_eq!(
        encode_features(first.executable, &first.seat(0), &window()).expect("encoded"),
        6
    );
    let room = 8_u64 << 30;
    let taken = speech_figures(&first);
    // the unbacked promises are the loads' own reservations alone here (no promise reserves anything)
    let unbacked = crate::executor::backend().promised_memory();
    crate::executor::backend().set_physical_room_for_test(Some(Some(room)));
    let fault = crate::seat_lifecycle::tests_fault::fail_at_allocation(1);
    let refused = encode_features(first.executable, &first.seat(1), &window())
        .expect_err("no memory for the seat");
    drop(fault);
    assert_eq!(refused.status(), Status::BUSY);
    let (made, own, effective, mapped, _) = speech_figures(&first);
    assert_eq!(
        (made, own),
        (taken.0, taken.1),
        "nothing taken (seat 0's record alone)"
    );
    let page = crate::placement::page_bytes();
    let free = (room - unbacked) / page * page;
    assert_eq!(
        effective,
        mapped + free,
        "the whole device's figure, its physical room"
    );
    // the room is back: the next promise recovers the budget first
    crate::executor::backend().set_physical_room_for_test(Some(Some(1 << 50)));
    {
        let mut backend = crate::executor::backend();
        crate::encoder_runtime::reserve(&mut backend, &first.seat(2), 4).expect("a promise");
    }
    assert_eq!(
        speech_figures(&first).2,
        p,
        "P_effective back at the promise"
    );
    crate::executor::backend().set_physical_room_for_test(None);
    host::reset();
}

/// **A step on a Whisper seat whose record went back, with no region written, takes nothing** (ABI 50, A12):
/// the seat is made for the step, the step is refused `INVALID` (no cross region), and the seat is given
/// back again, nothing held or mapped.
///
/// **Mutation caught:** a seat made for a refused word kept (its record held).
#[test]
fn a_step_on_a_trimmed_whisper_seat_with_no_region_takes_nothing() {
    let _lock = host::plugin_lock();
    host::reset();
    let first = two_whisper_workspaces(1 << 40);
    for expected in 0..2 {
        assert_eq!(acquire_id(&first), expected);
    }
    assert_eq!(
        encode_features(first.executable, &first.seat(0), &window()).expect("encoded"),
        6
    );
    let before = speech_figures(&first);
    assert_eq!(before.0, 1);
    assert!(before.1 > 0, "seat 0 is a record (C2.2)");
    let refused = step(&first, 1, 0, &[1, 2], true).expect_err("no region to attend to");
    assert_eq!(refused.status(), Status::INVALID);
    // the seat made for the refused word holds nothing: its record is the workspace's one spare (ADR-0069 step 4;
    // before, it was given back at once and the figures stood as before the word), one more seat and record made
    let after = speech_figures(&first);
    assert_eq!(after.0, before.0 + 1, "kept as the spare");
    assert_eq!(after.1, 2 * before.1, "its record mapped beside seat 0's");
    assert_eq!((after.2, after.4), (before.2, before.4));
    host::reset();
}

/// **A retire of a seat acquired as an id alone gives the id back with nothing else** (ABI 50, A12), and the
/// placement ledger's speech cache counts the seats made, not the ids: ids alone hold no cache, one made
/// seat its seat's cache.
///
/// **Mutation caught:** the speech cache counted over the acquired ids.
#[test]
fn a_whisper_id_alone_retires_and_the_ledger_counts_the_seats_made() {
    let _lock = host::plugin_lock();
    host::reset();
    let first = two_whisper_workspaces(1 << 40);
    for expected in 0..3 {
        assert_eq!(acquire_id(&first), expected);
    }
    let cache = || {
        crate::encoder_runtime::ledger(&crate::executor::backend(), &first.seat(0))
            .expect("the ledger")
            .cache
    };
    assert_eq!(cache(), 0, "ids alone hold no cache");
    assert_eq!(
        encode_features(first.executable, &first.seat(0), &window()).expect("encoded"),
        6
    );
    let one = cache();
    assert!(one > 0);
    let before = speech_figures(&first);
    crate::seat_lifecycle::retire(&mut crate::executor::backend(), &first.seat(2))
        .expect("an id alone retires");
    let after = speech_figures(&first);
    assert_eq!(after.4, before.4 - 1, "the id given back");
    assert_eq!((after.0, after.1, after.2), (before.0, before.1, before.2));
    assert_eq!(cache(), one);
    host::reset();
}
