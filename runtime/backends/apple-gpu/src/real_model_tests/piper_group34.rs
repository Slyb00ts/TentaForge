// =============================================================================
// File: piper_group34.rs
// Description: A real Piper voice loaded as a sealed `piper-vits` model and run through group 34 on Metal: the samples the ONNX voice speaks, the voice's own description, and the refusals.
// Example: cargo test --release -p tenta-backend-apple-gpu a_sealed_voice -- --ignored
// =============================================================================

//! **A voice through the one resident path.** The ONNX file and its config are made one resident
//! artifact (`tenta_serving::piper_artifact`), written through the model-load words chunk by chunk,
//! sealed, and then asked what it is (`get_voice`) and to speak (`synthesize`). The samples must be
//! what the same voice, read straight from the ONNX file, speaks.

use super::*;
use tenta_device::plugin::repr::{SynthesisInput, VoiceInfoRepr};
use tenta_serving::piper_artifact::{VoiceArtifact, voice_artifact_from_path};

/// Opens a device, begins a load of `artifact`, writes it and seals it: the sealed model and its context.
fn open_voice(
    adapter: &mut InProcessAdapter,
    artifact: &VoiceArtifact,
) -> (ModelHandle, ModelLoadContextRepr) {
    let snapshot = artifact.load_snapshot().expect("the snapshot");
    let manifest_bytes = artifact.manifest.encode().expect("encoded");
    let artifact_hash =
        ContentHashRepr::of(&artifact.manifest.content_address().expect("an address"))
            .expect("a hash");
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
        pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 1,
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
    artifact
        .for_each_chunk(|component, offset, bytes, hash| {
            adapter
                .write_model_chunk(
                    pair.load,
                    &context,
                    component,
                    offset,
                    bytes,
                    ContentHashRepr::of(&hash).expect("a hash"),
                )
                .expect("a chunk written");
            Ok(())
        })
        .expect("the artifact's chunks");
    let sealed = adapter
        .seal_model(pair.load, pair.workspace, &context)
        .expect("sealed");
    (sealed, context)
}

/// **A sealed voice speaks what its ONNX file speaks.** The ids of a phoneme string go through
/// `synthesize` at zero noise and at the voice's own noise with a seed: the samples are the bytes the
/// direct voice (`PiperVoice`, the ONNX file read on the same device) answers, and the description
/// states the voice's own rate, hop and bound. Refused before any work: a destination below the
/// request's bound, an id outside the alphabet, a length scale outside the range.
///
/// **Mutation.** A tensor stored in the wrong order in the canonical stream, a convolution's stride
/// or pad lost in the voice block, or a clamp that differs: the samples differ from the direct
/// voice's.
#[test]
#[ignore = "reads a Piper voice file and its config"]
fn a_sealed_voice_speaks_through_group_34_what_the_onnx_voice_speaks() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE.lock().unwrap_or_else(|p| p.into_inner());
    executor::reset();
    let path = {
        PathBuf::from(std::env::var_os("HOME").expect("a home"))
            .join("models/tts/en_US-ljspeech-medium.onnx")
    };
    let artifact = voice_artifact_from_path(&path).expect("the artifact");
    let onnx = std::fs::read(&path).expect("the voice");
    let config_path = format!("{}.json", path.display());
    let mut direct = crate::PiperVoice::open(
        &onnx,
        &std::fs::read_to_string(&config_path).expect("the config"),
    )
    .expect("the direct voice");
    let admitted =
        hosting::register(&mut AdapterRegistry::new(), &plugin::tables()).expect("registered");
    let mut adapter = hosting::in_process_adapter(admitted.generation()).expect("an adapter");
    let (model, context) = open_voice(&mut adapter, &artifact);

    let info = adapter.get_voice(model, &context).expect("the voice");
    let block = artifact.voice().expect("the voice block");
    assert_eq!(
        (
            info.sample_rate,
            info.hop,
            info.max_frames_per_id,
            info.id_count
        ),
        (
            block.sample_rate,
            block.hop,
            block.max_frames_per_id,
            block.symbol_count
        )
    );
    assert_eq!(
        info.length_scale_default,
        f32::from_bits(block.length_scale_bits)
    );
    assert!(info.working_set_bytes > 0 && info.max_ids >= 2);

    let phonemes = "həlˈoʊ wˈɜːld.";
    let config = tenta_tts::config::PiperConfig::parse(
        &std::fs::read_to_string(&config_path).expect("the config"),
    )
    .expect("config");
    let ids: Vec<u32> = config
        .ids(phonemes)
        .expect("ids")
        .into_iter()
        .map(|id| u32::try_from(id).expect("a small id"))
        .collect();
    let mut samples =
        vec![0.0_f32; ids.len() * info.max_frames_per_id as usize * info.hop as usize];
    for (noise_scale, noise_w, seed) in [(0.0, 0.0, 7), (config.noise_scale, config.noise_w, 11)] {
        let written = adapter
            .synthesize(
                model,
                &context,
                &SynthesisInput {
                    ids: &ids,
                    noise_scale,
                    length_scale: config.length_scale,
                    noise_w,
                    seed,
                },
                &mut samples,
            )
            .expect("spoken");
        let (expected, _) = direct
            .voice_samples(&ids, [noise_scale, config.length_scale, noise_w], seed)
            .expect("direct");
        assert_eq!(written as usize, expected.len(), "seed {seed}");
        assert_eq!(
            samples[..expected.len()],
            expected[..],
            "seed {seed}: the sealed voice speaks other samples than its ONNX file"
        );
        assert_eq!(written % u64::from(info.hop), 0);
    }

    // Refused before any work.
    fn request(ids: &[u32], length_scale: f32) -> SynthesisInput<'_> {
        SynthesisInput {
            ids,
            noise_scale: 0.0,
            length_scale,
            noise_w: 0.0,
            seed: 1,
        }
    }
    // the adapter refuses a request the voice's description does not admit before the backend is asked
    let mut small = vec![0.0_f32; 16];
    assert!(
        adapter
            .synthesize(model, &context, &request(&ids, 1.0), &mut small)
            .is_err()
    );
    let bad_id = [info.id_count];
    assert!(
        adapter
            .synthesize(model, &context, &request(&bad_id, 1.0), &mut samples)
            .is_err()
    );
    assert!(
        adapter
            .synthesize(model, &context, &request(&ids, 100.0), &mut samples)
            .is_err()
    );
    // **A refused `synthesize` writes its own group 39 record** (the host reads the record on every backend and
    // keeps no voice table of its own). Through the plugin's word itself, where the host's admission does not stand
    // in front: a length scale the voice's description refuses writes the voice's sentence for that request, a
    // second refusal writes its own over it, and the engine's own refusals (a destination below the bound, an id
    // past the alphabet) each write theirs. Not held here: a word that fails on a bare pointer check or names a
    // model no voice holds answers a bare status and leaves the older record standing.
    let word = plugin::synthesize_word();
    let record = || {
        let reason = crate::reason::of_the_open_device();
        (
            reason.code,
            String::from_utf8_lossy(&reason.detail[..reason.detail_len as usize]).into_owned(),
        )
    };
    let asked = |ids: &[u32], length_scale: f32, samples: &mut [f32]| {
        let repr = tenta_device::plugin::repr::SynthesisRequestRepr {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::SynthesisRequestRepr>(),
            ids: tenta_device::plugin::repr::SliceRepr::of(ids),
            noise_scale: 0.0,
            length_scale,
            noise_w: 0.0,
            reserved: 0,
            seed: 1,
        };
        let mut out = 0_u64;
        let status = word(
            model,
            &raw const context,
            &raw const repr,
            tenta_device::plugin::repr::MutSliceRepr::of(samples),
            &raw mut out,
        );
        (status, record())
    };
    let other = tenta_device::plugin::repr::RefusalReasonRepr::OTHER;
    let invalid = tenta_device::plugin::Status::INVALID;
    let (status, long) = asked(&ids, 100.0, &mut samples);
    assert_eq!(status, invalid);
    assert_eq!(long.0, other, "{long:?}");
    assert!(
        long.1.starts_with("the voice refuses: ") && long.1.contains("a length scale of 100"),
        "{long:?}"
    );
    let (status, short) = asked(&ids, 0.0, &mut samples);
    assert_eq!(status, invalid);
    assert_eq!(short.0, other, "{short:?}");
    assert!(
        short.1.starts_with("the voice refuses: ") && short.1.contains("a length scale of 0 "),
        "the second refusal wrote its own record over the first: {short:?}"
    );
    let (status, narrow) = asked(&ids, 1.0, &mut small);
    assert_eq!(status, invalid);
    assert_eq!(narrow.0, other, "{narrow:?}");
    assert!(
        narrow.1.starts_with("the voice refuses: ") && narrow.1 != short.1,
        "{narrow:?}"
    );
    let (status, foreign) = asked(&bad_id, 1.0, &mut samples);
    assert_eq!(status, invalid);
    assert_eq!(foreign.0, other, "{foreign:?}");
    assert!(
        foreign.1.starts_with("the voice refuses: ") && foreign.1 != narrow.1,
        "{foreign:?}"
    );
    println!("piper refused-synthesize records: {long:?} {short:?} {narrow:?} {foreign:?}");

    // **A word that ends refused and wrote no record of its own sets the record to none** (the rule at the plugin's
    // one wrapper): after an older record stood, a pointer that cannot be read, an empty destination and a model no
    // voice holds each leave `NONE`, on entries of different groups; the two queries the rule skips leave the older
    // record standing.
    let none = (
        tenta_device::plugin::repr::RefusalReasonRepr::NONE,
        String::new(),
    );
    let stale = |samples: &mut [f32]| {
        let (_, standing) = asked(&ids, 100.0, samples);
        assert_eq!(standing.0, other, "an older record stands");
        standing
    };
    let (get_voice, get_refusal_reason, acquire_seat, get_seat_supply) = plugin::words_for_tests();
    // a request pointer that cannot be read
    stale(&mut samples);
    let mut out = 0_u64;
    let status = word(
        model,
        &raw const context,
        std::ptr::null(),
        tenta_device::plugin::repr::MutSliceRepr::of(&mut samples),
        &raw mut out,
    );
    assert_eq!(
        (status, record()),
        (invalid, none.clone()),
        "a null request"
    );
    // an empty destination
    stale(&mut samples);
    let (status, after) = asked(&ids, 1.0, &mut []);
    assert_eq!(status, invalid);
    assert_ne!(
        after.1, long.1,
        "an empty destination left the older record: {after:?}"
    );
    assert!(
        after == none || after.1.starts_with("the voice refuses: "),
        "{after:?}"
    );
    // a model no voice holds: the routed refusal is the caller's error, which sets none
    stale(&mut samples);
    let mut nobody = model;
    nobody.0.raw ^= 0x5a5a;
    let mut info_out = info;
    let status = get_voice(nobody, &raw const context, &raw mut info_out);
    assert_ne!(status, tenta_device::plugin::Status::OK);
    assert_eq!(record(), none, "a model no voice holds, through get_voice");
    stale(&mut samples);
    let repr = tenta_device::plugin::repr::SynthesisRequestRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::SynthesisRequestRepr>(),
        ids: tenta_device::plugin::repr::SliceRepr::of(&ids),
        noise_scale: 0.0,
        length_scale: 1.0,
        noise_w: 0.0,
        reserved: 0,
        seed: 1,
    };
    let status = word(
        nobody,
        &raw const context,
        &raw const repr,
        tenta_device::plugin::repr::MutSliceRepr::of(&mut samples),
        &raw mut out,
    );
    assert_ne!(status, tenta_device::plugin::Status::OK);
    assert_eq!(record(), none, "a model no voice holds, through synthesize");
    // another group's entry: an acquire whose workspace pointer cannot be read
    stale(&mut samples);
    let mut acquired =
        std::mem::MaybeUninit::<tenta_device::plugin::repr::SeatAcquireRepr>::zeroed();
    assert_eq!(
        acquire_seat(std::ptr::null(), acquired.as_mut_ptr()),
        invalid
    );
    assert_eq!(record(), none, "a null workspace, through acquire_seat");
    // the two queries the rule skips: refused, they leave the older record for its reader
    let standing = stale(&mut samples);
    let mut supply = std::mem::MaybeUninit::<tenta_device::plugin::repr::SeatSupplyRepr>::zeroed();
    assert_eq!(
        get_seat_supply(std::ptr::null(), supply.as_mut_ptr()),
        invalid
    );
    assert_eq!(
        record(),
        standing,
        "get_seat_supply leaves the previous record"
    );
    let nobodys_device = DeviceHandle::new(0x7fff_0001, 1);
    assert_eq!(
        get_refusal_reason(nobodys_device, std::ptr::null_mut()),
        invalid
    );
    assert_eq!(
        record(),
        standing,
        "get_refusal_reason never clears what it is sent to read"
    );
    let _ = std::mem::size_of::<VoiceInfoRepr>();
}
