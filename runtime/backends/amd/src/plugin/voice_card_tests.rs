// =============================================================================
// File: voice_card_tests.rs
// Description: A real Piper voice through the AMD plugin's words on the card (ABI 35 group 34, TF-P02-082): the resident artifact the host builds written through group 13 under `piper-vits`, sealed, asked what it is and to speak; its samples are the CPU voice's in the programs' arithmetic bit for bit at zero noise and at the voice's own noise with a seed; every refusal comes before any work, and the release gives the voice back.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::voice_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::executor;
use super::hosting;
use tenta_device::plugin::hosting::{
    BackendAdapter, SourceParentInstallReply, TrustedModelTransport,
};
use tenta_device::plugin::repr::{
    ContentHashRepr, ModelLoadContextRepr, SourceOperationContext, SourceParentEndpoint,
    SourceParentReply, SourceParentRequest, SynthesisInput, WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;

extern "C" fn no_source_authority(
    _context: *mut core::ffi::c_void,
    _request: *const SourceParentRequest,
    _reply: *mut SourceParentReply,
) -> Status {
    Status::INVALID
}

fn voice_path() -> std::path::PathBuf {
    std::env::var_os("TENTA_PIPER_PL").map_or_else(
        || {
            std::path::PathBuf::from(tenta_test_models::path(
                "onnx/tts-piper-pl-jarvis/pl_PL-jarvis_wg_glos-medium.onnx",
            ))
        },
        std::path::PathBuf::from,
    )
}

/// **A sealed voice speaks through group 34 what the CPU voice in the programs' arithmetic
/// speaks.** The voice file is made the resident `piper-vits` artifact the host loads, its
/// capability row asked, written chunk by chunk through group 13 and sealed; `get_voice` states the
/// voice block's rate, hop, frame bound and alphabet; `synthesize` at zero noise and at the voice's
/// own noise with a seed answers the CPU voice's samples bit for bit. Refused before any work: a
/// destination below the request's bound, an id outside the alphabet, a length scale outside the
/// range, a context of another incarnation; the voice still speaks after them. A release gives the
/// voice back, and a word on it after is refused.
///
/// **Mutation.** A tensor read at another offset of the constants span, a convolution's dilation
/// lost at the seal, a clamp at another bound: the samples differ from the CPU voice's.
#[test]
#[ignore = "opens the first R9700 and reads a Piper voice (TENTA_PIPER_PL)"]
#[allow(clippy::too_many_lines)]
fn a_sealed_voice_speaks_through_group_34_what_the_cpu_voice_speaks() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let path = voice_path();
    let onnx = std::fs::read(&path).expect("the voice file");
    let config_text =
        std::fs::read_to_string(format!("{}.json", path.display())).expect("the config");
    let artifact = tenta_serving::piper_artifact::voice_artifact(
        &onnx,
        &config_text,
        tenta_serving::piper_artifact::UNSPECIFIED_LICENSE,
        &tenta_serving::piper_artifact::voice_binding().expect("the binding"),
    )
    .expect("the artifact");
    let config = tenta_tts::config::PiperConfig::parse(&config_text).expect("the config parses");
    let phonemes = tenta_tts::polish::PolishPhonemizer.phonemize("Dzień dobry, jak się masz?");
    let ids: Vec<u32> = config
        .ids(&phonemes)
        .expect("ids")
        .into_iter()
        .map(|id| u32::try_from(id).expect("a small id"))
        .collect();
    let weights = tenta_tts::weights::PiperWeights::from_onnx(&onnx).expect("the weights");

    let world = super::AmdWorld::on(crate::discovery::Device::First).expect("the first card");
    let mut adapter = hosting::in_process_adapter(1).expect("the AMD plugin hosts");
    let backend = adapter.create(world.create_info(1)).expect("the backend");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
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
        security: world.security,
        device_incarnation: device.generation(),
        source_operation: SourceOperationContext {
            row_id: 1,
            row_incarnation: 1,
            operation_nonce: 1,
            ..installation
        },
    };
    let snapshot = artifact.load_snapshot().expect("the snapshot");
    let capability = adapter
        .get_model_load_capability(device, snapshot.profile, &context.source_operation)
        .expect("the voice profile's capability row");
    for tensor in &artifact.manifest.tensors {
        assert!(capability.advertises(tensor.encoding), "{}", tensor.name);
    }
    assert_ne!(
        capability.supported_schedule_classes & (1 << artifact.manifest.schedule_class),
        0
    );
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
    let address = ContentHashRepr::of(&artifact.manifest.content_address().expect("an address"))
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
    let model = adapter
        .seal_model(pair.load, pair.workspace, &context)
        .expect("sealed");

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
    assert!(info.working_set_bytes > 0 && info.max_ids >= 2 && info.max_in_flight == 1);
    println!(
        "get_voice: {} Hz, hop {}, {} ids at most, {} frames an id, working set {} MiB",
        info.sample_rate,
        info.hop,
        info.max_ids,
        info.max_frames_per_id,
        info.working_set_bytes >> 20
    );

    let bound = ids.len() * info.max_frames_per_id as usize * info.hop as usize;
    let mut samples = vec![0.0_f32; bound];
    for (noise_scale, noise_w, seed) in [(0.0, 0.0, 7), (config.noise_scale, config.noise_w, 11)] {
        let request = SynthesisInput {
            ids: &ids,
            noise_scale,
            length_scale: config.length_scale,
            noise_w,
            seed,
        };
        let written = adapter
            .synthesize(model, &context, &request, &mut samples)
            .expect("spoken");
        assert_eq!(written % u64::from(info.hop), 0);
        let cpu = crate::kernels::piper_reference::synthesize(
            &weights,
            &ids,
            [noise_scale, config.length_scale, noise_w],
            seed,
            info.max_frames_per_id as usize,
        );
        assert_eq!(written as usize, cpu.len(), "seed {seed}");
        let differing = samples[..cpu.len()]
            .iter()
            .zip(&cpu)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!(
            "seed {seed}, noise {noise_scale}/{noise_w}: {written} samples ({:.2} s) through group 34, {differing} differ from the CPU voice",
            written as f64 / f64::from(info.sample_rate)
        );
        assert_eq!(
            differing, 0,
            "seed {seed}: the sealed voice is not the CPU voice"
        );
    }

    // refused before any work
    let request = |ids: &'static [u32], length_scale: f32| SynthesisInput {
        ids,
        noise_scale: 0.0,
        length_scale,
        noise_w: 0.0,
        seed: 1,
    };
    let leaked: &'static [u32] = Box::leak(ids.clone().into_boxed_slice());
    let mut small = vec![0.0_f32; 16];
    assert!(
        adapter
            .synthesize(model, &context, &request(leaked, 1.0), &mut small)
            .is_err()
    );
    let outside: &'static [u32] = Box::leak(vec![info.id_count].into_boxed_slice());
    assert!(
        adapter
            .synthesize(model, &context, &request(outside, 1.0), &mut samples)
            .is_err()
    );
    assert!(
        adapter
            .synthesize(model, &context, &request(leaked, 100.0), &mut samples)
            .is_err()
    );
    let stale = ModelLoadContextRepr {
        device_incarnation: context.device_incarnation + 1,
        ..context
    };
    assert!(adapter.get_voice(model, &stale).is_err());
    assert!(
        adapter
            .synthesize(model, &context, &request(leaked, 1.0), &mut samples)
            .is_ok(),
        "the voice still speaks after the refusals"
    );

    // the host's order: the workspace, then the model
    adapter
        .release_workspace(pair.workspace, &context)
        .expect("the workspace released");
    adapter.release_model(model, &context).expect("released");
    assert!(adapter.get_voice(model, &context).is_err());
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
    executor::reset();
}
