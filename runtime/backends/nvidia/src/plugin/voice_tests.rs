// =============================================================================
// File: voice_tests.rs
// Description: A real Piper voice through the in-process adapter on NVIDIA (ABI 35 group 34): the resident artifact the host
//              builds written through group 13, sealed, asked what it is and to speak; its samples are the engine's own over
//              the same artifact bit for bit, every refusal comes before any work, and the release gives the voice back.
//              Hardware, run by hand.
// Example: TENTA_PIPER_ONNX=~/piper-voices/pl_PL-darkman-medium.onnx cargo test --release -p tenta-backend-nvidia --lib voice_tests -- --ignored --nocapture
// =============================================================================

use crate::driver::Driver;
use crate::plugin::{executor, hosting};
use std::path::PathBuf;
use tenta_device::plugin::api::BackendCreateInfo;
use tenta_device::plugin::hosting::{
    BackendAdapter, SourceModelBeginReply, SourceParentInstallReply, TrustedModelTransport,
};
use tenta_device::plugin::repr::{
    ContentHashRepr, ModelLoadContextRepr, SecurityEnvelope, SourceOperationContext,
    SourceParentEndpoint, SourceParentReply, SourceParentRequest, SynthesisInput,
    WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;

const SECURITY: SecurityEnvelope = SecurityEnvelope {
    security_context: 1,
    tenant: 1,
};

/// The source parent's endpoint: this backend never calls it; the ABI requires a callable one.
extern "C" fn source_parent(
    _context: *mut core::ffi::c_void,
    _request: *const SourceParentRequest,
    _reply: *mut SourceParentReply,
) -> Status {
    Status::INVALID
}

fn source_context(row: u64) -> SourceOperationContext {
    SourceOperationContext {
        struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
        revision: 1,
        reserved: 0,
        endpoint_id: 1,
        parent_incarnation: 1,
        row_id: row,
        row_incarnation: row,
        transport_incarnation: 1,
        operation_nonce: row,
    }
}

fn voice_path() -> PathBuf {
    std::env::var_os("TENTA_PIPER_ONNX").map_or_else(
        || {
            PathBuf::from(std::env::var_os("HOME").expect("a home"))
                .join("piper-voices/pl_PL-darkman-medium.onnx")
        },
        PathBuf::from,
    )
}

/// **A sealed voice speaks through group 34 what the engine speaks over the same artifact.** The voice file is made the
/// resident `piper-vits` artifact the host loads, written chunk by chunk through group 13 and sealed; `get_voice` states
/// the voice block's rate, hop, frame bound and alphabet; `synthesize` at zero noise and at the voice's own noise with a
/// seed answers the bits the engine cut directly over the artifact's constants answers. Refused before any work: a
/// destination below the request's bound, an id outside the alphabet, a length scale outside the range, a context of
/// another incarnation. A release gives the voice back, and a word on it after is refused.
///
/// **Mutation.** A tensor read at another offset of the constants span, a convolution's dilation lost at the seal, a clamp
/// at another bound: the samples differ from the engine's.
#[test]
#[ignore = "opens a NVIDIA card and reads a Piper voice (TENTA_PIPER_ONNX)"]
#[allow(clippy::too_many_lines)]
fn a_sealed_voice_speaks_through_group_34_what_the_engine_speaks() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let path = voice_path();
    let artifact =
        tenta_serving::piper_artifact::voice_artifact_from_path(&path).expect("the artifact");
    let config = tenta_tts::config::PiperConfig::parse(
        &std::fs::read_to_string(format!("{}.json", path.display())).expect("the config"),
    )
    .expect("the config parses");
    let phonemes = tenta_tts::polish::PolishPhonemizer.phonemize("Dzień dobry, jak się masz?");
    let ids: Vec<u32> = config
        .ids(&phonemes)
        .expect("ids")
        .into_iter()
        .map(|id| u32::try_from(id).expect("a small id"))
        .collect();
    let cases = [(0.0, 0.0, 7), (config.noise_scale, config.noise_w, 11)];
    // the engine cut directly over the artifact's constants first: the card takes one opener, so it is given back
    // before the adapter opens it
    let expected: Vec<Vec<f32>> = {
        let card = Driver::load().expect("the driver").open(0).expect("card 0");
        let mut direct =
            crate::piper::NvidiaVoice::from_resident(&card, &artifact.metadata, &artifact.stream)
                .expect("the direct voice");
        let facts = *direct.facts();
        let mut out =
            vec![0.0_f32; ids.len() * facts.max_frames_per_id as usize * facts.hop as usize];
        cases
            .iter()
            .map(|(noise_scale, noise_w, seed)| {
                let written = direct
                    .synthesize(
                        &ids,
                        [*noise_scale, config.length_scale, *noise_w],
                        *seed,
                        &mut out,
                    )
                    .expect("the direct voice speaks");
                out[..written].to_vec()
            })
            .collect()
    };
    let mut adapter = hosting::in_process_adapter(1).expect("the adapter builds");
    let backend = adapter
        .create(BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: u32::try_from(adapter.generation()).expect("small"),
            security: SECURITY,
        })
        .expect("created");
    let device = adapter
        .open_device(backend, 1, SECURITY)
        .expect("card 0 opens");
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
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: SECURITY,
        device_incarnation: device.generation(),
        source_operation: source_context(4),
    };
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
    let manifest_bytes = artifact.manifest.encode().expect("encoded");
    let artifact_hash =
        ContentHashRepr::of(&artifact.manifest.content_address().expect("an address"))
            .expect("a hash");
    let snapshot = artifact.load_snapshot().expect("the snapshot");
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

    let bound = ids.len() * info.max_frames_per_id as usize * info.hop as usize;
    let mut samples = vec![0.0_f32; bound];
    for ((noise_scale, noise_w, seed), want) in cases.into_iter().zip(&expected) {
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
        assert_eq!(written as usize, want.len(), "seed {seed}");
        assert!(
            samples[..want.len()]
                .iter()
                .zip(want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "seed {seed}: the sealed voice speaks other samples than the engine over its artifact"
        );
        println!(
            "seed {seed}: {written} samples ({:.2} s) through group 34",
            written as f64 / f64::from(info.sample_rate)
        );
    }

    // **a scratch the card has no memory for is the word's BUSY with a memory record, and the device goes on**
    // (ADR-0069 step 2a's behaviour change; it crossed DEVICE_LOST): the scratch is made to answer as the driver's
    // out-of-memory does, the word is refused BUSY, group 39 names the memory and the bytes, and the same request
    // then speaks the same samples through the same device, the voice taking a scratch again
    {
        use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
        let (noise_scale, noise_w, seed) = cases[0];
        let again = SynthesisInput {
            ids: &ids,
            noise_scale,
            length_scale: config.length_scale,
            noise_w,
            seed,
        };
        let dropped_before = crate::plugin::reason::dropped();
        crate::piper::SCRATCH_REFUSES.with(|refuses| refuses.set(true));
        let refused = adapter.synthesize(model, &context, &again, &mut samples);
        crate::piper::SCRATCH_REFUSES.with(|refuses| refuses.set(false));
        let refused = refused.expect_err("the scratch was refused");
        println!("a refused scratch crosses as {refused:?}");
        assert!(
            format!("{refused:?}").contains(&format!("{:?}", Status::BUSY)),
            "BUSY, never a lost device: {refused:?}"
        );
        let reason = adapter.refusal_reason(device).expect("group 39 answers");
        println!("its record: {:?}", reason.text());
        assert_eq!(reason.code, Reason::MEMORY);
        assert!(reason.text().is_some_and(|text| text.starts_with(
            "scratch_short: a run's scratch could not be allocated on the card bytes="
        )));
        // **a second refusal writes ITS record** (the host's read of the first clears the word's device on this
        // thread; a word that did not name its device again would drop this one and leave the first standing): a
        // shorter request refused the same way reads back its own, smaller, byte count
        let first_text = reason.text().map(str::to_owned);
        let short = SynthesisInput {
            ids: &ids[..ids.len() / 2],
            ..again
        };
        crate::piper::SCRATCH_REFUSES.with(|refuses| refuses.set(true));
        let refused = adapter.synthesize(model, &context, &short, &mut samples);
        crate::piper::SCRATCH_REFUSES.with(|refuses| refuses.set(false));
        assert!(refused.is_err());
        let reason = adapter.refusal_reason(device).expect("group 39 answers");
        println!("the second refusal's record: {:?}", reason.text());
        assert_eq!(reason.code, Reason::MEMORY);
        assert!(
            reason
                .text()
                .is_some_and(|text| text.starts_with("scratch_short: "))
        );
        assert_ne!(
            reason.text().map(str::to_owned),
            first_text,
            "the second refusal's own bytes, not the first's"
        );
        assert_eq!(
            crate::plugin::reason::dropped(),
            dropped_before,
            "each refusal's word had named its device: no record was dropped"
        );
        let written = adapter
            .synthesize(model, &context, &again, &mut samples)
            .expect("the device goes on: the same request is spoken");
        assert!(
            samples[..written as usize]
                .iter()
                .zip(&expected[0])
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "the same samples after the refusal"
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
    // **a refused `synthesize` writes its own group 39 record or none** (the host reads the record on every backend
    // and keeps no table of its own): before each refusal another word's memory record is made to stand (a scratch
    // refused, as above), and after it the device's record is the refusal's own or `NONE`, never that one. On
    // this card the three refusals below are all the HOST's (its admission answers before the backend is asked),
    // so the record is rightly the earlier word's and the closure says so; the backend's own refusals of this
    // word are the scratch's above (each writes its own bytes) and the guard every word runs behind
    // (`every_word_runs_behind_the_record_guard`)
    let mut refused_with_its_own_record = |input: &SynthesisInput, into: &mut [f32], what: &str| {
        use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
        let mut room = vec![0.0_f32; bound];
        crate::piper::SCRATCH_REFUSES.with(|refuses| refuses.set(true));
        let stale = adapter.synthesize(model, &context, &request(leaked, 1.0), &mut room);
        crate::piper::SCRATCH_REFUSES.with(|refuses| refuses.set(false));
        assert!(stale.is_err());
        let standing = adapter.refusal_reason(device).expect("group 39 answers");
        assert_eq!(
            standing.code,
            Reason::MEMORY,
            "the earlier word's record stands"
        );
        let refused = adapter
            .synthesize(model, &context, input, into)
            .expect_err(what);
        println!("{what}: refused {refused:?}");
        if !format!("{refused:?}").contains("PluginRefused") {
            // the host's own refusal, before the backend: no word ran, so the record is the earlier word's
            // still, and a reader of the record must not take it for this refusal's
            println!(
                "{what}: refused by the host before the backend; the record is not this refusal's"
            );
            return;
        }
        let reason = adapter.refusal_reason(device).expect("group 39 answers");
        println!("{what}: code {} {:?}", reason.code, reason.text());
        assert!(
            reason.code == Reason::NONE
                || (reason.code != Reason::MEMORY
                    && reason
                        .text()
                        .is_some_and(|text| !text.starts_with("scratch_short"))),
            "{what}: the record is the earlier word's: {:?}",
            reason.text()
        );
    };
    refused_with_its_own_record(&request(leaked, 1.0), &mut small, "a destination too small");
    let outside: &'static [u32] = Box::leak(vec![info.id_count].into_boxed_slice());
    refused_with_its_own_record(
        &request(outside, 1.0),
        &mut samples,
        "an id past the alphabet",
    );
    refused_with_its_own_record(
        &request(leaked, 100.0),
        &mut samples,
        "a length scale past the bound",
    );
    let stale = ModelLoadContextRepr {
        device_incarnation: context.device_incarnation + 1,
        ..context
    };
    assert!(adapter.get_voice(model, &stale).is_err());
    // **the backend's own refusal of the word, over another word's standing record**: the host admits every
    // request above before the backend is asked, so the word is called here as the backend's table exposes it,
    // with an id past the alphabet: refused `INVALID` by the backend, and the device's record is the refusal's
    // own sentence, not the scratch's memory record made to stand first
    {
        use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
        crate::piper::SCRATCH_REFUSES.with(|refuses| refuses.set(true));
        let standing = adapter.synthesize(model, &context, &request(leaked, 1.0), &mut samples);
        crate::piper::SCRATCH_REFUSES.with(|refuses| refuses.set(false));
        assert!(standing.is_err());
        assert_eq!(
            adapter
                .refusal_reason(device)
                .expect("group 39 answers")
                .code,
            Reason::MEMORY
        );
        let word = crate::plugin::voice::speech_synthesis_table()
            .synthesize
            .expect("the word");
        let past = request(outside, 1.0);
        let mut written = 0_u64;
        let status = word(
            model,
            &context,
            &past.repr(),
            tenta_device::plugin::repr::MutSliceRepr::of(&mut samples),
            &mut written,
        );
        assert_eq!(status, Status::INVALID, "the backend refuses the id");
        let reason = adapter.refusal_reason(device).expect("group 39 answers");
        println!(
            "the backend's own refusal: code {} {:?}",
            reason.code,
            reason.text()
        );
        assert_ne!(
            reason.code,
            Reason::MEMORY,
            "the earlier word's record stands"
        );
        // its own record, not merely a cleared one: a backend that wiped the record and wrote nothing would
        // leave the client a bare status
        assert_eq!(
            reason.text(),
            Some("voice_request_refused: an id past the voice's alphabet"),
            "the refusal's own sentence"
        );
    }
    // the voice still speaks after the refusals
    assert!(
        adapter
            .synthesize(model, &context, &request(leaked, 1.0), &mut samples)
            .is_ok()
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
