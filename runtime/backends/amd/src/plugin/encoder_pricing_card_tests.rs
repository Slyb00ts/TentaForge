// =============================================================================
// File: encoder_pricing_card_tests.rs
// Description: The pricing word beside the model's manifest and resident metadata (ABI 57 and 58) on the card, for every AMD encoder (EmbeddingGemma 2, Llama Nemotron Embed and Rerank, Jina v5 small, the Qwen3 reranker, Whisper, the Qwen 3.8 vision tower) and a dense decoder: `plan_working_set_bytes` answered before the load held to what the card's ledger reads after it, its working set within a granule of the ledger's and its `device_weight_bytes` the weights the card holds, to the byte.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::encoder_pricing_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **The word is asked as the host asks it** (`PluginSession::placement_reports`): the shape, the
//! encoded manifest beside its address and the encoded resident metadata beside the address the
//! manifest's section names, the seats and the window. Each model is then loaded through the words
//! over the same seats and window, and its placement ledger read: the working set the ledger holds
//! (everything on the card past the weights and the cache) is the answer's `bytes` within a
//! granule, and the weights on the card are the answer's `device_weight_bytes` exactly (ABI 57: the
//! weights as this backend uploads them: the arena's bytes for a text model (not the page its span is
//! rounded to, which the ledger counts in its working residue), the planes,
//! constants and reordered convolutions for Whisper, the half planes and constants for the tower).
//!
//! A file that is absent skips its test with a line saying so.

use super::executor;
use super::vision_card_tests::{Host, Resident, path};
use tenta_device::plugin::hosting::{BackendAdapter, TrustedModelTransport};
use tenta_device::plugin::repr::{
    ContentHashRepr, ModelShapeRepr, PrecisionRoleRepr, precision_role as role,
};
use tenta_execution_artifact::ExecutionManifest;

/// **The plan the word is asked under**: one preferred native role, which every load computes as it
/// computes no plan (the word refuses an empty plan); the loads carry none.
fn native_plan() -> Vec<PrecisionRoleRepr> {
    vec![PrecisionRoleRepr::request(
        role::PROMPT_ACTIVATION,
        PrecisionRoleRepr::PREFERRED,
        PrecisionRoleRepr::NATIVE,
        [0; 4],
    )]
}

/// The seats every model is priced and loaded with (Whisper's `tenta serve` count).
const SEATS: u32 = 4;
/// The widest window a text model is served at here.
const MOST_WINDOW: u64 = 8_192;

/// What this process holds on the first card outside any model, as the ledger counts it.
fn held_on_the_card(card: &crate::submit::NativeContext) -> u64 {
    card.resident().on_the_card() - card.retention_report().parked_on_the_card()
}

/// The address the manifest's resident-metadata section names (ABI 58): the one section that names
/// `metadata` (`metadata_named_by`).
fn metadata_hash(manifest: &ExecutionManifest, metadata: &[u8]) -> ContentHashRepr {
    let encoded = manifest.encode().expect("encoded");
    let section = manifest
        .sections
        .iter()
        .find(|section| {
            tenta_execution_artifact::metadata_named_by(&encoded, (metadata, &section.hash)).is_ok()
        })
        .expect("a resident-metadata section naming the metadata");
    ContentHashRepr::of(&section.hash).expect("a hash")
}

/// The end of the manifest's last weights tensor (span 0), the arena the host reads without ABI 57.
fn manifest_arena(manifest: &ExecutionManifest) -> u64 {
    manifest
        .tensors
        .iter()
        .filter(|tensor| tensor.span == 0)
        .map(|tensor| tensor.offset + tensor.length)
        .max()
        .unwrap_or(0)
}

/// One model to price and load: its manifest, metadata, shape, window and how its chunks are written.
struct Asked<'a> {
    name: String,
    manifest: &'a ExecutionManifest,
    metadata: &'a [u8],
    snapshot: tenta_device::plugin::repr::ModelSnapshotRepr,
    window: u64,
    row_bytes: u64,
    chunk: u64,
}

/// **Prices `asked` beside its manifest and metadata, loads it and holds the answer to the ledger.**
fn priced_and_held(
    asked: &Asked<'_>,
    chunks: impl FnOnce(
        &mut dyn FnMut(
            u32,
            u64,
            &[u8],
            tenta_core_types::ContentHash,
        ) -> tenta_serving::error::ServingResult<()>,
    ) -> tenta_serving::error::ServingResult<()>,
) {
    let granule = crate::kernels::chunk::CHARGE.granule();
    executor::reset();
    let mut host = Host::open();
    let shape: ModelShapeRepr = asked.snapshot.shape;
    let plan = native_plan();
    let manifest_bytes = asked.manifest.encode().expect("encoded");
    let manifest_hash = ContentHashRepr::of(&asked.manifest.content_address().expect("an address"))
        .expect("a hash");
    let answer = host.adapter.plan_working_set(
        host.device,
        &shape,
        Some((&manifest_bytes, manifest_hash)),
        Some((
            asked.metadata,
            metadata_hash(asked.manifest, asked.metadata),
        )),
        u64::from(SEATS),
        asked.window,
        &plan,
    );
    // the shape alone, as the word answered before ABI 58 was read
    let shape_alone = host.adapter.plan_working_set(
        host.device,
        &shape,
        None,
        None,
        u64::from(SEATS),
        asked.window,
        &plan,
    );
    let card = crate::submit::NativeContext::open(crate::discovery::Device::First).expect("card 0");
    let held_before = held_on_the_card(&card);
    let resident: Resident = host.load_spanning(
        asked.manifest,
        &asked.snapshot,
        asked.window,
        asked.row_bytes,
        SEATS,
        asked.chunk,
        false,
        chunks,
    );
    let ledger = host
        .adapter
        .get_placement_ledger(&host.seat(&resident, 0))
        .expect("the ledger");
    let working = ledger.working - held_before - ledger.parked_card;
    let describe = |answer: &Result<tenta_device::plugin::repr::WorkingSetRepr, _>| match answer {
        Ok(answer) => format!(
            "bytes={} budgeted={} allocations={} code={} pass_scratch={} host_held={} \
             device_weight_bytes={}",
            answer.bytes,
            answer.budgeted,
            answer.allocations,
            answer.code_bytes,
            answer.pass_scratch_bytes,
            answer.host_held_bytes,
            answer.device_weight_bytes
        ),
        Err(refusal) => format!("refused={refusal:?}"),
    };
    println!(
        "encoder_pricing model={} seats={SEATS} window={} ledger_working={working} \
         ledger_weights_on_card={} ledger_weights={} ledger_cache={} ledger_host={} \
         manifest_arena={} beside_metadata: {} | shape_alone: {}",
        asked.name,
        asked.window,
        ledger.weights_on_card,
        ledger.weights,
        ledger.cache,
        ledger.host,
        manifest_arena(asked.manifest),
        describe(&answer),
        describe(&shape_alone),
    );
    let answer = answer.expect("the word answers beside the metadata");
    assert_eq!(answer.admit(), Ok(()));
    assert_eq!(
        answer.attributed_bytes(),
        answer.budgeted,
        "the parts are the charge"
    );
    assert!(
        answer.bytes.abs_diff(working) < granule,
        "{}: priced {}, the ledger reads {working}",
        asked.name,
        answer.bytes
    );
    assert!(
        answer.budgeted + granule >= working
            && answer.budgeted - working.min(answer.budgeted) < (answer.allocations + 5) * granule,
        "{}: the charge {} is not the ledger's {working} in whole granules",
        asked.name,
        answer.budgeted
    );
    assert_eq!(
        answer.device_weight_bytes, ledger.weights_on_card,
        "{}: the word's device_weight_bytes",
        asked.name
    );
    executor::reset();
}

/// **A text model file**: admitted, produced under `decode-v1` and held as [`priced_and_held`] holds it.
fn text_model(variable: &str, default: &str) {
    let file = path(variable, default);
    if !file.exists() {
        println!("encoder_pricing skipped={} (absent)", file.display());
        return;
    }
    let _lock = executor::plugin_lock();
    let mut original = tenta_serving::model::ModelAdmissionBody::prepare();
    assert!(
        tenta_serving::model::AdmittedModel::admit(&mut original, &file),
        "{:?}",
        original.refusal()
    );
    let model = original.model().expect("the admitted model");
    let snapshot = model.snapshot().expect("a snapshot");
    let schema = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1").expect("a schema id"),
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .expect("a sealed schema");
    let produced =
        tenta_serving::producer::ManifestProducer::produce(model, &schema).expect("a manifest");
    let asked = Asked {
        name: file.display().to_string(),
        manifest: produced.manifest(),
        metadata: produced.metadata(),
        snapshot: super::tests::snapshot_repr(&snapshot),
        window: (snapshot.shape().context as u64).min(MOST_WINDOW),
        row_bytes: snapshot.shape().vocabulary as u64 * 4,
        chunk: crate::kernels::working::CHUNK_TOKENS as u64,
    };
    priced_and_held(&asked, |write| {
        produced
            .upload(model, |chunk| -> Result<(), Box<dyn std::error::Error>> {
                write(chunk.component, chunk.offset, chunk.bytes, chunk.hash)
                    .map_err(|error| format!("{error:?}"))?;
                Ok(())
            })
            .expect("every chunk was written");
        Ok(())
    });
}

/// **EmbeddingGemma 2 Q8 (kind 6)**: priced beside its metadata as the card holds it.
#[test]
#[ignore = "opens /dev/kfd and needs the canonical EmbeddingGemma 2 Q8 file (TENTA_GEMMA2_Q8); card 0 under its lock"]
fn embeddinggemma_is_priced_as_the_card_holds_it() {
    text_model(
        "TENTA_GEMMA2_Q8",
        tenta_test_models::path("bench/embeddinggemma-2-Q8_0-canonical.gguf"),
    );
}

/// **Llama Nemotron Embed 1B v2 Q8 (kind 4)**.
#[test]
#[ignore = "opens /dev/kfd and needs the Llama Nemotron Embed 1B v2 Q8 file (TENTA_NEMOTRON_EMBED_Q8); card 0 under its lock"]
fn nemotron_embed_is_priced_as_the_card_holds_it() {
    text_model(
        "TENTA_NEMOTRON_EMBED_Q8",
        tenta_test_models::path("hf-embed/converted/llama-nemotron-embed-1b-v2-Q8_0.gguf"),
    );
}

/// **Llama Nemotron Rerank 1B v2 Q8 (kind 4)**.
#[test]
#[ignore = "opens /dev/kfd and needs the Llama Nemotron Rerank 1B v2 Q8 file (TENTA_NEMOTRON_RERANK_Q8); card 0 under its lock"]
fn nemotron_rerank_is_priced_as_the_card_holds_it() {
    text_model(
        "TENTA_NEMOTRON_RERANK_Q8",
        tenta_test_models::path("hf-embed/converted/llama-nemotron-rerank-1b-v2-Q8_0.gguf"),
    );
}

/// **Jina v5 small retrieval Q5_K_M (kind 3, the encode road of dense `qwen3`)**.
#[test]
#[ignore = "opens /dev/kfd and needs jina-v5-small-retrieval-Q5_K_M.gguf (TENTA_JINA_V5); card 0 under its lock"]
fn jina_v5_is_priced_as_the_card_holds_it() {
    text_model(
        "TENTA_JINA_V5",
        tenta_test_models::path("bench/jina-v5-small-retrieval-Q5_K_M.gguf"),
    );
}

/// **Qwen3-Reranker 0.6B Q8 (kind 3)**.
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3-Reranker-0.6B-Q8_0.gguf (TENTA_QWEN3_RERANKER); card 0 under its lock"]
fn qwen3_reranker_is_priced_as_the_card_holds_it() {
    text_model(
        "TENTA_QWEN3_RERANKER",
        tenta_test_models::path("hf-embed/converted/Qwen3-Reranker-0.6B-Q8_0.gguf"),
    );
}

/// **A dense decoder (Bielik 7B Q4_K_M)**: the weights the dense engine uploads, priced the same way.
#[test]
#[ignore = "opens /dev/kfd and needs bielik-7b-Q4_K_M.gguf (TENTA_DENSE); card 0 under its lock"]
fn a_dense_decoder_is_priced_as_the_card_holds_it() {
    text_model(
        "TENTA_DENSE",
        tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf"),
    );
}

/// **The hybrid decoder (Qwen 3.8 27B MXFP4 W4A4) on the mixed engine**: its 18 GB arena.
#[test]
#[ignore = "opens /dev/kfd and needs the 27B MXFP4 W4A4 file (TENTA_QWEN38_MXFP4); card 0 under its lock"]
fn the_27b_hybrid_decoder_is_priced_as_the_card_holds_it() {
    text_model(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
}

/// **Whisper base (kind 8)**: the planes, constants and reordered convolutions on the card, the
/// encoder's and decoder's scratch and the runner's code and queue its working set.
#[test]
#[ignore = "opens /dev/kfd and needs whisper.cpp's ggml-base.bin (TF_WHISPER_GGML); card 0 under its lock"]
fn whisper_is_priced_as_the_card_holds_it() {
    let file = path(
        "TF_WHISPER_GGML",
        tenta_test_models::path("whisper-readiness-20261008/ggerganov__whisper.cpp/ggml-base.bin"),
    );
    if !file.exists() {
        println!("encoder_pricing skipped={} (absent)", file.display());
        return;
    }
    let _lock = executor::plugin_lock();
    let (speech, bytes) =
        tenta_serving::whisper_artifact::artifact_from_path(&file).expect("the Whisper artifact");
    let asked = Asked {
        name: file.display().to_string(),
        manifest: &speech.manifest,
        metadata: &speech.metadata_bytes,
        snapshot: speech.load_snapshot().expect("the snapshot"),
        window: speech.metadata.shape.context as u64,
        row_bytes: speech.metadata.shape.vocabulary as u64 * 4,
        chunk: 64,
    };
    priced_and_held(&asked, |write| speech.for_each_chunk(&bytes, write));
}

/// **The Qwen 3.8 vision tower (kind 10)**: its half planes and constants on the card, a window of
/// the block's largest image its working set.
#[test]
#[ignore = "opens /dev/kfd and needs the Qwen 3.8 mmproj (TENTA_MMPROJ_BF16); card 0 under its lock"]
fn the_vision_tower_is_priced_as_the_card_holds_it() {
    let file = path(
        "TENTA_MMPROJ_BF16",
        tenta_test_models::path("mmproj-qwen38/mmproj-Qwen3.8-27B-BF16.gguf"),
    );
    if !file.exists() {
        println!("encoder_pricing skipped={} (absent)", file.display());
        return;
    }
    let _lock = executor::plugin_lock();
    let (artifact, bytes) = tenta_serving::vision_artifact::vision_artifact_from_path(&file)
        .expect("the mmproj artifact");
    let width = artifact.vision().expect("the block").projection;
    let asked = Asked {
        name: file.display().to_string(),
        manifest: &artifact.manifest,
        metadata: &artifact.metadata_bytes,
        snapshot: artifact.load_snapshot().expect("the snapshot"),
        window: artifact.metadata.shape.context as u64,
        row_bytes: width as u64 * 4,
        chunk: 64,
    };
    priced_and_held(&asked, |write| artifact.for_each_chunk(&bytes, write));
}
