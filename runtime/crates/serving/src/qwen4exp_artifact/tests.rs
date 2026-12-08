// =============================================================================
// File: qwen4exp_artifact/tests.rs
// Description: A llama.cpp `qwen4exp` file's resident metadata: the format crate's small synthetic member read into kind-14 metadata under profile version 2 (every tensor in its file's encoding, the n-gram table one tensor read in place), finalized into a class-5 manifest; the refusals by name; and, ignored, the published Qwen4-35B-A3B `Q4_K_M` file admitted and produced on the host.
// Example: cargo test -p tenta-serving --lib qwen4exp_artifact
// =============================================================================

use super::*;
use tenta_execution_artifact::{
    ChunkDigest, ExecutionManifest, ResidentProfileKind, STREAM_BINDING_SCHEMA_ID, chunk_count,
    stream_manifest,
};
use tenta_model_formats::qwen4exp_fixture::{document, family};

fn binding() -> BindingSchemaExpectation {
    stream_binding().expect("the routed-stream binding")
}

/// Synthetic leaves: one per tree chunk of each destination.
fn leaves(metadata: &ResidentMetadata) -> Vec<Vec<ChunkDigest>> {
    metadata
        .sources
        .iter()
        .map(|source| vec![[8; 32]; chunk_count(source.destination_length).expect("chunks")])
        .collect()
}

/// **A `qwen4exp` file becomes kind-14 metadata under version 2**: the reader's shape, the table tensor recorded where
/// the file holds it (its rows, its row bytes, the reader's digest) and never a source, every other tensor a source
/// kept as stored, encoded under `decode-routed-stream`, finalized into a class-5 manifest whose decoded metadata is the
/// produced one; the merged and split forms alike.
#[test]
fn a_qwen4exp_file_produces_kind_fourteen_metadata() {
    for merged in [true, false] {
        let (metadata, tensors) = family(false, merged);
        let document = document(&metadata, &tensors);
        let binding = binding();
        assert_eq!(binding.id, STREAM_BINDING_SCHEMA_ID);
        let resident = qwen4exp_resident(&document, &binding).expect("the resident metadata");
        let profile = qwen4exp_profile().expect("version 2");
        assert_eq!(profile.version, 2);
        assert_eq!(
            profile.decode_body().expect("body").profile_kind,
            ResidentProfileKind::RoutedStream
        );
        let metadata = &resident.metadata;
        assert_eq!(metadata.metadata_version, 8);
        assert!(metadata.layers.is_empty());
        assert_eq!(metadata.sources.len(), tensors.len() - 1);
        let block = metadata.routed_stream.as_ref().expect("the stream block");
        assert!(block.is_gguf());
        let table = block.table_tensor().expect("the table tensor");
        let read = tenta_model_formats::read_qwen4exp(&document).expect("read");
        let at = read
            .tensor(Qwen4ExpRole::NgramTable, None)
            .expect("the table")
            .index;
        let descriptor = &document.tensors()[at];
        assert_eq!(table.name, STREAM_TABLE_TENSOR);
        assert_eq!(table.encoding, RowEncoding::F16);
        assert_eq!(
            table.offset,
            document.data_offset() + descriptor.relative_offset
        );
        assert_eq!(
            table.rows,
            read.shape.stream.expect("stream").table_rows as u64
        );
        assert_eq!(table.stride * table.rows, descriptor.byte_len);
        assert_eq!(Some(table.content_sha256), document.tensor_sha256(at));
        assert_eq!(metadata.shape, read.shape);
        for source in &metadata.sources {
            let tensor = document
                .tensors()
                .iter()
                .find(|tensor| tensor.name == source.name)
                .expect("a tensor of the file");
            assert_ne!(source.name, STREAM_TABLE_TENSOR);
            assert_eq!(
                source.source_encoding,
                encoding_of(tensor.quantization).expect("kept")
            );
            assert_eq!(source.destination_encoding, source.source_encoding);
            assert_eq!(source.source_byte_length, tensor.byte_len);
            assert_eq!(
                source.source_byte_offset,
                document.data_offset() + tensor.relative_offset
            );
        }
        let manifest = stream_manifest(
            metadata,
            &resident.metadata_bytes,
            profile,
            &binding,
            leaves(metadata),
        )
        .expect("the manifest");
        assert_eq!(manifest.schedule_class, 5);
        assert_eq!(manifest.tensors.len(), metadata.sources.len());
        let encoded = manifest.encode().expect("encoded");
        assert_eq!(
            ExecutionManifest::decode(&encoded).expect("decoded"),
            manifest
        );
        let decoded = ResidentMetadata::decode(
            &resident.metadata_bytes,
            &ResidentMetadataContext {
                profile,
                manifest: Some(&manifest),
                admitted_source: &resident.admitted,
                expected_model_snapshot: &metadata.model_snapshot_hash,
                expected_binding_schema: &binding,
            },
        )
        .expect("decoded metadata");
        assert_eq!(&decoded, metadata);
        let load = resident.load_snapshot().expect("the load snapshot");
        assert_eq!(
            load.snapshot_hash,
            tenta_device::plugin::repr::ContentHashRepr::of(&manifest.model_snapshot_hash)
                .expect("a hash")
        );
    }
}

/// **The kind and its encodings**: only the `qwen4exp` family loads as the routed stream, version 2 keeps `F32`,
/// `BF16`, `F16`, `Q4_K`, `Q6_K` and `Q8_0` and nothing else, and the table's row encodings are `tenta-ngram`'s.
#[test]
fn only_the_qwen4exp_family_loads_as_the_routed_stream() {
    for family in tenta_core_types::ModelFamily::ALL {
        assert_eq!(
            family == tenta_core_types::ModelFamily::Qwen4Exp,
            crate::model::resident_profile_kind(family, &[]) == ResidentProfileKind::RoutedStream,
            "{family:?}"
        );
    }
    let kept = [
        (QuantizationType::F32, 0),
        (QuantizationType::Bf16, 1),
        (QuantizationType::F16, 2),
        (QuantizationType::Q4K, 3),
        (QuantizationType::Q6K, 4),
        (QuantizationType::Q8_0, 9),
    ];
    for (quantization, code) in kept {
        assert_eq!(encoding_of(quantization), Some(code), "{quantization:?}");
    }
    for refused in [
        QuantizationType::Iq4Nl,
        QuantizationType::Q4_0,
        QuantizationType::Mxfp4,
        QuantizationType::I32,
    ] {
        assert_eq!(encoding_of(refused), None, "{refused:?}");
    }
    assert_eq!(
        row_encoding_of(QuantizationType::Iq4Nl),
        Some(RowEncoding::Iq4Nl)
    );
    assert_eq!(row_encoding_of(QuantizationType::Q4K), None);
}

/// **What is refused, by name**: a tensor in an encoding version 2 does not keep (named with its type), a table in a
/// row encoding no reader takes, a prediction sidecar, and another architecture.
#[test]
fn qwen4exp_files_are_refused_by_name() {
    let binding = binding();
    let refused = |tensors: &[tenta_model_formats::PlannedTensor],
                   metadata: &tenta_model_formats::qwen4exp_fixture::Metadata|
     -> String {
        qwen4exp_resident(&document(metadata, tensors), &binding)
            .expect_err("refused")
            .to_string()
    };
    let (metadata, mut tensors) = family(false, true);
    let at = tensors
        .iter()
        .position(|tensor| tensor.name == "blk.0.ssm_a")
        .expect("ssm_a");
    tensors[at].quantization = QuantizationType::I32;
    let text = refused(&tensors, &metadata);
    assert!(text.contains("blk.0.ssm_a"), "{text}");
    let (metadata, mut tensors) = family(false, true);
    let at = tensors
        .iter()
        .position(|tensor| tensor.name == STREAM_TABLE_TENSOR)
        .expect("the table");
    tensors[at].quantization = QuantizationType::I32;
    let text = refused(&tensors, &metadata);
    assert!(text.contains(STREAM_TABLE_TENSOR), "{text}");
    let (mut metadata, mut tensors) = family(true, true);
    metadata.retain(|(key, _)| !key.starts_with("qwen4exp.ple."));
    tensors.retain(|tensor| {
        tensor.name.starts_with("blk.4.")
            || tensor.name == "token_embd.weight"
            || tensor.name == "output.weight"
    });
    let text = refused(&tensors, &metadata);
    assert!(text.contains("sidecar"), "{text}");
    let (mut metadata, tensors) = family(false, true);
    metadata[0].1 = tenta_model_formats::WrittenValue::String("qwen35".into());
    let text = refused(&tensors, &metadata);
    assert!(text.contains("qwen35"), "{text}");
}

/// **The published Qwen4-35B-A3B `Q4_K_M` file is admitted and produced on the host** (ignored: it reads and hashes the
/// 32.9 GB file twice, at admission and at the leaves; no device is opened). Recognised by its own metadata as
/// `qwen4exp`, its tokenizer `gpt2`/`qwen4`, it produces a kind-14 manifest under version 2: the routed experts `Q4_K`,
/// the table `IQ4_NL` of 160,003,584 rows of 72 bytes outside the sources, the load snapshot the manifest's.
#[test]
#[ignore = "reads the 32.9 GB Qwen4-35B-A3B file under the test-models directory"]
fn the_published_qwen4_35b_a3b_file_produces_its_manifest() {
    let path = tenta_test_models::path("qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_K_M.gguf");
    let mut original = crate::model::ModelAdmissionBody::prepare();
    assert!(
        crate::model::AdmittedModel::admit(&mut original, std::path::Path::new(path)),
        "admitted: {:?}",
        original.refusal().map(|cause| cause.to_string())
    );
    let model = original.model().expect("admitted");
    assert_eq!(
        model.recognised().family,
        tenta_core_types::ModelFamily::Qwen4Exp
    );
    let contract = model.tokenizer().expect("the tokenizer").contract();
    assert_eq!(
        (contract.model.as_str(), contract.pre_tokenizer.as_str()),
        ("gpt2", "qwen4")
    );
    assert!(
        model
            .snapshot()
            .expect_err("one snapshot a model")
            .to_string()
            .contains("qwen4exp_load_snapshot")
    );
    let schema = crate::producer::ManifestProducer::decoder_binding_schema().expect("decode-v1");
    let produced =
        crate::producer::ManifestProducer::produce(model, &schema).expect("the manifest");
    let manifest = produced.manifest();
    assert_eq!(manifest.schedule_class, 5);
    let resident = produced.resident_metadata();
    let block = resident.routed_stream.as_ref().expect("the stream block");
    let table = block.table_tensor().expect("the table tensor");
    assert_eq!(
        (table.encoding, table.rows, table.stride),
        (RowEncoding::Iq4Nl, 160_003_584, 72)
    );
    let shape = &resident.shape;
    assert_eq!(
        (shape.layers, shape.hidden, shape.vocabulary),
        (40, 2_048, 248_320)
    );
    let q4_k: u64 = resident
        .sources
        .iter()
        .filter(|source| source.source_encoding == STREAM_GGUF_Q4_K)
        .map(|source| source.source_byte_length)
        .sum();
    assert_eq!(q4_k, 17_280 << 20);
    assert_eq!(manifest.tensors.len(), resident.sources.len());
    let load = qwen4exp_load_snapshot(model).expect("the load snapshot");
    assert_eq!(
        load.snapshot_hash,
        tenta_device::plugin::repr::ContentHashRepr::of(&manifest.model_snapshot_hash)
            .expect("a hash")
    );
    eprintln!(
        "qwen4-35b-a3b: {} sources, weights {} bytes, metadata {} bytes",
        resident.sources.len(),
        manifest.spans[0].length,
        produced.metadata().len()
    );
}
