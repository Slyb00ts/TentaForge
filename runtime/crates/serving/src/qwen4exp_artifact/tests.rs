// =============================================================================
// File: qwen4exp_artifact/tests.rs
// Description: A `qwen4exp` member's resident metadata kept as stored: the format crate's small synthetic GGUF member and small MLX release read into kind-14 metadata under profile version 3 (every tensor in its file's encoding, an affine matrix three sources, the n-gram table one tensor read in place, the form in the block), finalized into a class-5 manifest; the refusals by name; and, ignored, the published Qwen4-35B-A3B `Q4_K_M` file and the MLX release produced on the host.
// Example: cargo test -p tenta-serving --lib qwen4exp_artifact
// =============================================================================

use super::*;
use tenta_execution_artifact::{
    ChunkDigest, ExecutionManifest, ResidentProfileKind, STREAM_BINDING_SCHEMA_ID, chunk_count,
    stream_manifest,
};
use tenta_model_formats::qwen4exp_fixture::{document, family};

/// The form a produced member's block records.
fn metadata_form(resident: &Qwen4ExpResident) -> Option<tenta_execution_artifact::StreamForm> {
    resident
        .metadata
        .routed_stream
        .as_ref()
        .and_then(StreamMetadata::form)
}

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

/// **A `qwen4exp` file becomes kind-14 metadata under version 3**: the reader's shape, the table tensor recorded where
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
        let profile = qwen4exp_profile().expect("version 3");
        assert_eq!(profile.version, 3);
        assert_eq!(
            metadata_form(&qwen4exp_resident(&document, &binding).expect("resident")),
            Some(tenta_execution_artifact::StreamForm::LlamaCpp)
        );
        assert_eq!(
            profile.decode_body().expect("body").profile_kind,
            ResidentProfileKind::RoutedStream
        );
        let metadata = &resident.metadata;
        assert_eq!(metadata.metadata_version, 8);
        assert!(metadata.layers.is_empty());
        assert_eq!(metadata.sources.len(), tensors.len() - 1);
        let block = metadata.routed_stream.as_ref().expect("the stream block");
        assert!(block.is_stored());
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

/// **The kind and its encodings**: only the `qwen4exp` family loads as the routed stream, version 3 keeps `F32`,
/// `BF16`, `F16`, `Q4_K`, `Q6_K`, `Q8_0` and an MLX affine matrix's `I32` code words and nothing else, and the table's row encodings are `tenta-ngram`'s.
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
        (QuantizationType::I32, 184),
    ];
    for (quantization, code) in kept {
        assert_eq!(encoding_of(quantization), Some(code), "{quantization:?}");
    }
    for refused in [
        QuantizationType::Iq4Nl,
        QuantizationType::Q4_0,
        QuantizationType::Mxfp4,
    ] {
        assert_eq!(encoding_of(refused), None, "{refused:?}");
    }
    assert_eq!(
        row_encoding_of(QuantizationType::Iq4Nl),
        Some(RowEncoding::Iq4Nl)
    );
    assert_eq!(row_encoding_of(QuantizationType::Q4K), None);
}

/// **What is refused, by name**: affine code words in a llama.cpp file (named), a table in a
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
/// `qwen4exp`, its tokenizer `gpt2`/`qwen4`, it produces a kind-14 manifest under version 3: the routed experts `Q4_K`,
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

/// **A small MLX release becomes kind-14 metadata in the checkpoint's form** (ADR-0068 amendment of 2026-12-09): read
/// through the door, its block names the checkpoint's form, its affine matrices are three sources each (code words,
/// scales, biases) kept as stored, its prediction block's sources are kept, and the shared tensor list holds every tensor
/// an engine reads to them, the checkpoint's pairs split and its indexer joined.
///
/// **Mutation caught.** The form recorded as llama.cpp's; an affine matrix's sidecars dropped; the pairs read merged.
#[cfg(feature = "fixture")]
#[test]
fn a_small_release_produces_checkpoint_form_metadata() {
    use tenta_execution_artifact::{
        STREAM_MLX_AFFINE, StreamForm, StreamGateUp, StreamMixerTensors, StreamPair, StreamTensors,
    };
    use tenta_model_formats::qwen4exp_fixture::{ReleaseFixture, write_release};
    let directory =
        std::env::temp_dir().join(format!("tenta-qwen4exp-release-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    write_release(&directory, ReleaseFixture::default());
    let (document, _files) = tenta_model_formats::read_release(&directory).expect("the release");
    let resident = qwen4exp_resident(&document, &binding()).expect("the resident metadata");
    let metadata = &resident.metadata;
    let block = metadata.routed_stream.as_ref().expect("the stream block");
    assert_eq!(block.form(), Some(StreamForm::Checkpoint));
    let affine: Vec<&str> = metadata
        .sources
        .iter()
        .filter(|source| source.source_encoding == STREAM_MLX_AFFINE)
        .map(|source| source.name.as_str())
        .collect();
    assert!(affine.contains(&"blk.3.attn_q.weight"), "{affine:?}");
    for codes in &affine {
        let base = codes.strip_suffix(".weight").expect("a weight");
        for part in ["scales", "biases"] {
            let name = format!("{base}.{part}");
            assert!(
                metadata.sources.iter().any(|source| source.name == name),
                "{name}"
            );
        }
    }
    let tensors =
        StreamTensors::of_sources(&metadata.shape, StreamForm::Checkpoint, &metadata.sources)
            .expect("the tensors");
    tensors.admit(&metadata.sources).expect("every tensor held");
    // an engine whose kernels read llama.cpp's form alone (AMD's, the Apple GPU's) refuses the checkpoint by name
    let refusal = tenta_schedule::stream::stream_plan(
        metadata,
        &tenta_execution_artifact::interleaved_format_recipes(),
        release_stride,
        &[StreamForm::LlamaCpp],
        tenta_schedule::stream::StreamAffineHeaders::Widened,
        tenta_schedule::stream::StreamRouter::Widened,
    )
    .expect_err("the checkpoint form refused");
    assert!(refusal.to_string().contains("do not read"), "{refusal}");
    assert!(matches!(
        tensors.layers[0].routed.gate_up,
        StreamGateUp::Split { .. }
    ));
    assert!(matches!(
        tensors.layers[0].attn.down_inject,
        StreamPair::Split { .. }
    ));
    let StreamMixerTensors::Gdn(gdn) = &tensors.layers[0].mixer else {
        panic!("layer 0 is recurrent");
    };
    assert!(matches!(gdn.qkv_gate, StreamPair::Split { .. }));
    assert!(matches!(gdn.beta_alpha, StreamPair::Split { .. }));
    let StreamMixerTensors::Qsa(qsa) = &tensors.layers[3].mixer else {
        panic!("layer 3 attends");
    };
    assert!(matches!(qsa.index_qk, StreamPair::Merged(_)));
    let layers = metadata.shape.layers;
    assert!(
        metadata
            .sources
            .iter()
            .any(|source| source.name.starts_with(&format!("blk.{layers}.")))
    );
    let _ = std::fs::remove_dir_all(&directory);
}

/// The stride the host test's products read: an MLX affine step's bytes, the interleaved `BF16` and `Q8_0` steps'.
fn release_stride(kind: tenta_schedule::plane::Kind) -> usize {
    use tenta_schedule::plane::Kind;
    match kind {
        Kind::Affine(layout) => layout.step_bytes(),
        Kind::Q8 => 272,
        Kind::Q4 => 144,
        Kind::Q6 => 210,
        _ => 512,
    }
}

/// **The MLX release `Qwen4-35B-A3B-oQ4e-mtp` produces its version-3 metadata and plan on the host** (ignored: it reads
/// and hashes the 33 GB release; no device is opened, no image is written). Read through the door in the checkpoint's
/// form, every tensor of the shared list is held to its sources, the shared plan places every one of them by the
/// interleaved and MLX affine recipes and sets the prediction block aside, and the vectors land as a kernel reads them:
/// each zero-centred norm's stored gain `w` as `1 + w`, `A_log` as `−exp(A_log)` (every decay negative). The stored mean
/// of every norm kind is printed for the amendment's record.
#[test]
#[ignore = "reads and hashes the 33 GB Qwen4-35B-A3B MLX release under the test-models directory"]
fn the_qwen4_35b_a3b_release_produces_its_version_three_plan() {
    use std::collections::BTreeMap;
    use tenta_execution_artifact::{
        STREAM_MLX_AFFINE, StreamConvention, StreamForm, StreamTensors, affine_format_recipes,
        interleaved_format_recipes,
    };
    use tenta_schedule::stream::{StreamLanded, StreamLanding, StreamTarget, stream_plan};
    let directory = tenta_test_models::path("mlx/Qwen4-35B-A3B-oQ4e-mtp");
    let (document, files) =
        tenta_model_formats::read_release(std::path::Path::new(&directory)).expect("the release");
    let resident = qwen4exp_resident(&document, &binding()).expect("the resident metadata");
    let metadata = &resident.metadata;
    let block = metadata.routed_stream.as_ref().expect("the stream block");
    assert_eq!(block.form(), Some(StreamForm::Checkpoint));
    let shape = &metadata.shape;
    assert_eq!(
        (shape.layers, shape.hidden, shape.vocabulary),
        (40, 2_048, 248_320)
    );
    let tensors = StreamTensors::of_sources(shape, StreamForm::Checkpoint, &metadata.sources)
        .expect("the tensors");
    tensors.admit(&metadata.sources).expect("every tensor held");
    let affine = metadata
        .sources
        .iter()
        .filter(|source| source.source_encoding == STREAM_MLX_AFFINE)
        .count();
    let mut recipes = interleaved_format_recipes();
    recipes.extend(affine_format_recipes());
    let plan = stream_plan(
        metadata,
        &recipes,
        release_stride,
        &[
            tenta_execution_artifact::StreamForm::LlamaCpp,
            tenta_execution_artifact::StreamForm::Checkpoint,
        ],
        tenta_schedule::stream::StreamAffineHeaders::Widened,
        // the release's BF16 routers as stored, two values a word (the Apple GPU's road)
        tenta_schedule::stream::StreamRouter::AsStored,
    )
    .expect("the plan");
    let parts = plan.stream.as_ref().expect("the stream parts");
    let kept: Vec<&str> = parts
        .destinations
        .iter()
        .filter(|destination| matches!(destination.target, StreamTarget::Kept { .. }))
        .map(|destination| destination.record.name.as_str())
        .collect();
    assert_eq!(
        kept.len(),
        parts.figures.layers,
        "one router kept a layer: {kept:?}"
    );
    assert!(
        kept.iter()
            .all(|name| name.ends_with("ffn_gate_inp.weight")),
        "{kept:?}"
    );
    assert!(
        plan.layers
            .iter()
            .all(|layer| layer.routed.is_some_and(|routed| routed.router_bf16))
    );
    assert_eq!(parts.form, StreamForm::Checkpoint);
    for aside in &parts.aside {
        let name = &metadata.sources[*aside as usize].name;
        assert!(name.starts_with("blk.40."), "{name} set aside");
    }
    eprintln!(
        "sources {} (affine matrices {affine}), destinations {}, set aside {}, arena {} bytes, vectors {}",
        metadata.sources.len(),
        parts.destinations.len(),
        parts.aside.len(),
        plan.arena_bytes,
        plan.vector_values.len()
    );
    // land every vector, and layer 3's query product, from the release's own bytes
    let mut landing = StreamLanding::new(parts, metadata).expect("the landing");
    let mut names = BTreeMap::new();
    for destination in &parts.destinations {
        let vector = matches!(
            destination.target,
            StreamTarget::Vector { .. } | StreamTarget::Kept { .. }
        );
        if !vector && destination.record.name != "blk.3.attn_q.weight" {
            continue;
        }
        if let StreamTarget::Vector { offset, .. } = destination.target {
            names.insert(offset, destination.record.name.clone());
        }
        for (source, (first, length)) in destination.parts() {
            let record = &metadata.sources[source as usize];
            let mut bytes = vec![0_u8; length as usize];
            files
                .read_exact_at(&mut bytes, record.source_byte_offset + first)
                .expect("the release's bytes");
            let stored = bytes.clone();
            for landed in landing
                .land(record.destination_offset + first, &bytes)
                .expect("landed")
            {
                match landed {
                    StreamLanded::Vector { offset, values } => {
                        let name = &names[&offset];
                        let kind = name
                            .split('.')
                            .skip_while(|part| part.parse::<u64>().is_ok() || *part == "blk")
                            .collect::<Vec<_>>()
                            .join(".");
                        let convention = tensors
                            .all()
                            .find(|tensor| &tensor.name == name)
                            .map(|tensor| tensor.convention)
                            .expect("a listed vector");
                        let mean = values.iter().map(|value| f64::from(*value)).sum::<f64>()
                            / values.len() as f64;
                        let stored = match convention {
                            StreamConvention::ZeroCentred => mean - 1.0,
                            _ => mean,
                        };
                        if convention == StreamConvention::LogDecay {
                            assert!(values.iter().all(|value| *value < 0.0), "{name}");
                        }
                        let table = format!("blk.{}.", parts.figures.table_layer);
                        let printed = ["blk.0.", "blk.3.", table.as_str()]
                            .iter()
                            .any(|prefix| name.starts_with(prefix));
                        if printed || !name.starts_with("blk.") {
                            eprintln!(
                                "{kind:<28} {convention:?}: landed mean {mean:+.4}, stored mean {stored:+.4}"
                            );
                        }
                    }
                    StreamLanded::Arena { bytes, .. } => assert!(!bytes.is_empty()),
                    // a router kept as stored lands its own bytes
                    StreamLanded::Kept { bytes, .. } => {
                        assert_eq!(
                            &bytes[..stored.len()],
                            &stored[..],
                            "{}",
                            destination.record.name
                        );
                    }
                }
            }
        }
    }
}

/// **A file's suppressed words reach the load's snapshot** (ABI 85; the review of b2ccfeac1, its High 3): the resident
/// metadata built from the document carries the file's own `tokenizer.ggml.suppress_tokens`, so every consumer of the
/// load snapshot (not only the session that once repaired it) loads with the list; a file without the key carries none,
/// one naming more than sixteen is refused by name, and a scalar under the key is refused, never read as absent.
#[test]
fn a_files_suppressed_words_reach_its_load_snapshot() {
    use tenta_model_formats::{SUPPRESS_TOKENS_KEY, WrittenValue};
    let binding = binding();
    let (mut metadata, tensors) = family(false, true);
    let bare = qwen4exp_resident(&document(&metadata, &tensors), &binding)
        .expect("resident")
        .load_snapshot()
        .expect("the load snapshot");
    assert_eq!(bare.shape.suppressed.count, 0);
    metadata.push((
        SUPPRESS_TOKENS_KEY.to_owned(),
        WrittenValue::Int32Array(vec![9, -1, 3, 9]),
    ));
    let resident = qwen4exp_resident(&document(&metadata, &tensors), &binding).expect("resident");
    let load = resident.load_snapshot().expect("the load snapshot");
    assert_eq!(load.shape.suppressed.ids(), [3, 9]);
    assert!(load.shape.admit().is_ok());
    metadata.pop();
    metadata.push((
        SUPPRESS_TOKENS_KEY.to_owned(),
        WrittenValue::Int32Array((0..17).collect()),
    ));
    let text = qwen4exp_resident(&document(&metadata, &tensors), &binding)
        .expect_err("past sixteen")
        .to_string();
    assert!(text.contains("suppress_tokens"), "{text}");
    metadata.pop();
    metadata.push((SUPPRESS_TOKENS_KEY.to_owned(), WrittenValue::Int32(3)));
    let text = qwen4exp_resident(&document(&metadata, &tensors), &binding)
        .expect_err("a scalar key")
        .to_string();
    assert!(text.contains(SUPPRESS_TOKENS_KEY), "{text}");
}
