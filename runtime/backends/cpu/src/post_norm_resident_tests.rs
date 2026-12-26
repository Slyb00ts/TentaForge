// =============================================================================
// File: post_norm_resident_tests.rs
// Description: The CPU's resident post-norm encoder through the plugin's words: the workspace charge of one encode's working rows, a seeded small encoder loaded through begin, write and seal and answering the first, last and mean hidden rows bit for bit as the engine, the same bits alone and beside another sequence, every refusal by name, and (ignored) the converted Polish reranker produced and uploaded as the host does.
// Example: cargo test -p tenta-backend-cpu --lib post_norm_resident -- --include-ignored
// =============================================================================

use super::*;
use crate::vision_resident::tests::{Host, Resident};
use crate::{executor, host};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_device::plugin::hosting::{BackendAdapter, TrustedModelTransport};
use tenta_device::plugin::repr::{EncodeInput, EncodeOutput};
use tenta_device::plugin::status::Status;
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, COMPONENT_CONSTANTS, COMPONENT_METADATA, COMPONENT_WEIGHTS,
    ExecutionManifest, PostNormMetadata, PostNormSourceSpan, ResidentMetadata,
    ResidentMetadataContext, chunk_hash, chunk_leaves, post_norm_layout, post_norm_manifest,
    post_norm_resident_metadata, post_norm_source_dimensions, post_norm_source_names,
    write_tree_hash,
};

const PAGE: u64 = 4096;

/// The shape a snapshot of `block` declares, over the small image's (every word the pricing does not read).
fn shape_of(block: &PostNormMetadata) -> ModelShapeRepr {
    ModelShapeRepr {
        hidden: u64::from(block.hidden),
        query_heads: u64::from(block.heads),
        kv_heads: u64::from(block.heads),
        feed_forward: u64::from(block.feed_forward),
        layers: u64::from(block.layers),
        context: u64::from(block.positions),
        vocabulary: u64::from(block.vocabulary),
        ..small_image().snapshot.shape
    }
}

/// The Polish reranker's block (`goldens/profile-bodies.json`, `post_norm_v9`).
fn reranker() -> PostNormMetadata {
    PostNormMetadata {
        hidden: 1024,
        heads: 16,
        feed_forward: 4096,
        layers: 24,
        positions: 8192,
        vocabulary: 128_064,
        epsilon_bits: 1e-5_f32.to_bits(),
        classes: 1,
    }
}

/// A small encoder: width 32, two heads of 16, feed-forward 64, two layers, 12 positions, 40 words.
fn small() -> PostNormMetadata {
    PostNormMetadata {
        hidden: 32,
        heads: 2,
        feed_forward: 64,
        layers: 2,
        positions: 12,
        vocabulary: 40,
        epsilon_bits: 1e-5_f32.to_bits(),
        classes: 1,
    }
}

/// **One encode's working rows are priced by hand.** The reranker at its 8,192 positions: `6 n h` (50,331,648),
/// `n f` (33,554,432), the product's band `n f` again (4,096 is whole bands of 64), `3 h` (3,072) and `heads n`
/// (131,072) values, four bytes each, and 64 bytes a position: 470,822,912 bytes, a whole number of pages. The figure
/// grows with the window, is page charged, and a window past sixty-four bits is refused by name. The begin reserves
/// it whatever the seats; no seat, a pool of positions and a room short of the model and the rows are refused.
///
/// **Mutation caught.** Dropping a term (the product's band, the heads' scores) or pricing the feed-forward at the
/// hidden width moves the hand count.
#[test]
fn the_workspace_is_one_encodes_working_rows() {
    let shape = shape_of(&reranker());
    let values = 6 * 8192 * 1024 + 8192 * 4096 + 8192 * 4096 + 3 * 1024 + 16 * 8192;
    assert_eq!(values, 117_574_656);
    let bytes = values * 4 + 8192 * 64;
    assert_eq!(working_bytes(&shape, 8192), Some(bytes));
    assert_eq!(bytes, 470_822_912);
    assert_eq!(
        workspace_charge(&shape, 8192, PAGE).expect("charged"),
        bytes
    );
    // the small encoder: 6*3*32 + 3*64 + 3*64 (64 is one band) + 3*32 + 2*3 values and 3*64 bytes, rounded to two pages
    let small_shape = shape_of(&small());
    let small_bytes = (6 * 3 * 32 + 3 * 64 + 3 * 64 + 3 * 32 + 2 * 3) * 4 + 3 * 64;
    assert_eq!(working_bytes(&small_shape, 3), Some(small_bytes));
    assert_eq!(small_bytes, 4440);
    assert_eq!(
        workspace_charge(&small_shape, 3, PAGE).expect("charged"),
        2 * PAGE
    );
    assert!(working_bytes(&shape, 512) < working_bytes(&shape, 8192));
    assert!(working_bytes(&shape, u64::MAX).is_none());
    assert!(
        workspace_charge(&shape, u64::MAX, PAGE)
            .err()
            .is_some_and(|refusal| refusal.reason.contains("working rows overflow"))
    );

    let snapshot = ModelSnapshotRepr {
        shape,
        ..small_image().snapshot
    };
    let policy = |seats: u32, pool_kind: u32, pool_value: u64| WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind,
        pool_reserved: 0,
        pool_value,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats,
        seats_reserved: 0,
        selected_context: 8192,
        prefill_chunk_tokens: 64,
    };
    let room = 1 << 40;
    for seats in [1, 4] {
        assert_eq!(
            begin_workspace(
                &snapshot,
                &policy(seats, WorkspacePolicyRepr::POOL_WHOLE, 0),
                1 << 30,
                room,
                PAGE
            )
            .expect("begun"),
            (8192, bytes),
            "the same rows for {seats} seat(s)"
        );
    }
    for refused in [
        policy(0, WorkspacePolicyRepr::POOL_WHOLE, 0),
        policy(1, WorkspacePolicyRepr::POOL_POSITIONS, 8192),
    ] {
        assert!(
            begin_workspace(&snapshot, &refused, 1 << 30, room, PAGE)
                .err()
                .is_some_and(|refusal| refusal.reason.contains("seat policy"))
        );
    }
    let short = begin_workspace(
        &snapshot,
        &policy(1, WorkspacePolicyRepr::POOL_WHOLE, 0),
        1 << 30,
        (1 << 30) + bytes - 1,
        PAGE,
    )
    .expect_err("short of room");
    assert_eq!(short.status(), Status::BUSY, "{}", short.reason);
    // a budget the policy names bounds it too
    assert!(
        begin_workspace(
            &snapshot,
            &policy(1, WorkspacePolicyRepr::POOL_FIT_BUDGET, 1 << 30),
            1 << 30,
            room,
            PAGE
        )
        .is_err()
    );
}

fn hash(domain: &str, fill: u8) -> ContentHash {
    ContentHash::new(SchemaId::of_source(domain).expect("schema"), [fill; 32])
}

/// **A seeded small encoder as the producer lays it out**: its admitted "file", the metadata and its bytes under the
/// `decode-v1` binding, the manifest over the destinations' leaves, the weights and constants spans and the snapshot a
/// load begins with.
struct SmallImage {
    resident: tenta_serving::post_norm_artifact::PostNormResident,
    manifest: ExecutionManifest,
    weights: Arc<Vec<u8>>,
    constants: Vec<u8>,
    snapshot: ModelSnapshotRepr,
}

fn seeded_file(block: &PostNormMetadata) -> (Vec<PostNormSourceSpan>, Vec<u8>) {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f32 / (1_u64 << 24) as f32) - 0.5
    };
    let (mut spans, mut file) = (Vec::new(), Vec::new());
    for name in post_norm_source_names(block) {
        let dimensions = post_norm_source_dimensions(block, &name).expect("dimensions");
        let count = dimensions.iter().product::<u64>() as usize;
        let offset = file.len() as u64;
        for _ in 0..count {
            let value = next();
            let value = if name.ends_with("norm.weight") {
                1.0 + 0.2 * value
            } else {
                0.4 * value
            };
            file.extend(value.to_le_bytes());
        }
        spans.push(PostNormSourceSpan {
            name,
            offset,
            length: (count * 4) as u64,
            dimensions,
            content_hash: hash("tentaforge-model-source", 3),
        });
    }
    (spans, file)
}

fn small_image() -> SmallImage {
    let block = small();
    let (spans, file) = seeded_file(&block);
    let admitted = AdmittedSourceDescriptor {
        identity: hash("gguf-artifact", 5),
        length: file.len() as u64,
    };
    let snapshot_hash = hash("model-snapshot", 6);
    let metadata: ResidentMetadata =
        post_norm_resident_metadata(block, snapshot_hash.clone(), &admitted.identity, &spans)
            .expect("the metadata");
    let binding = crate::encoder_load::decoder_binding().expect("decode-v1");
    let profile = tenta_serving::post_norm_artifact::post_norm_profile().expect("the profile");
    let metadata_bytes = metadata
        .encode(&ResidentMetadataContext {
            profile,
            manifest: None,
            admitted_source: &admitted,
            expected_model_snapshot: &snapshot_hash,
            expected_binding_schema: &binding,
        })
        .expect("encoded metadata");
    let (weight_length, _) = post_norm_layout(&metadata).expect("the layout");
    let constants_end = metadata
        .sources
        .iter()
        .filter(|source| source.destination_span == 1)
        .map(|source| source.destination_offset + source.destination_length)
        .max()
        .expect("constants");
    let mut weights = vec![0_u8; weight_length as usize];
    let mut constants = vec![0_u8; constants_end as usize];
    let mut leaves = Vec::new();
    for source in &metadata.sources {
        let from = source.source_byte_offset as usize;
        let payload = &file[from..from + source.source_byte_length as usize];
        let to = source.destination_offset as usize;
        let span = if source.destination_span == 0 {
            &mut weights
        } else {
            &mut constants
        };
        span[to..to + payload.len()].copy_from_slice(payload);
        leaves.push(chunk_leaves(payload));
    }
    let manifest = post_norm_manifest(&metadata, &metadata_bytes, profile, &binding, leaves)
        .expect("manifest");
    let resident = tenta_serving::post_norm_artifact::PostNormResident {
        admitted,
        metadata,
        metadata_bytes,
        suppressed: Vec::new(),
    };
    let snapshot = resident.load_snapshot().expect("the snapshot");
    SmallImage {
        resident,
        manifest,
        weights: Arc::new(weights),
        constants,
        snapshot,
    }
}

impl SmallImage {
    /// Loads the image through the words over `seats` seats at a window of `positions`.
    fn load(&self, host: &mut Host, positions: u64, seats: u32) -> Resident {
        host.load(&self.manifest, &self.snapshot, positions, seats, |write| {
            let metadata = &self.resident.metadata_bytes;
            write(
                COMPONENT_METADATA,
                0,
                metadata,
                chunk_hash(metadata).expect("a hash"),
            )?;
            write(
                COMPONENT_CONSTANTS,
                0,
                &self.constants,
                chunk_hash(&self.constants).expect("a hash"),
            )?;
            for tensor in self
                .manifest
                .tensors
                .iter()
                .filter(|tensor| tensor.span == 0)
            {
                let bytes =
                    &self.weights[tensor.offset as usize..(tensor.offset + tensor.length) as usize];
                write(
                    COMPONENT_WEIGHTS,
                    tensor.offset,
                    bytes,
                    write_tree_hash(tensor.length, &tensor.chunks).expect("a tree hash"),
                )?;
            }
            Ok(())
        })
    }

    /// The engine over the same image, outside the plugin.
    fn engine(&self) -> PostNormModel {
        PostNormModel::from_resident(&self.resident.metadata, &self.weights, &self.constants)
            .expect("the engine")
    }
}

/// Asks the encode word for `inputs`, each answer one hidden row of `width`.
fn ask(
    host: &mut Host,
    resident: &Resident,
    slot: u32,
    inputs: &[EncodeInput<'_>],
    width: usize,
) -> Result<Vec<Vec<f32>>, Status> {
    let seat = host.seat(resident, slot);
    let mut rows = vec![vec![f32::from_bits(0x7fc1_2345); width]; inputs.len()];
    let mut outputs: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
    let written = host
        .adapter
        .encode(resident.executable, &seat, inputs, &mut outputs)
        .map_err(|refusal| refusal.status())?;
    assert_eq!(written, inputs.len() as u64);
    Ok(rows)
}

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

fn first(tokens: &[u32]) -> EncodeInput<'_> {
    EncodeInput {
        tokens,
        output: EncodeOutput::FirstHidden,
    }
}

/// **A small post-norm encoder through the words**: the capability row names `F32` alone on the encoders' schedule; the
/// begin reserves one encode's working rows at the window and the seal backs them; the first, the last and the mean
/// hidden row of a sequence are the engine's bits (the mean each column's `f64` sum over the positions, rounded once);
/// a sequence's first row is the same bits alone and beside another sequence in one call, on either seat; selected
/// logits, an input past the load's window (inside the position table) and a token past the vocabulary are refused
/// `INVALID` with nothing held; the ledger holds no cache; the release gives every byte back.
///
/// **Mutation caught.** Answering the last row for the first-position code, or summing the mean in `f32`, moves the
/// bits; a word that ran the inputs as one sequence would move the paired answer.
#[test]
#[allow(clippy::too_many_lines)]
fn a_small_post_norm_encoder_answers_its_rows_through_the_encode_word() {
    let _lock = host::plugin_lock();
    host::reset();
    let image = small_image();
    let mut host = Host::open();
    let capability =
        crate::encoder_load::capability(&image.snapshot.profile).expect("the capability row");
    assert_eq!(capability.supported_encodings, 1);
    assert_eq!(capability.supported_schedule_classes, 1 << 1);
    let window = 8_u64;
    let resident = image.load(&mut host, window, 2);
    {
        let backend = executor::backend();
        let load = backend.residents().models[&resident.model.0.raw];
        let row = &backend.residents().loads[&load];
        // the load charged the host's own page (16 KiB on an Apple CPU), not the table tests' 4 KiB
        let charged = workspace_charge(
            &image.snapshot.shape,
            window,
            crate::placement::page_bytes(),
        )
        .expect("charged");
        assert_eq!(row.positions, window as usize);
        assert_eq!(
            (row.workspace_reserved, row.workspace_backed),
            (charged, charged)
        );
        assert!(row.post_norm.is_some() && row.program.is_none());
        assert!(row.constants.is_empty(), "the constants span went back");
    }
    let engine = image.engine();
    let h = 32;
    let one = [0_u32, 7, 39, 3, 3, 21, 2];
    let two = [5_u32, 1, 1];
    let rows = engine.encode(&one).expect("engine");
    let n = one.len();

    let alone = ask(&mut host, &resident, 0, &[first(&one)], h).expect("first");
    assert_eq!(bits(&alone[0]), bits(&rows[..h]));
    let last = ask(
        &mut host,
        &resident,
        0,
        &[EncodeInput {
            tokens: &one,
            output: EncodeOutput::Hidden,
        }],
        h,
    )
    .expect("last");
    assert_eq!(bits(&last[0]), bits(&rows[(n - 1) * h..]));
    let mean = ask(
        &mut host,
        &resident,
        1,
        &[EncodeInput {
            tokens: &one,
            output: EncodeOutput::MeanHidden,
        }],
        h,
    )
    .expect("mean");
    let want: Vec<f32> = (0..h)
        .map(|c| ((0..n).map(|t| f64::from(rows[t * h + c])).sum::<f64>() / n as f64) as f32)
        .collect();
    assert_eq!(bits(&mean[0]), bits(&want));
    assert_ne!(bits(&alone[0]), bits(&last[0]), "two positions, two rows");

    // the same bits beside another sequence, in either order, on the other seat
    let paired = ask(&mut host, &resident, 1, &[first(&two), first(&one)], h).expect("paired");
    assert_eq!(bits(&paired[1]), bits(&alone[0]));
    let two_alone = ask(&mut host, &resident, 0, &[first(&two)], h).expect("second alone");
    assert_eq!(bits(&paired[0]), bits(&two_alone[0]));
    assert_eq!(
        bits(&two_alone[0]),
        bits(&engine.encode(&two).expect("engine")[..h])
    );

    // refusals: no vocabulary head, past the load's window (the table holds 12), past the vocabulary
    let selected = ask(
        &mut host,
        &resident,
        0,
        &[EncodeInput {
            tokens: &one,
            output: EncodeOutput::SelectedLogits(&[1, 2]),
        }],
        h,
    );
    assert_eq!(selected.expect_err("no head"), Status::INVALID);
    let long = [1_u32; 9];
    assert_eq!(
        ask(&mut host, &resident, 0, &[first(&long)], h).expect_err("past the window"),
        Status::INVALID
    );
    assert_eq!(
        ask(&mut host, &resident, 0, &[first(&[40])], h).expect_err("past the vocabulary"),
        Status::INVALID
    );
    assert_eq!(
        ask(&mut host, &resident, 0, &[first(&[1; 8])], h)
            .expect("the whole window")
            .len(),
        1
    );
    {
        let backend = executor::backend();
        let load = backend.residents().models[&resident.model.0.raw];
        let row = &backend.residents().loads[&load];
        assert_eq!(row.claimed, [false, false]);
        assert_eq!(row.held, [0, 0]);
    }
    let ledger = host
        .adapter
        .get_placement_ledger(&host.seat(&resident, 0))
        .expect("the ledger");
    assert_eq!(ledger.cache, 0);
    assert_eq!(
        ledger.working,
        workspace_charge(
            &image.snapshot.shape,
            window,
            crate::placement::page_bytes()
        )
        .expect("charged")
    );
    assert_eq!(ledger.consistent, 1);
    host.adapter
        .release_workspace(resident.workspace, &resident.context)
        .expect("the workspace released");
    host.adapter
        .release_model(resident.model, &resident.context)
        .expect("the model released");
    host.adapter
        .unload_region(resident.executable)
        .expect("the executable unloaded");
}

/// **The converted Polish reranker through the words** (ignored: it reads and hashes the 1.77 GB file): admitted,
/// produced (`ManifestProducer::produce`, which hands kind 15 to `produce_post_norm`) and uploaded as the host does,
/// sealed over two seats at a 512-position window; the first `rerank 0 0` pair's first hidden row is
/// `PostNormModel::encode`'s first row bit for bit, alone and beside the next pair in one call.
#[test]
#[ignore = "reads the converted Polish reranker from <test models>"]
fn the_reranker_answers_the_first_position_through_the_words() {
    use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
    use tenta_serving::producer::ManifestProducer;
    let _lock = host::plugin_lock();
    host::reset();
    let path = tenta_test_models::path("bench/polish-reranker-roberta-v3-f32.gguf");
    let mut original = ModelAdmissionBody::prepare();
    assert!(
        AdmittedModel::admit(&mut original, std::path::Path::new(path)),
        "admitted: {:?}",
        original.refusal().map(|cause| cause.to_string())
    );
    let model = std::rc::Rc::clone(original.model().expect("the admitted model"));
    let snapshot =
        tenta_serving::post_norm_artifact::post_norm_load_snapshot(&model).expect("the snapshot");
    let schema = ManifestProducer::decoder_binding_schema().expect("decode-v1");
    let produced = ManifestProducer::produce(&model, &schema).expect("a manifest");
    let reference = include_str!(
        "../../../../evidence/TF-P02-104/polish-reranker-reference-20261130/reference.txt"
    );
    let ids = |line: &str| -> Vec<u32> {
        let fields: Vec<&str> = line.split_whitespace().collect();
        fields[6]
            .strip_prefix("ids=")
            .expect("ids")
            .split(',')
            .map(|id| id.parse().expect("an id"))
            .collect()
    };
    let one = &ids(reference
        .lines()
        .find(|line| line.starts_with("rerank 0 0 "))
        .expect("the first pair"));
    let other = &ids(reference
        .lines()
        .find(|line| line.starts_with("rerank ") && !line.starts_with("rerank 0 0 "))
        .expect("another pair"));

    let mut host = Host::open();
    let resident = host.load(produced.manifest(), &snapshot, 512, 2, |write| {
        produced
            .upload(&model, |chunk| {
                write(
                    chunk.component,
                    chunk.offset,
                    chunk.bytes,
                    chunk.hash.clone(),
                )
            })
            .map(|_| ())
    });
    let engine = {
        let backend = executor::backend();
        let load = backend.residents().models[&resident.model.0.raw];
        Arc::clone(
            backend.residents().loads[&load]
                .post_norm
                .as_ref()
                .expect("a post-norm load"),
        )
    };
    let h = 1024;
    let want = engine.encode(one).expect("the engine");
    let alone = ask(&mut host, &resident, 0, &[first(one)], h).expect("first");
    assert_eq!(bits(&alone[0]), bits(&want[..h]));
    let paired = ask(&mut host, &resident, 1, &[first(other), first(one)], h).expect("paired");
    assert_eq!(bits(&paired[1]), bits(&alone[0]));
    assert_eq!(
        bits(&paired[0]),
        bits(&engine.encode(other).expect("the engine")[..h])
    );
    println!(
        "post-norm-cpu tokens={} first[0..4]={:?}",
        one.len(),
        &alone[0][..4]
    );
    host.adapter
        .release_workspace(resident.workspace, &resident.context)
        .expect("the workspace released");
    host.adapter
        .release_model(resident.model, &resident.context)
        .expect("the model released");
}
