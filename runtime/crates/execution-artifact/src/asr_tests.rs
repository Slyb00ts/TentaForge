// =============================================================================
// File: asr_tests.rs
// Description: The Qwen3-ASR profile's codec tests: the audio block against its independent golden, a small tower beside the real decoder shape built, encoded, finalized into a manifest and decoded back, the derived row arithmetic, and the refusals of every rule the amendment adds.
// Example: cargo test -p tenta-execution-artifact asr
// =============================================================================

use super::tests::{
    context, producer_context, profile, refusal_reason, typed_producer_metadata_with_dense_variants,
};
use super::*;
use tenta_core_types::SchemaId;

/// The Qwen3-ASR 1.7B block, as `goldens/profile-bodies.json` (`qwen3_asr_v7`) packs it.
fn qwen3_asr_1_7b() -> AsrMetadata {
    AsrMetadata {
        mel_bins: 128,
        tower_layers: 24,
        tower_state: 1024,
        tower_heads: 16,
        tower_feed_forward: 4096,
        conv_channels: 480,
        chunk_frames: 100,
        window_chunks: 8,
        projection: 2048,
        audio_start_token: 151_669,
        audio_end_token: 151_670,
        audio_pad_token: 151_676,
        max_window_frames: 3000,
        epsilon_bits: 1e-5_f32.to_bits(),
    }
}

/// A tower small enough to lay out by hand beside the real decoder: one layer of width 8, the
/// decoder's hidden width as the projection.
fn small_audio() -> AsrMetadata {
    AsrMetadata {
        mel_bins: 16,
        tower_layers: 1,
        tower_state: 8,
        tower_heads: 2,
        tower_feed_forward: 16,
        conv_channels: 4,
        chunk_frames: 16,
        window_chunks: 2,
        projection: 2048,
        max_window_frames: 64,
        ..qwen3_asr_1_7b()
    }
}

fn source_hash(value: u8) -> ContentHash {
    ContentHash::new(
        SchemaId::of_source("tentaforge-model-source").expect("schema"),
        [value; 32],
    )
}

/// The decoder of the real shape as the dense `qwen3` table lays a converted file out.
fn decoder() -> ResidentMetadata {
    decoder_of(asr_shapes()[0])
}

/// A decoder of `shape` as the dense `qwen3` table lays a converted file out.
fn decoder_of(shape: ModelShape) -> ResidentMetadata {
    typed_producer_metadata_with_dense_variants(
        ResidentProfileKind::Qwen3Dense,
        false,
        false,
        Some(shape),
    )
}

/// The small tower's tensors as a file would hold them: past the decoder's last source byte, back to back.
fn tower_spans(audio: &AsrMetadata, decoder: &ResidentMetadata) -> Vec<AsrSourceSpan> {
    let mut offset = decoder
        .sources
        .iter()
        .map(|source| source.source_byte_offset + source.source_byte_length)
        .max()
        .expect("decoder sources");
    asr_tower_source_names(audio)
        .into_iter()
        .map(|name| {
            let (dimensions, class) =
                asr_tower_source_dimensions(audio, &name).expect("dimensions");
            let length = vision_source_length(&dimensions, class).expect("length");
            let span = AsrSourceSpan {
                name,
                offset,
                length,
                dimensions,
                encoding: class,
                content_hash: source_hash(44),
            };
            offset += length;
            span
        })
        .collect()
}

/// The wire bytes of `metadata` under the Qwen3-ASR profile: the codec's whole structural check.
fn encoded(metadata: &ResidentMetadata) -> ExecutionArtifactResult<Vec<u8>> {
    metadata.encode(&producer_context(metadata, profile("qwen3-asr")))
}

fn small_model() -> ResidentMetadata {
    small_model_of(asr_shapes()[0]).expect("the small model")
}

/// The small tower beside a decoder of `shape`, the tower projecting to the decoder's width.
fn small_model_of(shape: ModelShape) -> ExecutionArtifactResult<ResidentMetadata> {
    let decoder = decoder_of(shape);
    let audio = AsrMetadata {
        projection: u32::try_from(shape.hidden).expect("a width"),
        ..small_audio()
    };
    let mut spans: Vec<AsrSourceSpan> = decoder
        .sources
        .iter()
        .map(|source| AsrSourceSpan {
            name: source.name.clone(),
            offset: source.source_byte_offset,
            length: source.source_byte_length,
            dimensions: source.source_dimensions.clone(),
            encoding: source.source_encoding,
            content_hash: source.source_content_hash.clone(),
        })
        .collect();
    spans.extend(tower_spans(&audio, &decoder));
    asr_resident_metadata(
        audio,
        decoder.shape,
        decoder.model_snapshot_hash.clone(),
        &decoder.sources[0].source_artifact_hash,
        &spans,
    )
}

/// The decoder half of the builder's metadata is the dense `qwen3` table's own layout of a converted file: every destination field,
/// layer record, region and association equals the test fixture that table is checked with.
#[test]
fn the_builders_decoder_is_the_dense_tables_layout() {
    let built = small_model();
    let dense = decoder();
    let count = dense.sources.len();
    assert_eq!(built.sources[..count], dense.sources[..]);
    assert_eq!(built.layers, dense.layers);
    assert_eq!(built.regions, dense.regions);
    assert_eq!(built.head_source_index, dense.head_source_index);
    assert_eq!(built.embedding_source_index, dense.embedding_source_index);
    assert_eq!(
        built.output_norm_source_index,
        dense.output_norm_source_index
    );
    assert_eq!(built.shape, dense.shape);
}

#[test]
fn the_real_block_encodes_to_its_independent_golden() {
    let block = qwen3_asr_1_7b();
    block.admit().expect("the block is admitted");
    let mut writer = Writer::with_capacity(AsrMetadata::encoded_len()).expect("writer");
    block.encode(&mut writer);
    assert_eq!(
        writer.bytes,
        include_bytes!("../goldens/qwen3-asr-audio-v7.bin").as_slice()
    );
    let mut reader = Reader {
        bytes: &writer.bytes,
        pos: 0,
    };
    assert_eq!(AsrMetadata::decode(&mut reader).expect("decodes"), block);
}

#[test]
fn the_rows_of_a_window_are_the_references_arithmetic() {
    let block = qwen3_asr_1_7b();
    assert_eq!(block.rows_per_chunk(), 13);
    assert_eq!(block.frequency_bins(), 16);
    assert_eq!(block.conv_out_width(), 7_680);
    assert_eq!(block.max_rows(), 390);
    for (frames, rows) in [
        (1, 1),
        (51, 7),
        (99, 13),
        (100, 13),
        (1_541, 201),
        (3_000, 390),
    ] {
        assert_eq!(block.rows_for_frames(frames), rows, "{frames}");
    }
}

#[test]
fn the_real_tower_names_and_dimensions_are_the_pinned_releases() {
    let block = qwen3_asr_1_7b();
    let names = asr_tower_source_names(&block);
    // 24 layers of 16 tensors, three convolutions with a bias each, conv_out, ln_post (2), the table, two projections (4)
    assert_eq!(names.len(), 24 * 16 + 6 + 1 + 2 + 1 + 4);
    assert!(names.windows(2).all(|pair| pair[0] < pair[1]));
    let dimensions = |name: &str| asr_tower_source_dimensions(&block, name).expect("a tower name");
    assert_eq!(dimensions("a.conv1.weight"), (vec![9, 480], 1));
    assert_eq!(dimensions("a.conv2.weight"), (vec![4_320, 480], 1));
    assert_eq!(dimensions("a.conv_out.weight"), (vec![7_680, 1_024], 1));
    assert_eq!(dimensions("a.position_embd.weight"), (vec![1_024, 13], 0));
    assert_eq!(
        dimensions("a.blk.23.ffn_up.weight"),
        (vec![1_024, 4_096], 1)
    );
    assert_eq!(
        dimensions("a.blk.23.ffn_down.weight"),
        (vec![4_096, 1_024], 1)
    );
    assert_eq!(dimensions("a.proj2.weight"), (vec![1_024, 2_048], 1));
    assert_eq!(dimensions("a.proj2.bias"), (vec![2_048], 0));
    assert!(asr_tower_source_dimensions(&block, "a.blk.24.ffn_up.weight").is_err());
    assert!(asr_tower_source_dimensions(&block, "a.blk.01.ffn_up.weight").is_err());
    assert!(asr_tower_source_dimensions(&block, "blk.0.ffn_up.weight").is_err());
}

#[test]
fn a_small_tower_beside_the_real_decoder_is_admitted_and_round_trips() {
    let metadata = small_model();
    let encoded = encoded(&metadata).expect("the model is admitted");
    // decoded against a finalized manifest, which holds every tensor, span and region to the metadata
    let decoded = ResidentMetadata::decode(
        &encoded,
        &context(&metadata, &encoded, profile("qwen3-asr")),
    )
    .expect("decodes against its manifest");
    assert_eq!(decoded, metadata);
    assert_eq!(decoded.metadata_version, 7);
    assert_eq!(decoded.architecture_name, "qwen3-asr");
    assert!(decoded.audio.is_some());
    // the decoder's sources keep their dense `qwen3` indices and the tower's follow them
    let decoder_count = decoder().sources.len();
    assert!(
        decoded.sources[..decoder_count]
            .iter()
            .all(|source| !source.name.starts_with(ASR_TOWER_PREFIX))
    );
    assert!(
        decoded.sources[decoder_count..]
            .iter()
            .all(|source| source.name.starts_with(ASR_TOWER_PREFIX))
    );
}

#[test]
fn the_tower_follows_the_decoder_in_both_spans() {
    let metadata = small_model();
    let decoder_count = decoder().sources.len();
    let (weights, metadata_offset) = asr_layout(&metadata).expect("layout");
    let mut cursor_weights = 0_u64;
    let mut cursor_constants = 0_u64;
    for source in &metadata.sources[decoder_count..] {
        if source.destination_span == WEIGHTS_SPAN_KIND {
            assert!(source.destination_offset >= cursor_weights);
            assert_eq!(source.destination_offset % 256, 0);
            cursor_weights = source.destination_offset + source.destination_length;
        } else {
            assert!(source.destination_offset >= cursor_constants);
            cursor_constants = source.destination_offset + source.destination_length;
        }
    }
    assert_eq!(weights % 256, 0);
    assert!(weights >= cursor_weights);
    assert_eq!(metadata_offset % 8, 0);
    assert!(metadata_offset >= cursor_constants);
    let first_tower_plane = metadata.sources[decoder_count..]
        .iter()
        .find(|source| source.destination_span == WEIGHTS_SPAN_KIND)
        .expect("a tower plane");
    let decoder_end = metadata.sources[..decoder_count]
        .iter()
        .filter(|source| source.destination_span == WEIGHTS_SPAN_KIND)
        .map(|source| source.destination_offset + source.destination_length)
        .max()
        .expect("decoder planes");
    assert!(first_tower_plane.destination_offset >= decoder_end);
}

#[test]
fn every_rule_of_the_amendment_refuses_its_own_violation() {
    let good = small_model();
    encoded(&good).expect("the fixture is admitted");
    let decoder_count = decoder().sources.len();
    let reason_of =
        |metadata: &ResidentMetadata| encoded(metadata).expect_err("refused").to_string();
    let tower_index = |metadata: &ResidentMetadata, name: &str| {
        metadata
            .sources
            .iter()
            .position(|source| source.name == name)
            .expect("a tower source")
    };

    // the audio block belongs to this profile alone
    let mut elsewhere = typed_producer_metadata_with_dense_variants(
        ResidentProfileKind::Qwen3Dense,
        false,
        false,
        Some(asr_shapes()[0]),
    );
    elsewhere.audio = Some(small_audio());
    assert!(
        refusal_reason(&elsewhere, "amd-qwen3-dense").contains("audio block is not admitted"),
        "{}",
        refusal_reason(&elsewhere, "amd-qwen3-dense")
    );
    // and the dense table does not stand in for this one: the same decoder without the block is another profile's
    assert!(encoded(&decoder()).is_err());
    // a version-7 section under another profile is refused by its domain and block, not read as a dense one
    let mut seven = elsewhere.clone();
    seven.audio = Some(small_audio());
    seven.metadata_version = 7;
    assert!(
        refusal_reason(&seven, "amd-qwen3-dense").contains("not admitted"),
        "{}",
        refusal_reason(&seven, "amd-qwen3-dense")
    );
    let mut version = good.clone();
    version.metadata_version = 1;
    assert!(
        reason_of(&version).contains("header is not canonical"),
        "{}",
        reason_of(&version)
    );

    // a block that is not a geometry
    for (mutate, reason) in [
        (
            (|a: &mut AsrMetadata| a.tower_heads = 3) as fn(&mut AsrMetadata),
            "audio block is not a Qwen3-ASR geometry",
        ),
        (
            |a| a.audio_pad_token = a.audio_start_token,
            "not a Qwen3-ASR geometry",
        ),
        (|a| a.max_window_frames = 3_001, "not a Qwen3-ASR geometry"),
        (
            |a| a.epsilon_bits = f32::NAN.to_bits(),
            "not a Qwen3-ASR geometry",
        ),
        (|a| a.chunk_frames = 0, "not a Qwen3-ASR geometry"),
    ] {
        let mut changed = good.clone();
        mutate(changed.audio.as_mut().expect("block"));
        assert!(
            reason_of(&changed).contains(reason),
            "{}",
            reason_of(&changed)
        );
    }

    // the projection is the decoder's hidden width
    let mut projection = good.clone();
    projection.audio.as_mut().expect("block").projection = 1024;
    assert!(
        reason_of(&projection).contains("header is not canonical"),
        "{}",
        reason_of(&projection)
    );

    // a decoder shape the kernels do not compute (a head width the attention does not take)
    let mut shape = good.clone();
    shape.shape.head_dim = 80;
    shape.shape.rotary_dim = 80;
    shape.shape.kv_elements = 8 * 80;
    assert!(
        reason_of(&shape).contains("header is not canonical"),
        "{}",
        reason_of(&shape)
    );

    // a tower source: dropped, renamed, another dimension, another encoding, another offset, overlapping bytes
    let mut dropped = good.clone();
    dropped.sources.pop();
    assert!(
        reason_of(&dropped).contains("source count does not match shape"),
        "{}",
        reason_of(&dropped)
    );
    let mut renamed = good.clone();
    renamed.sources[decoder_count].name = "a.zzz".to_owned();
    assert!(
        reason_of(&renamed).contains("tower source name set is not canonical"),
        "{}",
        reason_of(&renamed)
    );
    let q = tower_index(&good, "a.blk.0.attn_q.weight");
    let mut dimension = good.clone();
    dimension.sources[q].source_dimensions = vec![8, 9];
    assert!(
        reason_of(&dimension).contains("tower source encoding or layout is invalid"),
        "{}",
        reason_of(&dimension)
    );
    let mut encoding = good.clone();
    encoding.sources[q].source_encoding = 2;
    encoding.sources[q].destination_encoding = 2;
    assert!(
        reason_of(&encoding).contains("tower source encoding or layout is invalid"),
        "{}",
        reason_of(&encoding)
    );
    let mut offset = good.clone();
    offset.sources[q].destination_offset += 256;
    assert!(
        reason_of(&offset).contains("tower constructor order is invalid"),
        "{}",
        reason_of(&offset)
    );
    let mut overlap = good.clone();
    overlap.sources[q].source_byte_offset = good.sources[decoder_count].source_byte_offset;
    assert!(
        reason_of(&overlap).contains("source ranges overlap"),
        "{}",
        reason_of(&overlap)
    );

    // a decoder source carrying the tower's prefix, and a decoder source gone
    let mut prefixed = good.clone();
    prefixed.sources[0].name = "a.blk.0.attn_k.weight".to_owned();
    assert!(
        reason_of(&prefixed).contains("tower prefix"),
        "{}",
        reason_of(&prefixed)
    );
    let mut missing = good.clone();
    missing.sources.remove(1);
    assert!(
        reason_of(&missing).contains("source count does not match shape"),
        "{}",
        reason_of(&missing)
    );
}

/// **Any decoder shape the kernels compute is admitted, another refused by the fact that failed** (ADR-0070, 6c): a
/// smaller `qwen3` decoder beside the tower builds, encodes and decodes as the 1.7B's does; a head width the attention
/// does not take, a rotary narrower than the head, grouped heads that do not divide and a routed block are each refused
/// by name, before anything is laid out.
#[test]
fn any_decoder_shape_the_kernels_compute_is_admitted_and_another_is_refused_by_name() {
    let smaller = ModelShape {
        layers: 4,
        hidden: 1_024,
        feed_forward: 3_072,
        query_heads: 16,
        kv_heads: 8,
        head_dim: 64,
        kv_elements: 512,
        rotary_dim: 64,
        rope_base: 500_000.0,
        ..asr_shapes()[0]
    };
    let metadata = small_model_of(smaller).expect("a smaller decoder is admitted");
    let wire = encoded(&metadata).expect("and encodes");
    let decoded = ResidentMetadata::decode(&wire, &context(&metadata, &wire, profile("qwen3-asr")))
        .expect("and decodes against its manifest");
    assert_eq!(decoded.shape, smaller);

    // refused at the builder's first word, before a span is read
    let refused = |shape: ModelShape| {
        let metadata = small_model();
        asr_resident_metadata(
            AsrMetadata {
                projection: u32::try_from(shape.hidden).expect("a width"),
                ..small_audio()
            },
            shape,
            metadata.model_snapshot_hash.clone(),
            &metadata.sources[0].source_artifact_hash,
            &[],
        )
        .expect_err("refused")
        .to_string()
    };
    let reason = refused(ModelShape {
        head_dim: 80,
        kv_elements: 8 * 80,
        rotary_dim: 80,
        ..asr_shapes()[0]
    });
    assert!(reason.contains("head width 80"), "{reason}");
    let reason = refused(ModelShape {
        rotary_dim: 64,
        ..asr_shapes()[0]
    });
    assert!(reason.contains("rotary width 64"), "{reason}");
    let reason = refused(ModelShape {
        query_heads: 12,
        ..asr_shapes()[0]
    });
    assert!(reason.contains("12 query heads"), "{reason}");
    let reason = refused(ModelShape {
        feed_forward: 6_100,
        ..asr_shapes()[0]
    });
    assert!(reason.contains("feed-forward width 6100"), "{reason}");
    assert!(admit_asr_decoder(&asr_shapes()[0]).is_ok());
}

/// **A tower tensor of the wrong dimensions is refused by its name** and what the audio block names for it.
#[test]
fn a_tower_tensor_of_the_wrong_dimensions_is_refused_by_name() {
    let decoder = decoder();
    let audio = small_audio();
    let mut spans: Vec<AsrSourceSpan> = decoder
        .sources
        .iter()
        .map(|source| AsrSourceSpan {
            name: source.name.clone(),
            offset: source.source_byte_offset,
            length: source.source_byte_length,
            dimensions: source.source_dimensions.clone(),
            encoding: source.source_encoding,
            content_hash: source.source_content_hash.clone(),
        })
        .collect();
    let mut tower = tower_spans(&audio, &decoder);
    let wrong = tower
        .iter_mut()
        .find(|span| span.name.ends_with("blk.0.attn_q.weight"))
        .expect("the query plane");
    wrong.dimensions.reverse();
    wrong.dimensions[0] += 1;
    spans.extend(tower);
    let reason = asr_resident_metadata(
        audio,
        decoder.shape,
        decoder.model_snapshot_hash.clone(),
        &decoder.sources[0].source_artifact_hash,
        &spans,
    )
    .expect_err("refused")
    .to_string();
    assert!(reason.contains("blk.0.attn_q.weight"), "{reason}");
}
