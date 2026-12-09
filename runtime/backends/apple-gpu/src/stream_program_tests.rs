// =============================================================================
// File: stream_program_tests.rs
// Description: The Stream program's host half: a small routed-stream image planned at this backend's strides through the
//              shared plan, every plane read by a Metal product; Qwen4-35B-A3B's seat page and position bytes; the
//              refusals by name of an MLX affine record, another schedule class and a shape outside the kernels.
// Example: cargo test -p tenta-backend-apple-gpu --lib stream_program
// =============================================================================

use super::*;
use tenta_core_types::{ContentHash, ModelShape, MoeShape, RecurrenceShape, SchemaId, StreamShape};
use tenta_execution_artifact::{
    ResidentMetadataSource, STREAM_GGUF_BF16, STREAM_GGUF_F32, STREAM_GGUF_Q4_K, STREAM_GGUF_Q8_0,
    StreamTensors,
};

/// **The kinds this slice's plans hold, read as the dense engine's `kernel_block_bytes` and `format_of` read them**
/// (that module is built only beside the device): the interleaved `Q4_K`, `Q6_K` and `Q8_0` steps and resident `BF16`.
fn format(kind: Kind) -> AppleResult<BlockFormat> {
    match kind {
        Kind::Q4 => Ok(BlockFormat::Q4K),
        Kind::Q6 => Ok(BlockFormat::Q6K),
        Kind::Q8 => Ok(BlockFormat::Q8Step),
        Kind::Bf16 => Ok(BlockFormat::Bf16),
        Kind::Affine(setting) => Ok(BlockFormat::Affine(setting)),
        other => Err(AppleRefusal::NotComputed(format!("{other:?}"))),
    }
}

fn stride(kind: Kind) -> usize {
    format(kind).map_or(0, BlockFormat::block_bytes)
}

const PRODUCTS: MetalProducts = MetalProducts { stride, format };

fn hash(byte: u8) -> ContentHash {
    ContentHash::new(
        SchemaId::new("tentaforge-model-source", 1).expect("a schema"),
        [byte; 32],
    )
}

/// **A small routed-stream shape** at widths the interleaved layouts take (rows and contractions of whole 256-value
/// steps): four layers of 256 (the fourth a sparse attention of two query heads over one key head of 256), Gated
/// DeltaNet of one key and two value heads of 128, four experts of 256 (two used) and a shared one of 256, a stream of
/// two branches of rank 256, an indexer of two heads of 128 over blocks of four, the table of two heads of 128 at
/// layer 1.
fn small_shape() -> ModelShape {
    ModelShape {
        kv_layout: None,
        layers: 4,
        hidden: 256,
        feed_forward: 256,
        query_heads: 2,
        kv_heads: 1,
        head_dim: 256,
        kv_elements: 256,
        rotary_dim: 64,
        rope_base: 10_000_000.0,
        epsilon: 1.0e-6,
        context: 4_096,
        vocabulary: 512,
        recurrence: Some(RecurrenceShape {
            state: 128,
            key_heads: 1,
            value_heads: 2,
            conv_kernel: 4,
            full_attention_interval: 4,
        }),
        moe: Some(MoeShape {
            expert_count: 4,
            top_k: 2,
            expert_width: 256,
            shared_experts: 1,
            shared_width: 256,
            moe_layers: 4,
            shared_gate: true,
        }),
        stream: Some(StreamShape {
            branches: 2,
            branch_rank: 256,
            index_heads: 2,
            index_kv_heads: 1,
            index_head_dim: 128,
            index_budget: 64,
            index_block: 4,
            table_layer: 1,
            table_rows: 1_024,
            table_width: 128,
            table_heads: 2,
            table_conv_kernel: 4,
            table_conv_dilation: 3,
            draft_layers: 0,
        }),
    }
}

/// Qwen4-35B-A3B's shape, as its own file states it (the shared tests' figures).
fn qwen4_35b_a3b_shape() -> ModelShape {
    ModelShape {
        kv_layout: None,
        layers: 40,
        hidden: 2_048,
        feed_forward: 512,
        query_heads: 16,
        kv_heads: 2,
        head_dim: 256,
        kv_elements: 512,
        rotary_dim: 64,
        rope_base: 10_000_000.0,
        epsilon: 1.0e-6,
        context: 262_144,
        vocabulary: 248_320,
        recurrence: Some(RecurrenceShape {
            state: 128,
            key_heads: 16,
            value_heads: 32,
            conv_kernel: 4,
            full_attention_interval: 4,
        }),
        moe: Some(MoeShape {
            expert_count: 256,
            top_k: 8,
            expert_width: 512,
            shared_experts: 1,
            shared_width: 512,
            moe_layers: 40,
            shared_gate: true,
        }),
        stream: Some(StreamShape {
            branches: 4,
            branch_rank: 256,
            index_heads: 4,
            index_kv_heads: 1,
            index_head_dim: 128,
            index_budget: 2_048,
            index_block: 4,
            table_layer: 1,
            table_rows: 160_003_584,
            table_width: 128,
            table_heads: 16,
            table_conv_kernel: 4,
            table_conv_dilation: 3,
            draft_layers: 1,
        }),
    }
}

/// The bytes `values` of `encoding` take as a llama.cpp file stores them.
fn stored_bytes(encoding: u32, values: u64) -> u64 {
    match encoding {
        STREAM_GGUF_Q8_0 => values / 32 * 34,
        STREAM_GGUF_Q4_K => values / 256 * 144,
        STREAM_GGUF_BF16 => values * 2,
        _ => values * 4,
    }
}

/// **The metadata of a llama.cpp `qwen4exp` file of `shape`**: every tensor of the shared list a source in the first
/// encoding it admits (`Q4_K` for the experts, `Q8_0` for the products, `F32` for the vectors), laid one after another as
/// stored, in byte order of their names.
fn image_of(shape: ModelShape) -> ResidentMetadata {
    let tensors = StreamTensors::of(&shape, false).expect("the shared tensor list");
    let mut offset = 0;
    let mut sources: Vec<ResidentMetadataSource> = tensors
        .all()
        .map(|tensor| {
            let encoding = [STREAM_GGUF_Q4_K, STREAM_GGUF_Q8_0, STREAM_GGUF_F32]
                .into_iter()
                .find(|code| tensor.encodings.contains(code))
                .unwrap_or(tensor.encodings[0]);
            let dimensions = match (tensor.n, tensor.outer) {
                (1, 1) => vec![tensor.k],
                (n, 1) => vec![tensor.k, n],
                (n, outer) => vec![tensor.k, n, outer],
            };
            let length = stored_bytes(encoding, tensor.values());
            let source = ResidentMetadataSource {
                name: tensor.name.clone(),
                source_artifact_hash: hash(1),
                source_byte_offset: offset,
                source_byte_length: length,
                source_dimensions: dimensions,
                source_encoding: encoding,
                source_content_hash: hash(2),
                destination_span: 0,
                destination_offset: offset,
                destination_length: length,
                destination_rows: 0,
                destination_columns: 0,
                destination_groups: 0,
                destination_encoding: encoding,
                destination_group_shift: 0,
                destination_row_padding: 0,
                destination_block_bytes: 0,
                destination_alignment: 4_096,
            };
            offset += length;
            source
        })
        .collect();
    sources.sort_by(|left, right| left.name.as_bytes().cmp(right.name.as_bytes()));
    ResidentMetadata {
        metadata_version: 8,
        model_snapshot_hash: hash(3),
        architecture_name: "qwen4exp".to_owned(),
        shape,
        attention_kinds: Vec::new(),
        embedding_scale_bits: 0,
        per_layer_input: 0,
        speech: None,
        voice: None,
        vision: None,
        audio: None,
        moe: None,
        routed_stream: None,
        post_norm: None,
        gemma4: None,
        sources,
        layers: Vec::new(),
        head_source_index: 0,
        output_norm_source_index: 0,
        embedding_source_index: 0,
        schedule_class: STREAM_SCHEDULE_CLASS,
        regions: Vec::new(),
    }
}

/// **A routed-stream image is planned at this backend's strides**: the shared plan places every tensor, each plane in a
/// layout a Metal product reads (the experts `Q4_K` interleaved, the products ADR-0016's `Q8_0` step), its figures the
/// shape's, the seat's page every Gated DeltaNet layer's half state and window, the n-gram history and the indexer's
/// rings, and a position the attention layer's key, value and pooled-key share.
///
/// **Mutation.** Drop a plane from `program_planes`, or let the seat page leave out the history or the rings: the
/// counts below no longer hold.
#[test]
fn a_routed_stream_image_is_planned_at_this_backends_strides() {
    let image = image_of(small_shape());
    let program = stream_program_plan(&image, &PRODUCTS).expect("the plan");
    let f = program.figures;
    assert_eq!(
        (f.layers, f.attention_layers(), f.stream_width()),
        (4, 1, 512)
    );
    // three recurrent layers of nine planes' worth (qkv, gate, alpha, beta, output, three expert stacks) and an
    // attention layer's seven, each layer's seven stream planes, the indexer's two, the n-gram, final mixer and head
    let planes = program_planes(&program.plan);
    assert_eq!(planes.len(), 3 * 8 + 7 + 4 * 7 + 2 + 4 + 1);
    assert!(planes.iter().all(|(_, plane)| format(plane.kind).is_ok()));
    let layer = &program.plan.layers[0];
    assert_eq!(layer.ffn_gate.kind, tenta_schedule::plane::Kind::Q4);
    assert_eq!(layer.ffn_gate.rows, 256, "one expert's plane");
    assert_eq!(
        layer.qkv.expect("qkv").kind,
        tenta_schedule::plane::Kind::Q8
    );
    // a half state of two heads of 128 squared and a window of three rows of 512 channels, each recurrent layer
    let recurrent = [2 * 128 * 128 * 2, 3 * 512 * 4];
    assert_eq!(program.seat.recurrent, recurrent.repeat(3));
    assert_eq!(program.seat.history, 9 * 512 * 4);
    assert_eq!(program.seat.rings, 4 * 128 * 4);
    assert_eq!(program.position_bytes, 4 * 256 + 128 * 2 / 4);
}

/// **Qwen4-35B-A3B's page and position**: thirty Gated DeltaNet layers of 32 half states of 128 squared and windows of
/// three rows of 8,192 channels, nine stream rows of 8,192, ten rings of four 128-wide keys; a position 21,120 bytes
/// (ten layers' two key heads of 256 in `f16` for keys and values, and 64 bytes of pooled key), NVIDIA's figure.
#[test]
fn qwen4_35b_a3b_s_seat_page_and_position_are_its_shapes() {
    let f = StreamFigures::of(&qwen4_35b_a3b_shape()).expect("the figures");
    let seat = stream_seat_bytes(&f).expect("the page");
    assert_eq!(seat.recurrent.len(), 60);
    assert_eq!(
        seat.total(),
        30 * (32 * 128 * 128 * 2 + 3 * 8_192 * 4) + 9 * 8_192 * 4 + 10 * 4 * 128 * 4
    );
    assert_eq!(stream_position_bytes(&f).expect("the position"), 21_120);
    admit_figures(&f).expect("the kernels hold it");
}

/// **What the program does not read is refused by name**: an MLX release's affine record (no profile row places it),
/// another schedule class, an attention head past the Metal attention, an indexer block that does not divide the
/// pool's.
#[test]
fn what_the_program_does_not_read_is_refused_by_name() {
    let mut image = image_of(small_shape());
    let name = image.sources[3].name.clone();
    image.sources[3].source_encoding = tenta_core_types::encoding_code::MLX_AFFINE_SOURCE;
    let refusal = stream_program_plan(&image, &PRODUCTS)
        .expect_err("an affine record")
        .to_string();
    assert!(
        refusal.contains(&name) && refusal.contains(STREAM_RELEASE_WAITS),
        "{refusal}"
    );

    let mut image = image_of(small_shape());
    image.schedule_class = 1;
    let refusal = stream_program_plan(&image, &PRODUCTS)
        .expect_err("class 1")
        .to_string();
    assert!(refusal.contains("schedule class 5, not 1"), "{refusal}");

    let base = StreamFigures::of(&small_shape()).expect("the figures");
    let mut wide = base;
    wide.head_dim = 512;
    let refusal = admit_figures(&wide).expect_err("a wide head").to_string();
    assert!(refusal.contains("wider than the 256"), "{refusal}");
    let mut odd = base;
    odd.index_block = 3;
    let refusal = admit_figures(&odd)
        .expect_err("a block of three")
        .to_string();
    assert!(
        refusal.contains("does not divide the pool's block of 16"),
        "{refusal}"
    );
}
