// =============================================================================
// File: stream_program_tests.rs
// Description: The Stream program's host half: a small routed-stream image planned at this backend's strides through the
//              shared plan, every plane read by a Metal product; Qwen4-35B-A3B's seat page and position bytes; the
//              refusals by name of an affine record in llama.cpp's form, another schedule class and a shape outside the
//              kernels; and the landing (slice 2): a small image of each form, a llama.cpp GGUF's and an MLX release's,
//              landed into the program's arena directly and through a `ModelLoad` that reserves it at the first weights
//              write, held to the shared landing plane by plane and to the conventions vector by vector.
// Example: cargo test -p tenta-backend-apple-gpu --lib stream_program
// =============================================================================

use super::*;
use tenta_core_types::{ContentHash, ModelShape, MoeShape, RecurrenceShape, SchemaId, StreamShape};
use tenta_execution_artifact::{
    ResidentMetadataSource, STREAM_GGUF_BF16, STREAM_GGUF_F32, STREAM_GGUF_Q4_K, STREAM_GGUF_Q8_0,
    StreamTensors,
};

fn hash(byte: u8) -> ContentHash {
    ContentHash::new(
        SchemaId::of_source("tentaforge-model-source").expect("a schema"),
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
            gdp: None,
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
            gdp: None,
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
        vox: None,
        nemochonk: None,
        muse_glimmer: None,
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
    let program = stream_program_plan(&image).expect("the plan");
    let f = program.figures;
    assert_eq!(
        (f.layers, f.attention_layers(), f.stream_width()),
        (4, 1, 512)
    );
    // three recurrent layers of nine planes' worth (qkv, gate, alpha, beta, output, three expert stacks) and an
    // attention layer's seven, each layer's seven stream planes, the indexer's two, the n-gram, final mixer and head
    let planes = program_planes(&program.plan);
    assert_eq!(planes.len(), 3 * 8 + 7 + 4 * 7 + 2 + 4 + 1);
    assert!(
        planes
            .iter()
            .all(|(_, plane)| program_format(plane.kind).is_ok())
    );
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
    let seat = stream_seat_bytes(&f, false).expect("the page");
    assert_eq!(seat.recurrent.len(), 60);
    assert_eq!(
        seat.total(),
        30 * (32 * 128 * 128 * 2 + 3 * 8_192 * 4) + 9 * 8_192 * 4 + 10 * 4 * 128 * 4
    );
    assert_eq!(stream_position_bytes(&f).expect("the position"), 21_120);
    admit_figures(&f).expect("the kernels hold it");
}

/// **The smallest pool's seat records are Qwen4-35B-A3B's own at the state width the load resolved** (the host's floor of
/// one budget, `ApplePricing::seat_records`): a state record is the engine's every recurrent place in whole pages (each
/// Gated DeltaNet layer's state and window, the n-gram history, each ring), and the checkpoint a copy of that set beside
/// the replay rows; on the bf16 road (`f32` state) each record is 30 MiB larger, a layer's half state of 1 MiB doubled.
///
/// **Mutation caught.** The pricing kept at the half state under the bf16 road (the f32 figure is the half one), or the
/// Stream program's history and rings left out (the record is not the engine's page).
#[test]
fn the_smallest_pools_seat_records_are_the_stream_programs_at_its_state_width() {
    use tenta_pool_runtime::Pricing as _;
    let shape = qwen4_35b_a3b_shape();
    let f = StreamFigures::of(&shape).expect("the figures");
    let repr = crate::placement::shape_repr(&shape);
    let page = 16_384_u64;
    let paged = |buffers: &[u64]| -> u64 { buffers.iter().map(|b| b.div_ceil(page) * page).sum() };
    let records = |state_f32: bool| {
        crate::placement::ApplePricing {
            page,
            stream_state_f32: state_f32,
        }
        .seat_records(&repr)
        .expect("a recurrent shape")
    };
    for state_f32 in [false, true] {
        let seat = stream_seat_bytes(&f, state_f32).expect("the page");
        let attention = f.attention_layers();
        let mut places = seat.recurrent.clone();
        places.push(seat.history);
        places.extend(std::iter::repeat_n(
            seat.rings / attention as u64,
            attention,
        ));
        let priced = records(state_f32);
        assert_eq!(
            priced.of(false),
            paged(&places),
            "the engine's page, f32 {state_f32}"
        );
        assert!(
            priced.verify > priced.of(false),
            "a checkpoint and its replay rows"
        );
    }
    let (half, wide) = (records(false), records(true));
    let grown = 30 * 32 * 128 * 128 * 2;
    assert_eq!(grown, 30 << 20);
    assert_eq!(wide.of(false) - half.of(false), grown, "a state record");
    assert_eq!(wide.verify - half.verify, grown, "a checkpoint");
    // no other engine reads the width
    let hybrid = tenta_device::plugin::repr::ModelShapeRepr {
        stream: tenta_device::plugin::repr::StreamShapeRepr::NONE,
        ..repr
    };
    let of = |state_f32: bool| {
        crate::placement::ApplePricing {
            page,
            stream_state_f32: state_f32,
        }
        .seat_records(&hybrid)
        .expect("a recurrent shape")
    };
    assert_eq!(of(true), of(false));
}

/// **The bf16 road and its `f32` state are decided by the metadata at the load** (`LoadPrecision::decide_stream_road`,
/// `crate::hybrid::stream::bf16_road_serves`): a llama.cpp image (`Q8_0` products, a `Q4_K` embedding) does not run the
/// road, so a preferred `BF16` entry is answered `NATIVE`, not computed, and the state stays half, and a required one
/// is refused by name and poisons the load, before anything is reserved.
///
/// **Mutation caught.** The load keeping the state `f32` for a model the road declines, or a required entry run as the
/// exact road.
#[test]
fn a_model_the_bf16_road_does_not_run_keeps_the_half_state() {
    use tenta_core_types::encoding_code::PLAN_BF16;
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let image = small_image(StreamForm::LlamaCpp);
    let program = stream_program_plan(&image.metadata).expect("the plan");
    assert!(!program.bf16_road_serves());
    let shape = image_snapshot(&image).shape;
    let asked = |requirement: u32| {
        crate::precision::resolve_plan_of(
            &[Role::request(
                role::PROMPT_ACTIVATION,
                requirement,
                PLAN_BF16,
                [0; 4],
            )],
            Some(&shape),
            Some(STREAM_SCHEDULE_CLASS),
        )
        .expect("asked on the Stream program")
    };
    let mut load: ModelLoad<Vec<u8>> = begun_under(&image, Some(asked(Role::PREFERRED)));
    assert!(
        load.precision().stream_state_f32(),
        "asked, before the metadata"
    );
    load.program_due().expect("the plan").expect("due");
    let precision = load.precision();
    assert!(!precision.prompt_bf16 && !precision.stream_state_f32());
    let answer = precision.answers[0];
    assert_eq!(
        (answer.encoding, answer.reason),
        (Role::NATIVE, Role::REASON_NOT_COMPUTED)
    );
    let mut load: ModelLoad<Vec<u8>> = begun_under(&image, Some(asked(Role::REQUIRED)));
    let refusal = load.program_due().expect_err("required").to_string();
    assert!(refusal.contains("bf16 activation road"), "{refusal}");
    assert!(load.poisoned());
}

/// **What the program does not read is refused by name**: an MLX affine record in a llama.cpp file (the shared list
/// keeps none in that form), another schedule class, an attention head past the Metal attention, an indexer block that
/// does not divide the pool's.
#[test]
fn what_the_program_does_not_read_is_refused_by_name() {
    let mut image = image_of(small_shape());
    let name = image.sources[3].name.clone();
    image.sources[3].source_encoding = tenta_core_types::encoding_code::MLX_AFFINE_SOURCE;
    let refusal = stream_program_plan(&image)
        .expect_err("an affine record")
        .to_string();
    assert!(
        refusal.contains(&name) && refusal.contains("encoding 184"),
        "{refusal}"
    );

    let mut image = image_of(small_shape());
    image.schedule_class = 1;
    let refusal = stream_program_plan(&image)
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

// ---- slice 2: the landing of a small image of each form ------------------------------------------------------------

use crate::model_load::{AdmittedManifest, ModelLoad};
use tenta_device::plugin::repr::{
    ContentHashRepr, ModelSnapshotRepr, ProfileRefRepr, SecurityEnvelope,
};
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, COMPONENT_CONSTANTS, COMPONENT_METADATA,
    COMPONENT_WEIGHTS, ExecutionManifest, ROUTED_STREAM_PROFILE_NAME, ResidentMetadataContext,
    ResidentProfile, STREAM_BINDING_SCHEMA_DIGEST, STREAM_BINDING_SCHEMA_ID,
    STREAM_BINDING_SCHEMA_VERSION, STREAM_MLX_AFFINE, STREAM_TABLE_TENSOR, StreamConvention,
    StreamJoins, StreamMetadata, StreamSourceSpan, StreamTable, StreamTableTensor, chunk_hash,
    chunk_leaves, resident_profiles, stream_manifest, stream_stored_resident_metadata,
    write_tree_hash,
};
use tenta_model_formats::qwen4exp_fixture::{EOS, table_config};
use tenta_schedule::stream::{StreamLanded, StreamTarget};

/// A zero-centred gain as both forms store it here: `w` in the release, already `1 + w` in a llama.cpp file.
const STORED_GAIN: f32 = 0.5;
/// `A_log` as the release stores it, and `ssm_a` as this llama.cpp file stores it (no kernel reads it as stored).
const STORED_DECAY: f32 = 1.0;
/// Every other vector's value, and every `BF16` matrix's.
const STORED_PLAIN: f32 = 0.25;
/// Every MLX affine matrix's scale and bias.
const AFFINE_SCALE: f32 = 0.25;
const AFFINE_BIAS: f32 = -0.5;

/// The small member's n-gram table hash (the format crate's fixture table, `table_config` and its end-of-text id).
fn table_hash() -> tenta_ngram::NgramHash {
    tenta_ngram::NgramHash::derive(&table_config(), EOS).expect("the fixture's table")
}

/// **The small shape at the program's widths**, its n-gram table the fixture's: [`small_shape`] with the table's rows,
/// heads and order, and a table width that makes its heads the hidden width.
fn landing_shape() -> ModelShape {
    let hash = table_hash();
    let mut shape = small_shape();
    let hidden = shape.hidden;
    let stream = shape.stream.as_mut().expect("a stream");
    stream.table_rows = usize::try_from(hash.table_rows()).expect("rows");
    stream.table_heads = hash.heads();
    stream.table_width = hidden / hash.heads();
    stream.table_conv_dilation = hash.order();
    shape
}

/// The MLX affine setting `(bits, group)` the release stores `name` in, `None` for `BF16`: the experts' gate and up at
/// 4 bits a group of 64, their down at 4 bits a group of 128, the attention's query at 8 bits a group of 64 and the
/// shared expert's gate (a one-row matrix the landing decodes into the vector arena) at 8 bits a group of 64.
fn release_affine(name: &str) -> Option<(u64, u64)> {
    if name.ends_with("ffn_gate_exps.weight") || name.ends_with("ffn_up_exps.weight") {
        Some((4, 64))
    } else if name.ends_with("ffn_down_exps.weight") {
        Some((4, 128))
    } else if name.ends_with("attn_q.weight") || name.ends_with("ffn_gate_inp_shexp.weight") {
        Some((8, 64))
    } else {
        None
    }
}

/// `count` bytes of a pattern seeded by `seed`.
fn pattern(count: u64, seed: u64) -> Vec<u8> {
    (0..count)
        .map(|at| ((at.wrapping_mul(131) + seed.wrapping_mul(17)) % 251) as u8)
        .collect()
}

fn bf16_of(value: f32, count: u64) -> Vec<u8> {
    ((value.to_bits() >> 16) as u16)
        .to_le_bytes()
        .repeat(usize::try_from(count).expect("small"))
}

fn f32_of(value: f32, count: u64) -> Vec<u8> {
    value
        .to_le_bytes()
        .repeat(usize::try_from(count).expect("small"))
}

/// The value a vector of `convention` stores.
fn stored_value(convention: StreamConvention) -> f32 {
    match convention {
        StreamConvention::ZeroCentred => STORED_GAIN,
        StreamConvention::LogDecay => STORED_DECAY,
        StreamConvention::Plain => STORED_PLAIN,
    }
}

/// **The value a kernel reads** of a vector of `convention` in `form`, written out: a llama.cpp file's as stored, the
/// release's gain `1 + w` and decay `−exp(A_log)` (in `f64`, rounded once).
fn landed_value(form: StreamForm, convention: StreamConvention) -> f32 {
    match (form, convention) {
        (StreamForm::Checkpoint, StreamConvention::ZeroCentred) => 1.0 + STORED_GAIN,
        (StreamForm::Checkpoint, StreamConvention::LogDecay) => {
            -(f64::from(STORED_DECAY).exp()) as f32
        }
        _ => stored_value(convention),
    }
}

/// **A small routed-stream image**: its resident metadata (through the shared codec, profile `qwen4-exp` version 3),
/// every source's bytes in the metadata's order, its encoded metadata, its admitted source and binding.
struct Image {
    metadata: ResidentMetadata,
    bytes: Vec<Vec<u8>>,
    metadata_bytes: Vec<u8>,
    admitted: AdmittedSourceDescriptor,
    binding: BindingSchemaExpectation,
    profile: &'static ResidentProfile,
}

fn content(schema: &str, byte: u8) -> ContentHash {
    ContentHash::new(SchemaId::of_source(schema).expect("a schema"), [byte; 32])
}

/// **A small image of `form`** over [`landing_shape`]: the shared tensor list in the form's pairs (llama.cpp's merged
/// residual, `qkv`/`gate` and `beta`/`alpha` pairs and split experts; the checkpoint's every pair split and its indexer
/// joined), each tensor a source as that form stores it. A llama.cpp file: the experts `Q4_K`, the products `Q8_0`, the
/// vectors `F32` (`BF16` where the list keeps no other). A release: [`release_affine`]'s tensors MLX affine (codes,
/// `BF16` scales and biases), every other tensor `BF16`. Vectors hold [`stored_value`], matrices a pattern; the table one
/// `F16` tensor of the file past every source.
#[allow(clippy::too_many_lines)]
fn small_image(form: StreamForm) -> Image {
    let shape = landing_shape();
    let joins = match form {
        StreamForm::LlamaCpp => StreamJoins::llama_cpp(false),
        StreamForm::Checkpoint => StreamJoins {
            gate_up: false,
            down_inject: false,
            qkv_gate: false,
            beta_alpha: false,
            index_qk: true,
        },
    };
    let tensors =
        tenta_execution_artifact::StreamTensors::of_layout(&shape, form, joins).expect("the list");
    let identity = content("gguf-artifact", 9);
    let mut spans = Vec::new();
    let mut payloads: Vec<(String, Vec<u8>)> = Vec::new();
    let mut offset = 0_u64;
    let mut push = |name: String, dimensions: Vec<u64>, encoding: u32, bytes: Vec<u8>| {
        spans.push(StreamSourceSpan {
            name: name.clone(),
            offset,
            length: bytes.len() as u64,
            dimensions,
            encoding,
            content_hash: content("tentaforge-model-source", 2),
        });
        offset += bytes.len() as u64;
        payloads.push((name, bytes));
    };
    for (seed, tensor) in (1_u64..).zip(tensors.all()) {
        let rows: Vec<u64> = [tensor.n, tensor.outer]
            .into_iter()
            .filter(|extent| *extent != 1)
            .collect();
        let dimensions = |columns: u64| {
            let mut dimensions = vec![columns];
            dimensions.extend(&rows);
            dimensions
        };
        let values = tensor.values();
        let vector = tensor.n == 1 && tensor.outer == 1;
        match form {
            StreamForm::LlamaCpp => {
                let encoding = [
                    STREAM_GGUF_Q4_K,
                    STREAM_GGUF_Q8_0,
                    STREAM_GGUF_F32,
                    STREAM_GGUF_BF16,
                ]
                .into_iter()
                .find(|code| tensor.encodings.contains(code))
                .expect("a llama.cpp encoding");
                let value = stored_value(tensor.convention);
                let bytes = match encoding {
                    STREAM_GGUF_F32 => f32_of(value, values),
                    STREAM_GGUF_BF16 => bf16_of(value, values),
                    other => pattern(stored_bytes(other, values), seed),
                };
                let dimensions = if vector {
                    vec![tensor.k]
                } else {
                    dimensions(tensor.k)
                };
                push(tensor.name.clone(), dimensions, encoding, bytes);
            }
            StreamForm::Checkpoint => match release_affine(&tensor.name) {
                Some((bits, group)) => {
                    let base = tensor.name.strip_suffix(".weight").expect("a weight");
                    let (words, groups) = (tensor.k * bits / 32, tensor.k / group);
                    let rows = values / tensor.k;
                    push(
                        tensor.name.clone(),
                        dimensions(words),
                        STREAM_MLX_AFFINE,
                        pattern(words * 4 * rows, seed),
                    );
                    push(
                        format!("{base}.scales"),
                        dimensions(groups),
                        STREAM_GGUF_BF16,
                        bf16_of(AFFINE_SCALE, groups * rows),
                    );
                    push(
                        format!("{base}.biases"),
                        dimensions(groups),
                        STREAM_GGUF_BF16,
                        bf16_of(AFFINE_BIAS, groups * rows),
                    );
                }
                None => {
                    let dimensions = if vector {
                        vec![tensor.k]
                    } else {
                        dimensions(tensor.k)
                    };
                    push(
                        tensor.name.clone(),
                        dimensions,
                        STREAM_GGUF_BF16,
                        bf16_of(stored_value(tensor.convention), values),
                    );
                }
            },
        }
    }
    let hash = table_hash();
    let width = shape.stream.expect("a stream").table_width as u64;
    let table = StreamTableTensor {
        name: STREAM_TABLE_TENSOR.to_owned(),
        encoding: tenta_ngram::RowEncoding::F16,
        offset,
        rows: hash.table_rows(),
        stride: width * 2,
        content_sha256: [7; 32],
        parameter_offsets: None,
    };
    let admitted = AdmittedSourceDescriptor {
        identity: identity.clone(),
        length: offset + hash.table_rows() * width * 2,
    };
    let block =
        StreamMetadata::of_stored(&shape, StreamTable::of_hash(&hash, 0, 0, 0, 1), form, table)
            .expect("the block");
    let snapshot = content("model-snapshot", 3);
    let metadata =
        stream_stored_resident_metadata(block, shape, snapshot.clone(), &identity, &spans)
            .expect("the resident metadata");
    let profile = resident_profiles()
        .expect("the registry")
        .iter()
        .find(|profile| profile.name == ROUTED_STREAM_PROFILE_NAME && profile.version == 3)
        .expect("qwen4-exp version 3");
    let binding = BindingSchemaExpectation {
        id: STREAM_BINDING_SCHEMA_ID.to_owned(),
        version: STREAM_BINDING_SCHEMA_VERSION,
        hash: ContentHash::new(
            SchemaId::new("binding-schema", 1).expect("a schema"),
            STREAM_BINDING_SCHEMA_DIGEST,
        ),
    };
    let metadata_bytes = metadata
        .encode(&ResidentMetadataContext {
            profile,
            manifest: None,
            admitted_source: &admitted,
            expected_model_snapshot: &snapshot,
            expected_binding_schema: &binding,
        })
        .expect("encoded");
    let bytes = metadata
        .sources
        .iter()
        .map(|source| {
            payloads
                .iter()
                .find(|(name, _)| *name == source.name)
                .map(|(_, bytes)| bytes.clone())
                .expect("a payload a source")
        })
        .collect();
    Image {
        metadata,
        bytes,
        metadata_bytes,
        admitted,
        binding,
        profile,
    }
}

/// **The shared landing's answer** for `image`: every source written whole, in the metadata's order.
fn reference(image: &Image) -> Vec<StreamLanded> {
    let program = stream_program_plan(&image.metadata).expect("the plan");
    let parts = program.plan.stream.as_deref().expect("parts");
    let mut landing = StreamLanding::new(parts, &image.metadata).expect("the landing");
    let mut landed = Vec::new();
    for (source, bytes) in image.metadata.sources.iter().zip(&image.bytes) {
        landed.extend(
            landing
                .land(source.destination_offset, bytes)
                .expect("landed"),
        );
    }
    assert!(landing.whole());
    landed
}

/// **The buffer holds what the shared landing answered**, plane by plane at its plan offset and vector by vector at the
/// vector arena's: the bytes of `arena` against [`reference`].
fn assert_holds(arena: &[u8], program: &StreamProgramPlan, reference: &[StreamLanded]) {
    for landed in reference {
        let (at, bytes) = match landed {
            StreamLanded::Arena { offset, bytes } => (*offset, bytes.clone()),
            StreamLanded::Vector { offset, values } => (
                program.vectors_at() + offset * 4,
                values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
            ),
            StreamLanded::Kept { offset, bytes } => {
                (program.vectors_at() + offset * 4, bytes.clone())
            }
        };
        let at = usize::try_from(at).expect("small");
        assert_eq!(&arena[at..at + bytes.len()], &bytes[..], "at {at}");
    }
}

/// **A small image of each form lands through the Apple landing with no device**: its plan places every plane inside
/// the program's arena, none over another, and every vector inside the vector arena past it; the image written in
/// pieces (each source cut in three at odd bytes, the sources in reverse) leaves the buffer what the shared landing
/// answers for the image written whole; and every vector holds what a kernel reads, written out per convention (a
/// llama.cpp file's as stored; the release's gains `1 + w`, its decays `−exp(A_log)`, its affine shared gate
/// `scale · code + bias`). A release's planes keep their own settings (4 bits a group of 64 and of 128, 8 bits a group
/// of 64), a GGUF's the interleaved steps.
///
/// **Mutation caught.** A vector written at its index instead of four bytes a value, or not past the planes; a
/// convention applied a second time on this side (`1 + (1 + w)`); a plane written at the source's offset instead of the
/// plan's; the affine recipes left out (the release refused).
#[test]
fn a_small_image_of_each_form_lands_in_the_programs_arena() {
    for form in STREAM_FORMS {
        let image = small_image(form);
        let program = stream_program_plan(&image.metadata).expect("the plan");
        assert_eq!(program.form(), form);
        let parts = program.plan.stream.as_deref().expect("parts");
        let values = program.plan.vector_values.len() as u64;
        assert_eq!(
            program.weights_bytes().expect("bytes"),
            program.plan.arena_bytes + values * 4
        );
        let mut planes: Vec<(u64, u64)> = parts
            .destinations
            .iter()
            .filter(|destination| destination.target == StreamTarget::Arena)
            .map(|destination| {
                (
                    destination.record.destination_offset,
                    destination.record.destination_length,
                )
            })
            .collect();
        planes.sort_unstable();
        assert!(
            planes
                .windows(2)
                .all(|pair| pair[0].0 + pair[0].1 <= pair[1].0)
        );
        assert!(
            planes
                .last()
                .is_some_and(|(at, length)| at + length <= program.vectors_at())
        );
        let layer = &program.plan.layers[0];
        let kinds = (layer.ffn_gate.kind, layer.ffn_down.kind);
        match form {
            StreamForm::LlamaCpp => assert_eq!(kinds, (Kind::Q4, Kind::Q4)),
            StreamForm::Checkpoint => {
                // the release's own `BF16` pairs where the group keeps them (at most 64), `f32` past it
                let setting = |bits, group: usize| {
                    let setting = tenta_execution_artifact::AffineResident::new(bits, group)
                        .expect("a setting");
                    Kind::Affine(if group <= 64 {
                        setting.with_header(tenta_execution_artifact::AffineScaleEncoding::Bf16)
                    } else {
                        setting
                    })
                };
                assert_eq!(kinds, (setting(4, 64), setting(4, 128)));
                assert_eq!(
                    program.plan.layers[3].query.expect("a query").kind,
                    setting(8, 64)
                );
                assert_eq!(layer.qkv.expect("qkv").kind, Kind::Bf16);
            }
        }
        // the image in pieces, the sources in reverse
        let bytes = usize::try_from(program.weights_bytes().expect("bytes")).expect("small");
        let mut weights =
            StreamWeights::new(&program, &image.metadata, vec![0_u8; bytes]).expect("the landing");
        assert_eq!(
            weights.spans(),
            (
                (0, program.vectors_at()),
                (program.vectors_at(), values * 4)
            )
        );
        for (source, payload) in image.metadata.sources.iter().zip(&image.bytes).rev() {
            let cuts = [
                0,
                payload.len() / 3 + 1,
                2 * payload.len() / 3 + 3,
                payload.len(),
            ];
            for pair in cuts.windows(2) {
                let (from, to) = (pair[0].min(payload.len()), pair[1].min(payload.len()));
                if from < to {
                    weights
                        .land(source.destination_offset + from as u64, &payload[from..to])
                        .expect("landed");
                }
            }
        }
        assert!(weights.whole());
        let arena = weights.into_arena().expect("whole");
        assert_holds(&arena, &program, &reference(&image));
        // every vector as a kernel reads it
        let tensors = tenta_execution_artifact::StreamTensors::of_sources(
            &image.metadata.shape,
            form,
            &image.metadata.sources,
        )
        .expect("the list");
        let mut checked = 0;
        for destination in &parts.destinations {
            let StreamTarget::Vector { offset, width, .. } = destination.target else {
                continue;
            };
            let tensor = tensors
                .all()
                .find(|tensor| tensor.name == destination.record.name)
                .expect("a listed vector");
            let at = usize::try_from(program.vectors_at() + offset * 4).expect("small");
            let read = |index: usize| {
                f32::from_le_bytes(
                    arena[at + index * 4..at + index * 4 + 4]
                        .try_into()
                        .expect("four bytes"),
                )
            };
            if destination.parameters.is_some() {
                // the release's shared gate: 8-bit codes, one a byte
                let source = image
                    .metadata
                    .sources
                    .iter()
                    .position(|source| source.name == destination.record.name)
                    .expect("its codes");
                for (index, code) in image.bytes[source].iter().take(4).enumerate() {
                    let code = f32::from(*code);
                    assert_eq!(
                        read(index),
                        AFFINE_SCALE * code + AFFINE_BIAS,
                        "{}",
                        tensor.name
                    );
                }
            } else {
                let expected = landed_value(form, tensor.convention);
                let count = usize::try_from(tensor.values()).expect("small");
                assert!(
                    (0..count).all(|index| read(index) == expected),
                    "{} lands {} where a kernel reads {expected} ({form:?}, width {width})",
                    tensor.name,
                    read(0)
                );
            }
            checked += 1;
        }
        assert_eq!(
            checked,
            parts
                .destinations
                .iter()
                .filter(|destination| matches!(destination.target, StreamTarget::Vector { .. }))
                .count()
        );
        assert!(checked > 0);
    }
}

/// The snapshot a load of `image` begins with: its admitted source, profile `qwen4-exp` version 3, its shape and
/// snapshot.
fn image_snapshot(image: &Image) -> ModelSnapshotRepr {
    let repr = |hash: &ContentHash| ContentHashRepr::of(hash).expect("a hash");
    ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: repr(&image.admitted.identity),
        source_artifact_length: image.admitted.length,
        profile: ProfileRefRepr::new(
            image.profile.name,
            image.profile.version,
            repr(&image.profile.body_hash),
            repr(&image.profile.schema_ref),
        )
        .expect("a reference"),
        shape_hash: repr(&content("tentaforge-model-source", 4)),
        shape: crate::placement::shape_repr(&image.metadata.shape),
        pinned_model_hash: repr(&content("tentaforge-model-source", 5)),
        pinned_processors_hash: repr(&content("tentaforge-model-source", 6)),
        pinned_configuration_hash: repr(&content("tentaforge-model-source", 7)),
        snapshot_hash: repr(&image.metadata.model_snapshot_hash),
    }
}

/// **A load of `image` over buffers of type `A`**, begun over its class-5 manifest (every source's leaves its bytes'),
/// its metadata and constants written: nothing is held yet.
fn begun<A: tenta_pool_runtime::weights::ArenaBuffer>(image: &Image) -> ModelLoad<A> {
    begun_under(image, None)
}

/// [`begun`] under a compute-precision plan, set before the first write as the executor sets it.
fn begun_under<A: tenta_pool_runtime::weights::ArenaBuffer>(
    image: &Image,
    precision: Option<crate::precision::LoadPrecision>,
) -> ModelLoad<A> {
    let leaves = image
        .bytes
        .iter()
        .map(|bytes| chunk_leaves(bytes))
        .collect();
    let manifest: ExecutionManifest = stream_manifest(
        &image.metadata,
        &image.metadata_bytes,
        image.profile,
        &image.binding,
        leaves,
    )
    .expect("the manifest");
    let arena_bytes = manifest
        .spans
        .iter()
        .map(|span| span.arena_offset + span.length)
        .max()
        .expect("spans");
    let constants = manifest
        .spans
        .iter()
        .find(|span| span.ordinal == 1)
        .expect("a constants span")
        .length;
    let snapshot = image_snapshot(image);
    let mut load = ModelLoad::begin(
        1,
        SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        },
        1,
        2,
        &snapshot,
        AdmittedManifest {
            manifest,
            profile: Some(image.profile),
            arena_bytes,
        },
        None,
    );
    assert!(load.is_program());
    if let Some(precision) = precision {
        load.set_precision(precision).expect("the plan");
    }
    let flat =
        |bytes: &[u8]| ContentHashRepr::of(&chunk_hash(bytes).expect("a hash")).expect("a repr");
    load.write_chunk(
        COMPONENT_METADATA,
        0,
        &image.metadata_bytes,
        flat(&image.metadata_bytes),
    )
    .expect("the metadata");
    let zeros = vec![0_u8; usize::try_from(constants).expect("small")];
    load.write_chunk(COMPONENT_CONSTANTS, 0, &zeros, flat(&zeros))
        .expect("the constants, never placed");
    load
}

/// One verified weights write of a whole source: its tree node.
fn node(bytes: &[u8]) -> ContentHashRepr {
    ContentHashRepr::of(&write_tree_hash(bytes.len() as u64, &chunk_leaves(bytes)).expect("a node"))
        .expect("a repr")
}

/// **A class-5 load reserves the program's arena at its first weights write and seals it landed**, for each form: at
/// `begin` nothing is held and the constants are checked and never placed; before the first weights write the load
/// answers the program's bytes (the figure the pricing word answers as `device_weight_bytes`), once; every verified
/// write lands; the sealed arena is the program's buffer, its weights span the plan's arena and its constants span the
/// vector arena, holding what the shared landing answers.
///
/// **Mutation caught.** The arena allocated at `begin` (or the manifest's arena reserved); a write landed before its
/// leaves are compared; the spans left the manifest's.
#[test]
fn a_class_five_load_reserves_its_arena_at_the_first_weights_write() {
    for form in STREAM_FORMS {
        let image = small_image(form);
        let program = stream_program_plan(&image.metadata).expect("the plan");
        let mut load: ModelLoad<Vec<u8>> = begun(&image);
        assert_eq!(load.placed_bytes(), 0, "nothing is held before the weights");
        let mut reserved = 0;
        for (source, bytes) in image.metadata.sources.iter().zip(&image.bytes) {
            if let Some(due) = load.program_due().expect("the plan") {
                assert_eq!(due, program.weights_bytes().expect("bytes"));
                reserved += 1;
                load.place_program(vec![0_u8; usize::try_from(due).expect("small")])
                    .expect("placed");
            }
            load.write_chunk(
                COMPONENT_WEIGHTS,
                source.destination_offset,
                bytes,
                node(bytes),
            )
            .expect("a verified write");
        }
        assert_eq!(reserved, 1, "reserved once, at the first weights write");
        let sealed = load.seal().expect("sealed");
        let vectors = program.plan.vector_values.len() as u64 * 4;
        assert_eq!(sealed.weights_span, (0, program.vectors_at()));
        assert_eq!(sealed.constants_span, (program.vectors_at(), vectors));
        let whole = sealed
            .arena
            .bytes(0, program.weights_bytes().expect("bytes"))
            .expect("the buffer");
        assert_holds(whole, &program, &reference(&image));
    }
}

/// **The reservation's refusals are by name and poison the load**: a weights write with no buffer placed, a buffer
/// shorter than the plan, and a disk tier asked of a load that never streams.
#[test]
fn the_reservation_refuses_by_name() {
    let image = small_image(StreamForm::LlamaCpp);
    let (source, bytes) = (&image.metadata.sources[0], &image.bytes[0]);

    let mut load: ModelLoad<Vec<u8>> = begun(&image);
    let refusal = load
        .write_chunk(
            COMPONENT_WEIGHTS,
            source.destination_offset,
            bytes,
            node(bytes),
        )
        .expect_err("no buffer")
        .to_string();
    assert!(
        refusal.contains("reserved before its first weights write"),
        "{refusal}"
    );
    assert!(load.poisoned());

    let mut load: ModelLoad<Vec<u8>> = begun(&image);
    let due = load.program_due().expect("the plan").expect("due");
    let refusal = load
        .place_program(vec![0_u8; usize::try_from(due).expect("small") - 1])
        .expect_err("short")
        .to_string();
    assert!(refusal.contains("shorter than its plan's"), "{refusal}");
    assert!(load.poisoned() && load.arena_released());

    let mut load: ModelLoad<Vec<u8>> = begun(&image);
    let refusal = load
        .set_tiers_pending()
        .expect_err("never streams")
        .to_string();
    assert!(refusal.contains(STREAMED_STREAM_PROGRAM), "{refusal}");
}

/// **The small llama.cpp image lands into a real Metal buffer** reserved as weights at the first weights write, and
/// reads back plane by plane and vector by vector as the shared landing answers (ignored: it opens the Metal device).
#[cfg(all(feature = "apple-gpu", target_os = "macos"))]
#[test]
#[ignore = "opens the Metal device and allocates its buffer"]
fn the_small_image_lands_into_a_metal_buffer() {
    use crate::platform::{HeldAs, PlatformBuffer, PlatformDevice};
    let device = PlatformDevice::open_default().expect("a Metal device");
    for form in STREAM_FORMS {
        let image = small_image(form);
        let program = stream_program_plan(&image.metadata).expect("the plan");
        let mut load: ModelLoad<PlatformBuffer> = begun(&image);
        for (source, bytes) in image.metadata.sources.iter().zip(&image.bytes) {
            if let Some(due) = load.program_due().expect("the plan") {
                let buffer = device
                    .allocate_as(HeldAs::Weights, usize::try_from(due).expect("small"))
                    .expect("a weights buffer");
                load.place_program(buffer).expect("placed");
            }
            load.write_chunk(
                COMPONENT_WEIGHTS,
                source.destination_offset,
                bytes,
                node(bytes),
            )
            .expect("a verified write");
        }
        let sealed = load.seal().expect("sealed");
        let whole = sealed
            .arena
            .bytes(0, program.weights_bytes().expect("bytes"))
            .expect("the buffer, read in place");
        assert_holds(whole, &program, &reference(&image));
        // **the cut admits the form that has run alone**: a llama.cpp GGUF's form is refused by name before any buffer
        if form == StreamForm::LlamaCpp {
            let cut = crate::platform::PlatformEngine::cut(
                &device,
                &image.metadata,
                &[],
                0,
                0,
                crate::placement::SeatPlan {
                    seats: 1,
                    window: 64,
                    pool_blocks: 4,
                    cache: crate::placement::CacheKind::Half,
                    budget: None,
                    account_cap: 0,
                    owner: 0,
                    recurrent_state_f32: false,
                },
                None,
            );
            assert!(
                matches!(&cut, Err(AppleRefusal::NotComputed(reason)) if reason == STREAM_LLAMA_CPP_FORM_NOT_RUN),
                "{:?}",
                cut.err()
            );
        }
    }
}

/// **The pass scratch is priced at the widest pass, and no pass within the cut needs more** (the memory contract's C1.3
/// and C6 for class 5): the working set's pass part is every role [`stream_pass_scratch`] sizes at
/// [`StreamPassNeed::widest`], charged in whole pages; a prompt chunk, a lone decode row and a batched step of every
/// answered seat, near the start and at the window's last position, each need no role past it (so the engine, cut at
/// that figure, allocates nothing in a pass); and the class-5 working set differs from the shape's hybrid list only by
/// the program's pass scratch and vector arena in place of the hybrid engine's.
///
/// **Mutation.** Size a role of the pass past its priced figure (the scores at a row's own position past the window, the
/// logits of every row of a prompt chunk), or price the hybrid's scratch for class 5: this fails.
#[test]
fn the_pass_scratch_is_priced_at_the_widest_pass_and_no_pass_needs_more() {
    let f = StreamFigures::of(&qwen4_35b_a3b_shape()).expect("the figures");
    let (chunk, window, rotary) = (crate::placement::METAL_PROMPT_PASS, 4_096_u64, 64);
    let widest = StreamPassNeed::widest(chunk, window).expect("the widest pass");
    let priced = stream_pass_scratch(&f, rotary, widest).expect("the priced scratch");
    let rows = crate::placement::pass_rows(chunk) as usize;
    let answers = crate::placement::PASS_ANSWER_ROWS as usize;
    assert_eq!((widest.rows, widest.answer_rows), (rows, answers));
    // a run of `rows` rows whose last row stands at `last`, `answered` of them answered, as the pass sizes it
    let need = |rows: usize, last: usize, answered: usize| StreamPassNeed {
        rows,
        answer_rows: answered,
        score_bytes: rows * tenta_schedule::qsa::visible_blocks(last).max(1) * 4,
        mask_bytes: rows
            * tenta_schedule::qsa::mask_words(tenta_schedule::qsa::attended_blocks(last))
            * 4,
    };
    let last = window as usize - 1;
    for (what, asked) in [
        ("a lone decode row at the start", need(1, 0, 1)),
        ("a lone decode row at the window's end", need(1, last, 1)),
        ("a prompt chunk at the window's end", need(rows, last, 1)),
        ("a prompt chunk at the start", need(rows, rows - 1, 1)),
        (
            "a batched step of every answered seat",
            need(answers, last, answers),
        ),
    ] {
        let sizes = stream_pass_scratch(&f, rotary, asked).expect("a pass's scratch");
        for (role, (asked, priced)) in sizes.iter().zip(&priced).enumerate() {
            assert!(
                asked <= priced,
                "{what}: role {role} needs {asked} of {priced} priced"
            );
        }
    }
    // the widest pass's own sizing is the price
    assert_eq!(
        stream_pass_scratch(&f, rotary, need(rows, last, answers)).expect("the widest"),
        priced
    );
    // the working set of the small image: the program's parts in place of the hybrid list's
    let image = image_of(small_shape());
    let program = stream_program_plan(&image).expect("the plan");
    let shape = crate::placement::shape_repr(&small_shape());
    let page = 16_384;
    let held =
        stream_held(&program, shape.rotary_dim as usize, (chunk, chunk), window).expect("held");
    assert_eq!(
        held.vector_bytes,
        program.plan.vector_values.len() as u64 * 4
    );
    let mode = crate::placement::PoolMode::OneBudget;
    let stream = crate::placement::stream_working_set(mode, &shape, 2, window, chunk, page, &held)
        .expect("the class-5 working set");
    let hybrid = crate::placement::working_set(mode, &shape, 2, window, chunk, page)
        .expect("the shape's hybrid working set");
    let charged: u64 = held
        .pass_scratch
        .iter()
        .map(|bytes| crate::placement::charged(*bytes, page))
        .sum();
    assert_eq!(stream.pass_scratch_bytes, charged);
    assert_ne!(stream.pass_scratch_bytes, hybrid.pass_scratch_bytes);
    // everything but the pass scratch and the vector arena (code) is the hybrid list's
    let rest = |working: &tenta_device::plugin::repr::WorkingSetRepr| {
        working.budgeted - working.pass_scratch_bytes - working.code_bytes
    };
    assert_eq!(rest(&stream), rest(&hybrid));
    // under a pool of seats the resident states and the seats' slope stand beside the parts, the same in both
    let seats = crate::placement::PoolMode::Seats;
    let stream = crate::placement::stream_working_set(seats, &shape, 2, window, chunk, page, &held)
        .expect("the class-5 working set");
    let hybrid = crate::placement::working_set(seats, &shape, 2, window, chunk, page)
        .expect("the shape's hybrid working set");
    assert!(rest(&hybrid) > 0, "the states are charged beside the parts");
    assert_eq!(rest(&stream), rest(&hybrid));
    assert_eq!(stream.pass_scratch_bytes, charged);
}
