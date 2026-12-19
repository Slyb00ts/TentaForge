// =============================================================================
// File: recognise_tests.rs
// Description: Recognition from a file's own metadata (ADR-0070): synthetic files written through the GGUF writer, each
//              tensor list built by hand beside the grammar it is checked against, and ignored tests over every former
//              release on this machine.
// Example: cargo test -p tenta-model-formats recognise
// =============================================================================

use super::*;
use crate::gguf::{GgufDocument, GgufHeader, GgufLimits};
use crate::{GgufReadConstruction, GgufReadInput, PlannedTensor, WrittenValue, write_gguf};
use std::io::Cursor;

type Metadata = Vec<(String, WrittenValue)>;

/// Writes `metadata` and `tensors` (every payload byte `fill`) and reads the document back.
fn document(metadata: &Metadata, tensors: &[PlannedTensor], fill: u8) -> GgufDocument {
    let mut bytes = Vec::new();
    write_gguf(&mut bytes, metadata, tensors, |index, buffer| {
        buffer.resize(tensors[index].byte_len().expect("sized") as usize, fill);
        Ok(())
    })
    .expect("written");
    let len = bytes.len() as u64;
    let mut original = GgufReadConstruction::holding(
        GgufReadInput::Reader {
            reader: Cursor::new(bytes),
            file_len: len,
        },
        GgufLimits::default(),
    );
    GgufDocument::read(&mut original, None).expect("read");
    original.document().expect("a document").clone()
}

fn tensor(
    name: impl Into<String>,
    dimensions: &[u64],
    quantization: QuantizationType,
) -> PlannedTensor {
    PlannedTensor {
        name: name.into(),
        dimensions: dimensions.to_vec(),
        quantization,
    }
}

fn u(key: &str, value: u32) -> (String, WrittenValue) {
    (key.to_owned(), WrittenValue::Uint32(value))
}

fn f(key: &str, value: f32) -> (String, WrittenValue) {
    (key.to_owned(), WrittenValue::Float32(value))
}

/// **A small Gemma 4 text file**: five layers (four sliding, then one full), the last two sharing keys and values,
/// width 32, two query heads over one key head of 16 (sliding) or 32 (full), feed-forward widths 64 then 128, per-layer
/// inputs of 8, a vocabulary of 64.
fn gemma4() -> (Metadata, Vec<PlannedTensor>) {
    use QuantizationType::{F16, F32, Q4_0, Q8_0};
    let (layers, shared, hidden, heads, ple, vocabulary) =
        (5_u64, 2_u64, 32_u64, 2_u64, 8_u64, 64_u64);
    let sliding = [true, true, true, true, false];
    let feed_forward = [64_u64, 64, 64, 128, 128];
    let metadata = vec![
        (
            "general.architecture".to_owned(),
            WrittenValue::String("gemma4".into()),
        ),
        u("gemma4.block_count", layers as u32),
        u("gemma4.context_length", 4096),
        u("gemma4.embedding_length", hidden as u32),
        (
            "gemma4.feed_forward_length".to_owned(),
            WrittenValue::Int32Array(feed_forward.iter().map(|width| *width as i32).collect()),
        ),
        u("gemma4.attention.head_count", heads as u32),
        u("gemma4.attention.head_count_kv", 1),
        f("gemma4.rope.freq_base", 1.0e6),
        f("gemma4.rope.freq_base_swa", 1.0e4),
        f("gemma4.attention.layer_norm_rms_epsilon", 1.0e-6),
        u("gemma4.attention.key_length", 32),
        u("gemma4.attention.value_length", 32),
        f("gemma4.final_logit_softcapping", 30.0),
        u("gemma4.attention.sliding_window", 512),
        u("gemma4.attention.shared_kv_layers", shared as u32),
        u("gemma4.embedding_length_per_layer_input", ple as u32),
        (
            "gemma4.attention.sliding_window_pattern".to_owned(),
            WrittenValue::BoolArray(sliding.to_vec()),
        ),
        u("gemma4.attention.key_length_swa", 16),
        u("gemma4.attention.value_length_swa", 16),
    ];
    let mut tensors = vec![
        tensor("token_embd.weight", &[hidden, vocabulary], Q8_0),
        tensor(
            "per_layer_token_embd.weight",
            &[layers * ple, vocabulary],
            F16,
        ),
        tensor("per_layer_model_proj.weight", &[hidden, layers * ple], F16),
        tensor("per_layer_proj_norm.weight", &[ple], F32),
        tensor("rope_freqs.weight", &[16], F32),
        tensor("output_norm.weight", &[hidden], F32),
    ];
    for layer in 0..layers {
        let width = if sliding[layer as usize] { 16 } else { 32 };
        let ffn = feed_forward[layer as usize];
        let at = |suffix: &str| format!("blk.{layer}.{suffix}");
        for norm in [
            "attn_norm",
            "post_attention_norm",
            "ffn_norm",
            "post_ffw_norm",
            "post_norm",
        ] {
            tensors.push(tensor(at(&format!("{norm}.weight")), &[hidden], F32));
        }
        tensors.push(tensor(at("layer_output_scale.weight"), &[1], F32));
        tensors.push(tensor(at("attn_q.weight"), &[hidden, heads * width], Q4_0));
        tensors.push(tensor(
            at("attn_output.weight"),
            &[heads * width, hidden],
            Q4_0,
        ));
        tensors.push(tensor(at("attn_q_norm.weight"), &[width], F32));
        if layer < layers - shared {
            tensors.push(tensor(at("attn_k.weight"), &[hidden, width], Q4_0));
            tensors.push(tensor(at("attn_v.weight"), &[hidden, width], Q4_0));
            tensors.push(tensor(at("attn_k_norm.weight"), &[width], F32));
        }
        tensors.push(tensor(at("ffn_gate.weight"), &[hidden, ffn], Q4_0));
        tensors.push(tensor(at("ffn_up.weight"), &[hidden, ffn], Q4_0));
        tensors.push(tensor(at("ffn_down.weight"), &[ffn, hidden], Q4_0));
        tensors.push(tensor(at("inp_gate.weight"), &[hidden, ple], Q4_0));
        tensors.push(tensor(at("proj.weight"), &[ple, hidden], F16));
    }
    (metadata, tensors)
}

/// **A small Qwen 3.5 hybrid**: four decoder layers (the fourth attention) and one prediction block, width 32, two
/// query heads over one key head of 32, a recurrence of two key groups and four value heads of state 8.
fn qwen35() -> (Metadata, Vec<PlannedTensor>) {
    use QuantizationType::{F32, Q4K, Q6K, Q8_0};
    let (hidden, vocabulary, ffn) = (256_u64, 64_u64, 256_u64);
    let (heads, kv, width) = (2_u64, 1_u64, 32_u64);
    let (groups, values, state) = (2_u64, 4_u64, 8_u64);
    let inner = values * state;
    let channels = 2 * groups * state + inner;
    let metadata = vec![
        (
            "general.architecture".to_owned(),
            WrittenValue::String("qwen35".into()),
        ),
        u("qwen35.block_count", 5),
        u("qwen35.nextn_predict_layers", 1),
        u("qwen35.context_length", 8192),
        u("qwen35.embedding_length", hidden as u32),
        u("qwen35.feed_forward_length", ffn as u32),
        u("qwen35.attention.head_count", heads as u32),
        u("qwen35.attention.head_count_kv", kv as u32),
        f("qwen35.rope.freq_base", 1.0e7),
        f("qwen35.attention.layer_norm_rms_epsilon", 1.0e-6),
        u("qwen35.attention.key_length", width as u32),
        u("qwen35.attention.value_length", width as u32),
        u("qwen35.ssm.conv_kernel", 4),
        u("qwen35.ssm.state_size", state as u32),
        u("qwen35.ssm.group_count", groups as u32),
        u("qwen35.ssm.time_step_rank", values as u32),
        u("qwen35.ssm.inner_size", inner as u32),
        u("qwen35.full_attention_interval", 4),
        u("qwen35.rope.dimension_count", 16),
    ];
    let mut tensors = vec![
        tensor("token_embd.weight", &[hidden, vocabulary], Q6K),
        tensor("output_norm.weight", &[hidden], F32),
    ];
    for layer in 0..5_u64 {
        let at = |suffix: &str| format!("blk.{layer}.{suffix}");
        tensors.push(tensor(at("attn_norm.weight"), &[hidden], F32));
        tensors.push(tensor(at("post_attention_norm.weight"), &[hidden], F32));
        if layer == 3 || layer == 4 {
            tensors.push(tensor(
                at("attn_q.weight"),
                &[hidden, 2 * heads * width],
                Q4K,
            ));
            tensors.push(tensor(at("attn_k.weight"), &[hidden, kv * width], Q4K));
            tensors.push(tensor(at("attn_v.weight"), &[hidden, kv * width], Q6K));
            tensors.push(tensor(
                at("attn_output.weight"),
                &[heads * width, hidden],
                Q8_0,
            ));
            tensors.push(tensor(at("attn_q_norm.weight"), &[width], F32));
            tensors.push(tensor(at("attn_k_norm.weight"), &[width], F32));
        } else {
            tensors.push(tensor(at("attn_qkv.weight"), &[hidden, channels], Q8_0));
            tensors.push(tensor(at("attn_gate.weight"), &[hidden, inner], Q4K));
            tensors.push(tensor(at("ssm_conv1d.weight"), &[4, channels], F32));
            tensors.push(tensor(at("ssm_a"), &[values], F32));
            tensors.push(tensor(at("ssm_dt.bias"), &[values], F32));
            tensors.push(tensor(at("ssm_alpha.weight"), &[hidden, values], Q8_0));
            tensors.push(tensor(at("ssm_beta.weight"), &[hidden, values], Q8_0));
            tensors.push(tensor(at("ssm_norm.weight"), &[state], F32));
            tensors.push(tensor(at("ssm_out.weight"), &[inner, hidden], Q8_0));
        }
        tensors.push(tensor(at("ffn_gate.weight"), &[hidden, ffn], Q4K));
        tensors.push(tensor(at("ffn_up.weight"), &[hidden, ffn], Q4K));
        tensors.push(tensor(at("ffn_down.weight"), &[ffn, hidden], Q6K));
        if layer == 4 {
            tensors.push(tensor(
                at("nextn.eh_proj.weight"),
                &[2 * hidden, hidden],
                Q8_0,
            ));
            for norm in ["enorm", "hnorm", "shared_head_norm"] {
                tensors.push(tensor(at(&format!("nextn.{norm}.weight")), &[hidden], F32));
            }
        }
    }
    (metadata, tensors)
}

fn recognised(
    metadata: &Metadata,
    tensors: &[PlannedTensor],
) -> Result<RecognisedModel, RecognitionError> {
    recognise(&document(metadata, tensors, 0))
}

fn set(metadata: &mut Metadata, key: &str, value: WrittenValue) {
    match metadata.iter_mut().find(|(name, _)| name == key) {
        Some(entry) => entry.1 = value,
        None => metadata.push((key.to_owned(), value)),
    }
}

/// **A Gemma 4 file and a Qwen 3.5 file are recognised by their metadata alone**, every tensor matched to a rule at its
/// layer, the prediction block counted apart from the decoder.
#[test]
fn a_file_is_recognised_by_its_metadata() {
    let (metadata, tensors) = gemma4();
    let model = recognised(&metadata, &tensors).expect("gemma4");
    assert_eq!(model.family, ModelFamily::Gemma4Text);
    assert_eq!(
        (
            model.blocks,
            model.decoder_layers,
            model.hidden,
            model.vocabulary
        ),
        (5, 5, 32, 64)
    );
    assert_eq!(model.tensors.len(), tensors.len());
    assert!(
        model
            .tensors
            .iter()
            .all(|tensor| tensor.part == TensorPart::Whole)
    );
    assert!(model.has_global("rope_freqs.weight"));
    let (metadata, tensors) = qwen35();
    let model = recognised(&metadata, &tensors).expect("qwen35");
    assert_eq!(model.family, ModelFamily::Qwen35Hybrid);
    assert_eq!((model.blocks, model.decoder_layers), (5, 4));
    assert!(!model.has_global("output.weight"));
}

/// **A fine-tune is the same model**: other weights (another file, another digest) under the same metadata recognise
/// identically, tensor for tensor; so do other matrix types (a requantized file), which only a product table judges.
#[test]
fn a_fine_tune_and_a_requantization_recognise_identically() {
    let (metadata, tensors) = gemma4();
    let base = recognise(&document(&metadata, &tensors, 0)).expect("base");
    let tuned = document(&metadata, &tensors, 0x5a);
    assert_ne!(document(&metadata, &tensors, 0).sha256(), tuned.sha256());
    assert_eq!(recognise(&tuned).expect("tuned"), base);
    let requantized: Vec<PlannedTensor> = tensors
        .iter()
        .map(|planned| {
            let mut planned = planned.clone();
            if planned.quantization == QuantizationType::Q4_0 {
                planned.quantization = QuantizationType::Q8_0;
            }
            planned
        })
        .collect();
    let model = recognised(&metadata, &requantized).expect("Q8_0");
    assert_eq!(model.family, base.family);
    assert!(model.stores(QuantizationType::Q8_0) && !model.stores(QuantizationType::Q4_0));
}

/// **A header read recognises what a whole read recognises** (ADR-0070): the metadata and the directory, no payload
/// byte, so a start-up decision reads a file's class without hashing it.
#[test]
fn a_header_read_recognises_what_a_whole_read_does() {
    let (metadata, tensors) = gemma4();
    let mut bytes = Vec::new();
    write_gguf(&mut bytes, &metadata, &tensors, |index, buffer| {
        buffer.resize(tensors[index].byte_len().expect("sized") as usize, 7);
        Ok(())
    })
    .expect("written");
    let len = bytes.len() as u64;
    let mut original = GgufReadConstruction::holding(
        GgufReadInput::Reader {
            reader: Cursor::new(bytes.clone()),
            file_len: len,
        },
        GgufLimits::default(),
    );
    let header = GgufHeader::read(&mut original).expect("a header");
    assert_eq!(header.file_len(), len);
    assert_eq!(recognise(&header), recognised(&metadata, &tensors));
    // a header whose directory runs past the file is refused, as a whole read refuses it
    let mut original = GgufReadConstruction::holding(
        GgufReadInput::Reader {
            reader: Cursor::new(bytes[..header.data_offset() as usize].to_vec()),
            file_len: header.data_offset(),
        },
        GgufLimits::default(),
    );
    assert!(GgufHeader::read(&mut original).is_err());
}

/// **A tensor of the wrong width is refused by name**, with what the shape gives and what the file holds.
#[test]
fn a_tensor_of_the_wrong_width_is_refused_by_name() {
    let (metadata, mut tensors) = gemma4();
    let query = tensors
        .iter_mut()
        .find(|planned| planned.name == "blk.4.attn_q.weight")
        .expect("a full layer's query");
    query.dimensions = vec![32, 32];
    assert_eq!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::Dimensions {
            name: "blk.4.attn_q.weight".into(),
            expected: vec![32, 64],
            found: vec![32, 32],
        })
    );
}

/// **A release's static cache scales are a pair of `F32 [1]` a full-attention layer, or none** (ADR-0050 amendment of
/// 2026-12-16): the pair is recognised, a lone scale is refused by its partner's name and a scale of another type by its
/// own.
#[test]
fn a_layers_cache_scales_come_as_an_f32_pair_or_not_at_all() {
    let (metadata, tensors) = qwen35();
    let scale = |plane: &str| {
        tensor(
            format!("blk.3.attn_{plane}.cache_scale"),
            &[1],
            QuantizationType::F32,
        )
    };
    let mut paired = tensors.clone();
    paired.extend([scale("k"), scale("v")]);
    recognised(&metadata, &paired).expect("a pair");
    let mut lone = tensors.clone();
    lone.push(scale("k"));
    assert_eq!(
        recognised(&metadata, &lone),
        Err(RecognitionError::MissingTensor {
            name: "blk.3.attn_v.cache_scale".into()
        })
    );
    let mut wide = paired.clone();
    wide.last_mut().expect("the values' scale").quantization = QuantizationType::Bf16;
    assert!(matches!(
        recognised(&metadata, &wide),
        Err(RecognitionError::TensorType { name, .. }) if name == "blk.3.attn_v.cache_scale"
    ));
}

/// **A block past the file's count is refused.**
#[test]
fn a_block_past_the_count_is_refused() {
    let (metadata, mut tensors) = gemma4();
    tensors.push(tensor(
        "blk.5.attn_norm.weight",
        &[32],
        QuantizationType::F32,
    ));
    assert!(matches!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::MisplacedTensor { name, .. }) if name == "blk.5.attn_norm.weight"
    ));
    let (metadata, mut tensors) = gemma4();
    tensors.push(tensor(
        "blk.03.attn_norm.weight",
        &[32],
        QuantizationType::F32,
    ));
    assert!(matches!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::MisplacedTensor { name, .. }) if name == "blk.03.attn_norm.weight"
    ));
}

/// **A shared layer carries no keys**: an `attn_k` in one of the last `shared_kv_layers` is refused, and an owning layer
/// without one lacks it.
#[test]
fn a_shared_layer_carries_no_keys() {
    let (metadata, mut tensors) = gemma4();
    tensors.push(tensor(
        "blk.3.attn_k.weight",
        &[32, 16],
        QuantizationType::Q4_0,
    ));
    assert!(matches!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::MisplacedTensor { name, .. }) if name == "blk.3.attn_k.weight"
    ));
    let (metadata, mut tensors) = gemma4();
    tensors.retain(|planned| planned.name != "blk.2.attn_v.weight");
    assert_eq!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::MissingTensor {
            name: "blk.2.attn_v.weight".into()
        })
    );
}

/// **The small Gemma 4 file in the 12B's and 31B's form**: no shared layer, no per-layer input, key heads a layer (two
/// sliding, one full), and the full layer's values read from its keys (no `attn_v`).
fn gemma4_large() -> (Metadata, Vec<PlannedTensor>) {
    use QuantizationType::{F32, Q4_0};
    let (mut metadata, mut tensors) = gemma4();
    set(
        &mut metadata,
        "gemma4.attention.shared_kv_layers",
        WrittenValue::Uint32(0),
    );
    set(
        &mut metadata,
        "gemma4.embedding_length_per_layer_input",
        WrittenValue::Uint32(0),
    );
    set(
        &mut metadata,
        "gemma4.attention.head_count_kv",
        WrittenValue::Int32Array(vec![2, 2, 2, 2, 1]),
    );
    tensors.retain(|planned| {
        !planned.name.starts_with("per_layer_")
            && !planned.name.ends_with(".inp_gate.weight")
            && !planned.name.ends_with(".proj.weight")
            && !planned.name.ends_with(".post_norm.weight")
            && !planned.name.ends_with(".attn_k.weight")
            && !planned.name.ends_with(".attn_v.weight")
    });
    for layer in 0..5 {
        let full = layer == 4;
        let width = if full { 32 } else { 16 };
        let kv = if full { 1 } else { 2 };
        let at = |suffix: &str| format!("blk.{layer}.{suffix}");
        tensors.push(tensor(at("attn_k.weight"), &[32, kv * width], Q4_0));
        if !full {
            tensors.push(tensor(at("attn_v.weight"), &[32, kv * width], Q4_0));
        }
        if layer >= 3 {
            tensors.push(tensor(at("attn_k_norm.weight"), &[width], F32));
        }
    }
    (metadata, tensors)
}

/// **The 12B's and 31B's form is recognised by its keys**: a full kind with no value projection reads its values from
/// its keys, and a file with no per-layer input carries none of its tensors. A sliding layer never reads its values from
/// its keys, a projecting kind's owning layer without its own `attn_v` still lacks it, a file with every `attn_v`
/// stripped (E2B's form) lacks its first sliding layer's, and a per-layer tensor in a file of no per-layer input is
/// refused.
///
/// **Mutation caught:** the value road taken per layer rather than per kind, a sliding kind let read its values from its
/// keys, or the per-layer tensors required at a width of zero.
#[test]
fn a_gemma4_without_per_layer_input_or_full_values_is_recognised() {
    let (metadata, tensors) = gemma4_large();
    let model = recognised(&metadata, &tensors).expect("recognised");
    assert_eq!(model.family, ModelFamily::Gemma4Text);
    let (metadata, mut tensors) = gemma4_large();
    tensors.retain(|planned| planned.name != "blk.2.attn_v.weight");
    assert_eq!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::MissingTensor {
            name: "blk.2.attn_v.weight".into()
        })
    );
    // every value projection stripped: the sliding kind may not read its values from its keys
    for (metadata, mut tensors) in [gemma4(), gemma4_large()] {
        tensors.retain(|planned| !planned.name.ends_with(".attn_v.weight"));
        assert_eq!(
            recognised(&metadata, &tensors),
            Err(RecognitionError::MissingTensor {
                name: "blk.0.attn_v.weight".into()
            })
        );
    }
    let (metadata, mut tensors) = gemma4_large();
    tensors.push(tensor("blk.0.proj.weight", &[0, 32], QuantizationType::F16));
    assert!(matches!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::MisplacedTensor { name, .. }) if name == "blk.0.proj.weight"
    ));
}

/// **A key of the wrong type, or a pattern of the wrong length, is refused by the key.**
#[test]
fn a_key_of_the_wrong_type_or_length_is_refused() {
    let (mut metadata, tensors) = gemma4();
    set(
        &mut metadata,
        "gemma4.embedding_length",
        WrittenValue::Float32(32.0),
    );
    assert!(matches!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::Key { key, .. }) if key == "gemma4.embedding_length"
    ));
    let (mut metadata, tensors) = gemma4();
    set(
        &mut metadata,
        "gemma4.attention.sliding_window_pattern",
        WrittenValue::BoolArray(vec![true, true, false]),
    );
    assert!(matches!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::Key { key, .. }) if key == "gemma4.attention.sliding_window_pattern"
    ));
    let (mut metadata, tensors) = gemma4();
    set(
        &mut metadata,
        "gemma4.block_count",
        WrittenValue::Uint32(5000),
    );
    assert!(matches!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::Key { .. })
    ));
    let (mut metadata, tensors) = gemma4();
    set(
        &mut metadata,
        "gemma4.final_logit_softcapping",
        WrittenValue::Float32(f32::NAN),
    );
    assert!(matches!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::Key { key, .. }) if key == "gemma4.final_logit_softcapping"
    ));
}

/// **An architecture no family answers to is refused by its name**, and a file with none is refused.
#[test]
fn an_unknown_architecture_is_refused_by_name() {
    let (mut metadata, tensors) = gemma4();
    set(
        &mut metadata,
        "general.architecture",
        WrittenValue::String("mamba2".into()),
    );
    assert_eq!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::UnsupportedArchitecture {
            name: "mamba2".into()
        })
    );
    let (mut metadata, tensors) = gemma4();
    metadata.retain(|(key, _)| key != "general.architecture");
    assert_eq!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::MissingArchitecture)
    );
}

/// **A norm stored in another type, or a tensor no rule names, is refused by name.**
#[test]
fn a_norm_in_another_type_or_an_unknown_tensor_is_refused() {
    let (metadata, mut tensors) = gemma4();
    tensors
        .iter_mut()
        .find(|planned| planned.name == "blk.1.attn_norm.weight")
        .expect("a norm")
        .quantization = QuantizationType::F16;
    assert!(matches!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::TensorType { name, .. }) if name == "blk.1.attn_norm.weight"
    ));
    let (metadata, mut tensors) = gemma4();
    tensors.push(tensor("output.weight", &[32, 64], QuantizationType::Q8_0));
    assert!(matches!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::UnexpectedTensor { name, .. }) if name == "output.weight"
    ));
}

/// **A prediction block holds attention and its joined projection; a recurrent layer holds no query.**
#[test]
fn the_hybrid_places_each_layout_in_its_own_layers() {
    let (metadata, mut tensors) = qwen35();
    tensors.push(tensor(
        "blk.0.attn_q.weight",
        &[256, 128],
        QuantizationType::Q4K,
    ));
    assert!(matches!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::MisplacedTensor { name, .. }) if name == "blk.0.attn_q.weight"
    ));
    let (metadata, mut tensors) = qwen35();
    tensors.retain(|planned| planned.name != "blk.4.nextn.eh_proj.weight");
    assert_eq!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::MissingTensor {
            name: "blk.4.nextn.eh_proj.weight".into()
        })
    );
}

/// **A packed matrix comes with its companions**: an NVFP4 matrix may carry its tensor and input scales, an FP8 matrix
/// needs its channel scale, and a scale beside a matrix of another encoding is refused.
#[test]
fn a_packed_matrix_comes_with_its_companions() {
    use QuantizationType::{Bf16, F32, I8, Nvfp4};
    let (metadata, mut tensors) = qwen35();
    for planned in &mut tensors {
        if planned.name == "blk.0.ffn_up.weight" {
            planned.quantization = Nvfp4;
        }
    }
    tensors.push(tensor("blk.0.ffn_up.scale", &[1], F32));
    tensors.push(tensor("blk.0.ffn_up.input_scale", &[1], F32));
    let model = recognised(&metadata, &tensors).expect("NVFP4 beside its scales");
    assert!(
        model
            .tensors
            .iter()
            .any(|tensor| tensor.part == TensorPart::TensorScale)
    );
    let (metadata, mut tensors) = qwen35();
    for planned in &mut tensors {
        if planned.name == "blk.0.ffn_up.weight" {
            planned.quantization = I8;
        }
    }
    assert_eq!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::MissingTensor {
            name: "blk.0.ffn_up.weight_scale".into()
        })
    );
    tensors.push(tensor("blk.0.ffn_up.weight_scale", &[256], Bf16));
    recognised(&metadata, &tensors).expect("FP8 beside its channel scale");
    let (metadata, mut tensors) = qwen35();
    tensors.push(tensor("blk.0.ffn_up.scale", &[1], F32));
    assert!(matches!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::TensorType { name, .. }) if name == "blk.0.ffn_up.weight"
    ));
}

/// **A Llama rotary scaling is computed or refused by name, never ignored** (ADR-0070, decision 3): a declared
/// `rope.scaling.*` key is refused; so are rotary divisors in a causal Llama file, whose engine computes none.
#[test]
fn a_rotary_scaling_is_refused_by_name() {
    let (mut metadata, tensors) = qwen35();
    set(
        &mut metadata,
        "qwen35.rope.scaling.type",
        WrittenValue::String("yarn".into()),
    );
    assert!(matches!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::RopeScaling { key, .. }) if key == "qwen35.rope.scaling.type"
    ));
    let (mut metadata, tensors) = qwen35();
    set(
        &mut metadata,
        "qwen35.rope.scaling.type",
        WrittenValue::String("none".into()),
    );
    recognised(&metadata, &tensors).expect("a scaling of none");
}

/// **Each family reads only its own geometry** (the review's hostile file): a Llama file that declares a full-attention
/// interval would read three blocks in four as recurrent and excuse their missing attention; it is refused by the key,
/// as are a recurrence key, prediction blocks or routed experts in any family whose geometry holds none, and a hybrid
/// file without its interval.
#[test]
fn a_key_of_another_familys_geometry_is_refused_by_name() {
    let (metadata, tensors) = qwen35();
    let mut llama: Metadata = metadata
        .iter()
        .filter(|(key, _)| {
            key != "general.architecture"
                && key != "qwen35.nextn_predict_layers"
                && !key.starts_with("qwen35.ssm.")
        })
        .map(|(key, value)| (key.replacen("qwen35.", "llama.", 1), value.clone()))
        .collect();
    llama.push((
        "general.architecture".to_owned(),
        WrittenValue::String("llama".into()),
    ));
    // only the attention layers' tensors survive, so an interval read as a recurrence would excuse the rest
    let attention: Vec<PlannedTensor> = tensors
        .iter()
        .filter(|planned| !planned.name.starts_with("blk.") || planned.name.starts_with("blk.3."))
        .cloned()
        .collect();
    assert_eq!(
        recognised(&llama, &attention),
        Err(RecognitionError::Shape(ShapeError::Foreign(
            "llama.full_attention_interval".into()
        )))
    );
    let (mut metadata, tensors) = gemma4();
    set(
        &mut metadata,
        "gemma4.expert_count",
        WrittenValue::Uint32(8),
    );
    assert_eq!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::Shape(ShapeError::Foreign(
            "gemma4.expert_count".into()
        )))
    );
    let (mut metadata, tensors) = gemma4();
    set(
        &mut metadata,
        "gemma4.nextn_predict_layers",
        WrittenValue::Uint32(1),
    );
    assert_eq!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::Shape(ShapeError::Foreign(
            "gemma4.nextn_predict_layers".into()
        )))
    );
    let (mut metadata, tensors) = gemma4();
    set(
        &mut metadata,
        "gemma4.ssm.state_size",
        WrittenValue::Uint32(8),
    );
    assert!(matches!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::Shape(ShapeError::Foreign(key))) if key == "gemma4.ssm.state_size"
    ));
    let (mut metadata, tensors) = qwen35();
    set(
        &mut metadata,
        "qwen35.stream.present",
        WrittenValue::Uint32(1),
    );
    assert_eq!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::Shape(ShapeError::Foreign(
            "qwen35.stream.present".into()
        )))
    );
    let (mut metadata, tensors) = qwen35();
    metadata.retain(|(key, _)| key != "qwen35.full_attention_interval");
    assert_eq!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::Shape(ShapeError::Missing(
            "qwen35.full_attention_interval".into()
        )))
    );
}

/// **An NVFP4 matrix's activation scale comes with its tensor scale**: a matrix may omit both (its block scales are
/// its own, the tensor scale one), as the published Qwen 3.6 NVFP4 file does, but an `input_scale` alone is refused.
#[test]
fn an_nvfp4_activation_scale_needs_its_tensor_scale() {
    let (metadata, mut tensors) = qwen35();
    for planned in &mut tensors {
        if planned.name == "blk.0.ffn_up.weight" {
            planned.quantization = QuantizationType::Nvfp4;
        }
    }
    recognised(&metadata, &tensors).expect("NVFP4 without a tensor scale");
    tensors.push(tensor(
        "blk.0.ffn_up.input_scale",
        &[1],
        QuantizationType::F32,
    ));
    assert_eq!(
        recognised(&metadata, &tensors),
        Err(RecognitionError::MissingTensor {
            name: "blk.0.ffn_up.scale".into()
        })
    );
}

/// **Every release a profile once pinned recognises by its metadata**, to its family, wherever this machine holds it
/// under the test-models directory. A file the machine lacks is skipped by name.
#[test]
#[ignore = "reads every former release under the test-models directory"]
fn every_former_release_recognises_by_its_metadata() {
    use ModelFamily::{
        Gemma4Text, GemmaEmbedding2, LlamaBidirectional, LlamaDense, MuseGlimmerText, OlmoeRouted,
        Qwen3Dense, Qwen35Hybrid, RobertaPostNorm,
    };
    let releases = [
        (
            "muse-glimmer/meta-gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            MuseGlimmerText,
        ),
        (
            "muse-glimmer/gguf/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
            MuseGlimmerText,
        ),
        (
            "muse-glimmer/gguf/Muse-Glimmer-1.5-30B-NVFP4.gguf",
            MuseGlimmerText,
        ),
        ("bench/bielik-7b-Q4_K_M.gguf", LlamaDense),
        ("bench/bielik-11b-Q4_K_M.gguf", LlamaDense),
        ("bench/bielik-7b-Q8_0.gguf", LlamaDense),
        ("bench/qwen36-27b-NVFP4.gguf", Qwen35Hybrid),
        ("bench/qwen38-27b-Q4_K_M.gguf", Qwen35Hybrid),
        ("bench-stock/qwen38-27b-stock-Q4_K_M.gguf", Qwen35Hybrid),
        ("bench/qwen38-27b-mxfp4-w4a4.gguf", Qwen35Hybrid),
        ("a49/fp8-out/qwen38-27b-nvfp4.gguf", Qwen35Hybrid),
        ("bench/Qwen3.5-0.8B-Q4_K_M.gguf", Qwen35Hybrid),
        ("bench/Qwen3.5-4B-Q4_K_M.gguf", Qwen35Hybrid),
        ("bench/jina-v5-small-retrieval-Q5_K_M.gguf", Qwen3Dense),
        ("bench/Qwen3-Reranker-0.6B-q5_k_m.gguf", Qwen3Dense),
        (
            "hf-embed/converted/jina-v5-small-retrieval-Q8_0.gguf",
            Qwen3Dense,
        ),
        (
            "hf-embed/converted/jina-v5-small-text-matching-Q8_0.gguf",
            Qwen3Dense,
        ),
        (
            "hf-embed/converted/jina-v5-small-retrieval-mlx-4bit.gguf",
            Qwen3Dense,
        ),
        (
            "hf-embed/converted/jina-v5-small-retrieval-mlx-8bit.gguf",
            Qwen3Dense,
        ),
        (
            "hf-embed/converted/Qwen3-Reranker-0.6B-Q8_0.gguf",
            Qwen3Dense,
        ),
        ("hf-embed/converted/Qwen3-Reranker-4B-Q8_0.gguf", Qwen3Dense),
        ("hf-embed/converted/Qwen3-Reranker-4B-BF16.gguf", Qwen3Dense),
        ("hf-embed/converted/jina-reranker-v3-Q8_0.gguf", Qwen3Dense),
        (
            "hf-embed/converted/jina-reranker-v3-mlx-Q8_0.gguf",
            Qwen3Dense,
        ),
        (
            "hf-embed/converted/llama-nemotron-embed-1b-v2-Q8_0.gguf",
            LlamaBidirectional,
        ),
        (
            "hf-embed/converted/llama-nemotron-rerank-1b-v2-Q8_0.gguf",
            LlamaBidirectional,
        ),
        (
            "bench/embeddinggemma-2-Q8_0-canonical.gguf",
            GemmaEmbedding2,
        ),
        (
            "tf-model-cache/embeddinggemma2-ud-q4kxl/embeddinggemma-2-UD-Q4_K_XL.gguf",
            GemmaEmbedding2,
        ),
        (
            "tf-model-cache/embeddinggemma2-ud-q5kxl/embeddinggemma-2-UD-Q5_K_XL.gguf",
            GemmaEmbedding2,
        ),
        (
            "bench/embeddinggemma-2-UD-Q6_K_XL-q8-ple.gguf",
            GemmaEmbedding2,
        ),
        ("bench/embeddinggemma-2-BF16-q8.gguf", GemmaEmbedding2),
        (
            "bench/embeddinggemma-2-safetensors-q8.gguf",
            GemmaEmbedding2,
        ),
        ("bench/embeddinggemma-2-mlx-4bit.gguf", GemmaEmbedding2),
        ("bench/embeddinggemma-2-mlx-5bit.gguf", GemmaEmbedding2),
        ("bench/embeddinggemma-2-mlx-6bit.gguf", GemmaEmbedding2),
        ("bench/embeddinggemma-2-mlx-8bit.gguf", GemmaEmbedding2),
        ("olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf", OlmoeRouted),
        ("bench/polish-reranker-roberta-v3-f32.gguf", RobertaPostNorm),
        ("bench/gemma-4-E2B_q4_0-it.gguf", Gemma4Text),
        ("bench/gemma-4-E4B_q4_0-it.gguf", Gemma4Text),
    ];
    let mut read = 0;
    for (name, family) in releases {
        let path = tenta_test_models::path(name);
        let Ok(file) = std::fs::File::open(path) else {
            eprintln!("skipped (absent): {path}");
            continue;
        };
        drop(file);
        let mut original = GgufReadConstruction::<std::fs::File>::holding(
            GgufReadInput::Path { path: path.into() },
            GgufLimits::default(),
        );
        let header = GgufHeader::read(&mut original).unwrap_or_else(|_| panic!("{name} reads"));
        let document: &dyn GgufMetadata = &header;
        let model = recognise(document).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(model.family, family, "{name}");
        assert_eq!(model.tensors.len(), document.tensors().len(), "{name}");
        read += 1;
    }
    eprintln!("{read} releases recognised");
    assert!(read > 0, "no release on this machine");
}

/// **A file's suppressed words are its own key's** (ABI 85, ADR-0013 amendment of 2026-12-17): absent, none; an array of
/// 32-bit integers, its ids at or past the vocabulary or below zero dropped, ascending and distinct; any other type refused
/// by name, as llama.cpp refuses it.
///
/// **Mutation.** Keep an id past the vocabulary, or read the key from an array of floats: this fails.
#[test]
fn a_files_suppressed_words_are_its_own_keys() {
    let (mut metadata, tensors) = gemma4();
    assert!(
        recognised(&metadata, &tensors)
            .expect("no key")
            .suppressed
            .is_empty()
    );
    set(
        &mut metadata,
        SUPPRESS_TOKENS_KEY,
        WrittenValue::Int32Array(vec![63, 7, -1, 64, 7, 1_000]),
    );
    assert_eq!(
        recognised(&metadata, &tensors).expect("the key").suppressed,
        vec![7, 63]
    );
    set(
        &mut metadata,
        SUPPRESS_TOKENS_KEY,
        WrittenValue::Float32Array(vec![7.0]),
    );
    assert!(recognised(&metadata, &tensors).is_err());
    // a scalar under the key is refused by name, never read as absent (the review of b2ccfeac1)
    set(&mut metadata, SUPPRESS_TOKENS_KEY, WrittenValue::Int32(7));
    let refused = recognised(&metadata, &tensors).expect_err("a scalar key");
    assert!(
        format!("{refused:?}").contains(SUPPRESS_TOKENS_KEY),
        "{refused:?}"
    );
}

/// **A small Muse Glimmer file**: four layers (three sliding, then one full), width 32, four query heads over two key
/// heads of 8, a feed-forward of 64, a vocabulary of 64, every matrix `Q8_0`.
fn muse_glimmer() -> (Metadata, Vec<PlannedTensor>) {
    use QuantizationType::{F32, Q8_0};
    let (layers, hidden, heads, kv_heads, head, ffn, vocabulary) =
        (4_u64, 32_u64, 4_u64, 2_u64, 8_u64, 64_u64, 64_u64);
    let metadata = vec![
        (
            "general.architecture".to_owned(),
            WrittenValue::String("muse-glimmer".into()),
        ),
        u("muse-glimmer.block_count", layers as u32),
        u("muse-glimmer.context_length", 4096),
        u("muse-glimmer.embedding_length", hidden as u32),
        u("muse-glimmer.feed_forward_length", ffn as u32),
        u("muse-glimmer.attention.head_count", heads as u32),
        u("muse-glimmer.attention.head_count_kv", kv_heads as u32),
        f("muse-glimmer.rope.freq_base", 5.0e5),
        f("muse-glimmer.attention.layer_norm_rms_epsilon", 1.0e-5),
        u("muse-glimmer.attention.key_length", head as u32),
        u("muse-glimmer.attention.value_length", head as u32),
        f("muse-glimmer.final_logit_softcapping", 20.0),
        f("muse-glimmer.logit_scale", 0.196),
        u("muse-glimmer.attention.sliding_window", 16),
        (
            "muse-glimmer.attention.sliding_window_pattern".to_owned(),
            WrittenValue::BoolArray(vec![true, true, true, false]),
        ),
    ];
    let mut tensors = vec![
        tensor("token_embd.weight", &[hidden, vocabulary], Q8_0),
        tensor("output.weight", &[hidden, vocabulary], Q8_0),
        tensor("output_norm.weight", &[hidden], F32),
    ];
    for layer in 0..layers {
        let at = |suffix: &str| format!("blk.{layer}.{suffix}");
        for norm in [
            "attn_norm",
            "post_attention_norm",
            "ffn_norm",
            "post_ffw_norm",
        ] {
            tensors.push(tensor(at(&format!("{norm}.weight")), &[hidden], F32));
        }
        tensors.push(tensor(at("attn_q.weight"), &[hidden, heads * head], Q8_0));
        tensors.push(tensor(
            at("attn_gate.weight"),
            &[hidden, heads * head],
            Q8_0,
        ));
        tensors.push(tensor(
            at("attn_k.weight"),
            &[hidden, kv_heads * head],
            Q8_0,
        ));
        tensors.push(tensor(
            at("attn_v.weight"),
            &[hidden, kv_heads * head],
            Q8_0,
        ));
        tensors.push(tensor(
            at("attn_output.weight"),
            &[heads * head, hidden],
            Q8_0,
        ));
        tensors.push(tensor(at("attn_q_norm.weight"), &[head], F32));
        tensors.push(tensor(at("attn_k_norm.weight"), &[head], F32));
        tensors.push(tensor(at("ffn_gate.weight"), &[hidden, ffn], Q8_0));
        tensors.push(tensor(at("ffn_up.weight"), &[hidden, ffn], Q8_0));
        tensors.push(tensor(at("ffn_down.weight"), &[ffn, hidden], Q8_0));
    }
    (metadata, tensors)
}

/// **A Muse Glimmer file is recognised by its metadata**: every tensor matched at its layer, the gate among them; one
/// without its gate, with a second rotary base, or with a pattern of the wrong length is refused by name.
#[test]
fn a_muse_glimmer_file_is_recognised_and_its_deltas_are_held() {
    let (metadata, tensors) = muse_glimmer();
    let model = recognised(&metadata, &tensors).expect("muse-glimmer");
    assert_eq!(model.family, ModelFamily::MuseGlimmerText);
    assert_eq!((model.blocks, model.hidden, model.vocabulary), (4, 32, 64));
    assert_eq!(model.tensors.len(), tensors.len());
    assert!(model.has_global("output.weight"));

    let gateless: Vec<_> = tensors
        .iter()
        .filter(|tensor| tensor.name != "blk.2.attn_gate.weight")
        .cloned()
        .collect();
    assert_eq!(
        recognised(&metadata, &gateless),
        Err(RecognitionError::MissingTensor {
            name: "blk.2.attn_gate.weight".to_owned()
        })
    );
    let mut second_base = metadata.clone();
    set(
        &mut second_base,
        "muse-glimmer.rope.freq_base_swa",
        WrittenValue::Float32(1.0e4),
    );
    assert!(matches!(
        recognised(&second_base, &tensors),
        Err(RecognitionError::Key { key, .. }) if key == "muse-glimmer.rope.freq_base_swa"
    ));
    let mut short = metadata;
    set(
        &mut short,
        "muse-glimmer.attention.sliding_window_pattern",
        WrittenValue::BoolArray(vec![true, false]),
    );
    assert!(matches!(
        recognised(&short, &tensors),
        Err(RecognitionError::Key { key, .. }) if key == "muse-glimmer.attention.sliding_window_pattern"
    ));
}
