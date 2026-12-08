// =============================================================================
// File: qwen4exp_tests.rs
// Description: Reading llama.cpp `qwen4exp` files: a small synthetic member of the family written through the GGUF writer (its keys named as the published Qwen4-35B-A3B header names them, its tensor list built by hand beside the grammar), read back to its shape, hash and tensors; the merged and split forms of each joinable matrix; a prediction-block sidecar; and the refusals.
// Example: cargo test -p tenta-model-formats qwen4exp
// =============================================================================

use super::*;
use crate::gguf::{GgufDocument, GgufLimits};
use crate::{GgufReadConstruction, GgufReadInput, PlannedTensor, WrittenValue, write_gguf};
use std::io::Cursor;
use tenta_ngram::NgramConfig;

type Metadata = Vec<(String, WrittenValue)>;

fn document(metadata: &Metadata, tensors: &[PlannedTensor]) -> GgufDocument {
    let mut bytes = Vec::new();
    write_gguf(&mut bytes, metadata, tensors, |index, buffer| {
        buffer.resize(tensors[index].byte_len().expect("sized") as usize, 0);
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

fn u(key: &str, value: u32) -> (String, WrittenValue) {
    (format!("qwen4exp.{key}"), WrittenValue::Uint32(value))
}

/// The small member's n-gram table: trigrams of two heads an order, 64 tokens, base 100, divisor 8.
fn table_config() -> NgramConfig {
    NgramConfig {
        vocabulary: 64,
        order: 3,
        heads_per_order: 2,
        base: 100,
        divisor: 8,
        seed: 1234,
        ple_index: 0,
    }
}

const EOS: u32 = 60;

/// **A small `qwen4exp` file** of four decoder blocks (the fourth sparse attention) and, with `draft`, one prediction
/// block: width 32, a stream of two branches of rank 8, two query heads over one key head of 16 (rotary 8), an indexer
/// of two heads of 8 over blocks of four within 8, Gated DeltaNet of two key and four value heads of 8, four experts of
/// 16 (two used) and a shared one of 16, the n-gram table of four heads of 8 at block 1. `merged` writes llama.cpp's
/// merged matrices, else their split forms.
fn family(draft: bool, merged: bool) -> (Metadata, Vec<PlannedTensor>) {
    use QuantizationType::{F16, F32, Q8_0};
    let (layers, hidden, branches, rank) = (4_u64, 32_u64, 2_u64, 8_u64);
    let blocks = layers + u64::from(draft);
    let (query, kv, head, index_heads, index_dim) = (2_u64, 1_u64, 16_u64, 2_u64, 8_u64);
    let (key_heads, value_heads, state, conv) = (2_u64, 4_u64, 8_u64, 4_u64);
    let (experts, expert_width) = (4_u64, 16_u64);
    let (vocabulary, table_width) = (64_u64, 8_u64);
    let hash = NgramHash::derive(&table_config(), EOS).expect("derive");
    let (multipliers, sizes, offsets) = hash.constants();
    let attends = |block: u64| block >= layers || (block + 1).is_multiple_of(4);
    let mut metadata = vec![
        (
            "general.architecture".to_owned(),
            WrittenValue::String("qwen4exp".into()),
        ),
        u("block_count", blocks as u32),
        u("context_length", 4096),
        u("embedding_length", hidden as u32),
        u("attention.head_count", query as u32),
        u("attention.head_count_kv", kv as u32),
        u("attention.key_length", head as u32),
        u("attention.value_length", head as u32),
        u("rope.dimension_count", 8),
        (
            "qwen4exp.rope.dimension_sections".to_owned(),
            WrittenValue::Int32Array(vec![2, 1, 1, 0]),
        ),
        (
            "qwen4exp.rope.freq_base".to_owned(),
            WrittenValue::Float32(1.0e7),
        ),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon".to_owned(),
            WrittenValue::Float32(1.0e-6),
        ),
        u("expert_count", experts as u32),
        u("expert_used_count", 2),
        u("expert_feed_forward_length", expert_width as u32),
        u("expert_shared_feed_forward_length", expert_width as u32),
        u("ssm.conv_kernel", conv as u32),
        u("ssm.state_size", state as u32),
        u("ssm.group_count", key_heads as u32),
        u("ssm.time_step_rank", value_heads as u32),
        u("ssm.inner_size", (value_heads * state) as u32),
        (
            "qwen4exp.attention.recurrent_layers".to_owned(),
            WrittenValue::BoolArray((0..blocks).map(|block| !attends(block)).collect()),
        ),
        u("full_attention_interval", 4),
        u("hyper_connection.count", branches as u32),
        u("hyper_connection.low_rank", rank as u32),
        u("attention.indexer.head_count", index_heads as u32),
        u("attention.indexer.key_length", index_dim as u32),
        u("attention.indexer.top_k", 8),
        (
            "qwen4exp.attention.compress_ratios".to_owned(),
            WrittenValue::Int32Array(
                (0..blocks)
                    .map(|block| if attends(block) { 4 } else { 0 })
                    .collect(),
            ),
        ),
        (
            "qwen4exp.ple.layers".to_owned(),
            WrittenValue::Int32Array(vec![1]),
        ),
        u("ple.ngram_size", 3),
        u("ple.heads_per_ngram", 2),
        u("ple.conv_kernel", 4),
        u("ple.eos_token_id", EOS),
        u("ple.image_token_id", 61),
        u("embedding_length_per_layer_input", table_width as u32),
        (
            "qwen4exp.ple.layer_multipliers".to_owned(),
            WrittenValue::Uint64Array(
                multipliers
                    .iter()
                    .map(|value| value.cast_unsigned())
                    .collect(),
            ),
        ),
        (
            "qwen4exp.ple.head_offsets".to_owned(),
            WrittenValue::Uint64Array(offsets.to_vec()),
        ),
        (
            "qwen4exp.ple.head_vocab_sizes".to_owned(),
            WrittenValue::Uint64Array(sizes.to_vec()),
        ),
    ];
    if draft {
        metadata.push(u("nextn_predict_layers", 1));
    }
    let width = hidden * branches;
    let channels = (2 * key_heads + value_heads) * state;
    let inner = value_heads * state;
    let mut tensors = Vec::new();
    let mut push = |name: String, dimensions: &[u64], quantization| {
        tensors.push(PlannedTensor {
            name,
            dimensions: dimensions.to_vec(),
            quantization,
        });
    };
    push("token_embd.weight".into(), &[hidden, vocabulary], Q8_0);
    push("output.weight".into(), &[hidden, vocabulary], Q8_0);
    push("output_hc_norm.weight".into(), &[width], F32);
    push("output_hc_down.weight".into(), &[width, rank], F16);
    push("output_hc_up.weight".into(), &[rank, width], F16);
    push(
        "per_layer_token_embd.weight".into(),
        &[table_width, hash.table_rows()],
        F16,
    );
    for block in 0..blocks {
        let name = |suffix: &str| format!("blk.{block}.{suffix}");
        for part in ["attn", "ffn"] {
            push(name(&format!("hc_{part}_norm.weight")), &[width], F32);
            push(name(&format!("hc_{part}_up.weight")), &[rank, width], F16);
            if merged {
                push(
                    name(&format!("hc_{part}_down_inject.weight")),
                    &[width, rank + branches],
                    F16,
                );
            } else {
                push(name(&format!("hc_{part}_down.weight")), &[width, rank], F16);
                push(
                    name(&format!("hc_{part}_inject.weight")),
                    &[width, branches],
                    F16,
                );
            }
        }
        if attends(block) {
            if merged {
                push(
                    name("attn_qkv.weight"),
                    &[hidden, 2 * query * head + 2 * kv * head],
                    Q8_0,
                );
            } else {
                push(name("attn_q.weight"), &[hidden, 2 * query * head], Q8_0);
                push(name("attn_k.weight"), &[hidden, kv * head], Q8_0);
                push(name("attn_v.weight"), &[hidden, kv * head], Q8_0);
            }
            push(name("attn_output.weight"), &[query * head, hidden], Q8_0);
            push(name("attn_q_norm.weight"), &[head], F32);
            push(name("attn_k_norm.weight"), &[head], F32);
            push(
                name("indexer.q_proj.weight"),
                &[hidden, index_heads * index_dim],
                F16,
            );
            push(name("indexer.k_proj.weight"), &[hidden, index_dim], F16);
            push(name("indexer.q_norm.weight"), &[index_dim], F32);
            push(name("indexer.k_norm.weight"), &[index_dim], F32);
        } else {
            if merged {
                push(
                    name("attn_qkv_gate.weight"),
                    &[hidden, channels + inner],
                    Q8_0,
                );
                push(
                    name("ssm_beta_alpha.weight"),
                    &[hidden, 2 * value_heads],
                    F32,
                );
            } else {
                push(name("attn_qkv.weight"), &[hidden, channels], Q8_0);
                push(name("attn_gate.weight"), &[hidden, inner], Q8_0);
                push(name("ssm_beta.weight"), &[hidden, value_heads], F32);
                push(name("ssm_alpha.weight"), &[hidden, value_heads], F32);
            }
            push(name("ssm_conv1d.weight"), &[conv, channels], F32);
            push(name("ssm_dt.bias"), &[value_heads], F32);
            push(name("ssm_a"), &[value_heads], F32);
            push(name("ssm_norm.weight"), &[state], F32);
            push(name("ssm_out.weight"), &[inner, hidden], Q8_0);
        }
        if block == 1 {
            push(name("ple_key.weight"), &[hidden, width], F16);
            push(name("ple_value.weight"), &[hidden, hidden], F16);
            push(name("ple_norm_key.weight"), &[width], F32);
            push(name("ple_norm_query.weight"), &[width], F32);
            push(name("ple_norm_conv.weight"), &[width], F32);
            push(name("ple_conv1d.weight"), &[4, width], F32);
        }
        push(name("ffn_gate_inp.weight"), &[hidden, experts], F32);
        if merged {
            push(
                name("ffn_gate_up_exps.weight"),
                &[hidden, 2 * expert_width, experts],
                Q8_0,
            );
        } else {
            push(
                name("ffn_gate_exps.weight"),
                &[hidden, expert_width, experts],
                Q8_0,
            );
            push(
                name("ffn_up_exps.weight"),
                &[hidden, expert_width, experts],
                Q8_0,
            );
        }
        push(
            name("ffn_down_exps.weight"),
            &[expert_width, hidden, experts],
            F16,
        );
        push(name("ffn_gate_inp_shexp.weight"), &[hidden], F32);
        push(name("ffn_gate_shexp.weight"), &[hidden, expert_width], Q8_0);
        push(name("ffn_up_shexp.weight"), &[hidden, expert_width], Q8_0);
        push(name("ffn_down_shexp.weight"), &[expert_width, hidden], F16);
        if block >= layers {
            push(name("nextn.eh_proj.weight"), &[2 * hidden, hidden], Q8_0);
            push(name("nextn.enorm.weight"), &[hidden], F32);
            push(name("nextn.hnorm.weight"), &[width], F32);
            push(name("nextn.hc_head_norm.weight"), &[width], F32);
            push(name("nextn.hc_head_down.weight"), &[width, rank], F16);
            push(name("nextn.hc_head_up.weight"), &[rank, width], F16);
        }
    }
    (metadata, tensors)
}

/// **A member of the family is read from its own keys**: the shape the residual-stream profile admits, the hash
/// from the file's buffers (the derivation of its configuration, which the file never states), every tensor with
/// its role and the file's encoding; the merged and split forms read alike.
#[test]
fn a_qwen4exp_file_is_read_from_its_own_keys() {
    for merged in [true, false] {
        let (metadata, tensors) = family(true, merged);
        let model = read_qwen4exp(&document(&metadata, &tensors)).expect("read");
        let shape = &model.shape;
        assert_eq!((shape.layers, shape.hidden, shape.vocabulary), (4, 32, 64));
        assert_eq!(
            (shape.query_heads, shape.kv_heads, shape.head_dim),
            (2, 1, 16)
        );
        assert_eq!(
            (shape.kv_elements, shape.rotary_dim, shape.feed_forward),
            (16, 8, 16)
        );
        assert_eq!(
            shape.recurrence,
            Some(RecurrenceShape {
                state: 8,
                key_heads: 2,
                value_heads: 4,
                conv_kernel: 4,
                full_attention_interval: 4,
            })
        );
        let moe = shape.moe.expect("routed");
        assert_eq!((moe.expert_count, moe.top_k, moe.moe_layers), (4, 2, 4));
        assert!(moe.shared_gate && moe.shared_experts == 1 && moe.shared_width == 16);
        let hash = NgramHash::derive(&table_config(), EOS).expect("derive");
        assert_eq!(
            shape.stream,
            Some(StreamShape {
                branches: 2,
                branch_rank: 8,
                index_heads: 2,
                index_kv_heads: 1,
                index_head_dim: 8,
                index_budget: 8,
                index_block: 4,
                table_layer: 1,
                table_rows: hash.table_rows() as usize,
                table_width: 8,
                table_heads: 4,
                table_conv_kernel: 4,
                table_conv_dilation: 3,
                draft_layers: 1,
            })
        );
        assert_eq!(model.ngram.as_ref(), Some(&hash));
        assert_eq!(model.image_token, Some(61));
        assert_eq!(model.rope_sections, [2, 1, 1, 0]);
        assert!(model.has_decoder);
        assert_eq!(model.tensors.len(), tensors.len());
        let qkv = if merged {
            Qwen4ExpRole::AttnQkvJoined
        } else {
            Qwen4ExpRole::AttnQ
        };
        assert!(model.tensor(qkv, Some(3)).is_some() && model.tensor(qkv, Some(4)).is_some());
        let recurrent = if merged {
            Qwen4ExpRole::SsmQkvGate
        } else {
            Qwen4ExpRole::SsmQkv
        };
        assert!(model.tensor(recurrent, Some(0)).is_some());
        let table = model
            .tensor(Qwen4ExpRole::NgramTable, None)
            .expect("the table");
        assert_eq!(table.quantization, QuantizationType::F16);
        assert!(model.tensor(Qwen4ExpRole::NextnEhProj, Some(4)).is_some());
    }
    let (mut metadata, tensors) = family(false, true);
    metadata.retain(|(key, _)| key != "qwen4exp.attention.recurrent_layers");
    let model = read_qwen4exp(&document(&metadata, &tensors)).expect("by the interval");
    assert_eq!(
        model.shape.stream.map(|stream| stream.draft_layers),
        Some(0)
    );
}

/// **A prediction-block sidecar** (the `mtp-*.gguf` llama.cpp publishes beside a model): its one block after the
/// decoder's, the embedding and the head, no table.
#[test]
fn a_prediction_sidecar_is_read() {
    let (mut metadata, mut tensors) = family(true, true);
    metadata.retain(|(key, _)| !key.starts_with("qwen4exp.ple."));
    tensors.retain(|tensor| {
        tensor.name.starts_with("blk.4.")
            || tensor.name == "token_embd.weight"
            || tensor.name == "output.weight"
    });
    let model = read_qwen4exp(&document(&metadata, &tensors)).expect("the sidecar");
    assert!(!model.has_decoder);
    assert!(model.ngram.is_none());
    let stream = model.shape.stream.expect("stream");
    assert_eq!((stream.table_rows, stream.draft_layers), (0, 1));
}

/// **What is refused, by name**: another architecture; a tensor of other dimensions, of no rule, at a block that
/// holds no such tensor, missing, or past the blocks; both forms of one matrix; a table whose buffers are not a table
/// or whose heads are not the width; a recurrent pattern of no interval.
#[test]
fn files_that_are_not_the_family_are_refused() {
    let (metadata, tensors) = family(false, true);
    let read = |metadata: &Metadata, tensors: &[PlannedTensor]| {
        read_qwen4exp(&document(metadata, tensors))
    };
    read(&metadata, &tensors).expect("the base file");
    let mut other = metadata.clone();
    other[0].1 = WrittenValue::String("qwen35moe".into());
    assert!(matches!(
        read(&other, &tensors),
        Err(Qwen4ExpGgufError::Architecture(_))
    ));
    let at = |name: &str| {
        tensors
            .iter()
            .position(|tensor| tensor.name == name)
            .expect(name)
    };
    let mut wide = tensors.clone();
    wide[at("blk.0.ffn_gate_inp.weight")].dimensions = vec![32, 5];
    assert!(matches!(
        read(&metadata, &wide),
        Err(Qwen4ExpGgufError::Tensor { .. })
    ));
    let mut foreign = tensors.clone();
    foreign[at("blk.0.ssm_norm.weight")].name = "blk.0.ssm_norm_extra.weight".into();
    assert!(read(&metadata, &foreign).is_err());
    let mut misplaced = tensors.clone();
    misplaced[at("blk.0.ssm_norm.weight")].name = "blk.3.ssm_norm.weight".into();
    assert!(read(&metadata, &misplaced).is_err());
    let mut past = tensors.clone();
    past[at("blk.0.ssm_norm.weight")].name = "blk.9.ssm_norm.weight".into();
    assert!(read(&metadata, &past).is_err());
    let mut missing = tensors.clone();
    missing.remove(at("blk.2.ssm_out.weight"));
    assert!(matches!(
        read(&metadata, &missing),
        Err(Qwen4ExpGgufError::Missing(name)) if name == "blk.2.ssm_out.weight"
    ));
    let mut no_table = tensors.clone();
    no_table.remove(at("per_layer_token_embd.weight"));
    assert!(read(&metadata, &no_table).is_err());
    let mut both = tensors.clone();
    both.push(PlannedTensor {
        name: "blk.0.hc_attn_down.weight".into(),
        dimensions: vec![64, 8],
        quantization: QuantizationType::F16,
    });
    both.push(PlannedTensor {
        name: "blk.0.hc_attn_inject.weight".into(),
        dimensions: vec![64, 2],
        quantization: QuantizationType::F16,
    });
    assert!(matches!(
        read(&metadata, &both),
        Err(Qwen4ExpGgufError::Inconsistent(_))
    ));
    let set = |key: &str, value: WrittenValue| {
        let mut metadata = metadata.clone();
        metadata
            .iter_mut()
            .find(|(name, _)| name == key)
            .expect(key)
            .1 = value;
        metadata
    };
    let zero_multiplier = set(
        "qwen4exp.ple.layer_multipliers",
        WrittenValue::Uint64Array(vec![0; 3]),
    );
    assert!(read(&zero_multiplier, &tensors).is_err());
    let narrow = set(
        "qwen4exp.embedding_length_per_layer_input",
        WrittenValue::Uint32(4),
    );
    assert!(read(&narrow, &tensors).is_err());
    let shifted = set(
        "qwen4exp.attention.recurrent_layers",
        WrittenValue::BoolArray(vec![true, false, true, false]),
    );
    assert!(read(&shifted, &tensors).is_err());
    let ratios = set(
        "qwen4exp.attention.compress_ratios",
        WrittenValue::Int32Array(vec![4, 0, 0, 4]),
    );
    assert!(read(&ratios, &tensors).is_err());
    let table_at_attention = set("qwen4exp.ple.layers", WrittenValue::Int32Array(vec![3]));
    assert!(read(&table_at_attention, &tensors).is_err());
}
