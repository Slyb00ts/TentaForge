// =============================================================================
// File: qwen4exp_fixture.rs
// Description: A small synthetic llama.cpp `qwen4exp` file (its keys named as the published Qwen4-35B-A3B header names them, its tensor list built by hand beside the grammar), for this crate's tests and, under the `fixture` feature, for the serving host's.
// Example: let (metadata, tensors) = family(false, true); let document = document(&metadata, &tensors);
// =============================================================================

#![allow(clippy::missing_panics_doc)]

use crate::gguf::{GgufDocument, GgufLimits};
use crate::{
    GgufReadConstruction, GgufReadInput, PlannedTensor, QuantizationType, WrittenValue, write_gguf,
};
use std::io::Cursor;
use tenta_ngram::{NgramConfig, NgramHash};

/// A file's metadata entries, as the writer takes them.
pub type Metadata = Vec<(String, WrittenValue)>;

/// **The read document of a file written from `metadata` and `tensors`** (every payload zero), with the reader's
/// digests.
#[must_use]
pub fn document(metadata: &Metadata, tensors: &[PlannedTensor]) -> GgufDocument {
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

/// A `qwen4exp.<key>` unsigned entry.
#[must_use]
pub fn u(key: &str, value: u32) -> (String, WrittenValue) {
    (format!("qwen4exp.{key}"), WrittenValue::Uint32(value))
}

/// The small member's n-gram table: trigrams of two heads an order, 64 tokens, base 100, divisor 8.
#[must_use]
pub fn table_config() -> NgramConfig {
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

/// The small member's `ple.eos_token_id`.
pub const EOS: u32 = 60;

/// **A small `qwen4exp` file** of four decoder blocks (the fourth sparse attention) and, with `draft`, one prediction
/// block: width 32, a stream of two branches of rank 8, two query heads over one key head of 16 (rotary 8), an indexer
/// of two heads of 8 over blocks of four within 8, Gated DeltaNet of two key and four value heads of 8, four experts of
/// 16 (two used) and a shared one of 16, the n-gram table of four heads of 8 at block 1. `merged` writes llama.cpp's
/// merged matrices, else their split forms.
#[must_use]
pub fn family(draft: bool, merged: bool) -> (Metadata, Vec<PlannedTensor>) {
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

// ---- a small MLX release of the family (`qwen4_moe`, ADR-0068 amendment of 2026-12-09) ----------------------------

/// **What a fixture release leaves out or changes**, for the door's refusals.
#[derive(Clone, Copy, Debug)]
pub struct ReleaseFixture {
    /// Whether the n-gram hash's three buffers are written.
    pub buffers: bool,
    /// The table's `weight_scale`.
    pub table_scale: f32,
    /// The width `config.json` declares for the query projections (the stored codes are 4 bits).
    pub declared_query_bits: u64,
}

impl Default for ReleaseFixture {
    fn default() -> Self {
        Self {
            buffers: true,
            table_scale: 1.0,
            declared_query_bits: 4,
        }
    }
}

/// The fixture release's n-gram table: trigrams of one head an order over 64 tokens, base 100, divisor 8.
#[must_use]
pub fn release_table_config() -> NgramConfig {
    NgramConfig {
        vocabulary: 64,
        order: 3,
        heads_per_order: 1,
        base: 100,
        divisor: 8,
        seed: 1234,
        ple_index: 0,
    }
}

/// The fixture release's table width (a head's row): one affine group of 32.
pub const RELEASE_TABLE_WIDTH: u64 = 32;

/// **The stored bytes of the fixture table's row `row`**: 4-bit codes `(row + k) mod 16` for value `k`, packed least
/// significant first (16 bytes), then its scale `BF16` `(row mod 4 + 1) / 8` and its bias `BF16` `−(row mod 3)`.
#[must_use]
pub fn release_table_row(row: u64) -> (Vec<u8>, [u8; 2], [u8; 2]) {
    let codes = (0..RELEASE_TABLE_WIDTH / 2)
        .map(|pair| {
            let low = (row + 2 * pair) % 16;
            let high = (row + 2 * pair + 1) % 16;
            (low | high << 4) as u8
        })
        .collect();
    let bf16 = |value: f32| ((value.to_bits() >> 16) as u16).to_le_bytes();
    (
        codes,
        bf16((row % 4 + 1) as f32 / 8.0),
        bf16(-((row % 3) as f32)),
    )
}

/// One tensor of a fixture shard: its published name, safetensors dtype, shape and bytes.
type ShardTensor = (String, &'static str, Vec<u64>, Vec<u8>);

/// A deterministic byte pattern of `length`.
fn pattern(length: u64, seed: u64) -> Vec<u8> {
    (0..length)
        .map(|at| ((at.wrapping_mul(31) ^ seed.wrapping_mul(17)) % 251) as u8)
        .collect()
}

/// Writes a safetensors file of `tensors` at `path`.
fn write_shard(path: &std::path::Path, tensors: &[ShardTensor]) {
    let mut header = String::from("{");
    let mut at = 0_usize;
    for (index, (name, dtype, shape, bytes)) in tensors.iter().enumerate() {
        if index > 0 {
            header.push(',');
        }
        let shape: Vec<String> = shape.iter().map(u64::to_string).collect();
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{at},{}]}}",
            shape.join(","),
            at + bytes.len()
        ));
        at += bytes.len();
    }
    header.push('}');
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header.as_bytes());
    for (_, _, _, bytes) in tensors {
        file.extend(bytes);
    }
    std::fs::write(path, file).expect("shard written");
}

/// **A small MLX release of Qwen4 MoE written into `directory`**: four decoder layers (the fourth full attention) and
/// one MTP layer of width 64, a stream of two branches of rank 8, two query heads over one key head of 16 (half
/// rotated), an indexer of two heads of 8 over blocks of four within 8, Gated DeltaNet of two key and four value heads
/// of 8, four experts of 32 (two used) and a shared one of 32, the n-gram table of two heads of 32 at layer 1 in two
/// row shards of 4-bit codes a group of 32 ([`release_table_row`]); the query projections and the routed experts 4-bit
/// codes a group of 32, the shared expert gate 8-bit a group of 64 (its own `config.json` entry), every other tensor
/// `BF16`; a vision tensor set beside them. Two shards and their index.
#[allow(clippy::too_many_lines)]
pub fn write_release(directory: &std::path::Path, options: ReleaseFixture) {
    let (layers, hidden, branches, rank) = (4_u64, 64_u64, 2_u64, 8_u64);
    let (query, kv, head, index_heads, index_dim) = (2_u64, 1_u64, 16_u64, 2_u64, 8_u64);
    let (key_heads, value_heads, state, conv) = (2_u64, 4_u64, 8_u64, 4_u64);
    let (experts, expert) = (4_u64, 32_u64);
    let vocabulary = 64_u64;
    let width = hidden * branches;
    let channels = (2 * key_heads + value_heads) * state;
    let inner = value_heads * state;
    let hash = NgramHash::derive(&release_table_config(), EOS).expect("derive");
    let (multipliers, sizes, offsets) = hash.constants();
    let mut tensors: Vec<ShardTensor> = Vec::new();
    let mut seed = 0_u64;
    let mut bf16 = |name: String, shape: &[u64]| {
        seed += 1;
        let bytes = pattern(shape.iter().product::<u64>() * 2, seed);
        tensors.push((name, "BF16", shape.to_vec(), bytes));
    };
    // `[rows…, columns]` at `bits` in groups of `group`: codes, scales, biases
    let affine = |name: &str, shape: &[u64], bits: u64, group: u64| -> Vec<ShardTensor> {
        let (columns, rows) = shape.split_last().expect("a matrix");
        let count: u64 = rows.iter().product();
        let mut codes_shape = rows.to_vec();
        codes_shape.push(columns * bits / 32);
        let mut scale_shape = rows.to_vec();
        scale_shape.push(columns / group);
        let one = ((0.25_f32).to_bits() >> 16) as u16;
        vec![
            (
                format!("{name}.weight"),
                "U32",
                codes_shape,
                pattern(count * columns * bits / 8, *columns),
            ),
            (
                format!("{name}.scales"),
                "BF16",
                scale_shape.clone(),
                one.to_le_bytes().repeat((count * columns / group) as usize),
            ),
            (
                format!("{name}.biases"),
                "BF16",
                scale_shape,
                0_u16
                    .to_le_bytes()
                    .repeat((count * columns / group) as usize),
            ),
        ]
    };
    let mut affines: Vec<ShardTensor> = Vec::new();
    let text = "language_model.model.";
    bf16(format!("{text}embed_tokens.weight"), &[vocabulary, hidden]);
    bf16(
        "language_model.lm_head.weight".into(),
        &[vocabulary, hidden],
    );
    bf16(
        format!("{text}hyper_connection_mixer.hc_norm.weight"),
        &[width],
    );
    bf16(
        format!("{text}hyper_connection_mixer.input_mix_weight_down.weight"),
        &[rank, width],
    );
    bf16(
        format!("{text}hyper_connection_mixer.input_mix_weight_up.weight"),
        &[width, rank],
    );
    for block in 0..=layers {
        let prediction = block == layers;
        let prefix = if prediction {
            "mtp.layers.0.".to_owned()
        } else {
            format!("{text}layers.{block}.")
        };
        let attends = prediction || (block + 1) % 4 == 0;
        for part in ["attn", "mlp"] {
            bf16(
                format!("{prefix}{part}_hyper_connection.hc_norm.weight"),
                &[width],
            );
            bf16(
                format!("{prefix}{part}_hyper_connection.input_mix_weight_up.weight"),
                &[width, rank],
            );
            bf16(
                format!("{prefix}{part}_hyper_connection.input_mix_weight_down.weight"),
                &[rank, width],
            );
            bf16(
                format!("{prefix}{part}_hyper_connection.block_inject_weight.weight"),
                &[branches, width],
            );
        }
        if attends {
            affines.extend(affine(
                &format!("{prefix}self_attn.q_proj"),
                &[2 * query * head, hidden],
                4,
                32,
            ));
            bf16(
                format!("{prefix}self_attn.k_proj.weight"),
                &[kv * head, hidden],
            );
            bf16(
                format!("{prefix}self_attn.v_proj.weight"),
                &[kv * head, hidden],
            );
            bf16(
                format!("{prefix}self_attn.o_proj.weight"),
                &[hidden, query * head],
            );
            bf16(format!("{prefix}self_attn.q_norm.weight"), &[head]);
            bf16(format!("{prefix}self_attn.k_norm.weight"), &[head]);
            bf16(
                format!("{prefix}self_attn.indexer.index_qk_proj.weight"),
                &[index_heads * index_dim + index_dim, hidden],
            );
            bf16(
                format!("{prefix}self_attn.indexer.q_layernorm.weight"),
                &[index_dim],
            );
            bf16(
                format!("{prefix}self_attn.indexer.k_layernorm.weight"),
                &[index_dim],
            );
        } else {
            bf16(
                format!("{prefix}linear_attn.in_proj_qkv.weight"),
                &[channels, hidden],
            );
            bf16(
                format!("{prefix}linear_attn.in_proj_z.weight"),
                &[inner, hidden],
            );
            bf16(
                format!("{prefix}linear_attn.in_proj_b.weight"),
                &[value_heads, hidden],
            );
            bf16(
                format!("{prefix}linear_attn.in_proj_a.weight"),
                &[value_heads, hidden],
            );
            bf16(
                format!("{prefix}linear_attn.conv1d.weight"),
                &[channels, conv, 1],
            );
            bf16(format!("{prefix}linear_attn.dt_bias"), &[value_heads]);
            bf16(format!("{prefix}linear_attn.A_log"), &[value_heads]);
            bf16(format!("{prefix}linear_attn.norm.weight"), &[state]);
            bf16(
                format!("{prefix}linear_attn.out_proj.weight"),
                &[hidden, inner],
            );
        }
        if block == 1 {
            bf16(format!("{prefix}ple.key_proj.weight"), &[width, hidden]);
            bf16(format!("{prefix}ple.value_proj.weight"), &[hidden, hidden]);
            bf16(format!("{prefix}ple.norm_key.weight"), &[width]);
            bf16(format!("{prefix}ple.norm_query.weight"), &[width]);
            bf16(format!("{prefix}ple.norm_conv.weight"), &[width]);
            bf16(format!("{prefix}ple.conv1d.weight"), &[width, 4, 1]);
        }
        bf16(format!("{prefix}mlp.gate.weight"), &[experts, hidden]);
        for (name, shape) in [
            ("gate_proj", [experts, expert, hidden]),
            ("up_proj", [experts, expert, hidden]),
            ("down_proj", [experts, hidden, expert]),
        ] {
            affines.extend(affine(
                &format!("{prefix}mlp.switch_mlp.{name}"),
                &shape,
                4,
                32,
            ));
        }
        affines.extend(affine(
            &format!("{prefix}mlp.shared_expert_gate"),
            &[1, hidden],
            8,
            64,
        ));
        bf16(
            format!("{prefix}mlp.shared_expert.gate_proj.weight"),
            &[expert, hidden],
        );
        bf16(
            format!("{prefix}mlp.shared_expert.up_proj.weight"),
            &[expert, hidden],
        );
        bf16(
            format!("{prefix}mlp.shared_expert.down_proj.weight"),
            &[hidden, expert],
        );
    }
    bf16("mtp.fc_embedding.weight".into(), &[hidden, hidden]);
    bf16("mtp.fc_hidden.weight".into(), &[hidden, hidden]);
    bf16("mtp.pre_fc_norm_embedding.weight".into(), &[hidden]);
    bf16("mtp.pre_fc_norm_hidden.weight".into(), &[width]);
    bf16("mtp.hyper_connection_mixer.hc_norm.weight".into(), &[width]);
    bf16(
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight".into(),
        &[rank, width],
    );
    bf16(
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight".into(),
        &[width, rank],
    );
    bf16("vision_tower.blocks.0.attn.qkv.weight".into(), &[8, 8]);
    tensors.extend(affines);
    // the n-gram layer's own tensors, in the second shard
    let ple = format!("{text}layers.1.ple.ple_embedding.");
    let mut second: Vec<ShardTensor> = Vec::new();
    let rows = hash.table_rows();
    let shard_rows = rows / 2;
    for shard in 0..2 {
        let (mut codes, mut scales, mut biases) = (Vec::new(), Vec::new(), Vec::new());
        for row in shard * shard_rows..(shard + 1) * shard_rows {
            let (row_codes, scale, bias) = release_table_row(row);
            codes.extend(row_codes);
            scales.extend(scale);
            biases.extend(bias);
        }
        let name = format!("{ple}ngram_embedding.shards.{shard}");
        second.push((
            format!("{name}.weight"),
            "U32",
            vec![shard_rows, RELEASE_TABLE_WIDTH * 4 / 32],
            codes,
        ));
        second.push((
            format!("{name}.scales"),
            "BF16",
            vec![shard_rows, 1],
            scales,
        ));
        second.push((
            format!("{name}.biases"),
            "BF16",
            vec![shard_rows, 1],
            biases,
        ));
    }
    second.push((
        format!("{ple}ngram_embedding.weight_scale"),
        "BF16",
        vec![1],
        (((options.table_scale.to_bits() >> 16) as u16).to_le_bytes()).to_vec(),
    ));
    if options.buffers {
        let words = |values: Vec<i64>| {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        second.push((
            format!("{ple}layer_multipliers"),
            "I64",
            vec![multipliers.len() as u64],
            words(multipliers.to_vec()),
        ));
        second.push((
            format!("{ple}ngram_heads_offsets"),
            "I64",
            vec![offsets.len() as u64],
            words(offsets.iter().map(|value| *value as i64).collect()),
        ));
        second.push((
            format!("{ple}ngram_heads_vocab_sizes"),
            "I64",
            vec![sizes.len() as u64],
            words(sizes.iter().map(|value| *value as i64).collect()),
        ));
    }
    std::fs::create_dir_all(directory).expect("directory");
    write_shard(
        &directory.join("model-00001-of-00002.safetensors"),
        &tensors,
    );
    write_shard(&directory.join("model-00002-of-00002.safetensors"), &second);
    let mut map: Vec<String> = Vec::new();
    for (file, list) in [
        ("model-00001-of-00002.safetensors", &tensors),
        ("model-00002-of-00002.safetensors", &second),
    ] {
        map.extend(
            list.iter()
                .map(|(name, ..)| format!("\"{name}\": \"{file}\"")),
        );
    }
    std::fs::write(
        directory.join("model.safetensors.index.json"),
        format!(
            "{{\"metadata\": {{}}, \"weight_map\": {{{}}}}}",
            map.join(", ")
        ),
    )
    .expect("index");
    let layer_types: Vec<&str> = (0..layers)
        .map(|layer| {
            if (layer + 1) % 4 == 0 {
                "\"full_attention\""
            } else {
                "\"linear_attention\""
            }
        })
        .collect();
    let config = format!(
        r#"{{"model_type": "qwen4_moe", "image_token_id": 61,
        "quantization": {{"group_size": 32, "bits": 4, "mode": "affine",
            "language_model.model.layers.3.self_attn.q_proj": {{"bits": {query_bits}, "group_size": 32, "mode": "affine"}},
            "mtp.layers.0.self_attn.q_proj": {{"bits": {query_bits}, "group_size": 32, "mode": "affine"}},
            {shared}}},
        "text_config": {{"model_type": "qwen4_moe_text", "eos_token_id": {EOS}, "full_attention_interval": 4,
            "hc_count": 2, "hc_lowrank": 8, "head_dim": 16, "heads_per_ngram": 1, "hidden_size": 64,
            "indexer_budget": 8, "indexer_compress_ratio": 4, "indexer_head_dim": 8, "indexer_kv_heads": 1,
            "indexer_n_heads": 2, "layer_types": [{types}], "linear_conv_kernel_dim": 4, "linear_key_head_dim": 8,
            "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_value_head_dim": 8,
            "max_position_embeddings": 4096, "moe_intermediate_size": 32, "mtp_num_hidden_layers": 1,
            "ngram_size": 3, "num_attention_heads": 2, "num_experts": 4, "num_experts_per_tok": 2,
            "num_hidden_layers": 4, "num_key_value_heads": 1, "ple_conv_kernel_size": 4, "ple_embed_dim": 64,
            "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
            "rope_parameters": {{"mrope_interleaved": true, "mrope_section": [2, 1, 1], "partial_rotary_factor": 0.5,
                "rope_theta": 10000000, "type": "default"}},
            "shared_expert_intermediate_size": 32, "vocab_size": 64}}}}"#,
        query_bits = options.declared_query_bits,
        shared = (0..=layers)
            .map(|block| {
                let prefix = if block == layers {
                    "mtp.layers.0.".to_owned()
                } else {
                    format!("{text}layers.{block}.")
                };
                format!("\"{prefix}mlp.shared_expert_gate\": {{\"bits\": 8, \"group_size\": 64, \"mode\": \"affine\"}}")
            })
            .collect::<Vec<_>>()
            .join(", "),
        types = layer_types.join(", "),
    );
    std::fs::write(directory.join("config.json"), config).expect("config");
}
