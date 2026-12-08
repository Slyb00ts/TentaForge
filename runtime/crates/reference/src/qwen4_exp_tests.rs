// =============================================================================
// File: qwen4_exp_tests.rs
// Description: Unit tests of the qwen4_exp oracle's rules that need no weights: the n-gram table
//              of the published configuration (held to the checkpoint's own integer buffers), the
//              end-of-text segmentation of the hash's context, and the QSA block selection.
// Example: cargo test -p tenta-reference qwen4_exp
// =============================================================================

use super::*;

/// The published `text_config`'s fields the n-gram table depends on (Qwen3.8-Flash-Next
/// `config.json`; it declares no `seed`, so the modelling code's default 1234 applies).
const PUBLISHED: &str = r#"{
  "model_type": "qwen4_exp",
  "text_config": {
    "model_type": "qwen4_exp_text", "vocab_size": 248320, "hidden_size": 2560,
    "num_hidden_layers": 48, "full_attention_interval": 4, "num_attention_heads": 24,
    "num_key_value_heads": 2, "head_dim": 256, "hidden_act": "silu", "output_gate_type": "sigmoid",
    "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10],
                        "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
    "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_key_head_dim": 128,
    "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
    "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 640,
    "shared_expert_intermediate_size": 640, "hc_count": 4, "hc_lowrank": 320,
    "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_budget": 2048,
    "indexer_compress_ratio": 4, "ple_layer_ids": [2], "ple_embed_dim": 2560,
    "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 8,
    "ngram_vocab_size_base": 20000000, "make_ngram_vocab_size_divisible_by": 128,
    "split_ngram_parts": 128, "eos_token_id": 248044, "rms_norm_eps": 1e-06,
    "mtp_num_hidden_layers": 1
  }
}"#;

fn published() -> Qwen4ExpConfig {
    Qwen4ExpConfig::from_json(&Json::parse(PUBLISHED).expect("the configuration parses"))
        .expect("the published configuration is admitted")
}

#[test]
fn the_published_configuration_reads_as_the_model_card_says() {
    let config = published();
    assert_eq!(config.layers.len(), 48);
    assert_eq!(
        config
            .layers
            .iter()
            .filter(|&&kind| kind == Qwen4ExpLayer::SparseAttention)
            .count(),
        12
    );
    assert_eq!(config.layers[3], Qwen4ExpLayer::SparseAttention);
    assert_eq!(config.layers[1], Qwen4ExpLayer::DeltaNet);
    assert_eq!(config.rotary_dim, 64);
    assert_eq!(config.ple_layers, [1]);
    assert_eq!(config.ngram_heads(), 16);
    assert_eq!(config.stream_width(), 10_240);
    assert_eq!(config.conv_channels(), 10_240);
    assert_eq!(config.ngram_seed, 1234);
}

/// **The derivation equals the checkpoint.** The three integer buffers of
/// `model.language_model.layers.1.ple.ple_embedding` were read from the published shards
/// `model-00005-of-00131` and `model-00037-of-00131` by byte range on 2026-11-11 (24 and 256 bytes,
/// no weight); the table's row count is the 128 shards' `[2500012, 160]` headers.
#[test]
fn the_expert_input_rules_round_as_their_products_do() {
    let v: Vec<f32> = (0..64).map(|i| (i as f32 - 20.5) * 0.37).collect();
    assert_eq!(ExpertActivations::F32.admit(v.clone()), v);
    let read = ExpertActivations::W4a8.admit(v.clone());
    let (codes, scales) = crate::w4a8::q8b32(&v);
    for (index, value) in read.iter().enumerate() {
        assert_eq!(
            value.to_bits(),
            (f32::from(codes[index]) * scales[index / 32]).to_bits()
        );
    }
    // the largest magnitude of a block is code 127 times its scale, so it is read back to an ulp
    assert!((read[63] - v[63]).abs() <= v[63].abs() * 1e-6);
    assert_ne!(read, v);
    assert_eq!(published().expert_activations, ExpertActivations::F32);
    // the checkpoint's own W4A4: each block of 32 through Quark's rule
    let mut expected = v.clone();
    for block in expected.as_chunks_mut::<32>().0 {
        crate::mxfp4::quark_mxfp4_qdq(block);
    }
    assert_eq!(ExpertActivations::W4a4.admit(v), expected);
    for rule in [
        ExpertActivations::F32,
        ExpertActivations::W4a8,
        ExpertActivations::W4a4,
    ] {
        assert_eq!(ExpertActivations::named(rule.name()), Some(rule));
    }
}

#[test]
fn the_published_ngram_table_is_the_checkpoints() {
    let table = published().ngram_table(0);
    assert_eq!(
        table.multipliers,
        [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
    );
    assert_eq!(
        table.sizes,
        [
            20_000_003, 20_000_023, 20_000_033, 20_000_047, 20_000_059, 20_000_063, 20_000_069,
            20_000_077, 20_000_081, 20_000_093, 20_000_107, 20_000_147, 20_000_153, 20_000_159,
            20_000_161, 20_000_171
        ]
    );
    assert_eq!(
        table.offsets,
        [
            0,
            20_000_003,
            40_000_026,
            60_000_059,
            80_000_106,
            100_000_165,
            120_000_228,
            140_000_297,
            160_000_374,
            180_000_455,
            200_000_548,
            220_000_655,
            240_000_802,
            260_000_955,
            280_001_114,
            300_001_275
        ]
    );
    assert_eq!(table.rows, 128 * 2_500_012);
    // no product of a token id and a multiplier leaves i64: the hash never wraps on this model
    let largest = *table.multipliers.iter().max().expect("three multipliers");
    assert!(
        i64::try_from(248_319_u64)
            .expect("fits")
            .checked_mul(largest)
            .is_some()
    );
}

#[test]
fn the_hash_context_never_crosses_an_end_of_text() {
    let eos = 9;
    // positions:      0  1  2   3  4  5
    let history = [5, 6, 9, 11, 12, 13];
    assert_eq!(
        ngram_context(&history[..1], 1, eos),
        eos,
        "before the sequence"
    );
    assert_eq!(ngram_context(&history[..2], 1, eos), 5);
    assert_eq!(
        ngram_context(&history[..2], 2, eos),
        eos,
        "before the sequence"
    );
    assert_eq!(ngram_context(&history[..3], 0, eos), 9, "the token itself");
    assert_eq!(
        ngram_context(&history[..3], 1, eos),
        6,
        "an end of text sees its own past"
    );
    assert_eq!(
        ngram_context(&history[..4], 1, eos),
        9,
        "the end of text itself"
    );
    assert_eq!(
        ngram_context(&history[..4], 2, eos),
        eos,
        "across the end of text"
    );
    assert_eq!(ngram_context(&history[..5], 1, eos), 11);
    assert_eq!(ngram_context(&history[..5], 2, eos), 9);
    assert_eq!(ngram_context(&history[..6], 2, eos), 11);
}

#[test]
fn the_bigram_and_trigram_rows_follow_the_hash() {
    let config = published();
    let table = config.ngram_table(0);
    let history = [1000_u32, 2000, 3000];
    let rows = table.rows_of(&config, &history);
    assert_eq!(rows.len(), 16);
    let [m0, m1, m2] = [
        table.multipliers[0],
        table.multipliers[1],
        table.multipliers[2],
    ];
    let bigram = (3000 * m0) ^ (2000 * m1);
    let trigram = bigram ^ (1000 * m2);
    for head in 0..8 {
        let size = table.sizes[head] as i64;
        assert_eq!(rows[head], (bigram % size) as u64 + table.offsets[head]);
        let size = table.sizes[8 + head] as i64;
        assert_eq!(
            rows[8 + head],
            (trigram % size) as u64 + table.offsets[8 + head]
        );
    }
    assert!(rows.iter().all(|&row| row < table.rows));
}

#[test]
fn the_indexer_keeps_the_highest_blocks_and_breaks_ties_by_the_lower_block() {
    // every block within the budget: all of them, dense attention
    assert_eq!(chosen_blocks(&[0.1, 0.5, 0.2], 4), [0, 1, 2]);
    // the two highest, answered in block order
    assert_eq!(chosen_blocks(&[0.1, 0.5, 0.2, 0.4], 2), [1, 3]);
    // equal scores at the boundary: the lower block
    assert_eq!(chosen_blocks(&[0.0, 0.3, 0.0, 0.0], 2), [0, 1]);
    assert_eq!(chosen_blocks(&[0.2, 0.0, 0.2, 0.2], 2), [0, 2]);
    // a NaN score ranks after every number
    assert_eq!(chosen_blocks(&[f32::NAN, 0.0, 0.1], 2), [1, 2]);
    assert!(chosen_blocks(&[], 2).is_empty());
}

#[test]
fn a_configuration_the_oracle_does_not_compute_is_refused() {
    let refused = |patch: &str, with: &str| {
        let text = PUBLISHED.replace(patch, with);
        Qwen4ExpConfig::from_json(&Json::parse(&text).expect("still JSON")).is_err()
    };
    assert!(refused(
        "\"rope_type\": \"default\"",
        "\"rope_type\": \"yarn\""
    ));
    assert!(refused(
        "\"indexer_budget\": 2048",
        "\"indexer_budget\": 2047"
    ));
    assert!(refused("\"ple_layer_ids\": [2]", "\"ple_layer_ids\": [4]"));
    assert!(refused("\"hc_count\": 4", "\"hc_count\": 1"));
    assert!(refused(
        "\"output_gate_type\": \"sigmoid\"",
        "\"output_gate_type\": \"tanh\""
    ));
}

/// **Qwen4-35B-A3B's configuration is the family's at its own widths** (`Qwen/Qwen4-35B-A3B` `config.json`'s
/// `text_config`, `model_type = qwen4_moe_text`): 40 layers of 2,048, 256 experts of 512, a stream rank of 256, and
/// its n-gram table derived with base 10,000,000 and divisor 512 to the GGUF's buffers (160,003,584 rows).
#[test]
fn qwen4_35b_a3b_reads_as_a_member_of_the_family() {
    let text = PUBLISHED
        .replace(
            "\"model_type\": \"qwen4_exp\"",
            "\"model_type\": \"qwen4_moe\"",
        )
        .replace("qwen4_exp_text", "qwen4_moe_text")
        .replace("\"hidden_size\": 2560", "\"hidden_size\": 2048")
        .replace("\"num_hidden_layers\": 48", "\"num_hidden_layers\": 40")
        .replace("\"num_attention_heads\": 24", "\"num_attention_heads\": 16")
        .replace(
            "\"linear_num_value_heads\": 48",
            "\"linear_num_value_heads\": 32",
        )
        .replace("\"num_experts\": 512", "\"num_experts\": 256")
        .replace("\"num_experts_per_tok\": 10", "\"num_experts_per_tok\": 8")
        .replace(
            "\"moe_intermediate_size\": 640",
            "\"moe_intermediate_size\": 512",
        )
        .replace(
            "\"shared_expert_intermediate_size\": 640",
            "\"shared_expert_intermediate_size\": 512",
        )
        .replace("\"hc_lowrank\": 320", "\"hc_lowrank\": 256")
        .replace("\"ple_embed_dim\": 2560", "\"ple_embed_dim\": 2048")
        .replace(
            "\"ngram_vocab_size_base\": 20000000",
            "\"ngram_vocab_size_base\": 10000000",
        )
        .replace(
            "\"make_ngram_vocab_size_divisible_by\": 128",
            "\"make_ngram_vocab_size_divisible_by\": 512",
        );
    let config = Qwen4ExpConfig::from_json(&Json::parse(&text).expect("JSON")).expect("admitted");
    assert_eq!(config.layers.len(), 40);
    assert_eq!(
        (config.hidden, config.experts, config.top_k),
        (2_048, 256, 8)
    );
    assert_eq!((config.expert_width, config.branch_rank), (512, 256));
    assert_eq!(config.stream_width(), 8_192);
    assert!(config.normalise_topk);
    let table = config.ngram_table(0);
    assert_eq!(table.rows, 160_003_584);
    assert_eq!(table.offsets.last(), Some(&150_002_747));
}
