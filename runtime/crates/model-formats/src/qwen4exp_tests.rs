// =============================================================================
// File: qwen4exp_tests.rs
// Description: Reading llama.cpp `qwen4exp` files: a small synthetic member of the family written through the GGUF writer (its keys named as the published Qwen4-35B-A3B header names them, its tensor list built by hand beside the grammar), read back to its shape, hash and tensors; the merged and split forms of each joinable matrix; a prediction-block sidecar; and the refusals.
// Example: cargo test -p tenta-model-formats qwen4exp
// =============================================================================

use super::*;
use crate::qwen4exp_fixture::{EOS, Metadata, document, family, table_config};
use crate::{PlannedTensor, WrittenValue};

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
                gdp: None,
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

/// **A `qwen4exp` file is recognised by its own metadata** (ADR-0070): `general.architecture` names the family, the
/// reader's grammar holds every tensor (each rule its role's name, the file's encoding), the admitted shape is the
/// reader's; a prediction sidecar is no model of its own, and the reader's refusals keep their names.
#[test]
fn a_qwen4exp_file_is_recognised_as_its_family() {
    use crate::recognise::{RecognitionError, recognise};
    use tenta_core_types::ModelFamily;
    for draft in [false, true] {
        let (metadata, tensors) = family(draft, true);
        let document = document(&metadata, &tensors);
        let model = recognise(&document).expect("recognised");
        assert_eq!(model.family, ModelFamily::Qwen4Exp);
        assert_eq!(model.family.architecture(), QWEN4EXP_ARCHITECTURE);
        assert_eq!(
            (model.decoder_layers, model.blocks, model.hidden),
            (4, 4 + usize::from(draft), 32)
        );
        assert_eq!(model.vocabulary, 64);
        assert_eq!(model.tensors.len(), tensors.len());
        let table = model
            .tensors
            .iter()
            .find(|tensor| tensor.rule == "per_layer_token_embd.weight")
            .expect("the table");
        assert_eq!(
            (table.layer, table.quantization),
            (None, QuantizationType::F16)
        );
        let experts = model
            .tensors
            .iter()
            .find(|tensor| tensor.rule == "ffn_gate_up_exps.weight" && tensor.layer == Some(2))
            .expect("the merged experts");
        assert_eq!(experts.quantization, QuantizationType::Q8_0);
        assert!(model.has_global("output.weight"));
        assert_eq!(
            crate::validate_frozen(&document).expect("admitted").family,
            ModelFamily::Qwen4Exp
        );
        assert!(crate::declared_rope_frequency_base(&document, ModelFamily::Qwen4Exp).is_ok());
        assert!(crate::declared_rms_norm_epsilon(&document, ModelFamily::Qwen4Exp).is_ok());
    }
    let (mut metadata, mut tensors) = family(true, true);
    metadata.retain(|(key, _)| !key.starts_with("qwen4exp.ple."));
    tensors.retain(|tensor| {
        tensor.name.starts_with("blk.4.")
            || tensor.name == "token_embd.weight"
            || tensor.name == "output.weight"
    });
    let sidecar = recognise(&document(&metadata, &tensors)).expect_err("a sidecar");
    assert!(sidecar.to_string().contains("sidecar"), "{sidecar}");
    let (metadata, mut tensors) = family(false, true);
    tensors.retain(|tensor| tensor.name != "blk.0.ssm_a");
    assert_eq!(
        recognise(&document(&metadata, &tensors)),
        Err(RecognitionError::MissingTensor {
            name: "blk.0.ssm_a".to_owned()
        })
    );
}
