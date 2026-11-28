// =============================================================================
// File: prefill-logits.rs
// Description: Runs the frozen differential prompt through the whole prefill path, all fifty layers and the output head, and checks that the greedy token is the one the frozen record holds.
// Example: cargo run -p tenta-backend-amd --features amd --example prefill-logits
// =============================================================================

use std::io;
use tenta_backend_amd::kernels::chunk::{
    DeviceArgmaxAdmission, HEAD_TOKENS, HIDDEN, HostOutputTransforms, KV_ELEMENTS, LayerPlan,
    NativePrefillEngine, ProgramShape,
};
use tenta_backend_amd::kernels::resident::{Kind, row_major};
use tenta_model_formats::{
    FrozenGguf, FrozenModelProfile, GgufLimits, MAX_PAYLOAD_READ_BYTES, QuantizationType,
    TensorPayload,
};
use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, BlockInput, K_QUANT_ELEMENTS, NumericRegistry,
    RegisteredSemanticRef, ScalarByteOrder, decode_block, standard_alias,
};
use tenta_reference::q4_k_row_dot;

fn model_file() -> &'static str {
    tenta_test_models::path("bench/bielik-11b-Q4_K_M.gguf")
}
const LAYERS: usize = 50;
const FEED_FORWARD: usize = 14_336;
/// The query-head count of the file this example opens. It is the model's, not the engine's: see
/// `NativePrefillEngine::query_heads`.
const QUERY_HEADS: usize = 32;
/// The prompt the frozen record was taken over, and the token it selects.
const DIFFERENTIAL_PROMPT: &[usize] = &[
    1, 32_000, 2_188, 13, 28_741, 32_001, 259, 13, 32_000, 13_892, 13,
];
const FROZEN_TOKEN: usize = 13;

fn read_bounded(payload: &TensorPayload<'_>, offset: u64, length: usize) -> io::Result<Vec<u8>> {
    let mut bytes = vec![0; length];
    let mut position = 0usize;
    while position < length {
        let chunk = (length - position).min(MAX_PAYLOAD_READ_BYTES);
        payload
            .read_into(
                offset + position as u64,
                &mut bytes[position..position + chunk],
            )
            .map_err(|error| io::Error::other(error.to_string()))?;
        position += chunk;
    }
    Ok(bytes)
}

fn dequantize_row(
    registry: &NumericRegistry,
    storage: &RegisteredSemanticRef,
    budget: &mut BlockDecodeBudget,
    bytes: &[u8],
    columns: usize,
) -> io::Result<Vec<f32>> {
    if !columns.is_multiple_of(K_QUANT_ELEMENTS) {
        return Err(io::Error::other("Q4_K row is not a whole block"));
    }
    let expected = (columns / K_QUANT_ELEMENTS)
        .checked_mul(144)
        .ok_or_else(|| io::Error::other("Q4_K row size overflow"))?;
    if bytes.len() != expected {
        return Err(io::Error::other(
            "Q4_K row byte length differs from its geometry",
        ));
    }
    registry
        .require_standard_block_storage(storage, "gguf-q4-k")
        .map_err(io::Error::other)?;
    let mut values = Vec::with_capacity(columns);
    for block in bytes.as_chunks::<144>().0 {
        let mut bits = [0_u32; K_QUANT_ELEMENTS];
        values.extend(
            decode_block(
                registry,
                storage,
                BlockInput {
                    bytes: block,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut bits,
                budget,
            )
            .map_err(io::Error::other)?
            .bits()
            .iter()
            .copied()
            .map(f32::from_bits),
        );
    }
    Ok(values)
}

fn norm(model: &FrozenGguf, name: &str) -> io::Result<Vec<f32>> {
    let tensor = model
        .tensor(name)
        .map_err(|error| io::Error::other(error.to_string()))?;
    let bytes = read_bounded(&tensor, 0, HIDDEN * 4)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect())
}

fn main() -> io::Result<()> {
    let model = {
        let path = std::path::Path::new(&model_file()).to_path_buf();
        let mut original = tenta_model_formats::FrozenGgufConstruction::holding(
            path,
            FrozenModelProfile::BielikQ4Km,
            GgufLimits::default(),
        );
        FrozenGguf::open(&mut original, None).map_err(|_| {
            if let Some(cause) = original.refusal() {
                eprintln!("{cause}");
            }
            io::Error::other("GGUF read interrupted; original refusal reported")
        })?;
        match original.into_ready() {
            tenta_model_formats::FrozenOutcome::Ready(model) => model,
            tenta_model_formats::FrozenOutcome::Interrupted(original) => {
                if let Some(cause) = original.refusal() {
                    eprintln!("{cause}");
                }
                return Err(io::Error::other(
                    "GGUF read interrupted; original refusal reported",
                ));
            }
        }
    };

    // The host expansion is checked against the reference dot product before it is trusted.
    let embedding = model
        .tensor("token_embd.weight")
        .map_err(|error| io::Error::other(error.to_string()))?;
    let row_bytes = HIDDEN / 256 * 144;
    let registry = NumericRegistry::with_standard_formats().map_err(io::Error::other)?;
    let reference = |name| -> Result<RegisteredSemanticRef, tenta_quant::NumericError> {
        RegisteredSemanticRef::of(registry.resolve(&standard_alias(&registry, name)?)?)
    };
    let q4 = reference("gguf-q4-k").map_err(io::Error::other)?;
    let blocks = (HEAD_TOKENS + 2)
        .checked_mul(HIDDEN / 256)
        .ok_or_else(|| io::Error::other("reference block count overflow"))?;
    let blocks = u64::try_from(blocks).map_err(io::Error::other)?;
    let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
        blocks,
        input_bytes: blocks
            .checked_mul(144)
            .ok_or_else(|| io::Error::other("reference byte count overflow"))?,
        output_elements: blocks
            .checked_mul(256)
            .ok_or_else(|| io::Error::other("reference element count overflow"))?,
    });
    let probe = read_bounded(
        &embedding,
        (DIFFERENTIAL_PROMPT[1] * row_bytes) as u64,
        row_bytes,
    )?;
    let expanded = dequantize_row(&registry, &q4, &mut budget, &probe, HIDDEN)?;
    let ones = vec![1.0f32; HIDDEN];
    let reference =
        q4_k_row_dot(&registry, &q4, &mut budget, &probe, &ones).map_err(io::Error::other)?;
    let summed: f32 = expanded.iter().sum();
    println!("prefill_logits embedding_expansion_check reference={reference} summed={summed}");
    if (reference - summed).abs() > 1.0e-2 * reference.abs().max(1.0) {
        return Err(io::Error::other(
            "the host expansion of a Q4_K row disagrees with the reference dot product",
        ));
    }

    let mut arena = 0u64;
    let mut plans: Vec<LayerPlan> = Vec::with_capacity(LAYERS);
    let mut pending: Vec<(u64, Vec<u8>)> = Vec::new();
    for layer in 0..LAYERS {
        let shapes: [(&str, usize, usize); 7] = [
            ("attn_q.weight", HIDDEN, HIDDEN),
            ("attn_k.weight", KV_ELEMENTS, HIDDEN),
            ("attn_v.weight", KV_ELEMENTS, HIDDEN),
            ("attn_output.weight", HIDDEN, HIDDEN),
            ("ffn_gate.weight", FEED_FORWARD, HIDDEN),
            ("ffn_up.weight", FEED_FORWARD, HIDDEN),
            ("ffn_down.weight", HIDDEN, FEED_FORWARD),
        ];
        let mut resident = Vec::with_capacity(7);
        for (suffix, rows, columns) in shapes {
            let name = format!("blk.{layer}.{suffix}");
            let tensor = model
                .tensor(&name)
                .map_err(|error| io::Error::other(error.to_string()))?;
            let q6 = tensor.descriptor().quantization == QuantizationType::Q6K;
            let stride = columns / 256 * if q6 { 210 } else { 144 };
            let bytes = read_bounded(&tensor, 0, rows * stride)?;
            let offset = arena;
            arena += bytes.len() as u64;
            resident.push(row_major(
                offset,
                rows,
                columns,
                if q6 { Kind::Q6 } else { Kind::Q4 },
            ));
            pending.push((offset, bytes));
        }
        plans.push(LayerPlan {
            query: resident[0],
            key: resident[1],
            value: resident[2],
            output: resident[3],
            gate: resident[4],
            up: resident[5],
            down: resident[6],
            attention_norm: norm(&model, &format!("blk.{layer}.attn_norm.weight"))?,
            feed_forward_norm: norm(&model, &format!("blk.{layer}.ffn_norm.weight"))?,
        });
    }
    let head_tensor = model
        .tensor("output.weight")
        .map_err(|error| io::Error::other(error.to_string()))?;
    let vocabulary = usize::try_from(head_tensor.descriptor().dimensions[1])
        .map_err(|_| io::Error::other("vocabulary exceeds usize"))?;
    let head_stride = HIDDEN / 256 * 210;
    let head_bytes = read_bounded(&head_tensor, 0, vocabulary * head_stride)?;
    let head = row_major(arena, vocabulary, HIDDEN, Kind::Q6);
    arena += head_bytes.len() as u64;
    pending.push((head.offset, head_bytes));
    let output_norm = norm(&model, "output_norm.weight")?;
    println!(
        "prefill_logits layers={LAYERS} vocabulary={vocabulary} resident_weight_bytes={arena}"
    );

    let mut engine = NativePrefillEngine::new(
        arena,
        LAYERS,
        model.rms_norm_epsilon(),
        FEED_FORWARD,
        ProgramShape {
            query_heads: QUERY_HEADS,
            hidden: HIDDEN,
            kv_elements: KV_ELEMENTS,
        },
    )?;
    for (offset, bytes) in &pending {
        engine.load_weights(*offset, bytes)?;
    }
    drop(pending);
    engine.load_norm_weights(&plans)?;
    // The rotary table is a resident plane the attention kernels read and loading a chunk does not
    // build it. Without this call every position rotates by coefficients of zero, which is a
    // different function and a different token: this probe reported `3007` against its own frozen
    // `13` until the call was restored. It was lost when `load_chunk` stopped taking the base.
    engine.build_rotary_table(model.rope_frequency_base())?;

    // The chunk is padded to the head's tile. Attention is causal, so a position after the prompt
    // cannot reach a position inside it, and the padding cannot move the result.
    let mut chunk = Vec::with_capacity(HEAD_TOKENS * HIDDEN);
    for index in 0..HEAD_TOKENS {
        let token = DIFFERENTIAL_PROMPT[index.min(DIFFERENTIAL_PROMPT.len() - 1)];
        let bytes = read_bounded(&embedding, (token * row_bytes) as u64, row_bytes)?;
        chunk.extend(dequantize_row(&registry, &q4, &mut budget, &bytes, HIDDEN)?);
    }
    engine.load_chunk(&chunk)?;
    engine.run_with(&plans, 0)?;
    // This probe prints the greedy token and applies nothing to the row, so the device's own scan
    // answers for it. The admission says so at the call rather than in a comment.
    let admission = DeviceArgmaxAdmission::for_pipeline(HostOutputTransforms::Identity)
        .ok_or_else(|| io::Error::other("the identity pipeline admits the device's selection"))?;
    let best = engine.run_output_head_with(
        &output_norm,
        head,
        DIFFERENTIAL_PROMPT.len() - 1,
        admission,
    )?;
    println!(
        "prefill_logits prompt_positions={} greedy_token={best} frozen_token={FROZEN_TOKEN}",
        DIFFERENTIAL_PROMPT.len(),
    );
    if best != FROZEN_TOKEN {
        return Err(io::Error::other(format!(
            "the prefill path selects token {best} where the frozen record holds {FROZEN_TOKEN}"
        )));
    }
    println!("prefill_logits verdict=matches_frozen_token");
    Ok(())
}
