// =============================================================================
// File: prefill-bielik7b.rs
// Description: Runs the whole frozen Bielik-7B, all forty layers resident, through prefill chunks on the device, checks the first layer against the exact CPU reference, and reports the prompt-length curve. Every layer holds its own weights, so the run pays the full weight stream a real prefill pays.
// Example: cargo run -p tenta-backend-amd --features amd --example prefill-bielik7b
// =============================================================================

use std::io;
use tenta_backend_amd::kernels::chunk::{
    HIDDEN, KV_ELEMENTS, LayerPlan, NativePrefillEngine, ProgramShape,
};
use tenta_backend_amd::kernels::gemm::{half_bits, half_value};
use tenta_backend_amd::kernels::resident::{Kind, row_major};
use tenta_model_formats::{
    FrozenGguf, FrozenModelProfile, GgufLimits, MAX_PAYLOAD_READ_BYTES, QuantizationType,
    TensorPayload,
};
use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, NumericRegistry, RegisteredSemanticRef, standard_alias,
};
use tenta_reference::{grouped_query_attention, q4_k_row_dot, q6_k_row_dot, rms_norm};

fn model_file() -> &'static str {
    tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf")
}
const LAYERS: usize = 40;
const FEED_FORWARD: usize = 11_264;
/// The query-head count of the file this example opens. It is the model's, not the engine's: see
/// `NativePrefillEngine::query_heads`.
const QUERY_HEADS: usize = 32;
const CHECK_TOKENS: usize = 64;
const EPSILON: f32 = 1.0e-5;
/// The rotary base the Bielik file this example opens declares (ADR-0070: no constant states it; `main` holds the
/// file to this value before it builds a table from it).
const ROPE_BASE: f32 = 1_000_000.0;
const HEAD_ELEMENTS: usize = 128;

fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 2_003) as f32 - 1_001.0) / 2_048.0
}

fn read_bounded(payload: &TensorPayload<'_>, length: usize) -> io::Result<Vec<u8>> {
    let mut bytes = vec![0; length];
    let mut offset = 0usize;
    while offset < length {
        let chunk = (length - offset).min(MAX_PAYLOAD_READ_BYTES);
        payload
            .read_into(offset as u64, &mut bytes[offset..offset + chunk])
            .map_err(|error| io::Error::other(error.to_string()))?;
        offset += chunk;
    }
    Ok(bytes)
}

fn rounded(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|value| half_value(half_bits(*value)))
        .collect()
}

fn rotary(values: &mut [f32], position: usize) {
    for head in values.as_chunks_mut::<HEAD_ELEMENTS>().0 {
        for (pair, chunk) in head.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let frequency = ROPE_BASE.powf(-((2 * pair) as f32) / HEAD_ELEMENTS as f32);
            let (sin, cos) = (position as f32 * frequency).sin_cos();
            let (left, right) = (chunk[0], chunk[1]);
            chunk[0] = left * cos - right * sin;
            chunk[1] = left * sin + right * cos;
        }
    }
}

struct Projection {
    bytes: Vec<u8>,
    rows: usize,
    columns: usize,
    q6: bool,
}

impl Projection {
    fn stride(&self) -> usize {
        self.columns / 256 * if self.q6 { 210 } else { 144 }
    }

    fn apply(
        &self,
        activation: &[f32],
        numeric: (
            &NumericRegistry,
            &RegisteredSemanticRef,
            &RegisteredSemanticRef,
        ),
        budget: &mut BlockDecodeBudget,
    ) -> io::Result<Vec<f32>> {
        let stride = self.stride();
        (0..self.rows)
            .map(|row| {
                let block = &self.bytes[row * stride..(row + 1) * stride];
                if self.q6 {
                    q6_k_row_dot(numeric.0, numeric.2, budget, block, activation)
                } else {
                    q4_k_row_dot(numeric.0, numeric.1, budget, block, activation)
                }
                .map_err(io::Error::other)
            })
            .collect()
    }
}

fn load(model: &FrozenGguf, name: &str, rows: usize, columns: usize) -> io::Result<Projection> {
    let tensor = model
        .tensor(name)
        .map_err(|error| io::Error::other(error.to_string()))?;
    let q6 = match tensor.descriptor().quantization {
        QuantizationType::Q6K => true,
        QuantizationType::Q4K => false,
        other => {
            return Err(io::Error::other(format!(
                "{name} is {other:?}, which no matrix kernel decodes"
            )));
        }
    };
    let stride = columns / 256 * if q6 { 210 } else { 144 };
    Ok(Projection {
        bytes: read_bounded(&tensor, rows * stride)?,
        rows,
        columns,
        q6,
    })
}

fn norm(model: &FrozenGguf, name: &str) -> io::Result<Vec<f32>> {
    let tensor = model
        .tensor(name)
        .map_err(|error| io::Error::other(error.to_string()))?;
    let bytes = read_bounded(&tensor, HIDDEN * 4)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect())
}

fn compare(label: &str, observed: &[f32], expected: &[f32], tolerance: f32) -> io::Result<()> {
    let mut maximum = 0.0f32;
    let mut magnitude = 0.0f32;
    let mut dot = 0.0f64;
    let mut square_left = 0.0f64;
    let mut square_right = 0.0f64;
    for (left, right) in observed.iter().zip(expected.iter()) {
        if !left.is_finite() {
            return Err(io::Error::other(format!(
                "{label} produced a non-finite value"
            )));
        }
        maximum = maximum.max((left - right).abs());
        magnitude = magnitude.max(right.abs());
        dot += f64::from(*left) * f64::from(*right);
        square_left += f64::from(*left) * f64::from(*left);
        square_right += f64::from(*right) * f64::from(*right);
    }
    let cosine = dot / (square_left.sqrt() * square_right.sqrt());
    println!(
        "bielik7b stage={label} max_absolute_error={maximum} reference_magnitude={magnitude} cosine_similarity={cosine}"
    );
    let relative = if magnitude > 0.0 {
        maximum / magnitude
    } else {
        maximum
    };
    // Negated method rather than the opposite operator: a difference that is not a number has to fail this, and every comparison with one answers false.
    if relative > tolerance || !cosine.gt(&0.999_9) {
        return Err(io::Error::other(format!(
            "{label} exceeds its tolerance: relative {relative}, cosine {cosine}"
        )));
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let model = {
        let path = std::path::Path::new(&model_file()).to_path_buf();
        let mut original = tenta_model_formats::FrozenGgufConstruction::holding(
            path,
            FrozenModelProfile::Bielik7BQ4Km,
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

    // Every layer keeps its own weights, so the run streams what a real prefill streams.
    let mut arena = 0u64;
    let mut plans: Vec<LayerPlan> = Vec::with_capacity(LAYERS);
    let mut first_layer: Option<[Projection; 7]> = None;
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
        let mut loaded = Vec::with_capacity(7);
        for (suffix, rows, columns) in shapes {
            let projection = load(&model, &format!("blk.{layer}.{suffix}"), rows, columns)?;
            let offset = arena;
            arena += projection.bytes.len() as u64;
            resident.push(row_major(
                offset,
                rows,
                columns,
                if projection.q6 { Kind::Q6 } else { Kind::Q4 },
            ));
            pending.push((offset, projection.bytes.clone()));
            loaded.push(projection);
        }
        if layer == 0 {
            let mut iterator = loaded.into_iter();
            first_layer = Some(std::array::from_fn(|_| iterator.next().expect("seven")));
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
    println!("bielik7b layers={LAYERS} resident_weight_bytes={arena}");
    let mut device = NativePrefillEngine::new(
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
        device.load_weights(*offset, bytes)?;
    }
    drop(pending);
    let engine = &mut device;
    let [query, key, value, output, gate, up, down] = first_layer.expect("first layer");

    let registry = NumericRegistry::with_standard_formats().map_err(io::Error::other)?;
    let reference = |name| -> Result<RegisteredSemanticRef, tenta_quant::NumericError> {
        RegisteredSemanticRef::of(registry.resolve(&standard_alias(&registry, name)?)?)
    };
    let q4 = reference("gguf-q4-k").map_err(io::Error::other)?;
    let q6 = reference("gguf-q6-k").map_err(io::Error::other)?;
    let numeric = (&registry, &q4, &q6);
    let reference_tokens = CHECK_TOKENS;
    let mut limits = BlockDecodeLimits {
        blocks: 0,
        input_bytes: 0,
        output_elements: 0,
    };
    for (projection, passes) in [
        (&query, 1),
        (&key, 1),
        (&value, 1),
        (&output, 1),
        (&gate, 1),
        (&up, 1),
        (&down, 1),
    ] {
        let blocks = projection
            .rows
            .checked_mul(projection.columns / 256)
            .and_then(|value| value.checked_mul(reference_tokens))
            .and_then(|value| value.checked_mul(passes))
            .ok_or_else(|| io::Error::other("reference block count overflow"))?;
        let blocks = u64::try_from(blocks).map_err(io::Error::other)?;
        let bytes = blocks
            .checked_mul(if projection.q6 { 210 } else { 144 })
            .ok_or_else(|| io::Error::other("reference byte count overflow"))?;
        let elements = blocks
            .checked_mul(256)
            .ok_or_else(|| io::Error::other("reference element count overflow"))?;
        limits.blocks = limits
            .blocks
            .checked_add(blocks)
            .ok_or_else(|| io::Error::other("reference block count overflow"))?;
        limits.input_bytes = limits
            .input_bytes
            .checked_add(bytes)
            .ok_or_else(|| io::Error::other("reference byte count overflow"))?;
        limits.output_elements = limits
            .output_elements
            .checked_add(elements)
            .ok_or_else(|| io::Error::other("reference element count overflow"))?;
    }
    let mut budget = BlockDecodeBudget::new(limits);

    // ---- one layer against the exact CPU reference -------------------------
    engine.load_norm_weights(&plans)?;
    // Same base the host rotation below uses. Missing until the engine started refusing a run
    // whose coefficients were never written.
    if model.rope_frequency_base().to_bits() != ROPE_BASE.to_bits() {
        return Err(io::Error::other(
            "the file declares another rotary base than this example's",
        ));
    }
    engine.build_rotary_table(ROPE_BASE)?;
    let states: Vec<Vec<f32>> = (0..CHECK_TOKENS)
        .map(|token| {
            (0..HIDDEN)
                .map(|i| pseudo_random(0x9e37 + token as u64, i))
                .collect()
        })
        .collect();
    let flat: Vec<f32> = states.iter().flatten().copied().collect();
    engine.load_chunk(&flat)?;
    engine.run_with(std::slice::from_ref(&plans[0]), 0)?;

    let mut queries = Vec::with_capacity(CHECK_TOKENS);
    let mut keys = Vec::new();
    let mut values_cache = Vec::new();
    for (token, state) in states.iter().enumerate() {
        let normalized =
            rms_norm(state, &plans[0].attention_norm, EPSILON).map_err(io::Error::other)?;
        let activation = rounded(&normalized);
        let mut q = query.apply(&activation, numeric, &mut budget)?;
        let mut k = key.apply(&activation, numeric, &mut budget)?;
        let v = value.apply(&activation, numeric, &mut budget)?;
        rotary(&mut q, token);
        rotary(&mut k, token);
        queries.push(q);
        keys.extend_from_slice(&k);
        values_cache.extend_from_slice(&v);
    }
    let query_flat: Vec<f32> = queries.iter().flatten().copied().collect();
    compare(
        "query_projection_rotary",
        &engine.read_query()?,
        &query_flat,
        2.0e-2,
    )?;
    compare("key_projection_rotary", &engine.read_key()?, &keys, 2.0e-2)?;

    let mut attention_reference = Vec::with_capacity(CHECK_TOKENS * HIDDEN);
    for (token, q) in queries.iter().enumerate() {
        let context = token + 1;
        attention_reference.extend(
            grouped_query_attention(
                q,
                &keys[..context * KV_ELEMENTS],
                &values_cache[..context * KV_ELEMENTS],
                context,
            )
            .map_err(io::Error::other)?,
        );
    }
    compare(
        "causal_attention",
        &engine.read_attention()?,
        &attention_reference,
        3.0e-2,
    )?;

    let mut hidden_reference = Vec::with_capacity(CHECK_TOKENS * HIDDEN);
    for (token, state) in states.iter().enumerate() {
        let attended = &attention_reference[token * HIDDEN..(token + 1) * HIDDEN];
        let projected = output.apply(&rounded(attended), numeric, &mut budget)?;
        let after: Vec<f32> = state
            .iter()
            .zip(projected.iter())
            .map(|(l, r)| l + r)
            .collect();
        let normalized =
            rms_norm(&after, &plans[0].feed_forward_norm, EPSILON).map_err(io::Error::other)?;
        let activation = rounded(&normalized);
        let g = gate.apply(&activation, numeric, &mut budget)?;
        let u = up.apply(&activation, numeric, &mut budget)?;
        let activated: Vec<f32> = g
            .iter()
            .zip(u.iter())
            .map(|(l, r)| l * r / (1.0 + (-l).exp()))
            .collect();
        let contracted = down.apply(&rounded(&activated), numeric, &mut budget)?;
        hidden_reference.extend(after.iter().zip(contracted.iter()).map(|(l, r)| l + r));
    }
    compare(
        "layer_output",
        &engine.read_hidden()?,
        &hidden_reference,
        2.0e-2,
    )?;
    println!("bielik7b verdict=layer_matches_reference");

    // ---- the prompt-length curve, all forty layers -------------------------
    for prompt in [256usize, 512, 1024, 1280] {
        let mut best = f64::INFINITY;
        for attempt in 0..4 {
            let mut total = 0.0f64;
            for first in (0..prompt).step_by(256) {
                let chunk: Vec<f32> = (0..256)
                    .flat_map(|token| {
                        (0..HIDDEN).map(move |i| pseudo_random(0x9e37 + (first + token) as u64, i))
                    })
                    .collect();
                engine.load_chunk(&chunk)?;
                total += engine.run_with(&plans, first as u32)?.as_secs_f64();
            }
            if attempt > 0 {
                best = best.min(total);
            }
        }
        println!(
            "bielik7b_prompt tokens={prompt} layers={LAYERS} wall_ms={:.3} tokens_per_second={:.1}",
            best * 1.0e3,
            prompt as f64 / best,
        );
    }
    Ok(())
}
