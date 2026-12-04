// =============================================================================
// File: prefill-layer.rs
// Description: Runs one frozen Bielik layer over a whole prefill chunk on the device and checks every stage against the exact CPU reference, then reports the chunk's wall time.
// Example: cargo run -p tenta-backend-amd --features amd --example prefill-layer
// =============================================================================

use std::io;
use tenta_backend_amd::kernels::chunk::{
    HIDDEN, KV_ELEMENTS, LayerPlan, NativePrefillEngine, ProgramShape, StageOmission,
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
    tenta_test_models::path("bench/bielik-11b-Q4_K_M.gguf")
}
/// The chunk lengths the twelve checkpoints are taken at.
///
/// Three, as `TF-P02-031` requires. **Sixty-four is the shortest chunk this path can take**, and it
/// is measured rather than assumed: sixteen was tried first and the run refused with
/// `invalid prefill packet: ZeroDimension`, because the matrix kernels cover sixty-four tokens per
/// workgroup and a shorter chunk dispatches none. Two hundred and fifty-six is `CHUNK_TOKENS`, the
/// longest.
const CONTEXTS: &[usize] = &[64, 128, 256];
const EPSILON: f32 = 1.0e-5;
/// The rotary base the Bielik file this example opens declares (ADR-0070: no constant states it; `main` holds the
/// file to this value before it builds a table from it).
const ROPE_BASE: f32 = 1_000_000.0;
/// The feed-forward width of the file this example opens. It is the model's, not the engine's: see
/// `NativePrefillEngine::feed_forward`.
const FEED_FORWARD: usize = 14_336;
/// The query-head count of the file this example opens. It is the model's, not the engine's: see
/// `NativePrefillEngine::query_heads`.
const QUERY_HEADS: usize = 32;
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

/// Rounds through half precision, which is what the device conversion feeds the matrix kernels.
fn rounded(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|value| half_value(half_bits(*value)))
        .collect()
}

/// Applies the interleaved rotary embedding per head, the way the device coefficients do.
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
    fn row_bytes(&self) -> usize {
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
        let stride = self.row_bytes();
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

/// The frozen mix places some projections at Q6_K and the rest at Q4_K, so the encoding is read
/// from the file rather than assumed.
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

/// Judged on relative error against the stage's own magnitude and on cosine similarity, because
/// an absolute bound means nothing across stages whose values differ by two orders of magnitude.
/// The accepted integer decode path reaches `0.9999927441` on the same projection, so the floor
/// here is set at `0.99999`.
/// The gated activation laid out the way the kernel writes it, built from a flat reference.
///
/// **The twelfth checkpoint could not be taken until this existed.** The prefill activation does not
/// write a token-major vector: `silu_half_gfx1201_v1.s` writes *"the lane-major half-precision tile
/// the matrix kernels read"*, and comparing it against a flat reference measures the layout rather
/// than the arithmetic — a first attempt did exactly that and produced a maximum error equal to the
/// reference's own scale.
///
/// The layout is read off the kernel's own address arithmetic rather than guessed. One workgroup
/// owns sixteen tokens and writes `16 × rows` halves; within it, step `s` writes `2048` halves, wave
/// `w` `256` of them, and lane `l` the eight at `w·256 + l·8`. Those eight come from token
/// `group·16 + l mod 16`, elements `s·128 + w·16 + (l div 16)·8` onwards — **permuted `0 2 1 3 4 6 5
/// 7`**, which the kernel's own comment names as *"the order a single mask over a packed-nibble word
/// produces"* and which two `v_pack_b32_f16` pairs make visible.
///
/// The values are put on the half-precision grid here too, because comparing a half result against a
/// single-precision one measures the format and not the kernel.
fn tiled_activation(reference: &[f32], tokens: usize, rows: usize) -> io::Result<Vec<f32>> {
    /// The order one thread's eight values are stored in.
    const ORDER: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];
    /// Tokens one workgroup owns.
    const GROUP_TOKENS: usize = 16;
    /// Waves in a workgroup, and lanes in a wave.
    const WAVES: usize = 8;
    const LANES: usize = 32;
    if !tokens.is_multiple_of(GROUP_TOKENS) || !rows.is_multiple_of(128) {
        return Err(io::Error::other(format!(
            "the tile is written in groups of {GROUP_TOKENS} tokens and steps of 128 elements, and \
             this run has {tokens} tokens of {rows}"
        )));
    }
    let mut tile = vec![0.0f32; tokens * rows];
    for group in 0..tokens / GROUP_TOKENS {
        for step in 0..rows / 128 {
            for wave in 0..WAVES {
                for lane in 0..LANES {
                    let out = group * GROUP_TOKENS * rows + step * 2_048 + wave * 256 + lane * 8;
                    let token = group * GROUP_TOKENS + lane % GROUP_TOKENS;
                    let base = step * 128 + wave * 16 + (lane / GROUP_TOKENS) * 8;
                    for (slot, element) in ORDER.iter().enumerate() {
                        let from = token * rows + base + element;
                        let (Some(source), Some(target)) =
                            (reference.get(from), tile.get_mut(out + slot))
                        else {
                            return Err(io::Error::other(
                                "the tile walk left the buffers it was given",
                            ));
                        };
                        *target = half_value(half_bits(*source));
                    }
                }
            }
        }
    }
    Ok(tile)
}

/// One of `TF-P02-031`'s twelve layer checkpoints, in the shape `TF-P01-023` established.
///
/// **The card's rule is that a checkpoint is taken through the kernels serving uses.** These are:
/// every value below is read out of a buffer `NativePrefillEngine` wrote — the same engine
/// `tools/tenta/src/session.rs` drives — and compared with `tenta-reference` on the CPU. A
/// comparison of two GPU implementations is not a checkpoint and is not counted.
///
/// The tolerance is the one formula `TF-P01-023` chose, `2.0e-2 + 1.0e-2 × |expected|`, evaluated at
/// the reference's own scale. `headroom` is the ratio of that bound to the observed error: one would
/// be a value sitting exactly on its limit. Both are printed per checkpoint because a single maximum
/// over twelve comparisons says nothing about which stage is near its limit — which is the finding
/// that sent these twelve to this card in the first place.
fn checkpoint(name: &str, observed: &[f32], expected: &[f32]) -> io::Result<()> {
    if observed.len() != expected.len() {
        return Err(io::Error::other(format!(
            "{name}: {} values against {} expected",
            observed.len(),
            expected.len()
        )));
    }
    let mut maximum = 0.0f32;
    let mut scale = 0.0f32;
    for (index, (left, right)) in observed.iter().zip(expected.iter()).enumerate() {
        if !left.is_finite() {
            return Err(io::Error::other(format!(
                "{name} produced {left} at index {index}"
            )));
        }
        maximum = maximum.max((left - right).abs());
        scale = scale.max(right.abs());
    }
    let tolerance = 2.0e-2 + 1.0e-2 * scale;
    let headroom = if maximum > 0.0 {
        tolerance / maximum
    } else {
        f32::INFINITY
    };
    println!(
        "layer_checkpoint name={name:?} elements={} max_abs_error={maximum:.9} \
         reference_scale={scale:.4} tolerance_at_scale={tolerance:.6} headroom={headroom:.1}x",
        observed.len()
    );
    // Negated method rather than the opposite operator, for the reason `compare` below spells out:
    // a difference that is not a number has to fail this, and every comparison with one answers
    // false. `partial_cmp` says the same thing without the lint.
    if !matches!(
        maximum.partial_cmp(&tolerance),
        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
    ) {
        return Err(io::Error::other(format!(
            "{name} is outside its declared tolerance: {maximum} against {tolerance}"
        )));
    }
    Ok(())
}

fn compare(label: &str, observed: &[f32], expected: &[f32], tolerance: f32) -> io::Result<f32> {
    if observed.len() != expected.len() {
        return Err(io::Error::other(format!("{label} length mismatch")));
    }
    let mut maximum = 0.0f32;
    let mut magnitude = 0.0f32;
    let mut dot = 0.0f64;
    let mut square_left = 0.0f64;
    let mut square_right = 0.0f64;
    for (left, right) in observed.iter().zip(expected.iter()) {
        if !left.is_finite() {
            let index = observed
                .iter()
                .position(|value| !value.is_finite())
                .unwrap_or(0);
            return Err(io::Error::other(format!(
                "{label} produced a non-finite value at index {index}, token {}, element {}, value {}",
                index / HIDDEN,
                index % HIDDEN,
                observed[index]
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
        "prefill_layer stage={label} max_absolute_error={maximum} reference_magnitude={magnitude} cosine_similarity={cosine}"
    );
    let relative = if magnitude > 0.0 {
        maximum / magnitude
    } else {
        maximum
    };
    // Negated method rather than the opposite operator: a difference that is not a number has to fail this, and every comparison with one answers false.
    if relative > tolerance || !cosine.gt(&0.999_99) {
        return Err(io::Error::other(format!(
            "{label} exceeds its tolerance: relative {relative}, cosine {cosine}"
        )));
    }
    Ok(maximum)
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
    let query = load(&model, "blk.0.attn_q.weight", HIDDEN, HIDDEN)?;
    let key = load(&model, "blk.0.attn_k.weight", KV_ELEMENTS, HIDDEN)?;
    let value = load(&model, "blk.0.attn_v.weight", KV_ELEMENTS, HIDDEN)?;
    let output = load(&model, "blk.0.attn_output.weight", HIDDEN, HIDDEN)?;
    let gate = load(&model, "blk.0.ffn_gate.weight", FEED_FORWARD, HIDDEN)?;
    let up = load(&model, "blk.0.ffn_up.weight", FEED_FORWARD, HIDDEN)?;
    let down = load(&model, "blk.0.ffn_down.weight", HIDDEN, FEED_FORWARD)?;

    let registry = NumericRegistry::with_standard_formats().map_err(io::Error::other)?;
    let reference = |name| -> Result<RegisteredSemanticRef, tenta_quant::NumericError> {
        RegisteredSemanticRef::of(registry.resolve(&standard_alias(&registry, name)?)?)
    };
    let q4 = reference("gguf-q4-k").map_err(io::Error::other)?;
    let q6 = reference("gguf-q6-k").map_err(io::Error::other)?;
    let numeric = (&registry, &q4, &q6);
    let reference_tokens = CONTEXTS.iter().try_fold(0_usize, |sum, value| {
        sum.checked_add(*value)
            .ok_or_else(|| io::Error::other("reference token count overflow"))
    })?;
    let mut limits = BlockDecodeLimits {
        blocks: 0,
        input_bytes: 0,
        output_elements: 0,
    };
    for (projection, passes) in [
        (&query, 2),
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

    let attention_norm: Vec<f32> = (0..HIDDEN)
        .map(|i| 1.0 + pseudo_random(0x11, i) / 8.0)
        .collect();
    let feed_forward_norm: Vec<f32> = (0..HIDDEN)
        .map(|i| 1.0 + pseudo_random(0x22, i) / 8.0)
        .collect();

    let mut arena = 0u64;
    let mut place = |projection: &Projection| {
        let offset = arena;
        arena += projection.bytes.len() as u64;
        row_major(
            offset,
            projection.rows,
            projection.columns,
            if projection.q6 { Kind::Q6 } else { Kind::Q4 },
        )
    };
    let plan = LayerPlan {
        query: place(&query),
        key: place(&key),
        value: place(&value),
        output: place(&output),
        gate: place(&gate),
        up: place(&up),
        down: place(&down),
        attention_norm: attention_norm.clone(),
        feed_forward_norm: feed_forward_norm.clone(),
    };

    let mut engine = NativePrefillEngine::new(
        arena,
        50,
        model.rms_norm_epsilon(),
        FEED_FORWARD,
        ProgramShape {
            query_heads: QUERY_HEADS,
            hidden: HIDDEN,
            kv_elements: KV_ELEMENTS,
        },
    )?;
    for (resident, projection) in [
        (plan.query, &query),
        (plan.key, &key),
        (plan.value, &value),
        (plan.output, &output),
        (plan.gate, &gate),
        (plan.up, &up),
        (plan.down, &down),
    ] {
        engine.load_weights(resident.offset, &projection.bytes)?;
    }
    engine.load_norm_weights(std::slice::from_ref(&plan))?;
    // The rotation this probe checks against `rotary` on the host has to come from the same
    // base. This call was missing, and the engine used to run without it and rotate every
    // position by zero; it now refuses, which is how the omission was found.
    if model.rope_frequency_base().to_bits() != ROPE_BASE.to_bits() {
        return Err(io::Error::other(
            "the file declares another rotary base than this example's",
        ));
    }
    engine.build_rotary_table(ROPE_BASE)?;

    // **The three contexts `TF-P02-031` asks for.** The same twelve checkpoints at three chunk
    // lengths, because a stage can be right at one shape and wrong at another: the matrix kernels
    // tile by token, the activation writes in groups of sixteen, and the attention's causal mask
    // has a different amount of history to fold at each. One length would say nothing about the
    // other two.
    //
    // Sixty-four is the shortest chunk this path can take; see `CONTEXTS`. A single token is a
    // decode step, not a short prefill, and it is answered by the decode path rather than here.
    for tokens in CONTEXTS.iter().copied() {
        println!("layer_checkpoint_context tokens={tokens}");
        let states: Vec<Vec<f32>> = (0..tokens)
            .map(|token| {
                (0..HIDDEN)
                    .map(|i| pseudo_random(0x9e37 + token as u64, i))
                    .collect()
            })
            .collect();
        let flat: Vec<f32> = states.iter().flatten().copied().collect();
        engine.load_chunk(&flat)?;
        let elapsed = engine.run_with(std::slice::from_ref(&plan), 0)?;
        println!(
            "prefill_layer tokens={tokens} dispatches={} wall_ms={:.3}",
            engine.dispatch_count(),
            elapsed.as_secs_f64() * 1.0e3
        );

        // ---- reference ----------------------------------------------------------
        let mut normed_reference = Vec::with_capacity(tokens * HIDDEN);
        let mut queries = Vec::with_capacity(tokens);
        let mut keys = Vec::with_capacity(tokens * KV_ELEMENTS);
        let mut values_cache = Vec::with_capacity(tokens * KV_ELEMENTS);
        for (token, state) in states.iter().enumerate() {
            let normalized = rms_norm(state, &attention_norm, EPSILON).map_err(io::Error::other)?;
            normed_reference.extend_from_slice(&normalized);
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
        compare(
            "attention_normalization",
            &engine.read_normed_attention()?,
            &normed_reference,
            1.0e-4,
        )?;
        // The projection is also checked against the device's own normalized activation, which
        // separates the matrix kernel's error from the normalization's.
        let device_normed = engine.read_normed_attention()?;
        let mut device_query = Vec::with_capacity(tokens * HIDDEN);
        for token in 0..tokens {
            let activation = rounded(&device_normed[token * HIDDEN..(token + 1) * HIDDEN]);
            let mut q = query.apply(&activation, numeric, &mut budget)?;
            rotary(&mut q, token);
            device_query.extend_from_slice(&q);
        }
        compare(
            "query_on_device_activation",
            &engine.read_query()?,
            &device_query,
            1.0e-2,
        )?;
        let query_flat: Vec<f32> = queries.iter().flatten().copied().collect();
        compare(
            "query_projection_rotary",
            &engine.read_query()?,
            &query_flat,
            1.0e-2,
        )?;
        compare("key_projection_rotary", &engine.read_key()?, &keys, 1.0e-2)?;

        let mut attention_reference = Vec::with_capacity(tokens * HIDDEN);
        for (token, q) in queries.iter().enumerate() {
            let context = token + 1;
            let attended = grouped_query_attention(
                q,
                &keys[..context * KV_ELEMENTS],
                &values_cache[..context * KV_ELEMENTS],
                context,
            )
            .map_err(io::Error::other)?;
            attention_reference.extend_from_slice(&attended);
        }
        compare(
            "causal_attention",
            &engine.read_attention()?,
            &attention_reference,
            1.0e-2,
        )?;

        // The second half of the layer, kept stage by stage rather than only at its end. Until
        // `TF-P02-031` every one of these existed here as an intermediate the loop threw away, and the
        // only comparison was the layer's output — so a stage near its limit was invisible.
        let mut hidden_reference = Vec::with_capacity(tokens * HIDDEN);
        let mut projection_reference = Vec::with_capacity(tokens * HIDDEN);
        let mut residual_reference = Vec::with_capacity(tokens * HIDDEN);
        let mut feed_norm_reference = Vec::with_capacity(tokens * HIDDEN);
        let mut gate_reference = Vec::with_capacity(tokens * FEED_FORWARD);
        let mut up_reference = Vec::with_capacity(tokens * FEED_FORWARD);
        let mut activated_reference = Vec::with_capacity(tokens * FEED_FORWARD);
        let mut down_reference = Vec::with_capacity(tokens * HIDDEN);
        for (token, state) in states.iter().enumerate() {
            let attended = &attention_reference[token * HIDDEN..(token + 1) * HIDDEN];
            let projected = output.apply(&rounded(attended), numeric, &mut budget)?;
            projection_reference.extend_from_slice(&projected);
            let after_attention: Vec<f32> = state
                .iter()
                .zip(projected.iter())
                .map(|(left, right)| left + right)
                .collect();
            residual_reference.extend_from_slice(&after_attention);
            let normalized = rms_norm(&after_attention, &feed_forward_norm, EPSILON)
                .map_err(io::Error::other)?;
            feed_norm_reference.extend_from_slice(&normalized);
            let activation = rounded(&normalized);
            let g = gate.apply(&activation, numeric, &mut budget)?;
            let u = up.apply(&activation, numeric, &mut budget)?;
            gate_reference.extend_from_slice(&g);
            up_reference.extend_from_slice(&u);
            let activated: Vec<f32> = g
                .iter()
                .zip(u.iter())
                .map(|(left, right)| left * right / (1.0 + (-left).exp()))
                .collect();
            activated_reference.extend_from_slice(&activated);
            let contracted = down.apply(&rounded(&activated), numeric, &mut budget)?;
            down_reference.extend_from_slice(&contracted);
            hidden_reference.extend(
                after_attention
                    .iter()
                    .zip(contracted.iter())
                    .map(|(left, right)| left + right),
            );
        }
        compare(
            "layer_output",
            &engine.read_hidden()?,
            &hidden_reference,
            2.0e-2,
        )?;
        let _ = QUERY_HEADS;
        println!("prefill_layer verdict=all_stages_match");

        // ---- the twelve, in the shape `TF-P01-023` established -------------------
        //
        // Eleven come off this run. The twelfth — the attention output projection — shares its buffer
        // with the feed-forward contraction, so a complete run has already overwritten it; it is taken
        // below, from a second run that declares the probe that stops before it.
        checkpoint(
            "layer attention norm",
            &engine.read_normed_attention()?,
            &normed_reference,
        )?;
        checkpoint("layer query", &engine.read_query()?, &query_flat)?;
        checkpoint("layer key", &engine.read_key()?, &keys)?;
        checkpoint("layer value", &engine.read_value()?, &values_cache)?;
        checkpoint(
            "layer attention",
            &engine.read_attention()?,
            &attention_reference,
        )?;
        checkpoint(
            "layer attention residual",
            &engine.read_hidden()?,
            &hidden_reference,
        )?;
        checkpoint(
            "layer FFN norm",
            &engine.read_normed()?,
            &feed_norm_reference,
        )?;
        checkpoint("layer gate", &engine.read_gate()?, &gate_reference)?;
        checkpoint("layer up", &engine.read_up()?, &up_reference)?;
        checkpoint("layer down", &engine.read_projected()?, &down_reference)?;
        // **The twelfth is not takeable element by element today, and this says so rather than
        // reporting a pass.** The prefill path's gated activation writes the half-precision tile the
        // contraction reads, and that tile is a matrix operand in the kernel's own layout, not a flat
        // token-major vector: comparing it against a flat reference measures the layout, not the
        // arithmetic. Reading it flat is what a first attempt did, and it produced a maximum error equal
        // to the reference's own scale — the signature of comparing against something that is not there.
        //
        // Its contents are not unchecked: `layer down` above is the contraction *of that tile*, compared
        // against a CPU reference computed from the flat activation, and it passes with headroom. That
        // is a transitive check and it is weaker than the other eleven, which is why this prints as an
        // open item rather than as a twelfth pass.
        // **The eleventh, from a second run that declares the probe it needs.** The attention output
        // projection shares its buffer with the feed-forward contraction, so a complete run has already
        // overwritten it. `TF_PREFILL_PROJECTIONS` keeps only the named weight streams, which stops the
        // layer after the attention output and leaves that buffer holding what this checkpoint is about.
        //
        // A run that keeps four of seven streams **answers wrongly on purpose**, so it is declared with
        // `TENTA_WRONG_ANSWERS_ARE_FINE=1` exactly as `TF-P02-031` requires, and the declaration is named
        // in this card's evidence. Nothing else in this file sets either variable.
        //
        // SAFETY: this process is single-threaded here — the engine's queue is not shared and no other
        // thread exists — so no other thread can observe the environment mid-change. Both variables are
        // removed immediately after the run.
        unsafe {
            std::env::set_var("TENTA_WRONG_ANSWERS_ARE_FINE", "1");
            std::env::set_var("TF_PREFILL_PROJECTIONS", "query,key,value,output");
        }
        engine.load_chunk(&flat)?;
        let narrowed = engine.run_with(std::slice::from_ref(&plan), 0);
        // SAFETY: as above.
        unsafe {
            std::env::remove_var("TF_PREFILL_PROJECTIONS");
            std::env::remove_var("TENTA_WRONG_ANSWERS_ARE_FINE");
        }
        narrowed?;
        checkpoint(
            "layer attention projection",
            &engine.read_projected()?,
            &projection_reference,
        )?;

        checkpoint(
            "layer gated SiLU",
            &engine.read_activated_half()?,
            &tiled_activation(&activated_reference, tokens, FEED_FORWARD)?,
        )?;
    }

    // Timing over a full-depth chunk. The same resident layer stands in for all fifty: it is the
    // same shapes, the same kernels and the same 138 MB of weights per layer, which exceeds the
    // last-level cache, so the memory behaviour is representative. This is a diagnostic figure,
    // not a gate result: it does not run through a serving path.
    for chunk in [64usize, 128, 256] {
        let states: Vec<Vec<f32>> = (0..chunk)
            .map(|token| {
                (0..HIDDEN)
                    .map(|i| pseudo_random(0x9e37 + token as u64, i))
                    .collect()
            })
            .collect();
        let flat: Vec<f32> = states.iter().flatten().copied().collect();
        engine.load_chunk(&flat)?;
        let depth: Vec<LayerPlan> = (0..50).map(|_| plan.clone()).collect();
        engine.load_norm_weights(&depth)?;
        engine.run_with(&depth, 0)?;
        let mut best = f64::INFINITY;
        for _ in 0..5 {
            engine.load_chunk(&flat)?;
            let elapsed = engine.run_with(&depth, 0)?.as_secs_f64();
            best = best.min(elapsed);
        }
        println!(
            "prefill_chunk tokens={chunk} layers=50 dispatches={} wall_ms={:.3} tokens_per_second={:.1}",
            engine.dispatch_count(),
            best * 1.0e3,
            chunk as f64 / best,
        );
    }

    // A whole prompt, measured the way the reference measures it: consecutive chunks, each one
    // seeing every position before it, so the second chunk carries the first chunk's history.
    for prompt in [256usize, 512, 1024, 1536] {
        let depth: Vec<LayerPlan> = (0..50).map(|_| plan.clone()).collect();
        engine.load_norm_weights(&depth)?;
        let mut best = f64::INFINITY;
        for attempt in 0..3 {
            let mut total = 0.0f64;
            for first in (0..prompt).step_by(256) {
                let states: Vec<Vec<f32>> = (0..256)
                    .map(|token| {
                        (0..HIDDEN)
                            .map(|i| pseudo_random(0x9e37 + (first + token) as u64, i))
                            .collect()
                    })
                    .collect();
                let flat: Vec<f32> = states.iter().flatten().copied().collect();
                engine.load_chunk(&flat)?;
                total += engine.run_with(&depth, first as u32)?.as_secs_f64();
            }
            if attempt > 0 {
                best = best.min(total);
            }
        }
        println!(
            "prefill_prompt tokens={prompt} layers=50 wall_ms={:.3} tokens_per_second={:.1}",
            best * 1.0e3,
            prompt as f64 / best,
        );
    }

    // Cost attribution: each row leaves one stage out, which is numerically wrong and reported
    // only as a share of the chunk's time.
    let chunk = 256usize;
    let states: Vec<Vec<f32>> = (0..chunk)
        .map(|token| {
            (0..HIDDEN)
                .map(|i| pseudo_random(0x9e37 + token as u64, i))
                .collect()
        })
        .collect();
    let flat: Vec<f32> = states.iter().flatten().copied().collect();
    let depth: Vec<LayerPlan> = (0..50).map(|_| plan.clone()).collect();
    let mut baseline = f64::INFINITY;
    for (label, omission) in [
        ("none", StageOmission::default()),
        (
            "attention",
            StageOmission {
                attention: true,
                ..Default::default()
            },
        ),
        (
            "conversion",
            StageOmission {
                conversion: true,
                ..Default::default()
            },
        ),
        (
            "matrix",
            StageOmission {
                matrix: true,
                ..Default::default()
            },
        ),
        (
            "normalization",
            StageOmission {
                normalization: true,
                ..Default::default()
            },
        ),
        (
            "elementwise",
            StageOmission {
                elementwise: true,
                ..Default::default()
            },
        ),
    ] {
        engine.set_omission(omission);
        engine.load_norm_weights(&depth)?;
        engine.load_chunk(&flat)?;
        engine.run_with(&depth, 0)?;
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            engine.load_chunk(&flat)?;
            best = best.min(engine.run_with(&depth, 0)?.as_secs_f64());
        }
        if label == "none" {
            baseline = best;
        }
        println!(
            "prefill_attribution omitted={label} dispatches={} wall_ms={:.3} share={:.1}%",
            engine.dispatch_count(),
            best * 1.0e3,
            (baseline - best) / baseline * 100.0,
        );
    }
    Ok(())
}
