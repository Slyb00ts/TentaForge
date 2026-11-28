// =============================================================================
// File: kernel-probes.rs
// Description: The three host-side kernel probes that used to live behind environment variables in the tenta binary's resident session — per-stage timing, the cache scan for non-finite halves, and the narrow-cache re-encoding — driven straight over this backend's dense engine.
// Example: cargo run --release -p tenta-backend-amd --features amd,conformance --example kernel-probes -- bielik-7b
// =============================================================================

//! **Three probes below the Plugin ABI, in the crate whose kernels they ask about**
//! (ADR-0034 Stage 3, S6; design Q9).
//!
//! `TF_CACHE_NVFP4`, `TENTA_STAGE_TIMING` and `TF_SCAN_CACHE` were read by
//! `tools/tenta/src/session.rs` alone. They ask nothing the serving entry can answer and nothing the
//! Plugin ABI has a word for: one times the embed, layer and head stages of a prefill chunk, one
//! reads a layer's key and value cache back looking for a half that is not finite, and one narrows
//! every written cache row through `tenta-state`'s exact `nvfp4` reference to price the encoding
//! before any kernel is rewritten for it. With the direct road deleted (ADR-0034 Stage 3, S8 —
//! `TENTA_EXECUTOR` is gone and there is one path) they would have been three variables an
//! operator could set on a run that reads none of them, so they moved here, where the engine they
//! probe is.
//!
//! **Each is a diagnostic and none of them is a result.** The narrowing probe in particular is not
//! exact in one direction: a position's own key and value are widened *after* the step that wrote
//! them has already attended over them, so each step sees one full-precision position out of its
//! whole history and every earlier position it reads is narrow. That was true of the probe in the
//! session and it is true here; what it prices is the encoding, and the number it prints is the
//! distance between two rows and not a quality claim.
//!
//! Usage:
//!
//! ```text
//! cargo run --release -p tenta-backend-amd --features amd,conformance \
//!     --example kernel-probes -- bielik-7b [--prompt 512] [--scan-layer 0]
//! ```

use std::io;
use std::time::Instant;

use tenta_backend_amd::kernels::chunk::{
    HEAD_TOKENS, HIDDEN, KV_ELEMENTS, LayerPlan, NativePrefillEngine, ProgramShape, ResidentLayout,
    Seat,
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
use tenta_reference::bielik::BielikShape;
use tenta_reference::gguf::ReferenceGguf;

/// The two dense-engine models this example admits, each with its own frozen profile.
const MODELS: &[(&str, &str, FrozenModelProfile)] = &[
    (
        "bielik-7b",
        "bench/bielik-7b-Q4_K_M.gguf",
        FrozenModelProfile::Bielik7BQ4Km,
    ),
    (
        "bielik-11b",
        "bench/bielik-11b-Q4_K_M.gguf",
        FrozenModelProfile::BielikQ4Km,
    ),
];

/// The query-head count of both files this example opens.
const QUERY_HEADS: usize = 32;
/// The cache this example cuts. One seat: none of the three probes is about batching.
const CACHE_POSITIONS: usize = 1024;

struct Options {
    model: &'static str,
    path: &'static str,
    profile: FrozenModelProfile,
    prompt: usize,
    scan_layer: usize,
}

fn options() -> io::Result<Options> {
    let mut chosen = MODELS[0];
    let mut prompt = 512usize;
    let mut scan_layer = 0usize;
    let mut words = std::env::args().skip(1);
    while let Some(word) = words.next() {
        match word.as_str() {
            "--prompt" => {
                prompt = words
                    .next()
                    .ok_or_else(|| io::Error::other("--prompt needs a token count"))?
                    .parse()
                    .map_err(|_| io::Error::other("--prompt needs a number"))?;
            }
            "--scan-layer" => {
                scan_layer = words
                    .next()
                    .ok_or_else(|| io::Error::other("--scan-layer needs a layer"))?
                    .parse()
                    .map_err(|_| io::Error::other("--scan-layer needs a number"))?;
            }
            other => {
                chosen = *MODELS
                    .iter()
                    .find(|(name, _, _)| *name == other)
                    .ok_or_else(|| {
                        io::Error::other(format!(
                            "{other} is not a model this example admits; they are bielik-7b and \
                             bielik-11b"
                        ))
                    })?;
            }
        }
    }
    if prompt == 0 || prompt > CACHE_POSITIONS {
        return Err(io::Error::other(format!(
            "--prompt is between one and {CACHE_POSITIONS}, which is the cache this example cuts"
        )));
    }
    Ok(Options {
        model: chosen.0,
        path: tenta_test_models::path(chosen.1),
        profile: chosen.2,
        prompt,
        scan_layer,
    })
}

fn read_bounded(payload: &TensorPayload<'_>, offset: u64, length: usize) -> io::Result<Vec<u8>> {
    let mut bytes = vec![0; length];
    let mut read = 0usize;
    while read < length {
        let chunk = (length - read).min(MAX_PAYLOAD_READ_BYTES);
        payload
            .read_into(offset + read as u64, &mut bytes[read..read + chunk])
            .map_err(|error| io::Error::other(error.to_string()))?;
        read += chunk;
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

/// The largest absolute difference and the cosine between two rows of the same width.
fn distance(left: &[f32], right: &[f32]) -> (f32, f64) {
    let mut worst = 0.0f32;
    let (mut dot, mut ln, mut rn) = (0.0f64, 0.0f64, 0.0f64);
    for (a, b) in left.iter().zip(right.iter()) {
        worst = worst.max((a - b).abs());
        dot += f64::from(*a) * f64::from(*b);
        ln += f64::from(*a) * f64::from(*a);
        rn += f64::from(*b) * f64::from(*b);
    }
    let denominator = (ln.sqrt() * rn.sqrt()).max(f64::MIN_POSITIVE);
    (worst, dot / denominator)
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0usize;
    for (index, value) in row.iter().enumerate() {
        if *value > row[best] {
            best = index;
        }
    }
    best
}

/// **The narrow-cache probe.** Reads every row this seat holds for `first .. first + count`, packs
/// it with `tenta-state`'s exact `nvfp4` reference, widens it and puts it back where it was.
fn narrow_cache_rows(
    engine: &mut NativePrefillEngine,
    seat: Seat,
    first: usize,
    count: usize,
) -> io::Result<usize> {
    if engine.layers() == 0 {
        return Err(io::Error::other(
            "the narrow-cache probe was asked of an engine with no resident model, so it would \
             narrow nothing and report success",
        ));
    }
    let region = seat.index();
    let mut narrowed = 0usize;
    for layer in 0..engine.layers() {
        for stream in 0..2 {
            for index in first..first + count {
                let row = engine.read_cache_row(layer, stream, region, index)?;
                let packed = tenta_state::encoding::codec::encode_nvfp4_row(&row)
                    .map_err(io::Error::other)?;
                let widened = tenta_state::encoding::codec::decode_nvfp4_row(&packed, row.len())
                    .map_err(io::Error::other)?;
                engine.write_cache_row(layer, stream, region, index, &widened)?;
                narrowed += 1;
            }
        }
    }
    Ok(narrowed)
}

fn main() -> io::Result<()> {
    let options = options()?;
    // **The shape is read from the file, not written here**, the same way
    // `decode-paths-differential` reads it: the two models differ in exactly two numbers, and a
    // constant for either would be a second place they are recorded.
    let reference_model =
        ReferenceGguf::open(options.path).map_err(|error| io::Error::other(error.to_string()))?;
    let shape =
        BielikShape::read(&reference_model).map_err(|error| io::Error::other(error.to_string()))?;
    if shape.hidden != HIDDEN || shape.kv_heads * shape.head_dim != KV_ELEMENTS {
        return Err(io::Error::other(format!(
            "{} carries hidden {} and {} key-value elements; this example's engine is cut for \
             {HIDDEN} and {KV_ELEMENTS}",
            options.path,
            shape.hidden,
            shape.kv_heads * shape.head_dim
        )));
    }
    if shape.heads != QUERY_HEADS {
        return Err(io::Error::other(format!(
            "{} carries {} query heads and this example dispatches {QUERY_HEADS}",
            options.path, shape.heads
        )));
    }
    let model = {
        let path = std::path::Path::new(&options.path).to_path_buf();
        let mut original = tenta_model_formats::FrozenGgufConstruction::holding(
            path,
            options.profile,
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
    let layers = shape.layers;
    let feed_forward = shape.feed_forward;
    println!(
        "kernel_probes model={} layers={layers} feed_forward={feed_forward} prompt={} \
         scan_layer={}",
        options.model, options.prompt, options.scan_layer
    );

    let mut arena = 0u64;
    let mut plans: Vec<LayerPlan> = Vec::with_capacity(layers);
    let mut pending: Vec<(u64, Vec<u8>)> = Vec::new();
    for layer in 0..layers {
        let shapes: [(&str, usize, usize); 7] = [
            ("attn_q.weight", HIDDEN, HIDDEN),
            ("attn_k.weight", KV_ELEMENTS, HIDDEN),
            ("attn_v.weight", KV_ELEMENTS, HIDDEN),
            ("attn_output.weight", HIDDEN, HIDDEN),
            ("ffn_gate.weight", feed_forward, HIDDEN),
            ("ffn_up.weight", feed_forward, HIDDEN),
            ("ffn_down.weight", HIDDEN, feed_forward),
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

    let embedding = model
        .tensor("token_embd.weight")
        .map_err(|error| io::Error::other(error.to_string()))?;
    let embedding_row_bytes = HIDDEN / 256 * 144;
    let embedding_offset = arena;
    let embedding_bytes = read_bounded(&embedding, 0, vocabulary * embedding_row_bytes)?;
    arena += embedding_bytes.len() as u64;
    pending.push((embedding_offset, embedding_bytes));
    let output_norm = norm(&model, "output_norm.weight")?;

    let mut engine = NativePrefillEngine::with_cache(
        arena,
        layers,
        1,
        CACHE_POSITIONS,
        model.rms_norm_epsilon(),
        feed_forward,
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
    // **Resident, not just loaded.** `load_norm_weights` alone leaves `layers()` at zero, which is
    // the trap the narrowing probe refuses on: a loop over `0..layers()` would narrow nothing and
    // report success. `Session::over` calls this for the same reason.
    engine.make_resident(ResidentLayout {
        layers: plans.clone(),
        head,
        output_norm: output_norm.clone(),
        embedding_offset,
        embedding_row_bytes,
        vocabulary,
    })?;
    engine.build_rotary_table(model.rope_frequency_base())?;

    // The synthetic prompt this tree's own diagnostics use: token `index % vocabulary`, which is
    // what `tenta --prompt <n>` builds.
    let prompt: Vec<usize> = (0..options.prompt)
        .map(|index| index % vocabulary)
        .collect();

    // ---- probe one: the per-stage timing of a prefill ----------------------------------------
    //
    // `TENTA_STAGE_TIMING`'s content. The embed, the layer stack and the head, each with the device
    // duration the engine reports and the host wall around it; their difference is what the host
    // spent on a stage the device instrument does not account for.
    engine.set_sequence(Seat::admitted(0))?;
    let registry = NumericRegistry::with_standard_formats().map_err(io::Error::other)?;
    let reference = |name| -> Result<RegisteredSemanticRef, tenta_quant::NumericError> {
        RegisteredSemanticRef::of(registry.resolve(&standard_alias(&registry, name)?)?)
    };
    let q4 = reference("gguf-q4-k").map_err(io::Error::other)?;
    let blocks = (options
        .prompt
        .div_ceil(HEAD_TOKENS)
        .checked_mul(HEAD_TOKENS)
        .ok_or_else(|| io::Error::other("padded reference token count overflow"))?)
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
    let mut first = 0usize;
    let last = prompt.len() - 1;
    let mut logits_full: Option<Vec<f32>> = None;
    while first <= last {
        let width = HEAD_TOKENS.min(prompt.len() - first);
        let mut chunk = Vec::with_capacity(HEAD_TOKENS * HIDDEN);
        for index in 0..HEAD_TOKENS {
            let token = prompt[(first + index).min(last)];
            let bytes = read_bounded(
                &embedding,
                (token * embedding_row_bytes) as u64,
                embedding_row_bytes,
            )?;
            chunk.extend(dequantize_row(&registry, &q4, &mut budget, &bytes, HIDDEN)?);
        }
        let embed_started = Instant::now();
        engine.load_chunk(&chunk)?;
        let embed_host = embed_started.elapsed();
        let layers_started = Instant::now();
        let layers_device = engine.run_with(&plans, first as u32)?;
        let layers_host = layers_started.elapsed();
        println!(
            "kernel_probes stage first={first} width={width} embed_host_ms={:.3} \
             layers_device_ms={:.3} layers_host_ms={:.3}",
            embed_host.as_secs_f64() * 1.0e3,
            layers_device.as_secs_f64() * 1.0e3,
            layers_host.as_secs_f64() * 1.0e3 - layers_device.as_secs_f64() * 1.0e3,
        );
        if first + width > last {
            let started = Instant::now();
            let row = engine.run_output_head_logits_with(&output_norm, head, last - first)?;
            println!(
                "kernel_probes stage head total_ms={:.3}",
                started.elapsed().as_secs_f64() * 1.0e3
            );
            logits_full = Some(row);
        }
        first += width;
    }
    let logits_full =
        logits_full.ok_or_else(|| io::Error::other("the prefill decided no logits row"))?;

    // ---- probe two: the cache scan -----------------------------------------------------------
    //
    // `TF_SCAN_CACHE`'s content. A continuation folds every position before it, so one half that is
    // not finite anywhere makes the running maximum infinite and every weight a NaN.
    match engine.scan_cache(options.scan_layer, prompt.len())? {
        Some((which, position, half)) => println!(
            "kernel_probes scan layer={} {} holds {half:#06x} at position {position} of {}",
            options.scan_layer,
            if which == 0 { "key" } else { "value" },
            prompt.len()
        ),
        None => println!(
            "kernel_probes scan layer={} finite=true positions={}",
            options.scan_layer,
            prompt.len()
        ),
    }

    // ---- probe three: the narrowed cache ------------------------------------------------------
    //
    // `TF_CACHE_NVFP4`'s content, and it is read where it shows: a **decode step**, which attends
    // over the whole history the prompt wrote. The head over the prompt's own chunk reads a hidden
    // state the cache never touched, so comparing two of those would compare a row with itself —
    // measured, and the reason this probe steps rather than re-reads.
    //
    // The order is the one `decode-paths-differential` uses for the same reason: each step rewrites
    // the cache at its own position, so the prefix the second reads is the narrowed prefix and
    // nothing else differs.
    let step_token = u32::try_from(argmax(&logits_full))
        .map_err(|_| io::Error::other("the prompt decided a token outside a u32"))?;
    let step_position = u32::try_from(prompt.len())
        .map_err(|_| io::Error::other("the prompt is longer than a position"))?;
    let (step_full, _) = engine.decode_step_logits_with(
        &plans,
        head,
        embedding_offset,
        embedding_row_bytes,
        &output_norm,
        step_token,
        step_position,
    )?;
    let narrowed = narrow_cache_rows(&mut engine, Seat::admitted(0), 0, prompt.len())?;
    let (step_narrow, _) = engine.decode_step_logits_with(
        &plans,
        head,
        embedding_offset,
        embedding_row_bytes,
        &output_norm,
        step_token,
        step_position,
    )?;
    let (worst, cosine) = distance(&step_full, &step_narrow);
    println!(
        "kernel_probes narrow rows={narrowed} positions={} step_token={step_token} \
         step_position={step_position} worst_absolute={worst:.6} cosine={cosine:.9} \
         argmax_full={} argmax_narrow={} argmax_agrees={}",
        prompt.len(),
        argmax(&step_full),
        argmax(&step_narrow),
        argmax(&step_full) == argmax(&step_narrow),
    );
    println!("kernel_probes done model={}", options.model);
    Ok(())
}
