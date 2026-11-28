// =============================================================================
// File: decode-paths-differential.rs
// Description: One decode step down both of this engine's paths — the single step that quantizes its activations to Q8_0 and the batched step that keeps them in half precision — each held to the exact CPU reference for the same state, over both dense-engine models and four contexts each, against criteria written down before the run.
// Example: cargo run --release -p tenta-backend-amd --features amd --example decode-paths-differential -- bielik-11b
// =============================================================================

//! **Which of the two decode paths is closer to the truth, and by how much.**
//!
//! `ServingEntry::prepare_batched_decode` picks between them on `steps.len() < 2` — that is, on how
//! many requests happen to be in flight — and they answer differently:
//! `evidence/TF-P02-055/the-batched-step-is-a-different-arithmetic.md` measured `0.86` on a logit of
//! `11.65` at the first decode step. The cause is not reduction order. The single step normalizes
//! into a `Q8_0` activation and takes matrix-vector products over it; the batched step keeps the
//! activation in half precision and takes tiled matrix products.
//!
//! Comparing the two against each other proves nothing — this tree's own rule — so each is held to
//! `tenta_reference::bielik::whole_model_logits`, the whole model on the CPU in `f32`. The
//! reference for a decode step at position `n` is the last row of the same model run over the
//! prompt with that token appended: the same state, computed a way that shares no code with either
//! path.
//!
//! Tolerances: `evidence/TF-P02-053/decode-paths-tolerances-declared-before-the-run.md`, written
//! before this file was ever executed, and
//! `evidence/TF-P02-049/rows-tolerances-declared-before-the-run.md`, which widened the run to both
//! models and four contexts each and made one change to the criteria.
//!
//! **The one change: the token is a conclusion from the row, not a criterion beside it.** `T4` of
//! the first declaration asked for the device argmax and the reference argmax to be the same token,
//! with zero tolerance. That cannot hold in general and no threshold repairs it: where a row's two
//! largest logits are closer together than the error of summing them, the row does not determine a
//! token at all, and which one wins is a property of the summation order. `TF-P02-049` measured
//! that `llama.cpp` at `temperature 0` moves four of eight answers on `bielik-11b` between
//! `--parallel 1` and `--parallel 8` for the same reason. So `R3` — the error is under half the
//! reference's own top-two gap — now decides which question is asked: on a row it holds for, the
//! argmax must match and a mismatch is a defect; on a row it does not, the argmax must be one of
//! the reference's own top two, which is the line between choosing the other side of a tie and
//! wandering off.

use std::io;
use tenta_backend_amd::kernels::chunk::BatchStream;
use tenta_backend_amd::kernels::chunk::{
    HEAD_TOKENS, HIDDEN, KV_ELEMENTS, LayerPlan, NativePrefillEngine, ProgramShape,
};
use tenta_backend_amd::kernels::resident::{Kind, row_major};
use tenta_model_formats::{
    FrozenGguf, FrozenModelProfile, GgufLimits, MAX_PAYLOAD_READ_BYTES, QuantizationType,
    TensorPayload,
};
use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, BlockInput, K_QUANT_ELEMENTS, NumericRegistry,
    Q6_K_BLOCK_BYTES, RegisteredSemanticRef, ScalarByteOrder, decode_block, standard_alias,
};
use tenta_reference::bielik::{BielikShape, whole_model_logits};
use tenta_reference::gguf::ReferenceGguf;

/// **Both models of the dense engine.** `TF-P02-049` asked for a gate over both, because the
/// divergence it was opened for was read off one prompt on one of them and turns out to belong to
/// neither in particular. `qwen38-27b` runs on the mixed engine and has its own reference in
/// `examples/qwen38-cpu-reference.rs`; nothing here may be read across to it.
/// Each with its own admission profile: a frozen profile carries that file's own length, so the
/// two are not interchangeable and passing one for the other is a refusal rather than a wrong run.
const MODELS: &[(&str, FrozenModelProfile)] = &[
    (
        "bench/bielik-11b-Q4_K_M.gguf",
        FrozenModelProfile::BielikQ4Km,
    ),
    (
        "bench/bielik-7b-Q4_K_M.gguf",
        FrozenModelProfile::Bielik7BQ4Km,
    ),
];
/// The query-head count of the files this example opens. It is the model's, not the engine's: see
/// `NativePrefillEngine::query_heads`. Both files carry the same one; a file that does not is
/// refused rather than run against the wrong geometry.
const QUERY_HEADS: usize = 32;
/// The prompt the frozen record was taken over, and the token it selects.
const DIFFERENTIAL_PROMPT: &[usize] = &[
    1, 32_000, 2_188, 13, 28_741, 32_001, 259, 13, 32_000, 13_892, 13,
];
/// The token the prompt selects, which is the token the decode step under test consumes.
const FROZEN_TOKEN: usize = 13;
/// Positions the cache is cut for. The longest context below is well inside it.
const CACHE_POSITIONS: usize = 512;

/// **The corpus: four contexts a model, because one row is not a gate.** A regression that moves
/// one row and not another is exactly what a single context cannot see. The three beside the
/// differential prompt are synthetic, built the way `tenta --prompt <n>` builds one — `1 + i % 4096`
/// — so a reader can reproduce any of them without this file.
///
/// They are short by necessity, not by choice: the reference runs the whole model on the CPU over
/// the whole prompt, so a context of five hundred tokens would cost what fifty of these cost. This
/// run therefore says nothing about how the deviations grow with context length.
fn corpus() -> Vec<(String, Vec<usize>, usize)> {
    let synthetic =
        |count: usize| -> Vec<usize> { (0..count).map(|index| 1 + index % 4096).collect() };
    let declared: Vec<(String, Vec<usize>, usize)> = vec![
        (
            "differential".to_owned(),
            DIFFERENTIAL_PROMPT.to_vec(),
            FROZEN_TOKEN,
        ),
        ("synthetic8".to_owned(), synthetic(8), 1),
        ("synthetic24".to_owned(), synthetic(24), 13),
        ("synthetic64".to_owned(), synthetic(64), 259),
    ];
    // **A corpus of real text, when one is named.** The declared four and the sweep are synthetic,
    // `1 + i % 4096`, which is the worst case for ties: on gibberish the model has no opinion and a
    // row's top candidates sit inside the error of summing them. `TF-P02-049`'s step 4 measured on
    // real text that the two paths mostly agree, and this reads the same rows against the exact
    // reference instead of against each other. One line a context, comma-separated token
    // identifiers, tokenized by the model's own vocabulary.
    if let Some(path) = std::env::var_os("TF_DECODE_PATHS_CORPUS") {
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let mut real = Vec::new();
        for (index, line) in text.lines().enumerate() {
            let ids: Vec<usize> = line
                .split(',')
                .filter_map(|item| item.trim().parse::<usize>().ok())
                .collect();
            // The last identifier is the step's own token and the rest are its prompt, so a line
            // of one names a step with no context and is skipped rather than run as an empty one.
            if ids.len() < 2 {
                continue;
            }
            let (prompt, token) = ids.split_at(ids.len() - 1);
            real.push((format!("text{index}"), prompt.to_vec(), token[0]));
        }
        if !real.is_empty() {
            return real;
        }
    }
    let Some(width) = sweep_width() else {
        return declared;
    };
    // **A sweep is a measurement and not this gate.** The declared corpus is four contexts and the
    // criteria were written against those four; widening it answers a different question — how
    // often each path departs from the reference's own token — and the verdict line says which of
    // the two a run was. The four declared contexts stay at the front so a sweep contains the gate
    // rather than replacing it.
    let mut wide = declared;
    for index in 0..width {
        let length = 8 + index * 5;
        wide.push((
            format!("sweep{length}"),
            synthetic(length),
            1 + (index * 37) % 4096,
        ));
    }
    wide
}

/// How many extra contexts a sweep adds, or `None` for the declared corpus of the gate.
fn sweep_width() -> Option<usize> {
    let value = std::env::var("TF_DECODE_PATHS_SWEEP").ok()?;
    value.parse::<usize>().ok().filter(|width| *width > 0)
}

/// Cosine similarity of two rows. Scale-invariant, which is why it is the load-bearing shape check.
fn cosine(left: &[f32], right: &[f32]) -> f64 {
    let dot: f64 = left
        .iter()
        .zip(right)
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum();
    let a: f64 = left.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
    let b: f64 = right.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
    dot / (a.sqrt() * b.sqrt())
}

/// The largest value of a row and the distance to the next largest.
fn peak_and_gap(row: &[f32]) -> (usize, f32, f32) {
    let (mut best, mut best_index) = (f32::NEG_INFINITY, 0usize);
    let mut second = f32::NEG_INFINITY;
    for (index, value) in row.iter().copied().enumerate() {
        if value > best {
            second = best;
            best = value;
            best_index = index;
        } else if value > second {
            second = value;
        }
    }
    (best_index, best, best - second)
}

/// What one path answered, held to the declared criteria.
struct Verdict {
    name: &'static str,
    token: usize,
    max_error: f32,
    cosine: f64,
    within_shape: bool,
    within_magnitude: bool,
    /// `R3`: the error is under half the reference's own top-two gap, so the row determines a
    /// token. Not a criterion — a statement about the row, which decides which question `R4` asks.
    determined: bool,
    /// `R4`, and what it means depends on `determined`: on a determined row the argmax must be the
    /// reference's; on a tied one it must be one of the reference's two largest.
    token_holds: bool,
}

impl Verdict {
    /// `R1` and `R2` together: how far this row sits from the exact reference. That is
    /// `TF-P02-053`'s question and these are its thresholds. `R4` — the token — is reported beside
    /// it rather than folded into it, because the two have different owners and a magnitude known
    /// since `TF-P02-053` must not hide whether this card's own criterion holds.
    ///
    /// `determined` is in neither: a tied row is a fact about the model's own logits, not a
    /// failure of a path.
    fn within_magnitude_criteria(&self) -> bool {
        self.within_shape && self.within_magnitude
    }
}

fn judge(name: &'static str, device: &[f32], reference: &[f32]) -> io::Result<Verdict> {
    if device.len() != reference.len() {
        return Err(io::Error::other(format!(
            "the {name} row holds {} values and the reference holds {}",
            device.len(),
            reference.len()
        )));
    }
    let max_error = device
        .iter()
        .zip(reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let scale = reference
        .iter()
        .fold(0.0f32, |m, v| m.max(v.abs()))
        .max(1.0);
    let (token, _, _) = peak_and_gap(device);
    let (reference_token, _, reference_gap) = peak_and_gap(reference);
    let similarity = cosine(device, reference);
    let determined = max_error < reference_gap / 2.0;
    // **On a tied row the reference's own runner-up is the other admissible answer.** Which of the
    // two wins is decided by the summation order, so a path that names either has named what the
    // row holds; a path that names a third token has not, and that is the line this check draws.
    let token_holds = if determined {
        token == reference_token
    } else {
        token == reference_token || token == runner_up(reference)
    };
    Ok(Verdict {
        name,
        token,
        max_error,
        cosine: similarity,
        within_shape: similarity >= 0.999_9,
        within_magnitude: max_error <= 5.0e-2 * scale,
        determined,
        token_holds,
    })
}

/// The index of the second largest value of a row, by the same rule as [`peak_and_gap`]: ties go to
/// the lower index, because that is the rule this tree's selection and `llama.cpp`'s both state.
fn runner_up(row: &[f32]) -> usize {
    let (peak, _, _) = peak_and_gap(row);
    let mut best = f32::NEG_INFINITY;
    let mut index = peak;
    for (candidate, value) in row.iter().enumerate() {
        if candidate != peak && *value > best {
            best = *value;
            index = candidate;
        }
    }
    index
}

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

/// One model, every context of the corpus, both paths. Answers whether every criterion held.
fn run_model(model_path: &str, profile: FrozenModelProfile) -> io::Result<bool> {
    // **The shape is read from the file, not written here.** The two models differ in exactly two
    // numbers — fifty layers against forty, a feed-forward of `14336` against `11264` — and a
    // constant for either would be a second place they are recorded.
    let reference_model =
        ReferenceGguf::open(model_path).map_err(|error| io::Error::other(error.to_string()))?;
    let shape =
        BielikShape::read(&reference_model).map_err(|error| io::Error::other(error.to_string()))?;
    if shape.hidden != HIDDEN || shape.kv_heads * shape.head_dim != KV_ELEMENTS {
        return Err(io::Error::other(format!(
            "{model_path} carries hidden {} and {} key-value elements; this example's engine is cut for {HIDDEN} and {KV_ELEMENTS}",
            shape.hidden,
            shape.kv_heads * shape.head_dim
        )));
    }
    if shape.heads != QUERY_HEADS {
        return Err(io::Error::other(format!(
            "{model_path} carries {} query heads and this example dispatches {QUERY_HEADS}",
            shape.heads
        )));
    }
    let layers = shape.layers;
    let feed_forward = shape.feed_forward;
    println!(
        "decode_paths model={model_path} layers={layers} feed_forward={feed_forward} vocabulary={}",
        shape.vocabulary
    );

    let model = {
        let path = std::path::Path::new(&model_path).to_path_buf();
        let mut original = tenta_model_formats::FrozenGgufConstruction::holding(
            path,
            profile,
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

    // **The decode step gathers its embedding on the card**, so the table is resident here rather
    // than expanded on the host the way the prefill probe does it.
    let embedding = model
        .tensor("token_embd.weight")
        .map_err(|error| io::Error::other(error.to_string()))?;
    let embedding_row_bytes = HIDDEN / 256 * 144;
    let embedding_offset = arena;
    let embedding_bytes = read_bounded(&embedding, 0, vocabulary * embedding_row_bytes)?;
    arena += embedding_bytes.len() as u64;
    pending.push((embedding_offset, embedding_bytes));
    let output_norm = norm(&model, "output_norm.weight")?;

    // Two regions, because the batched path is the one under test and it cuts one per seat.
    let mut engine = NativePrefillEngine::with_cache(
        arena,
        layers,
        2,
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
    engine.load_norm_weights(&plans)?;
    engine.build_rotary_table(model.rope_frequency_base())?;

    let mut magnitude_held = true;
    let mut token_held = true;
    // How often each path names the reference's own argmax. `R4` admits the runner-up of a tied
    // row, so this counts something `R4` deliberately does not: which path agrees with the exact
    // arithmetic more often, which is a different question from whether either is admissible.
    let mut single_matched = 0usize;
    let mut batched_matched = 0usize;
    let mut rows = 0usize;
    let registry = NumericRegistry::with_standard_formats().map_err(io::Error::other)?;
    let reference = |name| -> Result<RegisteredSemanticRef, tenta_quant::NumericError> {
        RegisteredSemanticRef::of(registry.resolve(&standard_alias(&registry, name)?)?)
    };
    let q4 = reference("gguf-q4-k").map_err(io::Error::other)?;
    let q6 = reference("gguf-q6-k").map_err(io::Error::other)?;
    for (context, prompt_tokens, step_token) in corpus() {
        let blocks = (HEAD_TOKENS)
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

        // The prompt, prefilled into seat zero. The chunk is padded to the head's tile with repeats of
        // the last token; attention is causal and the step below reaches only as far as its own
        // position, so no padded position is ever read.
        engine.set_sequence(tenta_backend_amd::kernels::chunk::Seat::admitted(0))?;
        let mut chunk = Vec::with_capacity(HEAD_TOKENS * HIDDEN);
        for index in 0..HEAD_TOKENS {
            let token = prompt_tokens[index.min(prompt_tokens.len() - 1)];
            let bytes = read_bounded(
                &embedding,
                (token * embedding_row_bytes) as u64,
                embedding_row_bytes,
            )?;
            chunk.extend(dequantize_row(&registry, &q4, &mut budget, &bytes, HIDDEN)?);
        }
        engine.load_chunk(&chunk)?;
        engine.run_with(&plans, 0)?;

        let position = u32::try_from(prompt_tokens.len())
            .map_err(|_| io::Error::other("the prompt is longer than a position"))?;
        let token = u32::try_from(step_token)
            .map_err(|_| io::Error::other("the token is outside a u32"))?;

        // **The order is a control, not a preference.** Each path rewrites the cache at the position
        // it is given, so the prefix both read is the same either way — and `TF_DECODE_PATHS_REVERSED`
        // runs them the other way round so that claim is checked rather than asserted.
        let reversed = std::env::var_os("TF_DECODE_PATHS_REVERSED").is_some();
        if reversed {
            engine.decode_batch_with(
                &plans,
                &[token],
                embedding_offset,
                embedding_row_bytes,
                &[BatchStream {
                    position,
                    region: 0,
                }],
            )?;
            let _ = engine.run_output_head_batch_logits_with(&output_norm, head)?;
        }

        // **Path A: the single step.** Normalizes into a `Q8_0` activation and takes matrix-vector
        // products over it.
        let (single, _) = engine.decode_step_logits_with(
            &plans,
            head,
            embedding_offset,
            embedding_row_bytes,
            &output_norm,
            token,
            position,
        )?;

        // **Path B: the batched step**, one stream, over the same state. The step above wrote the cache
        // at this position and this one writes it again, to the same place, so the prefix both read is
        // the same prefix.
        engine.decode_batch_with(
            &plans,
            &[token],
            embedding_offset,
            embedding_row_bytes,
            &[BatchStream {
                position,
                region: 0,
            }],
        )?;
        let batched_rows = engine.run_output_head_batch_logits_with(&output_norm, head)?;
        let batched = batched_rows
            .into_iter()
            .next()
            .ok_or_else(|| io::Error::other("the batched head answered no rows"))?;

        // **The reference.** The whole model on the CPU, over the prompt with the step's token
        // appended: the last row of that run is the row this step is supposed to produce.
        let mut prompt = prompt_tokens.clone();
        prompt.push(step_token);
        let mut whole_budget = whole_model_budget(&shape, prompt.len())?;
        let reference = whole_model_logits(
            &reference_model,
            &shape,
            &prompt,
            &|_, _| {},
            (&registry, &q4, &q6),
            &mut whole_budget,
        )
        .map_err(|error| io::Error::other(error.to_string()))?;

        let (reference_token, reference_peak, reference_gap) = peak_and_gap(&reference);
        println!(
            "decode_paths context={context} positions={} reference_token={reference_token} logit={reference_peak:.6} gap={reference_gap:.6} runner_up={}",
            prompt.len(),
            runner_up(&reference)
        );

        let verdicts = [
            judge("single_q8_activation", &single, &reference)?,
            judge("batched_half_activation", &batched, &reference)?,
        ];
        for verdict in &verdicts {
            println!(
                "decode_paths context={context} path={} token={} max_error={:.6} cosine={:.9} shape={} magnitude={} determined={} token={}",
                verdict.name,
                verdict.token,
                verdict.max_error,
                verdict.cosine,
                verdict.within_shape,
                verdict.within_magnitude,
                verdict.determined,
                verdict.token_holds,
            );
            magnitude_held &= verdict.within_magnitude_criteria();
            token_held &= verdict.token_holds;
        }
        rows += 1;
        single_matched += usize::from(verdicts[0].token == reference_token);
        batched_matched += usize::from(verdicts[1].token == reference_token);
        // The two device paths beside each other. This is the result of the run and not a criterion:
        // comparing two GPU paths proves nothing about either.
        let between = single
            .iter()
            .zip(&batched)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "decode_paths context={context} between_the_two_device_paths max_error={between:.6} closer={}",
            if verdicts[0].max_error <= verdicts[1].max_error {
                verdicts[0].name
            } else {
                verdicts[1].name
            }
        );
    }
    println!(
        "decode_paths model={model_path} corpus={} token_criterion={} magnitude_criteria={} \
         reference_token_matched single={single_matched}/{rows} batched={batched_matched}/{rows}",
        if std::env::var_os("TF_DECODE_PATHS_CORPUS").is_some() {
            "text".to_owned()
        } else {
            match sweep_width() {
                None => "gate".to_owned(),
                Some(width) => format!("sweep+{width}"),
            }
        },
        if token_held { "held" } else { "left" },
        if magnitude_held { "held" } else { "left" },
    );
    Ok(token_held && magnitude_held)
}

/// **One model a process, and which one is said rather than defaulted.**
///
/// The device context and its queue are opened once per process and never released — there is no
/// `Drop` that gives the queue back — so a second engine in the same run is refused by the driver
/// with `Invalid argument` on its queue descriptor. That is the shape of this backend and not
/// something this example should work around by being clever.
///
/// So the model is an argument, and a run without one is a **refusal naming both commands** rather
/// than a run of whichever came first. `TF-P02-049` asks for a gate over both models; a default
/// here would let a run cover one of them and still print a verdict, which is the half-gate that
/// reads like a whole one.
fn main() -> io::Result<()> {
    let requested = std::env::args().nth(1);
    let Some(requested) = requested else {
        let commands = MODELS
            .iter()
            .map(|(path, _)| {
                format!(
                    "  cargo run --release -p tenta-backend-amd --features amd \\\n    --example decode-paths-differential -- {path}"
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "this example runs one model a process and names no default; \
                 `TF-P02-049` gates both, so run both:\n{commands}"
            ),
        ));
    };
    let Some((path, profile)) = MODELS
        .iter()
        .find(|(path, _)| *path == requested || path.contains(&requested))
    else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "`{requested}` is not a model this example carries an admission profile for; it has {}",
                MODELS
                    .iter()
                    .map(|(path, _)| *path)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ));
    };
    let path = tenta_test_models::path(path);
    let held = run_model(path, *profile)?;
    println!(
        "decode_paths model={path} verdict={}",
        if held {
            "every_path_within_the_declared_criteria_on_every_row"
        } else {
            "a_path_left_the_declared_criteria"
        }
    );
    Ok(())
}

fn whole_model_budget(shape: &BielikShape, tokens: usize) -> io::Result<BlockDecodeBudget> {
    let overflow = || io::Error::other("whole-model decode geometry overflow");
    let product = |left: usize, right: usize| left.checked_mul(right).ok_or_else(overflow);
    let hidden_square = product(shape.hidden, shape.hidden)?;
    let hidden_kv = product(shape.hidden, shape.kv_row())?;
    let hidden_ffn = product(shape.hidden, shape.feed_forward)?;
    let layer_elements = product(hidden_square, 2)?
        .checked_add(product(hidden_kv, 2)?)
        .and_then(|value| value.checked_add(hidden_ffn.checked_mul(3)?))
        .ok_or_else(overflow)?;
    let all_layers = product(layer_elements, shape.layers)?;
    let embedding_elements = product(shape.hidden, tokens)?;
    let head_elements = product(shape.hidden, shape.vocabulary)?;
    let elements = all_layers
        .checked_add(embedding_elements)
        .and_then(|value| value.checked_add(head_elements))
        .ok_or_else(overflow)?;
    if !shape.hidden.is_multiple_of(K_QUANT_ELEMENTS)
        || !shape.feed_forward.is_multiple_of(K_QUANT_ELEMENTS)
    {
        return Err(io::Error::other("whole-model K row is not a whole block"));
    }
    let blocks = u64::try_from(elements / K_QUANT_ELEMENTS).map_err(io::Error::other)?;
    // Every admitted K block is at most Q6_K bytes; actual reads retain their own profile charge.
    let input_bytes = blocks
        .checked_mul(Q6_K_BLOCK_BYTES as u64)
        .ok_or_else(overflow)?;
    let output_elements = blocks
        .checked_mul(K_QUANT_ELEMENTS as u64)
        .ok_or_else(overflow)?;
    Ok(BlockDecodeBudget::new(BlockDecodeLimits {
        blocks,
        input_bytes,
        output_elements,
    }))
}
