// =============================================================================
// File: post_norm_tests.rs
// Description: The Metal post-norm encoder against an independent f64 definition of a seeded small encoder, a sequence's bits alone and beside others in one pass, its refusals, and (ignored) the converted Polish reranker through group 20 against the frozen Hugging Face logits.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib post_norm -- --include-ignored
// =============================================================================

use crate::device::{MetalBuffer, MetalDevice};
use crate::device_tests::DEVICE;
use crate::post_norm::PostNormEngine;
use crate::refusal::AppleRefusal;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_device::plugin::repr::{
    ENCODE_OUTPUT_FIRST_HIDDEN, ENCODE_OUTPUT_HIDDEN, ENCODE_OUTPUT_MEAN_HIDDEN,
    ENCODE_OUTPUT_SELECTED_LOGITS,
};
use tenta_execution_artifact::{
    PostNormMetadata, PostNormSourceSpan, ResidentMetadata, post_norm_layout,
    post_norm_resident_metadata, post_norm_source_dimensions, post_norm_source_names,
};

fn hash(domain: &str) -> ContentHash {
    ContentHash::new(SchemaId::of_source(domain).expect("schema"), [4; 32])
}

/// A small encoder of the head width the kernels compute: width 128, two heads of 64, feed-forward 256, two layers,
/// a position table of 4,200 rows (a sequence past one block of 1,024 keys, and the window of
/// `post_norm::GEMM_WIDE_ROWS` rows and 1,100 more the tiles' test cuts), 40 words.
fn small() -> PostNormMetadata {
    PostNormMetadata {
        hidden: 128,
        heads: 2,
        feed_forward: 256,
        layers: 2,
        positions: 4200,
        vocabulary: 40,
        epsilon_bits: 1e-5_f32.to_bits(),
        classes: 1,
    }
}

/// A seeded "file": its sources' spans, its bytes and each tensor's values by name.
type Seeded = (Vec<PostNormSourceSpan>, Vec<u8>, Vec<(String, Vec<f32>)>);

/// Every tensor of `block` with seeded values (norm weights near one), laid end to end in a "file".
fn seeded(block: &PostNormMetadata) -> Seeded {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f32 / (1_u64 << 24) as f32) - 0.5
    };
    let (mut spans, mut file, mut named) = (Vec::new(), Vec::new(), Vec::new());
    for name in post_norm_source_names(block) {
        let dimensions = post_norm_source_dimensions(block, &name).expect("dimensions");
        let count = dimensions.iter().product::<u64>() as usize;
        let values: Vec<f32> = (0..count)
            .map(|_| {
                let value = next();
                if name.ends_with("norm.weight") {
                    1.0 + 0.2 * value
                } else {
                    0.2 * value
                }
            })
            .collect();
        spans.push(PostNormSourceSpan {
            name: name.clone(),
            offset: file.len() as u64,
            length: (count * 4) as u64,
            dimensions,
            content_hash: hash("tentaforge-model-source"),
        });
        file.extend(values.iter().flat_map(|value| value.to_le_bytes()));
        named.push((name, values));
    }
    (spans, file, named)
}

/// **A sealed image of `block` over `file`**: the metadata of the spans `file`'s tensors take, and the weights and
/// constants spans the producer lays out.
fn image(
    block: PostNormMetadata,
    spans: &[PostNormSourceSpan],
    file: &[u8],
) -> (ResidentMetadata, Vec<u8>, Vec<u8>) {
    let metadata =
        post_norm_resident_metadata(block, hash("model-snapshot"), &hash("gguf-artifact"), spans)
            .expect("the metadata");
    let (weight_length, constants_end) = post_norm_layout(&metadata).expect("the layout");
    let mut weights = vec![0_u8; weight_length as usize];
    let mut constants = vec![0_u8; constants_end as usize];
    for source in &metadata.sources {
        let from = source.source_byte_offset as usize;
        let payload = &file[from..from + source.source_byte_length as usize];
        let to = source.destination_offset as usize;
        let span = if source.destination_span == 0 {
            &mut weights
        } else {
            &mut constants
        };
        span[to..to + payload.len()].copy_from_slice(payload);
    }
    (metadata, weights, constants)
}

/// `erf` in `f64` by its Taylor series (every input here is far inside its reach).
fn erf(x: f64) -> f64 {
    if x.abs() > 5.0 {
        return x.signum();
    }
    let (mut term, mut sum, square) = (x, x, x * x);
    for n in 1..200 {
        term *= -square / n as f64;
        let next = term / (2 * n + 1) as f64;
        sum += next;
        if next.abs() < 1e-18 {
            break;
        }
    }
    sum * 2.0 / std::f64::consts::PI.sqrt()
}

/// **The definition in `f64`, written apart from the engine**: every row of the final hidden state.
fn definition(block: &PostNormMetadata, named: &[(String, Vec<f32>)], tokens: &[u32]) -> Vec<f64> {
    let get = |name: &str| -> Vec<f64> {
        named
            .iter()
            .find(|(n, _)| n == name)
            .expect(name)
            .1
            .iter()
            .map(|v| f64::from(*v))
            .collect()
    };
    let (h, heads) = (block.hidden as usize, block.heads as usize);
    let d = h / heads;
    let eps = f64::from(f32::from_bits(block.epsilon_bits));
    let norm = |x: &mut [f64], prefix: &str| {
        let (w, b) = (
            get(&format!("{prefix}.weight")),
            get(&format!("{prefix}.bias")),
        );
        for row in x.chunks_exact_mut(h) {
            let mean = row.iter().sum::<f64>() / h as f64;
            let var = row.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / h as f64;
            for (i, value) in row.iter_mut().enumerate() {
                *value = (*value - mean) / (var + eps).sqrt() * w[i] + b[i];
            }
        }
    };
    let linear = |x: &[f64], prefix: &str, rows: usize, columns: usize| -> Vec<f64> {
        let (w, b) = (
            get(&format!("{prefix}.weight")),
            get(&format!("{prefix}.bias")),
        );
        x.chunks_exact(columns)
            .flat_map(|row| {
                (0..rows)
                    .map(|r| {
                        b[r] + (0..columns)
                            .map(|c| w[r * columns + c] * row[c])
                            .sum::<f64>()
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    let n = tokens.len();
    let (table, positions) = (get("token_embd.weight"), get("position_embd.weight"));
    let mut x: Vec<f64> = (0..n)
        .flat_map(|t| (0..h).map(move |i| (t, i)))
        .map(|(t, i)| table[tokens[t] as usize * h + i] + positions[t * h + i])
        .collect();
    norm(&mut x, "token_embd_norm");
    let f = block.feed_forward as usize;
    for layer in 0..block.layers {
        let p = |s: &str| format!("blk.{layer}.{s}");
        let (q, k, v) = (
            linear(&x, &p("attn_q"), h, h),
            linear(&x, &p("attn_k"), h, h),
            linear(&x, &p("attn_v"), h, h),
        );
        let mut context = vec![0.0; n * h];
        for head in 0..heads {
            for i in 0..n {
                let scores: Vec<f64> = (0..n)
                    .map(|j| {
                        (0..d)
                            .map(|e| q[i * h + head * d + e] * k[j * h + head * d + e])
                            .sum::<f64>()
                            / (d as f64).sqrt()
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let total: f64 = weights.iter().sum();
                for e in 0..d {
                    context[i * h + head * d + e] = (0..n)
                        .map(|j| weights[j] * v[j * h + head * d + e])
                        .sum::<f64>()
                        / total;
                }
            }
        }
        let attended = linear(&context, &p("attn_output"), h, h);
        for (x, a) in x.iter_mut().zip(&attended) {
            *x += a;
        }
        norm(&mut x, &p("attn_output_norm"));
        let up: Vec<f64> = linear(&x, &p("ffn_up"), f, h)
            .into_iter()
            .map(|u| 0.5 * u * (1.0 + erf(u / std::f64::consts::SQRT_2)))
            .collect();
        let down = linear(&up, &p("ffn_down"), h, f);
        for (x, a) in x.iter_mut().zip(&down) {
            *x += a;
        }
        norm(&mut x, &p("layer_output_norm"));
    }
    x
}

/// A small engine over a seeded image, its weights in an arena buffer at offset zero, cut at `window` rows.
fn small_engine(
    device: &MetalDevice,
    window: usize,
) -> (
    PostNormEngine,
    crate::device::MetalBuffer,
    Vec<(String, Vec<f32>)>,
) {
    small_engine_poisoned(device, window, None, 1.0)
}

/// [`small_engine`], with the token table's row `poisoned` NaN where one is named: a sequence that holds that token has
/// no number on any row.
fn small_engine_poisoned(
    device: &MetalDevice,
    window: usize,
    poisoned: Option<u32>,
    sharpen: f32,
) -> (
    PostNormEngine,
    crate::device::MetalBuffer,
    Vec<(String, Vec<f32>)>,
) {
    let block = small();
    let (spans, mut file, mut named) = seeded(&block);
    // the query and key weights times `sharpen`, in the file and in the values the definition reads
    if sharpen != 1.0 {
        for (name, values) in &mut named {
            if !(name.ends_with("attn_q.weight") || name.ends_with("attn_k.weight")) {
                continue;
            }
            let span = spans
                .iter()
                .find(|span| span.name == *name)
                .expect("the span");
            for (index, value) in values.iter_mut().enumerate() {
                *value *= sharpen;
                let at = span.offset as usize + index * 4;
                file[at..at + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
    }
    if let Some(token) = poisoned {
        let table = spans
            .iter()
            .find(|span| span.name == "token_embd.weight")
            .expect("the token table");
        let width = block.hidden as usize * 4;
        let from = table.offset as usize + token as usize * width;
        for word in file[from..from + width].as_chunks_mut::<4>().0 {
            word.copy_from_slice(&f32::NAN.to_le_bytes());
        }
    }
    let (metadata, weights, constants) = image(block, &spans, &file);
    let mut arena = device.allocate(weights.len()).expect("the arena");
    arena.write(&weights).expect("the weights");
    let engine = PostNormEngine::from_resident(
        device,
        &metadata,
        (0, weights.len()),
        &constants,
        (2, window, window),
        (0, 0),
    )
    .expect("the engine");
    (engine, arena, named)
}

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

/// **The engine answers the definition, and a sequence's answer is the same bits in any pass.** A seeded small
/// encoder's first, last and mean rows agree with the `f64` definition within `2e-4`, for a short sequence and for one
/// of 1,030 tokens (two blocks of keys); each input encoded alone answers the same bits as inside one call beside the
/// others, in either order, and on a second call.
///
/// **Mutation caught.** Dropping the position row, the attention scale, either residual, a bias, or the tanh GELU in
/// place of the exact one moves a value far past the bound; an attention that reads past its own sequence's keys
/// breaks the bits beside another sequence.
#[test]
#[ignore = "opens the Metal device"]
fn the_engine_answers_the_f64_definition_and_the_same_bits_in_any_pass() {
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    let (mut engine, arena, named) = small_engine(&device, 1100);
    let block = small();
    let h = block.hidden as usize;
    let short = [0_u32, 7, 39, 3, 3, 21, 2];
    let long: Vec<u32> = (0..1030).map(|i| (i * 7 + 3) % 40).collect();
    let one = [11_u32];
    for tokens in [&short[..], &long, &one] {
        let want = definition(&block, &named, tokens);
        let n = tokens.len();
        let mean: Vec<f64> = (0..h)
            .map(|c| (0..n).map(|r| want[r * h + c]).sum::<f64>() / n as f64)
            .collect();
        for (output, row) in [
            (ENCODE_OUTPUT_FIRST_HIDDEN, &want[..h]),
            (ENCODE_OUTPUT_HIDDEN, &want[(n - 1) * h..]),
            (ENCODE_OUTPUT_MEAN_HIDDEN, &mean[..]),
        ] {
            let got = engine
                .encode(&device, &arena, 0, &[tokens], output)
                .expect("encode")
                .remove(0);
            assert_eq!(got.len(), h);
            for (index, (got, want)) in got.iter().zip(row).enumerate() {
                assert!(
                    (f64::from(*got) - want).abs() < 2e-4,
                    "{n} tokens, output {output}, value {index}: {got} against {want}"
                );
            }
        }
    }
    for output in [
        ENCODE_OUTPUT_FIRST_HIDDEN,
        ENCODE_OUTPUT_HIDDEN,
        ENCODE_OUTPUT_MEAN_HIDDEN,
    ] {
        let alone: Vec<Vec<u32>> = [&short[..], &long, &one]
            .iter()
            .map(|tokens| {
                bits(
                    &engine
                        .encode(&device, &arena, 0, &[tokens], output)
                        .expect("alone")[0],
                )
            })
            .collect();
        let together = engine
            .encode(&device, &arena, 1, &[&short, &long, &one], output)
            .expect("together");
        let reversed = engine
            .encode(&device, &arena, 0, &[&one, &long, &short], output)
            .expect("reversed");
        for (index, answer) in together.iter().enumerate() {
            assert_eq!(bits(answer), alone[index], "output {output} input {index}");
            assert_eq!(bits(&reversed[2 - index]), alone[index]);
        }
    }
}

/// **A row whose maximum moves past the rescale's slack keeps the definition and its bits** (`PN_RESCALE_SLACK`): the
/// query and key weights six times sharper, so a row's scores spread over tens of units and a later step of keys passes
/// its running maximum by more than eight. A sequence of 1,030 tokens, one of 7 and one of 1 answer the f64 definition,
/// and the same bits alone, together and in reverse order.
///
/// **Mutation caught.** Taking a step's rescale only where the simdgroup's maxima moved, but deciding it after the
/// running maximum is updated (so no row ever rescales), leaves a moved row's earlier sums unscaled: the long sequence
/// misses the definition.
#[test]
#[ignore = "opens the Metal device"]
fn a_row_past_the_rescale_slack_answers_the_definition_in_any_pass() {
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    let (mut engine, arena, named) = small_engine_poisoned(&device, 1100, None, 6.0);
    let block = small();
    let h = block.hidden as usize;
    let short = [0_u32, 7, 39, 3, 3, 21, 2];
    let long: Vec<u32> = (0..1030).map(|i| (i * 7 + 3) % 40).collect();
    let one = [11_u32];
    let inputs = [&short[..], &long, &one];
    for tokens in inputs {
        let want = definition(&block, &named, tokens);
        let n = tokens.len();
        let got = engine
            .encode(&device, &arena, 0, &[tokens], ENCODE_OUTPUT_HIDDEN)
            .expect("encode")
            .remove(0);
        for (index, (got, want)) in got.iter().zip(&want[(n - 1) * h..]).enumerate() {
            assert!(
                (f64::from(*got) - want).abs() < 2e-4,
                "{n} tokens, value {index}: {got} against {want}"
            );
        }
    }
    let alone: Vec<Vec<u32>> = inputs
        .iter()
        .map(|tokens| {
            bits(
                &engine
                    .encode(&device, &arena, 0, &[tokens], ENCODE_OUTPUT_MEAN_HIDDEN)
                    .expect("alone")[0],
            )
        })
        .collect();
    let together = engine
        .encode(&device, &arena, 1, &inputs, ENCODE_OUTPUT_MEAN_HIDDEN)
        .expect("together");
    let reversed = engine
        .encode(
            &device,
            &arena,
            0,
            &[&one, &long, &short],
            ENCODE_OUTPUT_MEAN_HIDDEN,
        )
        .expect("reversed");
    for (index, answer) in together.iter().enumerate() {
        assert_eq!(bits(answer), alone[index], "input {index}");
        assert_eq!(bits(&reversed[2 - index]), alone[index]);
    }
}

/// **A sequence with no number reaches no other sequence's rows**: a 45-token sequence (two steps of keys, its last
/// simdgroup of queries past its end after five rows) answers the same bits alone, beside a sequence whose every row is NaN in the same call, and after a
/// longer call of NaN rows has left them past the pass's end; the NaN sequence's own rows are NaN.
///
/// **Mutation caught.** A rescale applied to the queries past a sequence (a diagonal product over the whole fragment)
/// lets `0 x NaN` reach the live rows.
#[test]
#[ignore = "opens the Metal device"]
fn a_sequence_with_no_number_reaches_no_other_sequence() {
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    let (mut engine, arena, _) = small_engine_poisoned(&device, 1100, Some(39), 1.0);
    let clean: Vec<u32> = (0..45).map(|i| (i * 5 + 1) % 39).collect();
    let poisoned: Vec<u32> = (0..40).map(|i| if i == 3 { 39 } else { i % 39 }).collect();
    for output in [
        ENCODE_OUTPUT_FIRST_HIDDEN,
        ENCODE_OUTPUT_HIDDEN,
        ENCODE_OUTPUT_MEAN_HIDDEN,
    ] {
        let alone = engine
            .encode(&device, &arena, 0, &[&clean], output)
            .expect("alone")
            .remove(0);
        assert!(alone.iter().all(|value| value.is_finite()));
        let beside = engine
            .encode(&device, &arena, 0, &[&clean, &poisoned], output)
            .expect("beside");
        assert_eq!(
            bits(&beside[0]),
            bits(&alone),
            "output {output} beside NaN rows"
        );
        assert!(beside[1].iter().all(|value| value.is_nan()));
        let long: Vec<u32> = (0..600)
            .map(|i| if i % 50 == 0 { 39 } else { i % 39 })
            .collect();
        engine
            .encode(&device, &arena, 0, &[&long], output)
            .expect("a long NaN pass");
        let after = engine
            .encode(&device, &arena, 0, &[&clean], output)
            .expect("after")
            .remove(0);
        assert_eq!(
            bits(&after),
            bits(&alone),
            "output {output} after stale NaN rows"
        );
    }
}

/// **A pass holds more rows than the window**: an engine of a 16-token window and 64-token passes runs four 16-token
/// sequences in one pass with the bits each answers alone, still refuses a 17-token sequence, and a pass under its
/// window is refused at the cut.
#[test]
#[ignore = "opens the Metal device"]
fn a_pass_past_the_window_holds_several_sequences_with_their_own_bits() {
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    let block = small();
    let (spans, file, _) = seeded(&block);
    let (metadata, weights, constants) = image(block, &spans, &file);
    let mut arena = device.allocate(weights.len()).expect("the arena");
    arena.write(&weights).expect("the weights");
    let cut = |pass_rows| {
        PostNormEngine::from_resident(
            &device,
            &metadata,
            (0, weights.len()),
            &constants,
            (2, 16, pass_rows),
            (0, 0),
        )
    };
    assert!(matches!(cut(15), Err(AppleRefusal::ModelManifest(_))));
    let mut engine = cut(64).expect("the engine");
    assert_eq!(engine.window(), 16);
    assert!(
        engine
            .check_encode(0, &[1; 17], ENCODE_OUTPUT_FIRST_HIDDEN, &[])
            .is_err()
    );
    let inputs: Vec<Vec<u32>> = (0..4_u32)
        .map(|s| (0..16).map(|i| (i * 7 + s * 5 + 1) % 40).collect())
        .collect();
    let slices: Vec<&[u32]> = inputs.iter().map(Vec::as_slice).collect();
    let together = engine
        .encode(&device, &arena, 0, &slices, ENCODE_OUTPUT_MEAN_HIDDEN)
        .expect("one pass");
    for (input, row) in slices.iter().zip(&together) {
        let alone = engine
            .encode(&device, &arena, 0, &[input], ENCODE_OUTPUT_MEAN_HIDDEN)
            .expect("alone")
            .remove(0);
        assert_eq!(bits(row), bits(&alone));
    }
}

/// **The products' two tiles answer the same bits**: sequences of 7 and 1,030 tokens alone run their products on the
/// narrow tile, and beside a sequence of `GEMM_WIDE_ROWS` tokens in one pass on the wide one; every output is the same
/// bits.
///
/// **Mutation caught.** A wide tile that rounds its bias otherwise than the narrow.
#[test]
#[ignore = "opens the Metal device"]
fn the_wide_tile_answers_the_narrow_tiles_bits() {
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    let wide = crate::post_norm::GEMM_WIDE_ROWS;
    let (mut engine, arena, _) = small_engine(&device, wide + 1100);
    let short: Vec<u32> = (0..7).map(|i| (i * 3 + 2) % 40).collect();
    let middle: Vec<u32> = (0..1030).map(|i| (i * 7 + 5) % 40).collect();
    let long: Vec<u32> = (0..u32::try_from(wide).expect("rows"))
        .map(|i| (i * 11 + 1) % 40)
        .collect();
    assert!(short.len() + middle.len() < wide);
    for output in [
        ENCODE_OUTPUT_FIRST_HIDDEN,
        ENCODE_OUTPUT_HIDDEN,
        ENCODE_OUTPUT_MEAN_HIDDEN,
    ] {
        let alone = engine
            .encode(&device, &arena, 0, &[&short, &middle], output)
            .expect("on the narrow tile");
        let beside = engine
            .encode(&device, &arena, 0, &[&short, &long, &middle], output)
            .expect("on the wide tile");
        assert_eq!(
            bits(&beside[0]),
            bits(&alone[0]),
            "output {output}, 7 tokens"
        );
        assert_eq!(
            bits(&beside[2]),
            bits(&alone[1]),
            "output {output}, 1,030 tokens"
        );
    }
}

/// **A call past one pass is cut into passes in input order, with the same bits**: at a window of 16 rows, five
/// inputs of 7, 9, 16, 1 and 5 tokens take four passes and answer what each answers alone.
#[test]
#[ignore = "opens the Metal device"]
fn a_call_past_the_window_is_cut_into_passes_with_the_same_bits() {
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    let (mut engine, arena, _) = small_engine(&device, 16);
    let inputs: Vec<Vec<u32>> = [7_u32, 9, 16, 1, 5]
        .iter()
        .map(|n| (0..*n).map(|i| (i * 13 + n) % 40).collect())
        .collect();
    let slices: Vec<&[u32]> = inputs.iter().map(Vec::as_slice).collect();
    let together = engine
        .encode(&device, &arena, 0, &slices, ENCODE_OUTPUT_FIRST_HIDDEN)
        .expect("together");
    for (input, answer) in slices.iter().zip(&together) {
        let alone = engine
            .encode(&device, &arena, 0, &[input], ENCODE_OUTPUT_FIRST_HIDDEN)
            .expect("alone");
        assert_eq!(bits(answer), bits(&alone[0]));
    }
}

/// **What the engine refuses, before any work**: selected logits (no vocabulary head), an empty input, a token past the
/// vocabulary, an input past the window, a seat past the policy's; an image without the block or with a head width the
/// attention does not compute is refused at the cut.
#[test]
#[ignore = "opens the Metal device"]
fn the_engine_refuses_what_it_cannot_encode() {
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    let (engine, _arena, _) = small_engine(&device, 16);
    assert_eq!(
        engine.check_encode(0, &[1], ENCODE_OUTPUT_SELECTED_LOGITS, &[]),
        Err(AppleRefusal::NoEngine(
            "a post-norm encoder has no vocabulary head: it answers hidden rows only"
        ))
    );
    for (seat, tokens, selected) in [
        (0, &[][..], &[][..]),
        (0, &[40][..], &[][..]),
        (0, &[1; 17][..], &[][..]),
        (0, &[1][..], &[1][..]),
    ] {
        assert!(
            engine
                .check_encode(seat, tokens, ENCODE_OUTPUT_FIRST_HIDDEN, selected)
                .is_err()
        );
    }
    assert!(
        engine
            .check_encode(2, &[1], ENCODE_OUTPUT_FIRST_HIDDEN, &[])
            .is_err()
    );
    assert!(
        engine
            .check_encode(1, &[1; 16], ENCODE_OUTPUT_FIRST_HIDDEN, &[])
            .is_ok()
    );
    let block = small();
    let (spans, file, _) = seeded(&block);
    let (metadata, weights, constants) = image(block.clone(), &spans, &file);
    let cut = |metadata: &ResidentMetadata| {
        PostNormEngine::from_resident(
            &device,
            metadata,
            (0, weights.len()),
            &constants,
            (2, 16, 16),
            (0, 0),
        )
        .err()
    };
    let mut blockless = metadata.clone();
    blockless.post_norm = None;
    assert!(cut(&blockless).is_some());
    let narrow = PostNormMetadata { heads: 4, ..block };
    let (spans, file, _) = seeded(&narrow);
    let (metadata, _, _) = image(narrow, &spans, &file);
    assert!(matches!(cut(&metadata), Some(AppleRefusal::NotComputed(_))));
}

/// **The converted Polish reranker, loaded as the host loads it**: admitted, produced (`ManifestProducer::produce`
/// hands kind 15 to `produce_post_norm`), uploaded, sealed over `seats` seats at a `window`-row pass and bound.
struct Reranker {
    adapter: tenta_device::plugin::hosting::InProcessAdapter,
    executable: tenta_device::plugin::repr::ExecutableHandle,
    seat: tenta_device::plugin::repr::SeatContextRepr,
    /// The classifier's tensors from the file, in `f64`: the dense layer, its bias, the output row, its bias.
    classifier: [Vec<f64>; 4],
    device: tenta_device::plugin::repr::DeviceHandle,
    shape: tenta_device::plugin::repr::ModelShapeRepr,
    /// The manifest and the resident metadata the load was produced with.
    manifest: Vec<u8>,
    metadata: Vec<u8>,
}

const RERANKER: &str = "bench/polish-reranker-roberta-v3-f32.gguf";

const ENVELOPE: tenta_device::plugin::repr::SecurityEnvelope =
    tenta_device::plugin::repr::SecurityEnvelope {
        security_context: 1,
        tenant: 1,
    };

extern "C" fn no_parent(
    _context: *mut core::ffi::c_void,
    _request: *const tenta_device::plugin::repr::SourceParentRequest,
    _reply: *mut tenta_device::plugin::repr::SourceParentReply,
) -> tenta_device::plugin::status::Status {
    tenta_device::plugin::status::Status::INVALID
}

fn operation(row: u64) -> tenta_device::plugin::repr::SourceOperationContext {
    tenta_device::plugin::repr::SourceOperationContext {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::SourceOperationContext>()
            as u64,
        revision: 1,
        reserved: 0,
        endpoint_id: 1,
        parent_incarnation: 1,
        row_id: row,
        row_incarnation: row,
        transport_incarnation: 1,
        operation_nonce: row,
    }
}

impl Reranker {
    fn open(window: u64, seats: u32) -> Self {
        use tenta_device::plugin::api::BackendCreateInfo;
        use tenta_device::plugin::hosting::{
            BackendAdapter, SourceModelBeginReply, SourceParentInstallReply, TrustedModelTransport,
        };
        use tenta_device::plugin::repr::{
            ContentHashRepr, ModelLoadContextRepr, SeatContextRepr, SourceOperationContext,
            SourceParentEndpoint, WorkspacePolicyRepr,
        };
        use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
        use tenta_serving::producer::ManifestProducer;
        let path = tenta_test_models::path(RERANKER);
        assert!(
            std::path::Path::new(&path).is_file(),
            "missing the converted reranker {path}"
        );
        let mut original = ModelAdmissionBody::prepare();
        assert!(
            AdmittedModel::admit(&mut original, std::path::Path::new(&path)),
            "admitted: {:?}",
            original.refusal().map(|cause| cause.to_string())
        );
        let model = std::rc::Rc::clone(original.model().expect("the admitted model"));
        let snapshot = tenta_serving::post_norm_artifact::post_norm_load_snapshot(&model)
            .expect("the snapshot");
        let schema = ManifestProducer::decoder_binding_schema().expect("decode-v1");
        let produced = ManifestProducer::produce(&model, &schema).expect("a manifest");
        let manifest_bytes = produced.manifest().encode().expect("encoded");
        let artifact_hash = ContentHashRepr::of(produced.content_address()).expect("a hash");
        let admitted = crate::hosting::register(
            &mut tenta_device::plugin::registry::AdapterRegistry::new(),
            &crate::plugin::tables(),
        )
        .expect("registered");
        let mut adapter =
            crate::hosting::in_process_adapter(admitted.generation()).expect("an adapter");
        let backend = adapter
            .create(BackendCreateInfo {
                struct_size: std::mem::size_of::<BackendCreateInfo>(),
                abi_version: tenta_device::plugin::version::PLUGIN_ABI_VERSION,
                generation: u32::try_from(adapter.generation()).expect("small"),
                security: ENVELOPE,
            })
            .expect("created");
        let physical = crate::hosting::default_physical_device().expect("the GPU");
        let device = adapter
            .open_device(backend, physical, ENVELOPE)
            .expect("opened");
        static PARENT: u8 = 1;
        let endpoint = SourceParentEndpoint {
            struct_size: std::mem::size_of::<SourceParentEndpoint>(),
            revision: 1,
            reserved: 0,
            context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
            callback: Some(no_parent),
        };
        let installation = SourceOperationContext {
            row_id: 0,
            row_incarnation: 0,
            operation_nonce: 0,
            ..operation(1)
        };
        let mut install_reply: Option<SourceParentInstallReply> = None;
        adapter
            .install_source_parent(device, &endpoint, &installation, &mut install_reply)
            .expect("installed");
        let policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
            pool_reserved: 0,
            pool_value: 0,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats,
            seats_reserved: 0,
            selected_context: window,
            prefill_chunk_tokens: 512,
        };
        let context = ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security: ENVELOPE,
            device_incarnation: device.generation(),
            source_operation: operation(4),
        };
        let mut reply: Option<SourceModelBeginReply> = None;
        let pair = adapter
            .begin_model_load(
                device,
                &context,
                &manifest_bytes,
                artifact_hash,
                &snapshot,
                &policy,
                &mut reply,
            )
            .expect("begun");
        produced
            .upload(&model, |chunk| -> Result<(), Box<dyn std::error::Error>> {
                adapter.write_model_chunk(
                    pair.load,
                    &context,
                    chunk.component,
                    chunk.offset,
                    chunk.bytes,
                    ContentHashRepr::of(&chunk.hash)?,
                )?;
                Ok(())
            })
            .expect("uploaded");
        let sealed = adapter
            .seal_model(pair.load, pair.workspace, &context)
            .expect("sealed");
        let executable = adapter
            .compile_region(device, &tenta_device::plugin::repr::ArtifactRepr::NULL)
            .expect("a region from no artifact");
        let world = tenta_device::plugin::conformance::ConformanceWorld {
            security: ENVELOPE,
            ..tenta_device::plugin::conformance::ConformanceWorld::fixed()
        };
        adapter
            .bind(
                executable,
                &tenta_device::plugin::conformance::bind_info(&world),
                &[],
            )
            .expect("bound");
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: ENVELOPE,
            device_incarnation: device.generation(),
            model: sealed,
            workspace: pair.workspace,
            slot: 0,
            reserved: 0,
        };
        adapter
            .bind_model(executable, &seat)
            .expect("the executable bound to the model");
        let file = std::fs::read(path).expect("the file");
        let spans = {
            use tenta_model_formats::{
                GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, GgufReadOutcome,
            };
            let mut read = GgufReadConstruction::<std::io::Empty>::holding(
                GgufReadInput::Path {
                    path: path.to_owned().into(),
                },
                GgufLimits::default(),
            );
            GgufDocument::read(&mut read, None).expect("read");
            let GgufReadOutcome::Ready(ready) = read.into_ready() else {
                panic!("not read");
            };
            tenta_serving::post_norm_artifact::post_norm_source_spans(ready.document())
                .expect("spans")
        };
        let tensor = |name: &str| -> Vec<f64> {
            let span = spans.iter().find(|span| span.name == name).expect(name);
            file[span.offset as usize..(span.offset + span.length) as usize]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f64::from(f32::from_le_bytes(*word)))
                .collect()
        };
        let classifier = [
            tensor("cls.dense.weight"),
            tensor("cls.dense.bias"),
            tensor("cls.output.weight"),
            tensor("cls.output.bias"),
        ];
        Self {
            adapter,
            executable,
            seat,
            classifier,
            device,
            shape: snapshot.shape,
            metadata: produced.metadata().to_vec(),
            manifest: manifest_bytes,
        }
    }

    /// Each input's first hidden row through group 20, in one call.
    fn first_rows(&mut self, inputs: &[&[u32]]) -> Vec<Vec<f32>> {
        use tenta_device::plugin::hosting::TrustedModelTransport;
        use tenta_device::plugin::repr::{EncodeInput, EncodeOutput};
        let encoded: Vec<EncodeInput<'_>> = inputs
            .iter()
            .map(|tokens| EncodeInput {
                tokens,
                output: EncodeOutput::FirstHidden,
            })
            .collect();
        let mut rows = vec![vec![f32::NAN; 1024]; inputs.len()];
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        assert_eq!(
            self.adapter
                .encode(self.executable, &self.seat, &encoded, &mut views)
                .expect("encoded"),
            inputs.len() as u64
        );
        rows
    }

    /// The classifier in `f64` over a first hidden row: `output . tanh(dense . first + dense_bias) + output_bias`.
    fn logit(&self, first: &[f32]) -> f64 {
        let [dense, dense_bias, output, output_bias] = &self.classifier;
        let first: Vec<f64> = first.iter().map(|v| f64::from(*v)).collect();
        let pooled: Vec<f64> = (0..1024)
            .map(|r| {
                (dense_bias[r]
                    + (0..1024)
                        .map(|c| dense[r * 1024 + c] * first[c])
                        .sum::<f64>())
                .tanh()
            })
            .collect();
        output_bias[0] + (0..1024).map(|c| output[c] * pooled[c]).sum::<f64>()
    }
}

/// The reference pairs: query, document, the frozen logit and the token ids.
fn reference_pairs() -> Vec<(String, f64, Vec<u32>)> {
    include_str!("../../../../evidence/TF-P02-104/polish-reranker-reference-20261130/reference.txt")
        .lines()
        .filter(|line| line.starts_with("rerank "))
        .map(|line| {
            let fields: Vec<&str> = line.split_whitespace().collect();
            let logit = fields[4]
                .strip_prefix("logit=")
                .expect("logit")
                .parse()
                .expect("a number");
            let ids = fields[6]
                .strip_prefix("ids=")
                .expect("ids")
                .split(',')
                .map(|id| id.parse().expect("an id"))
                .collect();
            (format!("{} {}", fields[1], fields[2]), logit, ids)
        })
        .collect()
}

/// **The converted Polish reranker answers the frozen Hugging Face logits through group 20** (ignored: it reads the
/// 1.77 GB file). The reference is `transformers`' f32 CPU run of the release
/// (`evidence/TF-P02-104/polish-reranker-reference-20261130/reference.txt`); the classifier runs in `f64` over the
/// first position's row the word answers. Every logit agrees within `2e-3`, the pairs' order within each query is the
/// reference's, and every pair's row is the same bits alone and inside one call of all thirteen.
#[test]
#[ignore = "reads the converted Polish reranker from <test models>"]
fn the_reranker_answers_the_reference_logits_through_group_20() {
    let _plugin = crate::executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::executor::reset();
    let mut reranker = Reranker::open(8192, 2);
    // the working-set word, asked beside the manifest, prices what the engine allocated, buffer for buffer
    let working = crate::executor::backend()
        .plan_working_set_bytes(
            reranker.device,
            &reranker.shape,
            2,
            8192,
            &[],
            Some((&reranker.manifest, &reranker.metadata)),
        )
        .expect("answered")
        .expect("priced");
    let held = crate::executor::backend()
        .engine_charge_of_the_one_model()
        .expect("one model");
    assert_eq!(
        (working.allocations, working.budgeted),
        (held.0 as u64, held.1)
    );
    let pairs = reference_pairs();
    assert_eq!(pairs.len(), 13);
    let all: Vec<&[u32]> = pairs.iter().map(|(_, _, ids)| ids.as_slice()).collect();
    let together = reranker.first_rows(&all);
    let mut by_query: std::collections::BTreeMap<String, Vec<(f64, f64)>> = Default::default();
    let mut worst = 0.0_f64;
    for ((name, want, ids), paired) in pairs.iter().zip(&together) {
        let alone = reranker.first_rows(&[ids]).remove(0);
        assert_eq!(
            bits(&alone),
            bits(paired),
            "{name}: alone and among thirteen"
        );
        let got = reranker.logit(&alone);
        worst = worst.max((got - want).abs());
        println!(
            "post-norm-metal {name} tokens={} logit={got:.6} reference={want:.6}",
            ids.len()
        );
        assert!((got - want).abs() < 2e-3, "{name}: {got} against {want}");
        let query = name.split(' ').next().expect("a query").to_owned();
        by_query.entry(query).or_default().push((got, *want));
    }
    for pairs in by_query.values() {
        let order = |key: fn(&(f64, f64)) -> f64| {
            let mut index: Vec<usize> = (0..pairs.len()).collect();
            index.sort_by(|a, b| key(&pairs[*b]).total_cmp(&key(&pairs[*a])));
            index
        };
        assert_eq!(order(|pair| pair.0), order(|pair| pair.1));
    }
    println!("post-norm-metal pairs=13 worst_logit_error={worst:.2e} alone=paired");
    drop(reranker);
    crate::executor::reset();
}

/// **Diagnostic: one and sixteen 512-token pairs through group 20** (ignored; a diagnostic of the word, not a gate and
/// not an HTTP figure). For each, one warm call and five timed calls: each call's wall time and its rows a second.
#[test]
#[ignore = "reads the converted Polish reranker; a diagnostic rate"]
fn diagnostic_one_and_sixteen_512_token_pairs() {
    let _plugin = crate::executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::executor::reset();
    let mut reranker = Reranker::open(8192, 2);
    let inputs: Vec<Vec<u32>> = (0..16_u32)
        .map(|pair| {
            let mut ids = vec![0_u32];
            ids.extend((1..511).map(|i| 1000 + (i * 37 + pair * 101) % 60000));
            ids.push(2);
            ids
        })
        .collect();
    for pairs in [1_usize, 16] {
        let slices: Vec<&[u32]> = inputs[..pairs].iter().map(Vec::as_slice).collect();
        reranker.first_rows(&slices);
        for call in 0..5 {
            let started = std::time::Instant::now();
            reranker.first_rows(&slices);
            let seconds = started.elapsed().as_secs_f64();
            println!(
                "post-norm-metal diagnostic call={call} pairs={pairs} tokens=512 seconds={seconds:.4} \
                 tokens_per_s={:.0}",
                pairs as f64 * 512.0 / seconds
            );
        }
    }
    drop(reranker);
    crate::executor::reset();
}

/// **Diagnostic: the post-norm kernels at a pass of 8,192 rows** (ignored; prints `PNKERNEL`): the attention over one
/// 8,192-token sequence of 16 heads of 64 for the served source and for the probe sources `PN_PROBES` names (defines put
/// in front of the post-norm source, a diagnostic's libraries only), the best of four runs; and the served wide product
/// at the Polish reranker's three shapes, the best of four runs of four dispatches. FLOPs: the attention's two products over the whole square,
/// a product's `2 M N K`.
#[test]
#[ignore = "a timing diagnostic"]
fn diagnostic_post_norm_kernels_at_8192_rows() {
    use crate::device::{MetalBinding, MetalDispatch};
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    let filled = |values: &[f32]| {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut buffer = device.allocate(bytes.len()).expect("a buffer");
        buffer.write(&bytes).expect("same length");
        buffer
    };
    let noise = |count: usize, salt: usize| -> Vec<f32> {
        (0..count)
            .map(|i| {
                ((i.wrapping_mul(2_654_435_761).wrapping_add(salt) >> 7) % 257) as f32 / 256.0 - 0.5
            })
            .collect()
    };
    let (rows, heads, hidden) = (8_192_usize, 16_usize, 1_024_usize);
    let padded = rows + 64;
    let (q, k, v) = (
        filled(&noise(padded * hidden, 1)),
        filled(&noise(padded * hidden, 2)),
        filled(&noise(padded * hidden, 3)),
    );
    let tiles = {
        let words: Vec<u32> = (0..rows as u32)
            .step_by(32)
            .flat_map(|first| [0, rows as u32, first, 0])
            .collect();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut buffer = device.allocate(bytes.len()).expect("a buffer");
        buffer.write(&bytes).expect("same length");
        buffer
    };
    let words = |values: &[u32]| crate::whisper::params(values);
    let scale = (1.0_f32 / 8.0).to_bits();
    let mut context = filled(&vec![0.0; padded * hidden]);
    // the wide product's shapes: q, k, v and o (1,024 x 1,024), up (4,096 x 1,024), down (1,024 x 4,096)
    let shapes = [(1_024_usize, 1_024_usize), (4_096, 1_024), (1_024, 4_096)];
    let inputs: Vec<MetalBuffer> = [1_024_usize, 4_096]
        .iter()
        .map(|depth| filled(&noise(padded * depth, 4)))
        .collect();
    let weights: Vec<(MetalBuffer, MetalBuffer)> = shapes
        .iter()
        .map(|(columns, depth)| {
            (
                filled(&noise(columns * depth, 5)),
                filled(&noise(*columns, 6)),
            )
        })
        .collect();
    let mut outputs: Vec<MetalBuffer> =
        (0..4).map(|_| filled(&vec![0.0; padded * 4_096])).collect();
    for (label, prefix) in PN_PROBES {
        let library = device
            .compile(&format!(
                "{}\n{prefix}{}",
                crate::whisper::WHISPER_SOURCE,
                crate::post_norm::POST_NORM_SOURCE
            ))
            .expect("the post-norm source compiles");
        let attention = device
            .pipeline(&library, "pn_attention")
            .expect("a pipeline");
        let gemm = device
            .pipeline(&library, "pn_gemm_f32_wide")
            .expect("a pipeline");
        let mut best = f64::MAX;
        let mut digest = 0_u64;
        for _ in 0..4 {
            let dispatch = MetalDispatch::checked(
                &attention,
                vec![
                    MetalBinding::Read(&q),
                    MetalBinding::Read(&k),
                    MetalBinding::Read(&v),
                    MetalBinding::Read(&tiles),
                    MetalBinding::Write(&mut context),
                    MetalBinding::Inline(words(&[rows as u32, heads as u32, scale])),
                ],
                [rows / 32, heads, 1],
                [128, 1, 1],
            );
            best = best.min(device.run(&[dispatch]).expect("ran").gpu_seconds);
            digest = context.as_bytes()[..rows * hidden * 4]
                .iter()
                .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                    (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
                });
        }
        let flops = 4.0 * (rows as f64).powi(2) * hidden as f64;
        eprintln!(
            "PNKERNEL ({label}) attention {rows}x{heads}x64: {:.3} ms, {:.1} TFLOPS digest={digest:016x}",
            best * 1e3,
            flops / best / 1e12
        );
        if label != "served" {
            continue;
        }
        for ((columns, depth), (weight, bias)) in shapes.iter().zip(&weights) {
            let input = &inputs[usize::from(*depth == 4_096)];
            let mut best = f64::MAX;
            for _ in 0..4 {
                let dispatches: Vec<_> = outputs
                    .iter_mut()
                    .map(|output| {
                        MetalDispatch::checked(
                            &gemm,
                            vec![
                                MetalBinding::Read(input),
                                MetalBinding::Read(weight),
                                MetalBinding::Read(bias),
                                MetalBinding::Read(input),
                                MetalBinding::Write(output),
                                MetalBinding::Inline(words(&[
                                    rows as u32,
                                    *columns as u32,
                                    *depth as u32,
                                    0,
                                ])),
                            ],
                            [columns / 64, rows / 64, 1],
                            [64, 1, 1],
                        )
                    })
                    .collect();
                best = best.min(device.run(&dispatches).expect("ran").gpu_seconds / 4.0);
            }
            let flops = 2.0 * rows as f64 * *columns as f64 * *depth as f64;
            eprintln!(
                "PNKERNEL ({label}) product {rows}x{columns}x{depth}: {:.3} ms, {:.1} TFLOPS",
                best * 1e3,
                flops / best / 1e12
            );
        }
    }
}

/// The probe sources of [`diagnostic_post_norm_kernels_at_8192_rows`]: a label and the defines put in front.
const PN_PROBES: [(&str, &str); 5] = [
    ("served", ""),
    ("no exp", "#define PN_PROBE_NO_EXP 1\n"),
    ("no rescale", "#define PN_PROBE_NO_RESCALE 1\n"),
    ("no pv", "#define PN_PROBE_NO_PV 1\n"),
    ("no scores", "#define PN_PROBE_NO_SCORES 1\n"),
];
