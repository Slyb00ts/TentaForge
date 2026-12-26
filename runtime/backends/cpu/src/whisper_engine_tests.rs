// =============================================================================
// File: whisper_engine_tests.rs
// Description: The CPU Whisper engine's tests: the exact GELU's erf, the encoder and the decoder against an f64 definition on a seeded small model, row, batch and chunk invariance, window independence, the refusals, and (run by hand) the real base model against the retained HF and whisper.cpp oracles on the JFK clip through the host's window and decoding loops.
// Example: cargo test -p tenta-backend-cpu whisper_engine -- --include-ignored
// =============================================================================

use super::*;
use std::collections::HashMap;

/// A seeded generator of values in `[-scale, scale)`.
struct Seeded(u64);

impl Seeded {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1_u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Owned tensors by name, as a source would hold them.
pub(crate) struct Tensors(pub(crate) HashMap<String, (Vec<usize>, WhisperStorage, Vec<u8>)>);

impl Tensors {
    fn view(&self, name: &str) -> Option<WhisperTensorView<'_>> {
        self.0
            .get(name)
            .map(|(dimensions, storage, bytes)| WhisperTensorView {
                dimensions,
                storage: *storage,
                bytes,
                arena_offset: None,
            })
    }

    /// The tensor's values as `f32` (half precision converted exactly).
    fn values(&self, name: &str) -> Vec<f64> {
        let (_, storage, bytes) = &self.0[name];
        match storage {
            WhisperStorage::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| f64::from(f32::from_le_bytes(*w)))
                .collect(),
            WhisperStorage::F16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|w| f64::from(tenta_quant::fp16_to_f32(u16::from_le_bytes(*w))))
                .collect(),
        }
    }
}

pub(crate) const SMALL: WhisperShape = WhisperShape {
    vocabulary: 40,
    audio_context: 6,
    audio_state: 32,
    audio_heads: 2,
    audio_layers: 2,
    text_context: 16,
    text_state: 32,
    text_heads: 2,
    text_layers: 2,
    mel_bins: 16,
};

/// A seeded model of `shape` with the GGML names, dimensions and storage of a real file.
pub(crate) fn seeded_tensors(shape: &WhisperShape, seed: u64) -> Tensors {
    let mut rng = Seeded(seed);
    let mut map = HashMap::new();
    let f32_tensor = |map: &mut HashMap<_, _>,
                      rng: &mut Seeded,
                      name: String,
                      dims: Vec<usize>,
                      scale: f32,
                      offset: f32| {
        let count: usize = dims.iter().product();
        let bytes: Vec<u8> = (0..count)
            .flat_map(|_| (offset + scale * rng.next()).to_le_bytes())
            .collect();
        map.insert(name, (dims, WhisperStorage::F32, bytes));
    };
    let f16_tensor =
        |map: &mut HashMap<_, _>, rng: &mut Seeded, name: String, dims: Vec<usize>, scale: f32| {
            let count: usize = dims.iter().product();
            let bytes: Vec<u8> = (0..count)
                .flat_map(|_| f16_bits(scale * rng.next()).to_le_bytes())
                .collect();
            map.insert(name, (dims, WhisperStorage::F16, bytes));
        };
    let (d, t, bins) = (shape.audio_state, shape.text_state, shape.mel_bins);
    f16_tensor(
        &mut map,
        &mut rng,
        "encoder.conv1.weight".into(),
        vec![3, bins, d],
        0.3,
    );
    f32_tensor(
        &mut map,
        &mut rng,
        "encoder.conv1.bias".into(),
        vec![1, d],
        0.1,
        0.0,
    );
    f16_tensor(
        &mut map,
        &mut rng,
        "encoder.conv2.weight".into(),
        vec![3, d, d],
        0.15,
    );
    f32_tensor(
        &mut map,
        &mut rng,
        "encoder.conv2.bias".into(),
        vec![1, d],
        0.1,
        0.0,
    );
    f32_tensor(
        &mut map,
        &mut rng,
        "encoder.positional_embedding".into(),
        vec![d, shape.audio_context],
        0.5,
        0.0,
    );
    let norm = |map: &mut HashMap<_, _>, rng: &mut Seeded, prefix: String, width: usize| {
        f32_tensor(map, rng, format!("{prefix}.weight"), vec![width], 0.2, 1.0);
        f32_tensor(map, rng, format!("{prefix}.bias"), vec![width], 0.1, 0.0);
    };
    let linear = |map: &mut HashMap<_, _>,
                  rng: &mut Seeded,
                  prefix: String,
                  rows: usize,
                  columns: usize,
                  bias: bool| {
        f16_tensor(
            map,
            rng,
            format!("{prefix}.weight"),
            vec![columns, rows],
            1.0 / (columns as f32).sqrt(),
        );
        if bias {
            let count = rows;
            let bytes: Vec<u8> = (0..count)
                .flat_map(|_| (0.05 * rng.next()).to_le_bytes())
                .collect();
            map.insert(
                format!("{prefix}.bias"),
                (vec![rows], WhisperStorage::F32, bytes),
            );
        }
    };
    for layer in 0..shape.audio_layers {
        let p = format!("encoder.blocks.{layer}");
        norm(&mut map, &mut rng, format!("{p}.attn_ln"), d);
        for (name, bias) in [
            ("query", true),
            ("key", false),
            ("value", true),
            ("out", true),
        ] {
            linear(&mut map, &mut rng, format!("{p}.attn.{name}"), d, d, bias);
        }
        norm(&mut map, &mut rng, format!("{p}.mlp_ln"), d);
        linear(&mut map, &mut rng, format!("{p}.mlp.0"), 4 * d, d, true);
        linear(&mut map, &mut rng, format!("{p}.mlp.2"), d, 4 * d, true);
    }
    norm(&mut map, &mut rng, "encoder.ln_post".into(), d);
    f16_tensor(
        &mut map,
        &mut rng,
        "decoder.token_embedding.weight".into(),
        vec![t, shape.vocabulary],
        0.5,
    );
    f32_tensor(
        &mut map,
        &mut rng,
        "decoder.positional_embedding".into(),
        vec![t, shape.text_context],
        0.3,
        0.0,
    );
    for layer in 0..shape.text_layers {
        let p = format!("decoder.blocks.{layer}");
        norm(&mut map, &mut rng, format!("{p}.attn_ln"), t);
        for (name, bias) in [
            ("query", true),
            ("key", false),
            ("value", true),
            ("out", true),
        ] {
            linear(&mut map, &mut rng, format!("{p}.attn.{name}"), t, t, bias);
        }
        norm(&mut map, &mut rng, format!("{p}.cross_attn_ln"), t);
        for (name, bias) in [
            ("query", true),
            ("key", false),
            ("value", true),
            ("out", true),
        ] {
            let columns = if name == "key" || name == "value" {
                d
            } else {
                t
            };
            linear(
                &mut map,
                &mut rng,
                format!("{p}.cross_attn.{name}"),
                t,
                columns,
                bias,
            );
        }
        norm(&mut map, &mut rng, format!("{p}.mlp_ln"), t);
        linear(&mut map, &mut rng, format!("{p}.mlp.0"), 4 * t, t, true);
        linear(&mut map, &mut rng, format!("{p}.mlp.2"), t, 4 * t, true);
    }
    norm(&mut map, &mut rng, "decoder.ln".into(), t);
    Tensors(map)
}

fn small_model(tensors: &Tensors) -> WhisperModel {
    WhisperModel::from_tensors(SMALL, &|name: &str| tensors.view(name)).expect("the small model")
}

pub(crate) fn seeded_window(shape: &WhisperShape, seed: u64) -> Vec<f32> {
    let mut rng = Seeded(seed);
    (0..shape.mel_bins * shape.frames())
        .map(|_| rng.next())
        .collect()
}

// ---- the f64 definition, written from the model's description and nothing of the engine's ----

struct Definition<'a> {
    tensors: &'a Tensors,
    shape: WhisperShape,
}

impl Definition<'_> {
    fn v(&self, name: &str) -> Vec<f64> {
        self.tensors.values(name)
    }

    /// `y[i][o] = sum_c W[o][c] x[i][c] + b[o]` for a matrix stored `[columns, rows]`.
    fn linear(&self, prefix: &str, x: &[Vec<f64>], bias: bool) -> Vec<Vec<f64>> {
        let w = self.v(&format!("{prefix}.weight"));
        let columns = x[0].len();
        let rows = w.len() / columns;
        let b = if bias {
            self.v(&format!("{prefix}.bias"))
        } else {
            vec![0.0; rows]
        };
        x.iter()
            .map(|row| {
                (0..rows)
                    .map(|o| {
                        (0..columns)
                            .map(|c| w[o * columns + c] * row[c])
                            .sum::<f64>()
                            + b[o]
                    })
                    .collect()
            })
            .collect()
    }

    fn norm(&self, prefix: &str, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let (w, b) = (
            self.v(&format!("{prefix}.weight")),
            self.v(&format!("{prefix}.bias")),
        );
        x.iter()
            .map(|row| {
                let n = row.len() as f64;
                let mean = row.iter().sum::<f64>() / n;
                let var = row.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
                row.iter()
                    .enumerate()
                    .map(|(i, x)| (x - mean) / (var + 1e-5).sqrt() * w[i] + b[i])
                    .collect()
            })
            .collect()
    }

    fn gelu(x: f64) -> f64 {
        0.5 * x * (1.0 + erf(x / 2.0_f64.sqrt()))
    }

    /// Multi-head attention of `q` over `k`, `v`, query `i` seeing keys `0..visible(i)`.
    fn attend(
        q: &[Vec<f64>],
        k: &[Vec<f64>],
        v: &[Vec<f64>],
        heads: usize,
        visible: impl Fn(usize) -> usize,
    ) -> Vec<Vec<f64>> {
        let width = q[0].len() / heads;
        q.iter()
            .enumerate()
            .map(|(i, query)| {
                let mut out = vec![0.0; query.len()];
                for h in 0..heads {
                    let range = h * width..(h + 1) * width;
                    let scores: Vec<f64> = (0..visible(i))
                        .map(|j| {
                            range.clone().map(|e| query[e] * k[j][e]).sum::<f64>()
                                / (width as f64).sqrt()
                        })
                        .collect();
                    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                    let total: f64 = exps.iter().sum();
                    for e in range.clone() {
                        out[e] = exps
                            .iter()
                            .enumerate()
                            .map(|(j, p)| p * v[j][e])
                            .sum::<f64>()
                            / total;
                    }
                }
                out
            })
            .collect()
    }

    fn add(a: &mut [Vec<f64>], b: &[Vec<f64>]) {
        for (x, y) in a.iter_mut().zip(b) {
            for (p, q) in x.iter_mut().zip(y) {
                *p += q;
            }
        }
    }

    fn encoder(&self, mel: &[f32]) -> Vec<Vec<f64>> {
        let s = &self.shape;
        let frames = s.frames();
        let conv = |input: &dyn Fn(usize, usize) -> f64,
                    channels: usize,
                    outputs: usize,
                    stride: usize,
                    prefix: &str|
         -> Vec<Vec<f64>> {
            let w = self.v(&format!("{prefix}.weight"));
            let b = self.v(&format!("{prefix}.bias"));
            let d = b.len();
            (0..outputs)
                .map(|t| {
                    (0..d)
                        .map(|o| {
                            let mut sum = b[o];
                            for c in 0..channels {
                                for k in 0..3 {
                                    let at = (stride * t + k) as isize - 1;
                                    if at >= 0 && (at as usize) < frames {
                                        sum +=
                                            w[(o * channels + c) * 3 + k] * input(c, at as usize);
                                    }
                                }
                            }
                            Self::gelu(sum)
                        })
                        .collect()
                })
                .collect()
        };
        let h1 = conv(
            &|c, t| f64::from(mel[c * frames + t]),
            s.mel_bins,
            frames,
            1,
            "encoder.conv1",
        );
        let mut x = conv(
            &|c, t| h1[t][c],
            s.audio_state,
            s.audio_context,
            2,
            "encoder.conv2",
        );
        let positions = self.v("encoder.positional_embedding");
        for (t, row) in x.iter_mut().enumerate() {
            for (c, value) in row.iter_mut().enumerate() {
                *value += positions[t * s.audio_state + c];
            }
        }
        for layer in 0..s.audio_layers {
            let p = format!("encoder.blocks.{layer}");
            let h = self.norm(&format!("{p}.attn_ln"), &x);
            let q = self.linear(&format!("{p}.attn.query"), &h, true);
            let k = self.linear(&format!("{p}.attn.key"), &h, false);
            let v = self.linear(&format!("{p}.attn.value"), &h, true);
            let a = Self::attend(&q, &k, &v, s.audio_heads, |_| s.audio_context);
            Self::add(&mut x, &self.linear(&format!("{p}.attn.out"), &a, true));
            let h = self.norm(&format!("{p}.mlp_ln"), &x);
            let mut up = self.linear(&format!("{p}.mlp.0"), &h, true);
            up.iter_mut().flatten().for_each(|x| *x = Self::gelu(*x));
            Self::add(&mut x, &self.linear(&format!("{p}.mlp.2"), &up, true));
        }
        self.norm("encoder.ln_post", &x)
    }

    /// The decoder's logits of every token of `tokens` from position zero, the caches rounded to
    /// half precision as the engine stores them (that rounding is part of the engine's definition).
    fn decoder(&self, encoded: &[Vec<f64>], tokens: &[u32]) -> Vec<Vec<f64>> {
        let s = &self.shape;
        let half = |rows: Vec<Vec<f64>>| -> Vec<Vec<f64>> {
            rows.into_iter()
                .map(|r| {
                    r.into_iter()
                        .map(|x| f64::from(f16_value(f16_bits(x as f32))))
                        .collect()
                })
                .collect()
        };
        let t = s.text_state;
        let embedding = self.v("decoder.token_embedding.weight");
        let positions = self.v("decoder.positional_embedding");
        let mut x: Vec<Vec<f64>> = tokens
            .iter()
            .enumerate()
            .map(|(i, token)| {
                (0..t)
                    .map(|e| embedding[*token as usize * t + e] + positions[i * t + e])
                    .collect()
            })
            .collect();
        for layer in 0..s.text_layers {
            let p = format!("decoder.blocks.{layer}");
            let h = self.norm(&format!("{p}.attn_ln"), &x);
            let q = self.linear(&format!("{p}.attn.query"), &h, true);
            let k = half(self.linear(&format!("{p}.attn.key"), &h, false));
            let v = half(self.linear(&format!("{p}.attn.value"), &h, true));
            let a = Self::attend(&q, &k, &v, s.text_heads, |i| i + 1);
            Self::add(&mut x, &self.linear(&format!("{p}.attn.out"), &a, true));
            let h = self.norm(&format!("{p}.cross_attn_ln"), &x);
            let q = self.linear(&format!("{p}.cross_attn.query"), &h, true);
            let k = half(self.linear(&format!("{p}.cross_attn.key"), encoded, false));
            let v = half(self.linear(&format!("{p}.cross_attn.value"), encoded, true));
            let a = Self::attend(&q, &k, &v, s.text_heads, |_| s.audio_context);
            Self::add(
                &mut x,
                &self.linear(&format!("{p}.cross_attn.out"), &a, true),
            );
            let h = self.norm(&format!("{p}.mlp_ln"), &x);
            let mut up = self.linear(&format!("{p}.mlp.0"), &h, true);
            up.iter_mut().flatten().for_each(|x| *x = Self::gelu(*x));
            Self::add(&mut x, &self.linear(&format!("{p}.mlp.2"), &up, true));
        }
        let x = self.norm("decoder.ln", &x);
        x.iter()
            .map(|row| {
                (0..s.vocabulary)
                    .map(|v| (0..t).map(|e| embedding[v * t + e] * row[e]).sum())
                    .collect()
            })
            .collect()
    }
}

fn worst(engine: &[f32], definition: &[f64]) -> f64 {
    engine
        .iter()
        .zip(definition)
        .map(|(a, b)| (f64::from(*a) - b).abs())
        .fold(0.0, f64::max)
}

fn bits(rows: &[Vec<f32>]) -> Vec<Vec<u32>> {
    rows.iter()
        .map(|r| r.iter().map(|x| x.to_bits()).collect())
        .collect()
}

#[test]
fn erf_agrees_with_the_published_values() {
    // Python 3.14 `math.erf` (the C library's), each to the last printed digit
    for (x, expected) in [
        (0.0, 0.0),
        (0.1, 0.112_462_916_018_284_9),
        (0.5, 0.520_499_877_813_046_5),
        (1.0, 0.842_700_792_949_714_9),
        (2.0, 0.995_322_265_018_952_7),
        (2.499, 0.999_590_864_244_255_4),
        (2.5, 0.999_593_047_982_555),
        (3.0, 0.999_977_909_503_001_4),
        (4.0, 0.999_999_984_582_742_1),
        (5.9, 0.999_999_999_999_999_9),
        (7.0, 1.0),
    ] {
        for sign in [1.0, -1.0] {
            let got = erf(sign * x);
            assert!(
                (got - sign * expected).abs() < 1e-13,
                "erf({}) = {got}, not {}",
                sign * x,
                sign * expected
            );
        }
    }
    // the exact GELU at a few points, against the f64 formula rounded once
    for x in [-3.0_f32, -0.5, 0.0, 0.25, 1.0, 4.0] {
        let expected = (0.5 * f64::from(x) * (1.0 + erf(f64::from(x) / 2.0_f64.sqrt()))) as f32;
        assert_eq!(gelu(x).to_bits(), expected.to_bits());
    }
}

/// **The encoder and the decoder against the f64 definition** on a seeded small model: the
/// encoder output, then every logits row of a six-token prompt.
#[test]
fn the_engine_computes_the_f64_definition() {
    let tensors = seeded_tensors(&SMALL, 7);
    let model = small_model(&tensors);
    let definition = Definition {
        tensors: &tensors,
        shape: SMALL,
    };
    let mel = seeded_window(&SMALL, 11);
    let encoded = model.encode(&mel).expect("encode");
    let reference = definition.encoder(&mel);
    let flat: Vec<f64> = reference.iter().flatten().copied().collect();
    let gap = worst(&encoded, &flat);
    assert!(gap < 2e-5, "the encoder is {gap} from the definition");

    let tokens = [3_u32, 17, 0, 39, 22, 5];
    let mut seat = model.seat(SMALL.text_context).expect("a seat");
    assert_eq!(model.encode_features(&mut seat, 16, 12, &mel), Ok(6));
    let rows = model
        .step(&mut seat, &tokens, 0, &[0, 1, 2, 3, 4, 5])
        .expect("the prompt");
    let expected = definition.decoder(&reference, &tokens);
    for (row, want) in rows.iter().zip(&expected) {
        let gap = worst(row, want);
        assert!(gap < 1e-3, "a logits row is {gap} from the definition");
    }
    assert_eq!(seat.positions(), 6);
}

/// **Rows of one call are the single steps' bits, and a chunked prompt is the whole one's.**
#[test]
fn rows_batches_and_chunks_answer_the_same_bits() {
    let tensors = seeded_tensors(&SMALL, 3);
    let model = small_model(&tensors);
    let mel = seeded_window(&SMALL, 5);
    let tokens = [1_u32, 2, 30, 4, 11, 9, 8];
    let encoded_seat = || {
        let mut seat = model.seat(SMALL.text_context).expect("a seat");
        model
            .encode_features(&mut seat, 16, 12, &mel)
            .expect("encode");
        seat
    };
    let all: Vec<usize> = (0..tokens.len()).collect();
    let mut whole = encoded_seat();
    let batched = model.step(&mut whole, &tokens, 0, &all).expect("whole");

    let mut single = encoded_seat();
    let mut one_by_one = Vec::new();
    for (position, token) in tokens.iter().enumerate() {
        one_by_one.extend(
            model
                .step(&mut single, &[*token], position, &[0])
                .expect("a step"),
        );
    }
    assert_eq!(bits(&batched), bits(&one_by_one));

    let mut chunked = encoded_seat();
    let mut rows = model
        .step(&mut chunked, &tokens[..3], 0, &[0, 1, 2])
        .expect("chunk 1");
    rows.extend(
        model
            .step(&mut chunked, &tokens[3..], 3, &[0, 1, 2, 3])
            .expect("chunk 2"),
    );
    assert_eq!(bits(&batched), bits(&rows));

    // asking for fewer rows does not change the ones asked for
    let mut last_only = encoded_seat();
    let row = model
        .step(&mut last_only, &tokens, 0, &[6])
        .expect("last row");
    assert_eq!(bits(&row)[0], bits(&batched)[6]);

    // a rewind and a replay answer the same rows again
    whole.truncate(4).expect("rewind");
    let again = model
        .step(&mut whole, &tokens[4..], 4, &[0, 1, 2])
        .expect("replay");
    assert_eq!(bits(&again), bits(&batched)[4..].to_vec());
}

/// **A window's cross region is a function of its frames alone**: a seat that held another window
/// first answers the fresh seat's bits.
#[test]
fn a_window_does_not_depend_on_the_one_before() {
    let tensors = seeded_tensors(&SMALL, 21);
    let model = small_model(&tensors);
    let (first, second) = (seeded_window(&SMALL, 1), seeded_window(&SMALL, 2));
    let tokens = [5_u32, 6, 7];
    let mut reused = model.seat(SMALL.text_context).expect("a seat");
    model
        .encode_features(&mut reused, 16, 12, &first)
        .expect("first window");
    let before = model
        .step(&mut reused, &tokens, 0, &[2])
        .expect("first window's step");
    model.drop_cross(&mut reused);
    assert_eq!((reused.cross_positions(), reused.positions()), (0, 0));
    model
        .encode_features(&mut reused, 16, 12, &second)
        .expect("second window");
    let after = model
        .step(&mut reused, &tokens, 0, &[2])
        .expect("second window's step");

    let mut fresh = model.seat(SMALL.text_context).expect("a seat");
    model
        .encode_features(&mut fresh, 16, 12, &second)
        .expect("fresh");
    let expected = model
        .step(&mut fresh, &tokens, 0, &[2])
        .expect("fresh step");
    assert_eq!(bits(&after), bits(&expected));
    assert_ne!(bits(&before), bits(&after), "two windows answer two rows");
}

/// **Every rule refuses before any work**, and a refused call leaves the seat as it was.
#[test]
fn the_words_refuse_what_the_seat_cannot_hold() {
    let tensors = seeded_tensors(&SMALL, 9);
    let model = small_model(&tensors);
    let mel = seeded_window(&SMALL, 4);
    let mut seat = model.seat(8).expect("a seat");
    // the decoder needs a cross region
    assert!(matches!(
        model.step(&mut seat, &[1], 0, &[0]),
        Err(WhisperRefusal::Invalid(_))
    ));
    // a window of another shape, length or value
    assert!(matches!(
        model.encode_features(&mut seat, 15, 12, &mel),
        Err(WhisperRefusal::Invalid(_))
    ));
    assert!(matches!(
        model.encode_features(&mut seat, 16, 11, &mel),
        Err(WhisperRefusal::Invalid(_))
    ));
    assert!(matches!(
        model.encode_features(&mut seat, 16, 12, &mel[1..]),
        Err(WhisperRefusal::Invalid(_))
    ));
    let mut poisoned = mel.clone();
    poisoned[7] = f32::NAN;
    assert!(matches!(
        model.encode_features(&mut seat, 16, 12, &poisoned),
        Err(WhisperRefusal::Invalid(_))
    ));
    assert_eq!(seat.cross_positions(), 0);
    // a region, then a second encode is BUSY, and so is one over decoder positions
    assert_eq!(model.encode_features(&mut seat, 16, 12, &mel), Ok(6));
    assert!(matches!(
        model.encode_features(&mut seat, 16, 12, &mel),
        Err(WhisperRefusal::Busy(_))
    ));
    model.step(&mut seat, &[1, 2], 0, &[1]).expect("two tokens");
    // steps that do not continue the seat, past its capacity, outside the vocabulary or the rows
    assert!(matches!(
        model.step(&mut seat, &[1], 0, &[0]),
        Err(WhisperRefusal::Invalid(_))
    ));
    assert!(matches!(
        model.step(&mut seat, &[1; 7], 2, &[0]),
        Err(WhisperRefusal::Invalid(_))
    ));
    assert!(matches!(
        model.step(&mut seat, &[40], 2, &[0]),
        Err(WhisperRefusal::Invalid(_))
    ));
    assert!(matches!(
        model.step(&mut seat, &[1], 2, &[1]),
        Err(WhisperRefusal::Invalid(_))
    ));
    assert!(matches!(
        model.step(&mut seat, &[], 2, &[]),
        Err(WhisperRefusal::Invalid(_))
    ));
    assert_eq!(seat.positions(), 2);
    assert!(matches!(seat.truncate(3), Err(WhisperRefusal::Invalid(_))));
    // a seat beyond the decoder's context
    assert!(model.seat(SMALL.text_context + 1).is_err());
    assert!(model.seat(0).is_err());
}

/// **The model refuses tensors that are not its shape**: a missing tensor, other dimensions, an
/// `f32` matrix, a short payload, a non-finite value, and a shape the kernels do not compute.
#[test]
fn a_source_that_is_not_the_shape_is_refused() {
    let good = seeded_tensors(&SMALL, 1);
    let refuse = |edit: &dyn Fn(&mut Tensors)| {
        let mut tensors = seeded_tensors(&SMALL, 1);
        edit(&mut tensors);
        WhisperModel::from_tensors(SMALL, &|name: &str| tensors.view(name)).expect_err("refused")
    };
    let _ = small_model(&good);
    refuse(&|t| {
        t.0.remove("decoder.blocks.1.cross_attn.value.bias");
    });
    refuse(&|t| {
        t.0.get_mut("encoder.conv1.weight").expect("conv1").0 = vec![3, 15, 32];
    });
    refuse(&|t| {
        let entry =
            t.0.get_mut("decoder.blocks.0.attn.query.weight")
                .expect("query");
        entry.1 = WhisperStorage::F32;
    });
    refuse(&|t| {
        t.0.get_mut("decoder.ln.bias").expect("ln").2.pop();
    });
    refuse(&|t| {
        let bytes = &mut t.0.get_mut("encoder.ln_post.weight").expect("ln_post").2;
        bytes[..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
    });
    refuse(&|t| {
        let bytes = &mut t.0.get_mut("encoder.blocks.0.mlp.0.weight").expect("fc1").2;
        bytes[..2].copy_from_slice(&0x7e00_u16.to_le_bytes());
    });
    let odd = WhisperShape {
        audio_heads: 3,
        ..SMALL
    };
    assert!(WhisperModel::from_tensors(odd, &|name: &str| good.view(name)).is_err());
}

/// **The region's bytes are the ADR's figure for base** (`1500 x 6 x 2 x 512 x 2`), and a small
/// model's are its own.
#[test]
fn the_cross_region_is_counted_as_the_adr_states() {
    let base = WhisperShape {
        vocabulary: 51_865,
        audio_context: 1_500,
        audio_state: 512,
        audio_heads: 8,
        audio_layers: 6,
        text_context: 448,
        text_state: 512,
        text_heads: 8,
        text_layers: 6,
        mel_bins: 80,
    };
    assert_eq!(base.cross_region_bytes(), 18_432_000);
    assert_eq!(base.self_cache_bytes(448), 5_505_024);
    assert_eq!(base.frames(), 3_000);
    let tensors = seeded_tensors(&SMALL, 2);
    let model = small_model(&tensors);
    assert_eq!(
        model.cross_region(),
        CrossRegionFacts {
            needs_cross: true,
            bins: 16,
            frames: 12,
            cross_positions: 6,
            bytes: 6 * 2 * 2 * 32 * 2
        }
    );
}

/// **The model read from a resident image is the model read from its named tensors**: the small
/// seeded model's tensors become a `whisper-encoder-decoder` artifact (slice 1's builder), the image
/// is each payload at its destination, and the two models answer the same bits.
#[test]
fn a_resident_image_is_the_named_tensors_model() {
    use tenta_execution_artifact::{
        SpeechMetadata, WEIGHT_FORM_FP16, WhisperSourceSpan, whisper_resident_metadata,
    };
    let mut tensors = seeded_tensors(&SMALL, 13);
    let mel: Vec<u8> = (0..201 * SMALL.mel_bins)
        .flat_map(|i| (i as f32 * 1e-3).to_le_bytes())
        .collect();
    tensors.0.insert(
        "mel_filters".to_owned(),
        (vec![201, SMALL.mel_bins], WhisperStorage::F32, mel),
    );
    // the "file": every payload back to back
    let mut file = Vec::new();
    let mut spans = Vec::new();
    let mut names: Vec<&String> = tensors.0.keys().collect();
    names.sort();
    for name in names {
        let (dimensions, storage, bytes) = &tensors.0[name];
        spans.push(WhisperSourceSpan {
            name: name.clone(),
            offset: file.len() as u64,
            length: bytes.len() as u64,
            dimensions: dimensions.iter().map(|d| *d as u64).collect(),
            encoding: if *storage == WhisperStorage::F32 {
                0
            } else {
                2
            },
            content_hash: tenta_core_types::ContentHash::new(
                tenta_core_types::SchemaId::of_source("tentaforge-model-source").expect("schema"),
                [9; 32],
            ),
        });
        file.extend_from_slice(bytes);
    }
    let width = |v: usize| v as u32;
    let speech = SpeechMetadata {
        mel_bins: width(SMALL.mel_bins),
        audio_context: width(SMALL.audio_context),
        audio_state: width(SMALL.audio_state),
        audio_heads: width(SMALL.audio_heads),
        audio_layers: width(SMALL.audio_layers),
        text_context: width(SMALL.text_context),
        text_state: width(SMALL.text_state),
        text_heads: width(SMALL.text_heads),
        text_layers: width(SMALL.text_layers),
        vocabulary: width(SMALL.vocabulary),
        weight_form: WEIGHT_FORM_FP16,
        vocabulary_entries: Vec::new(),
    };
    let hash = |domain: &str| {
        tenta_core_types::ContentHash::new(
            tenta_core_types::SchemaId::of_source(domain).expect("schema"),
            [4; 32],
        )
    };
    let metadata = whisper_resident_metadata(
        speech,
        hash("model-snapshot"),
        &hash("whisper-ggml-artifact"),
        &spans,
    )
    .expect("the metadata");
    let (weight_length, constants_end) =
        tenta_execution_artifact::whisper_layout(&metadata).expect("the layout");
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
    let resident = WhisperModel::from_resident(
        &metadata,
        &std::sync::Arc::new(weights.clone()),
        &constants,
        crate::encoder_int::Compute::Exact,
    )
    .expect("resident");
    let named = small_model(&tensors);
    let mel_window = seeded_window(&SMALL, 3);
    assert_eq!(
        resident
            .encode(&mel_window)
            .expect("encode")
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        named
            .encode(&mel_window)
            .expect("encode")
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
    let mut a = resident.seat(8).expect("seat");
    let mut b = named.seat(8).expect("seat");
    resident
        .encode_features(&mut a, 16, 12, &mel_window)
        .expect("encode");
    named
        .encode_features(&mut b, 16, 12, &mel_window)
        .expect("encode");
    let tokens = [2_u32, 9, 33];
    assert_eq!(
        bits(&resident.step(&mut a, &tokens, 0, &[0, 1, 2]).expect("step")),
        bits(&named.step(&mut b, &tokens, 0, &[0, 1, 2]).expect("step"))
    );
    // an image of another span or a short one is refused
    assert!(
        WhisperModel::from_resident(
            &metadata,
            &std::sync::Arc::new(weights[..weights.len() - 2].to_vec()),
            &constants,
            crate::encoder_int::Compute::Exact,
        )
        .is_err()
    );
}

/// **A seat another model made is refused, never indexed past**: same layer count, another width,
/// window or capacity.
#[test]
fn a_seat_of_another_model_is_refused() {
    let tensors = seeded_tensors(&SMALL, 5);
    let model = small_model(&tensors);
    let mel = seeded_window(&SMALL, 6);
    for other in [
        WhisperShape {
            text_context: 32,
            ..SMALL
        },
        WhisperShape {
            audio_context: 8,
            ..SMALL
        },
        WhisperShape {
            text_state: 48,
            text_heads: 3,
            ..SMALL
        },
    ] {
        let tensors = seeded_tensors(&other, 5);
        let foreign =
            WhisperModel::from_tensors(other, &|name: &str| tensors.view(name)).expect("model");
        let mut seat = foreign.seat(other.text_context).expect("a seat");
        assert!(matches!(
            model.encode_features(&mut seat, 16, 12, &mel),
            Err(WhisperRefusal::Invalid(_))
        ));
        let foreign_mel = seeded_window(&other, 6);
        foreign
            .encode_features(&mut seat, 16, other.frames(), &foreign_mel)
            .expect("its own");
        assert!(matches!(
            model.step(&mut seat, &[1], 0, &[0]),
            Err(WhisperRefusal::Invalid(_))
        ));
    }
    assert!(model.encode(&mel[1..]).is_err(), "a short window");
}

/// **The GELU's negative tail is `erfc`'s**, with no cancellation: at -6 and -9 it is the tiny
/// negative value, not zero or a tenth off.
#[test]
fn the_gelu_tail_is_exact() {
    // 0.5 x erfc(|x| / sqrt 2), Python 3.14 `math.erfc` (the C library's)
    for (x, expected) in [
        (-6.0_f32, -5.919_525_870_226_208e-9_f64),
        (-9.0, -1.015_729_565_358_458_1e-18),
    ] {
        let got = f64::from(gelu(x));
        assert!(
            ((got - expected) / expected).abs() < 1e-6,
            "gelu({x}) = {got}, not {expected}"
        );
    }
    assert_eq!(gelu(-40.0), -0.0);
}

/// Where one encoder query's attention goes on one thread (run by hand): 1,500 keys of width 64 per head, the scores, the softmax numerators and the weighted values, each timed over 400 queries.
#[test]
#[ignore = "timing, run by hand"]
fn attention_query_pieces() {
    use std::time::Instant;
    let (positions, width, queries) = (1500_usize, 64_usize, 400_usize);
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64 / (1_u64 << 53) as f64 * 2.0 - 1.0) as f32
    };
    let keys: Vec<f32> = (0..positions * width).map(|_| next()).collect();
    let values: Vec<f32> = (0..positions * width).map(|_| next()).collect();
    let query: Vec<f32> = (0..queries * width).map(|_| next()).collect();
    let isa = Isa::detect();
    struct Pieces<'a> {
        keys: &'a [f32],
        values: &'a [f32],
        query: &'a [f32],
        width: usize,
        positions: usize,
        queries: usize,
        out: &'a mut [f64; 4],
    }
    impl SimdKernel for Pieces<'_> {
        type Output = ();
        fn scalar(self) {
            self.run();
        }
        #[cfg(target_arch = "x86_64")]
        #[inline(always)]
        fn avx2(self, _token: Avx2) {
            self.run();
        }
    }
    impl Pieces<'_> {
        #[inline(always)]
        fn run(self) {
            use std::time::Instant;
            let scale = (self.width as f32).sqrt().recip();
            let mut scores = vec![0.0_f32; self.positions];
            let mut result = vec![0.0_f32; self.width];
            let (mut t_scores, mut t_soft, mut t_values) = (0.0, 0.0, 0.0);
            let mut sink = 0.0_f32;
            for q in 0..self.queries {
                let q = &self.query[q * self.width..(q + 1) * self.width];
                let started = Instant::now();
                scores_of(q, self.keys, self.width, scale, &mut scores);
                t_scores += started.elapsed().as_secs_f64();
                let started = Instant::now();
                let denominator = softmax_numerators(&mut scores);
                t_soft += started.elapsed().as_secs_f64();
                let started = Instant::now();
                weighted_values(&scores, self.values, self.width, &mut result);
                t_values += started.elapsed().as_secs_f64();
                sink += result[0] / denominator;
            }
            self.out[0] = t_scores;
            self.out[1] = t_soft;
            self.out[2] = t_values;
            self.out[3] = f64::from(sink);
        }
    }
    let mut out = [0.0_f64; 4];
    let started = Instant::now();
    isa.dispatch(Pieces {
        keys: &keys,
        values: &values,
        query: &query,
        width,
        positions,
        queries,
        out: &mut out,
    });
    let per = |seconds: f64| seconds / queries as f64 * 1e6;
    println!(
        "per query (1,500 keys): scores {:.1} us ({:.1} ns a key), softmax {:.1} us ({:.1} ns a key), values {:.1} us ({:.1} ns a key); total {:.1} us (checksum {})",
        per(out[0]),
        per(out[0]) * 1e3 / positions as f64,
        per(out[1]),
        per(out[1]) * 1e3 / positions as f64,
        per(out[2]),
        per(out[2]) * 1e3 / positions as f64,
        started.elapsed().as_secs_f64() / queries as f64 * 1e6,
        out[3]
    );
}

/// **The encoder's attention block is the plain loops, bit for bit** (permanent): a reference written as the original loops (`dot` per key, `softmax_numerators`, the accumulation over a slice) against `AttendBlock`
/// at the detected level and at the scalar body, for head widths 16, 32, 48 and 64 and context lengths that leave every remainder of four keys, query blocks that start mid-sequence.
///
/// **Mutation caught:** a key group that adds the chunks in another order, a lane tree that differs from `reduce`, a remainder key scored by another path, the 64-wide accumulators started from something other than zero or
/// adding the keys in another order.
#[test]
fn the_encoder_attention_block_is_the_plain_loops_bit_for_bit() {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64 / (1_u64 << 53) as f64 * 4.0 - 2.0) as f32
    };
    for width in [16_usize, 32, 48, 64] {
        for context in [1_usize, 2, 3, 4, 5, 7, 8, 13, 64, 67] {
            let heads = 2;
            let stride = heads * width;
            let query: Vec<f32> = (0..context * stride).map(|_| next()).collect();
            let keys: Vec<f32> = (0..context * width).map(|_| next()).collect();
            let values: Vec<f32> = (0..context * width).map(|_| next()).collect();
            let (first, count) = (context / 3, context - context / 3);
            let reference = |head: usize| -> Vec<u32> {
                let scale = (width as f32).sqrt().recip();
                let mut out = Vec::new();
                for position in first..first + count {
                    let at = position * stride + head * width;
                    let q = &query[at..at + width];
                    let mut scores: Vec<f32> = keys
                        .chunks_exact(width)
                        .map(|key| dot(q, key) * scale)
                        .collect();
                    let denominator = softmax_numerators(&mut scores);
                    let mut result = vec![0.0_f32; width];
                    for (score, value) in scores.iter().zip(values.chunks_exact(width)) {
                        for (to, v) in result.iter_mut().zip(value) {
                            *to += score * v;
                        }
                    }
                    out.extend(result.iter().map(|v| (v / denominator).to_bits()));
                }
                out
            };
            for head in 0..heads {
                let wanted = reference(head);
                for portable in [false, true] {
                    let cells: Vec<AtomicU32> =
                        (0..context * stride).map(|_| AtomicU32::new(0)).collect();
                    let block = AttendBlock {
                        query: &query,
                        keys: &keys,
                        values: &values,
                        stride,
                        offset: head * width,
                        width,
                        first,
                        count,
                        context,
                        out: &cells,
                    };
                    if portable {
                        block.scalar();
                    } else {
                        Isa::detect().dispatch(block);
                    }
                    let mut got = Vec::new();
                    for position in first..first + count {
                        let at = position * stride + head * width;
                        got.extend(
                            cells[at..at + width]
                                .iter()
                                .map(|c| c.load(Ordering::Relaxed)),
                        );
                    }
                    assert_eq!(
                        got, wanted,
                        "width {width}, context {context}, head {head}, portable {portable}"
                    );
                }
            }
        }
    }
}

/// **LayerNorm over the pool is LayerNorm row by row, bit for bit** (permanent): 1, 63, 64, 65, 200 and 1,500 rows, so both sides of the pool threshold and a ragged last task.
///
/// **Mutation caught:** a task that writes another task's rows, an off-by-one in the task's last row, a row normalised with the statistics of a neighbour.
#[test]
fn layer_norm_over_the_pool_is_row_by_row_layer_norm() {
    let width = 96;
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64 / (1_u64 << 53) as f64 * 6.0 - 3.0) as f32
    };
    let norm = Norm {
        weight: (0..width).map(|_| next()).collect(),
        bias: (0..width).map(|_| next()).collect(),
    };
    for rows in [1_usize, 63, 64, 65, 200, 1500] {
        let input: Vec<f32> = (0..rows * width).map(|_| next()).collect();
        let mut wanted = vec![0.0_f32; rows * width];
        for (from, to) in input
            .chunks_exact(width)
            .zip(wanted.chunks_exact_mut(width))
        {
            layer_norm(from, &norm, to);
        }
        let mut got = vec![0.0_f32; rows * width];
        layer_norm_rows(&input, &norm, width, &mut got);
        assert!(
            wanted
                .iter()
                .zip(&got)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{rows} rows"
        );
    }
}

// ---- the real base model, by hand ------------------------------------------------------------

mod real {
    use super::*;
    use std::path::PathBuf;
    use tenta_model_formats::{
        WhisperGgmlConstruction, WhisperGgmlInput, WhisperGgmlLimits, WhisperGgmlOutcome,
    };

    fn ggml_path() -> PathBuf {
        std::env::var_os("TF_WHISPER_GGML").map_or_else(
            || {
                PathBuf::from(tenta_test_models::path(
                    "whisper-readiness-20261008/ggerganov__whisper.cpp/ggml-base.bin",
                ))
            },
            PathBuf::from,
        )
    }

    fn evidence(relative: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../evidence")
            .join(relative)
    }

    /// A `.gz` file's one member, inflated (no dependency of the shipped crate: `miniz_oxide` is the
    /// workspace's pinned inflater, a development edge here).
    fn gunzip(path: &std::path::Path) -> Vec<u8> {
        let bytes = std::fs::read(path).expect("the gzip file");
        assert_eq!(&bytes[..3], &[0x1f, 0x8b, 8], "a gzip member");
        let flags = bytes[3];
        let mut at = 10;
        if flags & 4 != 0 {
            at += 2 + usize::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]));
        }
        for flag in [8, 16] {
            if flags & flag != 0 {
                at += bytes[at..]
                    .iter()
                    .position(|b| *b == 0)
                    .expect("a terminated field")
                    + 1;
            }
        }
        if flags & 2 != 0 {
            at += 2;
        }
        miniz_oxide::inflate::decompress_to_vec(&bytes[at..bytes.len() - 8]).expect("inflated")
    }

    fn f32s(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect()
    }

    pub(super) struct Loaded {
        pub model: WhisperModel,
        pub vocabulary: Vec<Vec<u8>>,
    }

    /// The pinned base GGML file through TF-P02-090's original reader: the reader admits the whole
    /// file (framing, digests, hyperparameters) and the engine reads the payloads at the spans it
    /// retained.
    pub(super) fn load() -> Loaded {
        load_with(crate::encoder_int::Compute::Exact)
    }

    /// [`load`] with the encoder in `compute` (the integer product quantises the encoder's layers at the load).
    pub(super) fn load_with(compute: crate::encoder_int::Compute) -> Loaded {
        let path = ggml_path();
        let mut construction = WhisperGgmlConstruction::<std::fs::File>::holding(
            WhisperGgmlInput::Path { path: path.clone() },
            WhisperGgmlLimits::default(),
        );
        construction.read().expect("the reader completes");
        let WhisperGgmlOutcome::Ready(ready) = construction.into_ready() else {
            panic!("the reader did not complete");
        };
        // **The one load path's artifact** (slice 1): the host's builder names, places and
        // finalizes the sources, and the resident image is the file's payloads at their
        // destinations, written as a backend's upload writes them.
        let binding = tenta_execution_artifact::BindingSchemaExpectation {
            id: "decode-v1".to_owned(),
            version: 1,
            hash: tenta_core_types::ContentHash::new(
                tenta_core_types::SchemaId::new("binding-schema", 1).expect("schema"),
                [3; 32],
            ),
        };
        let mut file = std::fs::File::open(&path).expect("the file");
        let artifact =
            tenta_serving::whisper_artifact::whisper_artifact(ready.source(), &mut file, &binding)
                .expect("the artifact");
        let bytes = std::fs::read(&path).expect("the file");
        let spans = &artifact.manifest.spans;
        let mut weights = vec![0_u8; spans[0].length as usize];
        let mut constants = vec![0_u8; spans[1].length as usize];
        for source in &artifact.metadata.sources {
            let from = source.source_byte_offset as usize;
            let payload = &bytes[from..from + source.source_byte_length as usize];
            let to = source.destination_offset as usize;
            let span = if source.destination_span == 0 {
                &mut weights
            } else {
                &mut constants
            };
            span[to..to + payload.len()].copy_from_slice(payload);
        }
        let model = WhisperModel::from_resident(
            &artifact.metadata,
            &std::sync::Arc::new(weights),
            &constants,
            compute,
        )
        .expect("the base model");
        Loaded {
            model,
            vocabulary: artifact
                .metadata
                .speech
                .as_ref()
                .expect("speech block")
                .vocabulary_entries
                .clone(),
        }
    }

    /// **The encoder on the HF processor's JFK log-mel against the HF F32 encoder output** (the
    /// retained TF-P02-081 oracle). The HF model's weights are F32 and these are the GGML file's
    /// half precision, so the figure is the half-precision weights' distance, stated, not a bit
    /// claim (measured 2026-10-27: relative rms 1.1e-5, worst element 0.0052 of an rms of 1.46).
    #[test]
    #[ignore = "reads the 148 MB Whisper base GGML file (seconds)"]
    fn the_base_encoder_agrees_with_the_hf_oracle() {
        let loaded = load();
        let mel = f32s(&gunzip(&evidence(
            "TF-P02-081/hf-reference-readiness-20261008/jfk-11s-logmel-f32le.bin.gz",
        )));
        let hf = f32s(&gunzip(&evidence(
            "TF-P02-081/hf-reference-readiness-20261008/jfk-encoder-f32le.bin.gz",
        )));
        assert_eq!((mel.len(), hf.len()), (80 * 3000, 1500 * 512));
        let started = std::time::Instant::now();
        let encoded = loaded.model.encode(&mel).expect("encode");
        let seconds = started.elapsed().as_secs_f64();
        let compare = |label: &str, oracle: &[f32]| -> (f64, f64) {
            let worst = encoded
                .iter()
                .zip(oracle)
                .map(|(a, b)| f64::from((a - b).abs()))
                .fold(0.0, f64::max);
            let rms_diff = (encoded
                .iter()
                .zip(oracle)
                .map(|(a, b)| f64::from(a - b).powi(2))
                .sum::<f64>()
                / oracle.len() as f64)
                .sqrt();
            let rms = (oracle.iter().map(|b| f64::from(*b).powi(2)).sum::<f64>()
                / oracle.len() as f64)
                .sqrt();
            println!(
                "encoder vs {label}: worst |diff| {worst:.6}, rms diff {rms_diff:.6}, oracle rms {rms:.6}, relative rms {:.3e}",
                rms_diff / rms
            );
            (worst, rms_diff / rms)
        };
        println!("encoder of one window: {seconds:.3} s");
        let (_, relative) = compare("HF F32", &hf);
        assert!(
            relative < 1e-4,
            "the encoder is {relative} (relative rms) from the HF oracle"
        );
    }

    /// The host's text side over the GGML file's byte vocabulary, with zlib for the compression ratio.
    pub(super) struct ByteText<'a>(pub &'a [Vec<u8>]);

    impl tenta_whisper::transcribe::TextCodec for ByteText<'_> {
        fn decode(&self, tokens: &[u32]) -> String {
            let bytes: Vec<u8> = tokens
                .iter()
                .filter_map(|t| self.0.get(*t as usize))
                .flatten()
                .copied()
                .collect();
            String::from_utf8_lossy(&bytes).into_owned()
        }

        fn compressed_len(&self, bytes: &[u8]) -> usize {
            miniz_oxide::deflate::compress_to_vec_zlib(bytes, 6).len()
        }
    }

    /// The engine as the host loop's backend: one seat, the encoder into its cross region, the
    /// decoder fed through the prompt and step words.
    pub(super) struct EngineBackend<'a> {
        pub model: &'a WhisperModel,
        pub seat: WhisperSeat,
        pub encode_seconds: f64,
        pub decode_seconds: f64,
        pub steps: usize,
    }

    impl tenta_whisper::transcribe::SpeechBackend for EngineBackend<'_> {
        type Error = WhisperRefusal;

        fn encode(&mut self, mel: &[f32]) -> Result<(), WhisperRefusal> {
            let started = std::time::Instant::now();
            self.model.drop_cross(&mut self.seat);
            let s = self.model.shape();
            self.model
                .encode_features(&mut self.seat, s.mel_bins, s.frames(), mel)?;
            self.encode_seconds += started.elapsed().as_secs_f64();
            Ok(())
        }

        fn reset_decoder(&mut self) -> Result<(), WhisperRefusal> {
            self.seat.truncate(0)
        }

        fn feed(
            &mut self,
            tokens: &[u32],
            rows: &[usize],
        ) -> Result<Vec<Vec<f32>>, WhisperRefusal> {
            let started = std::time::Instant::now();
            let at = self.seat.positions();
            let answer = self.model.step(&mut self.seat, tokens, at, rows);
            self.decode_seconds += started.elapsed().as_secs_f64();
            self.steps += 1;
            answer
        }
    }

    /// **The 8-bit encoder against the exact encoder and the HF oracle** (run by hand, owner decision of 2026-11-06): the same JFK log-mel through the exact and the integer encoder; the
    /// cosine and the relative rms of each against the HF F32 output, and of the integer one against the exact one. The integer encoder is a different, stated approximation, not a bit claim.
    #[test]
    #[ignore = "reads the 148 MB Whisper base GGML file (seconds)"]
    fn the_integer_encoder_against_the_exact_encoder_and_the_hf_oracle() {
        let mel = f32s(&gunzip(&evidence(
            "TF-P02-081/hf-reference-readiness-20261008/jfk-11s-logmel-f32le.bin.gz",
        )));
        let hf = f32s(&gunzip(&evidence(
            "TF-P02-081/hf-reference-readiness-20261008/jfk-encoder-f32le.bin.gz",
        )));
        let exact = load_with(crate::encoder_int::Compute::Exact)
            .model
            .encode(&mel)
            .expect("exact");
        let loaded = load_with(crate::encoder_int::Compute::Int);
        assert!(
            loaded.model.int_bytes() > 0,
            "the encoder's layers were quantised"
        );
        let int = loaded.model.encode(&mel).expect("integer");
        let measure = |a: &[f32], b: &[f32]| -> (f64, f64) {
            let (mut dot, mut na, mut nb, mut diff) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for (x, y) in a.iter().zip(b) {
                let (x, y) = (f64::from(*x), f64::from(*y));
                dot += x * y;
                na += x * x;
                nb += y * y;
                diff += (x - y) * (x - y);
            }
            (dot / (na.sqrt() * nb.sqrt()), (diff / nb).sqrt())
        };
        let (c_e, r_e) = measure(&exact, &hf);
        let (c_i, r_i) = measure(&int, &hf);
        let (c_x, r_x) = measure(&int, &exact);
        println!(
            "ORACLE exact vs HF: cosine {c_e:.6} rel-rms {r_e:.5} | integer vs HF: cosine {c_i:.6} rel-rms {r_i:.5} | integer vs exact: cosine {c_x:.6} rel-rms {r_x:.5} | int bytes {}",
            loaded.model.int_bytes()
        );
        assert!(c_i > 0.99, "the 8-bit encoder keeps the oracle's direction");
    }

    /// **The 8-bit encoder's rows are the same bits alone and in any call** (run by hand against the base file): the window encoded twice alone and twice at once on two threads, each
    /// the same bits (the participant counts and levels are held by the integer product's own tests).
    #[test]
    #[ignore = "reads the 148 MB Whisper base GGML file (seconds)"]
    fn the_integer_encoder_is_the_same_bits_alone_and_beside_another_window() {
        let mel = f32s(&gunzip(&evidence(
            "TF-P02-081/hf-reference-readiness-20261008/jfk-11s-logmel-f32le.bin.gz",
        )));
        let loaded = load_with(crate::encoder_int::Compute::Int);
        let m = &loaded.model;
        let alone = m.encode(&mel).expect("alone");
        let same = |what: &str, other: &[f32]| {
            assert!(
                alone
                    .iter()
                    .zip(other)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{what}: not the solo bits"
            );
        };
        let again = m.encode(&mel).expect("again");
        same("a second window alone", &again);
        let (a, b) = std::thread::scope(|scope| {
            let x = scope.spawn(|| m.encode(&mel).expect("a window"));
            let y = scope.spawn(|| m.encode(&mel).expect("a window"));
            (x.join().expect("thread"), y.join().expect("thread"))
        });
        same("two windows at once, first", &a);
        same("two windows at once, second", &b);
    }

    /// **Concurrent encoder windows** (run by hand): `TENTA_WHISPER_CLIENTS` windows (default 2) encoded at once on that many threads, the wall of the batch and each window's own time.
    #[test]
    #[ignore = "timing, reads the 148 MB Whisper base GGML file; run by hand"]
    fn concurrent_encoder_windows() {
        use std::time::Instant;
        for compute in [
            crate::encoder_int::Compute::Exact,
            crate::encoder_int::Compute::Int,
        ] {
            let loaded = load_with(compute);
            let mel = f32s(&gunzip(&evidence(
                "TF-P02-081/hf-reference-readiness-20261008/jfk-11s-logmel-f32le.bin.gz",
            )));
            let m = &loaded.model;
            m.encode(&mel).expect("warm-up");
            let clients: usize = std::env::var("TENTA_WHISPER_CLIENTS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2);
            let mut walls = Vec::new();
            let mut each = Vec::new();
            for _ in 0..3 {
                let started = Instant::now();
                let times: Vec<f64> = std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..clients)
                        .map(|_| {
                            scope.spawn(|| {
                                let at = Instant::now();
                                m.encode(&mel).expect("a window");
                                at.elapsed().as_secs_f64()
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("thread"))
                        .collect()
                });
                walls.push(started.elapsed().as_secs_f64());
                each.push(times.iter().sum::<f64>() / clients as f64);
            }
            walls.sort_by(f64::total_cmp);
            each.sort_by(f64::total_cmp);
            println!(
                "CONCURRENT {compute:?} {clients} windows: wall {:.0} ms (median of 3), a window {:.0} ms",
                walls[1] * 1e3,
                each[1] * 1e3
            );
        }
    }

    /// **Where one 30 s window and one decoder step spend their time** (run by hand, `TF_WHISPER_GGML` names the base file): the encoder's phases with the same calls as `encode`, summed
    /// over three runs after a warm-up, then twenty single-token decoder steps.
    #[test]
    #[ignore = "timing, reads the 148 MB Whisper base GGML file; run by hand"]
    fn the_base_encoder_and_decoder_phase_times() {
        use std::time::Instant;
        let loaded = load_with(if std::env::var_os("TENTA_WHISPER_PHASES_INT").is_some() {
            crate::encoder_int::Compute::Int
        } else {
            crate::encoder_int::Compute::Exact
        });
        let mel = f32s(&gunzip(&evidence(
            "TF-P02-081/hf-reference-readiness-20261008/jfk-11s-logmel-f32le.bin.gz",
        )));
        let m = &loaded.model;
        let s = &m.shape;
        let (bins, frames, d) = (s.mel_bins, s.frames(), s.audio_state);
        let positions = s.audio_context;
        m.encode(&mel).expect("warm-up");
        let names = [
            "im2col",
            "conv1",
            "gelu conv",
            "conv2",
            "layer_norm",
            "q k v",
            "attention",
            "out",
            "mlp up",
            "mlp gelu",
            "mlp down",
            "adds",
        ];
        let mut spent = [0.0_f64; 12];
        let runs = 3;
        for _ in 0..runs {
            let mut at = Instant::now();
            let mut lap = |slot: usize| {
                spent[slot] += at.elapsed().as_secs_f64();
                at = Instant::now();
            };
            let mut columns = vec![0.0_f32; frames * 3 * bins];
            for (t, row) in columns.chunks_exact_mut(3 * bins).enumerate() {
                for c in 0..bins {
                    for k in 0..3 {
                        let source = (t + k).checked_sub(1).filter(|i| *i < frames);
                        row[c * 3 + k] = source.map_or(0.0, |i| mel[c * frames + i]);
                    }
                }
            }
            lap(0);
            let mut hidden = m.enc_linear(&m.conv1, &columns, frames).expect("a layer");
            lap(1);
            m.gelu(&mut hidden);
            lap(2);
            let mut columns = vec![0.0_f32; positions * 3 * d];
            for (t, row) in columns.chunks_exact_mut(3 * d).enumerate() {
                for k in 0..3 {
                    let Some(source) = (2 * t + k).checked_sub(1).filter(|i| *i < frames) else {
                        continue;
                    };
                    for (c, value) in hidden[source * d..(source + 1) * d].iter().enumerate() {
                        row[c * 3 + k] = *value;
                    }
                }
            }
            lap(0);
            let mut state = m
                .enc_linear(&m.conv2, &columns, positions)
                .expect("a layer");
            lap(3);
            m.gelu(&mut state);
            lap(2);
            for (to, from) in state.iter_mut().zip(&m.encoder_positions) {
                *to += *from;
            }
            lap(11);
            let mut normed = vec![0.0_f32; state.len()];
            for block in &m.encoder {
                layer_norm_rows(&state, &block.attention_norm, d, &mut normed);
                lap(4);
                let query = m
                    .enc_linear(&block.attention.query, &normed, positions)
                    .expect("a layer");
                let key = m
                    .enc_linear(&block.attention.key, &normed, positions)
                    .expect("a layer");
                let value = m
                    .enc_linear(&block.attention.value, &normed, positions)
                    .expect("a layer");
                lap(5);
                let attended = m.bidirectional(&query, &key, &value, positions);
                lap(6);
                let projected = m
                    .enc_linear(&block.attention.out, &attended, positions)
                    .expect("a layer");
                lap(7);
                add_into(&mut state, &projected);
                lap(11);
                layer_norm_rows(&state, &block.mlp_norm, d, &mut normed);
                lap(4);
                let mut hidden = m
                    .enc_linear(&block.mlp.up, &normed, positions)
                    .expect("a layer");
                lap(8);
                m.gelu(&mut hidden);
                lap(9);
                let projected = m
                    .enc_linear(&block.mlp.down, &hidden, positions)
                    .expect("a layer");
                lap(10);
                add_into(&mut state, &projected);
                lap(11);
            }
        }
        let total: f64 = spent.iter().sum::<f64>() / f64::from(runs);
        println!("encoder window: {:.0} ms", total * 1e3);
        for (name, seconds) in names.iter().zip(spent) {
            let ms = seconds / f64::from(runs) * 1e3;
            println!(
                "  {name:11} {ms:7.1} ms  {:4.1} %",
                ms / (total * 1e3) * 100.0
            );
        }
        let mut seat = m.seat(448).expect("a seat");
        let started = Instant::now();
        m.encode_features(&mut seat, bins, frames, &mel)
            .expect("cross region");
        println!(
            "encode_features (encoder + cross keys and values): {:.0} ms",
            started.elapsed().as_secs_f64() * 1e3
        );
        let started = Instant::now();
        let steps = 20;
        for position in 0..steps {
            m.step(&mut seat, &[400], position, &[0]).expect("a step");
        }
        println!(
            "decoder step: {:.2} ms each over {steps}",
            started.elapsed().as_secs_f64() * 1e3 / steps as f64
        );
    }

    /// The 16 kHz mono samples of the frozen JFK clip (PCM16), through `tenta-audio`.
    pub(super) fn jfk_samples() -> Vec<f32> {
        let path = std::env::var_os("TF_WHISPER_JFK").map_or_else(
            || {
                PathBuf::from(tenta_test_models::path(
                    "whisper-reference-20261008/samples/jfk.wav",
                ))
            },
            PathBuf::from,
        );
        let bytes = std::fs::read(path).expect("the JFK clip");
        tenta_audio::to_16k_mono(&bytes, &tenta_audio::wav::Limits::default())
            .expect("the clip's samples")
    }

    /// whisper.cpp's 26 tokens of the JFK clip (the retained TF-P02-081 oracle: English, transcribe,
    /// no timestamps, greedy), the terminal end of text included.
    const WHISPER_CPP_TOKENS: [u32; 26] = [
        400, 370, 452, 7177, 6280, 11, 1029, 406, 437, 428, 1941, 393, 360, 337, 291, 11, 1029,
        437, 291, 393, 360, 337, 428, 1941, 13, 50257,
    ];

    /// **The JFK clip transcribed on the CPU through the host's window and decoding loops**
    /// (`tenta-audio`'s log-mel, `tenta-whisper`'s loops and filters, this engine), token for token
    /// against whisper.cpp's oracle, with the real-time factor printed.
    #[test]
    #[ignore = "reads the 148 MB Whisper base GGML file and transcribes 11 s of audio (seconds)"]
    fn the_jfk_clip_transcribes_as_the_oracle_does() {
        let loaded = load();
        let samples = jfk_samples();
        assert_eq!(samples.len(), 176_000);
        let mut padded = samples.clone();
        padded.extend(std::iter::repeat_n(0.0, tenta_audio::mel::WINDOW_SAMPLES));
        let bank = tenta_audio::mel::MelBank::new(80).expect("the mel bank");
        let started = std::time::Instant::now();
        let spectrogram = tenta_audio::mel::Spectrogram::compute(&bank, &padded);
        let mel_seconds = started.elapsed().as_secs_f64();
        let layout = tenta_whisper::TokenLayout::from_vocab_size(loaded.model.shape().vocabulary)
            .expect("layout");
        let mut options =
            tenta_whisper::transcribe::TranscribeOptions::defaults(&layout, vec![220, layout.eot]);
        options.language = Some("en".to_owned());
        options.timestamps = false;
        let mut backend = EngineBackend {
            model: &loaded.model,
            seat: loaded.model.seat(448).expect("a seat"),
            encode_seconds: 0.0,
            decode_seconds: 0.0,
            steps: 0,
        };
        let text = ByteText(&loaded.vocabulary);
        let mut draw = || 0.5_f32;
        let started = std::time::Instant::now();
        let transcript = tenta_whisper::transcribe::transcribe(
            &mut backend,
            &text,
            &layout,
            &spectrogram,
            samples.len() / 160,
            &options,
            &mut draw,
        )
        .expect("the transcript");
        let total = started.elapsed().as_secs_f64() + mel_seconds;
        let tokens: Vec<u32> = transcript
            .segments
            .iter()
            .flat_map(|s| s.tokens.iter().copied())
            .collect();
        println!("transcript: {:?}", transcript.text());
        println!("tokens: {tokens:?}");
        println!(
            "mel {mel_seconds:.3} s, encoder {:.3} s, decoder {:.3} s over {} calls, whole {total:.3} s for 11.0 s of audio: real-time factor {:.3}",
            backend.encode_seconds,
            backend.decode_seconds,
            backend.steps,
            total / 11.0
        );
        let expected: Vec<u32> = WHISPER_CPP_TOKENS
            .iter()
            .copied()
            .filter(|t| *t < layout.eot)
            .collect();
        assert_eq!(tokens, expected, "the oracle's tokens");
        assert_eq!(
            transcript.text(),
            " And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country."
        );
    }
}

/// **The fast GELU has the exact evaluation's bits for every input**: a dense sweep of the `f32` line (every pattern of a fine stride through the exponent
/// ranges that matter, both signs, plus the neighbours of the interval joins and of zero), the special values, and the distance the two `f64` values keep
/// from each other, which the fast path's slack must cover with room to spare.
#[test]
fn the_fast_gelu_has_the_exact_gelus_bits() {
    let table = erf_table();
    let mut worst_erf = 0.0_f64;
    let mut checked = 0_u64;
    let mut check = |x: f32| {
        let want = gelu_exact(x);
        assert_eq!(gelu(x).to_bits(), want.to_bits(), "gelu({x:e})");
        checked += 1;
    };
    // every 4,099th pattern of the positive line up to 2^128 and of the negative one: 1M inputs
    let stride = if cfg!(debug_assertions) {
        40_009
    } else {
        4_099
    };
    for bits in (0..0x7f80_0000_u32).step_by(stride) {
        check(f32::from_bits(bits));
        check(f32::from_bits(bits | 0x8000_0000));
    }
    // the working range densely: a step of 2^-14 over [-16, 16], and the joins of the intervals
    let step = if cfg!(debug_assertions) {
        1.0 / 1024.0
    } else {
        1.0 / 16384.0
    };
    let mut x = -16.0_f32;
    while x < 16.0 {
        check(x);
        x += step;
    }
    for join in 0..=ERF_INTERVALS + TAIL_INTERVALS {
        for sign in [1.0_f64, -1.0] {
            let at = if join <= ERF_INTERVALS {
                join as f64 * 0.25
            } else {
                2.5 + (join - ERF_INTERVALS) as f64 * 0.25
            };
            let at = (at * std::f64::consts::SQRT_2) as f32 * sign as f32;
            let mut v = at;
            for _ in 0..64 {
                v = f32::from_bits(v.to_bits().wrapping_add(1));
                check(v);
            }
            let mut v = at;
            for _ in 0..64 {
                v = f32::from_bits(v.to_bits().wrapping_sub(1));
                check(v);
            }
        }
    }
    for special in [
        0.0_f32,
        -0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1e-45,
        -1e-45,
    ] {
        let (a, b) = (gelu(special), gelu_exact(special));
        assert!(
            a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
            "{special:e}"
        );
    }
    // the two erfs, on a fine grid
    let mut a = 0.0_f64;
    while a < 2.5 {
        worst_erf = worst_erf.max((erf_fast(table, a) - erf(a)).abs());
        a += 1e-4;
    }
    assert!(worst_erf < 1e-13, "erf differs by {worst_erf:e}");
    assert!(
        GELU_ERROR >= 10.0 * worst_erf,
        "the slack must be ten times the measured distance"
    );
    assert!(checked > 100_000);
}

/// Run by hand: **every `f32` between -16 and 16** (about a billion) answers the exact GELU's bits, on eight threads.
#[test]
#[ignore = "about a billion exact evaluations; run by hand"]
fn the_fast_gelu_has_the_exact_bits_on_every_input_in_range() {
    let low = (-16.0_f32).to_bits(); // the negative patterns descend from here to the sign bit
    let high = 16.0_f32.to_bits();
    let threads = 8_u32;
    let failures: Vec<u32> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    let mut bad = Vec::new();
                    for bits in (t..high).step_by(threads as usize) {
                        for pattern in [bits, bits | 0x8000_0000] {
                            let x = f32::from_bits(pattern);
                            if pattern & 0x8000_0000 != 0 && pattern > low | 0x8000_0000 {
                                continue;
                            }
                            if gelu(x).to_bits() != gelu_exact(x).to_bits() && bad.len() < 8 {
                                bad.push(pattern);
                            }
                        }
                    }
                    bad
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_default())
            .collect()
    });
    assert!(failures.is_empty(), "{failures:x?}");
}

/// A seeded Whisper whose encoder widths are whole 256-column steps, so its integer encoder quantises every block's layers.
const WIDE: WhisperShape = WhisperShape {
    vocabulary: 40,
    audio_context: 6,
    audio_state: 256,
    audio_heads: 4,
    audio_layers: 1,
    text_context: 16,
    text_state: 256,
    text_heads: 4,
    text_layers: 1,
    mel_bins: 16,
};

/// **Whisper's encoder and decoder answer one set of bits at every kernel set** (permanent, owner decision of 2026-11-17):
/// the 256-wide seeded model, its encoder exact and in integers, one window and a seven-token decode, every logits row,
/// forced through every set of `Isa::kernel_sets` (the model's own products and attention at the set, the integer encoder
/// product and its quantiser at the set through `encoder_kernels::at_kernel_set`) and held on aarch64 to one digest.
///
/// **What the sets can split:** the dense product (`dense_kernels`' `Band`: a portable body at `scalar` and the NEON body at
/// `neon`, `neon-dot` and `neon-i8mm`) and the integer encoder tile (`block_dot_neon`, `dot::tile`, `mm::tile`, one a set). The
/// encoder and cached attention (`AttendBlock`, `AttendCached`) and the activation quantiser have one body at every set, so no set
/// can split them. No mutation was run on this test; the encoder tests' mutations (`encoder_kernel_set_tests`) cover the integer
/// tile's set bodies.
#[test]
fn whisper_answers_one_digest_at_every_kernel_set() {
    let tensors = seeded_tensors(&WIDE, 3);
    let mel = seeded_window(&WIDE, 5);
    let tokens = [1_u32, 2, 30, 4, 11, 9, 8];
    let all: Vec<usize> = (0..tokens.len()).collect();
    crate::encoder_kernel_set_tests::one_answer_at_every_kernel_set(
        "whisper",
        crate::encoder_kernel_set_tests::WHISPER,
        || {
            let mut bits = Vec::new();
            for compute in [Compute::Exact, Compute::Int] {
                let mut model = WhisperModel::from_tensors(WIDE, &|name: &str| tensors.view(name))
                    .expect("the wide model");
                // the model's own products and attention at the set the call is forced to
                model.isa = crate::encoder_kernels::kernel_isa();
                model.compute = compute;
                if compute == Compute::Int {
                    model.quantise_encoder().expect("the integer encoder");
                    assert!(model.int_bytes() > 0, "the integer planes");
                }
                let mut seat = model.seat(WIDE.text_context).expect("a seat");
                model
                    .encode_features(&mut seat, WIDE.mel_bins, WIDE.frames(), &mel)
                    .expect("encode");
                for row in model.step(&mut seat, &tokens, 0, &all).expect("decode") {
                    assert!(row.iter().all(|value| value.is_finite()));
                    bits.extend(row.iter().map(|value| value.to_bits()));
                }
            }
            bits
        },
    );
}
