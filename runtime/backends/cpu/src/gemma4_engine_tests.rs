// =============================================================================
// File: gemma4_engine_tests.rs
// Description: The CPU Gemma 4 oracle's permanent controls: a seat's rows alone and inside a batch of three, the prefill skip's last rows, and every kernel set, over a small Gemma 4 image built through the profile's own metadata; and, run by hand on the E2B file, the oracle's own drift when its norms' last bit moves (the measure a GPU's end-to-end bound is stated in).
// Example: cargo test -p tenta-backend-cpu gemma4_engine
// =============================================================================

use super::*;
use crate::dense_engine::{DenseProgram, DenseRun};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{
    Gemma4Metadata, Gemma4SourceSpan, gemma4_destination, gemma4_embedding_scale_bits,
    gemma4_layer_table, gemma4_resident_metadata, gemma4_source_names, gemma4_source_tensor,
};

/// A small Gemma 4: width 256, four query heads over one key/value head, heads of 64 sliding and 128 full, four layers
/// (sliding, full, sliding, full) whose last two read layers 0 and 1, a window of 4 positions, per-layer inputs of 256.
fn block() -> Gemma4Metadata {
    Gemma4Metadata {
        hidden: 256,
        query_heads: 4,
        vocabulary: 320,
        context: 64,
        sliding_window: 4,
        per_layer_input: 256,
        sliding_rope_base_bits: 10_000.0_f32.to_bits(),
        full_rope_base_bits: 1_000_000.0_f32.to_bits(),
        soft_cap_bits: 30.0_f32.to_bits(),
        embedding_scale_bits: gemma4_embedding_scale_bits(256),
        epsilon_bits: 1e-6_f32.to_bits(),
        layers: gemma4_layer_table(
            &[true, false, true, false],
            2,
            (&[256, 256, 512, 512], &[1; 4], &[false; 4]),
            (64, 128),
        )
        .expect("the small table"),
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A value in `[-1, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next() % 2001) as f32 / 1000.0 - 1.0
    }
}

fn hash(name: &str, value: u8) -> ContentHash {
    ContentHash::new(SchemaId::of_source(name).expect("schema"), [value; 32])
}

fn half(value: f32) -> [u8; 2] {
    tenta_quant::f32_to_fp16(value).to_le_bytes()
}

/// The bytes of a source of `length` bytes in `encoding`: `Q4_0` and `Q6_K` blocks of random codes under small scales,
/// `F16` values of a small range, `F32` vectors near one (the rotary factors: a quarter ones, the rest 10^30).
fn source_bytes(name: &str, encoding: u32, length: usize, rng: &mut Rng) -> Vec<u8> {
    let mut bytes: Vec<u8> = (0..length).map(|_| (rng.next() >> 24) as u8).collect();
    match encoding {
        GEMMA4_Q6_K => {
            for block in bytes.as_chunks_mut::<210>().0.iter_mut() {
                block[208..210].copy_from_slice(&half(0.002));
            }
        }
        GEMMA4_F16 => {
            for value in bytes.as_chunks_mut::<2>().0.iter_mut() {
                value.copy_from_slice(&half(rng.unit() * 0.1));
            }
        }
        GEMMA4_F32 => {
            let count = length / 4;
            for (index, value) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let number = if name == "rope_freqs.weight" {
                    if index < count / 4 { 1.0 } else { 1e30 }
                } else if name.ends_with("layer_output_scale.weight") {
                    0.75
                } else {
                    1.0 + rng.unit() * 0.25
                };
                value.copy_from_slice(&number.to_le_bytes());
            }
        }
        _ => {
            for block in bytes.as_chunks_mut::<18>().0.iter_mut() {
                block[..2].copy_from_slice(&half(0.004 + (rng.next() % 8) as f32 * 0.001));
            }
        }
    }
    bytes
}

/// The small model's program, its weights arena and the per-source bytes it was built from.
fn program() -> (DenseProgram, Vec<u8>) {
    program_of(block())
}

/// The program of `block`, its weights arena built from the fixed seed.
fn program_of(block: Gemma4Metadata) -> (DenseProgram, Vec<u8>) {
    let mut rng = Rng(0x6e44_a4c0_ffee_0001);
    let mut spans = Vec::new();
    let mut at = 0_u64;
    for name in gemma4_source_names(&block) {
        let (dimensions, encoding) = gemma4_source_tensor(&block, &name).expect("a name");
        let (.., length) = gemma4_destination(&name, &dimensions, encoding).expect("kept");
        spans.push(Gemma4SourceSpan {
            name,
            offset: at,
            length,
            dimensions,
            encoding,
            content_hash: hash("tentaforge-model-source", 7),
        });
        at += length;
    }
    let metadata = gemma4_resident_metadata(
        block,
        hash("tentaforge-model-snapshot", 1),
        &hash("tentaforge-model-source", 2),
        &spans,
    )
    .expect("the small model's metadata");
    let end = |span: u32| {
        metadata
            .sources
            .iter()
            .filter(|source| source.destination_span == span)
            .map(|source| (source.destination_offset + source.destination_length) as usize)
            .max()
            .unwrap_or(0)
    };
    let (mut weights, mut constants) = (vec![0_u8; end(0)], vec![0_u8; end(1)]);
    for source in &metadata.sources {
        let bytes = source_bytes(
            &source.name,
            source.destination_encoding,
            source.destination_length as usize,
            &mut rng,
        );
        let into = if source.destination_span == 0 {
            &mut weights
        } else {
            &mut constants
        };
        let start = source.destination_offset as usize;
        into[start..start + bytes.len()].copy_from_slice(&bytes);
    }
    let program = DenseProgram::new(&metadata, &constants).expect("the small program");
    program
        .admit_arena(weights.len())
        .expect("inside the arena");
    (program, weights)
}

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

const PROMPTS: [&[u32]; 3] = [
    &[3, 17, 5, 201, 9, 44, 120],
    &[250, 1, 1, 8, 63, 64, 65, 66, 300, 12, 7],
    &[2, 105, 77],
];
const DECODES: [&[u32]; 3] = [&[44, 7, 120, 9], &[2, 99, 280, 3], &[11, 12, 13, 14]];

/// Every logits row of each seat alone: its prompt, then its decode tokens one at a time.
fn alone(program: &DenseProgram, weights: &[u8]) -> Vec<Vec<Vec<u32>>> {
    let width = program.vocabulary;
    PROMPTS
        .iter()
        .zip(DECODES)
        .map(|(prompt, decode)| {
            let mut seat = program.seat(32).expect("a seat");
            let mut row = vec![0.0_f32; width];
            program
                .step(weights, &mut seat, prompt, 0, Some(&mut row))
                .expect("a prompt");
            let mut got = vec![bits(&row)];
            for token in decode {
                let at = seat.positions();
                program
                    .step(weights, &mut seat, &[*token], at, Some(&mut row))
                    .expect("a decode token");
                got.push(bits(&row));
            }
            got
        })
        .collect()
}

/// Every logits row of the three seats stepped together: the three prompts in one call, then each decode step's three
/// tokens in one call.
fn together(program: &DenseProgram, weights: &[u8]) -> Vec<Vec<Vec<u32>>> {
    let width = program.vocabulary;
    let mut seats = [
        program.seat(32).expect("a seat"),
        program.seat(32).expect("a seat"),
        program.seat(32).expect("a seat"),
    ];
    let mut rows = [
        vec![0.0_f32; width],
        vec![0.0_f32; width],
        vec![0.0_f32; width],
    ];
    let mut got = vec![Vec::new(), Vec::new(), Vec::new()];
    for step in 0..=DECODES[0].len() {
        let tokens: Vec<Vec<u32>> = (0..3)
            .map(|seat| {
                if step == 0 {
                    PROMPTS[seat].to_vec()
                } else {
                    vec![DECODES[seat][step - 1]]
                }
            })
            .collect();
        let firsts: Vec<usize> = seats.iter().map(|seat| seat.positions()).collect();
        let [a, b, c] = &mut seats;
        let [ra, rb, rc] = &mut rows;
        let mut runs = [
            DenseRun {
                seat: a,
                tokens: &tokens[0],
                first: firsts[0],
                logits: Some(ra),
            },
            DenseRun {
                seat: b,
                tokens: &tokens[1],
                first: firsts[1],
                logits: Some(rb),
            },
            DenseRun {
                seat: c,
                tokens: &tokens[2],
                first: firsts[2],
                logits: Some(rc),
            },
        ];
        program.admit_runs(&mut runs).expect("admitted");
        program
            .step_runs(weights, &mut runs)
            .expect("a step of three");
        for (seat, row) in rows.iter().enumerate() {
            got[seat].push(bits(row));
        }
    }
    got
}

fn body(program: &mut DenseProgram) -> &mut Gemma4Body {
    program.gemma4.as_deref_mut().expect("a Gemma 4 program")
}

/// **A Gemma 4 seat's rows are the same bits alone and inside a batch of three** (the one-path rule, permanent): three
/// seats of 7, 11 and 3 prompt tokens (past the window of 4, so the sliding layers cut every long row's view), each
/// prefilled and decoded four tokens alone, then the three through shared calls; and a prompt cut into two chunks answers
/// its last row's bits.
///
/// **Mutation caught:** a sliding row's view started at another row's window, a row's keys written to another seat's
/// blocks or the producer's layer mistaken, a shared layer's rows gathered at another place, scratch shared across rows.
#[test]
fn a_gemma4_seats_rows_are_the_same_bits_alone_and_in_a_batch_of_three() {
    let (program, weights) = program();
    let solo = alone(&program, &weights);
    assert!(solo[0][0].iter().any(|bits| *bits != 0), "a logits row");
    assert_ne!(solo[0][0], solo[1][0], "two prompts answer two rows");
    assert_eq!(
        solo,
        together(&program, &weights),
        "alone against a batch of three"
    );
    let width = program.vocabulary;
    let mut seat = program.seat(32).expect("a seat");
    let mut row = vec![0.0_f32; width];
    program
        .step(&weights, &mut seat, &PROMPTS[1][..5], 0, None)
        .expect("the first chunk");
    program
        .step(&weights, &mut seat, &PROMPTS[1][5..], 5, Some(&mut row))
        .expect("the second chunk");
    assert_eq!(bits(&row), solo[1][0], "a prompt in two chunks");
}

/// **The prefill skip keeps the last rows' bits** (decision 7 of the ADR-0016 amendment of 2026-12-02, permanent): with
/// the skip on, a wave carries only the rows read through the shared layers; with it off, every row. Alone, in a batch
/// of three and in a batch where one seat's prompt asks no logits (its rows end at the first shared layer), every row
/// read is the same bits, and the seats' decode rows after it too (the skip writes the same keys and values).
///
/// **Mutation caught:** the skip's gather taking another row (the first of a run instead of its last), the skip placed
/// before the last owning layer (a shared layer's producer left unwritten), a run that asks no logits stopping the wave
/// for the others.
#[test]
fn the_prefill_skip_keeps_the_last_rows_bits() {
    let (mut program, weights) = program();
    let mut answers = Vec::new();
    for skip in [true, false] {
        body(&mut program).skip = skip;
        let mut got = alone(&program, &weights);
        got.extend(together(&program, &weights));
        // a batch where the middle seat's prompt asks no logits, then all three decode
        let width = program.vocabulary;
        let mut seats = [
            program.seat(32).expect("a seat"),
            program.seat(32).expect("a seat"),
            program.seat(32).expect("a seat"),
        ];
        let mut rows = [vec![0.0_f32; width], vec![0.0_f32; width]];
        {
            let [a, b, c] = &mut seats;
            let [ra, rc] = &mut rows;
            let mut runs = [
                DenseRun {
                    seat: a,
                    tokens: PROMPTS[0],
                    first: 0,
                    logits: Some(ra),
                },
                DenseRun {
                    seat: b,
                    tokens: PROMPTS[1],
                    first: 0,
                    logits: None,
                },
                DenseRun {
                    seat: c,
                    tokens: PROMPTS[2],
                    first: 0,
                    logits: Some(rc),
                },
            ];
            program.admit_runs(&mut runs).expect("admitted");
            program
                .step_runs(&weights, &mut runs)
                .expect("a step of three");
        }
        let mut quiet = vec![bits(&rows[0]), bits(&rows[1])];
        let mut row = vec![0.0_f32; width];
        for (seat, decode) in seats.iter_mut().zip(DECODES) {
            let at = seat.positions();
            program
                .step(&weights, seat, &decode[..1], at, Some(&mut row))
                .expect("a decode token");
            quiet.push(bits(&row));
        }
        got.push(quiet);
        answers.push(got);
    }
    assert_eq!(
        answers[0], answers[1],
        "the rows read with and without the skip"
    );
}

/// **Every kernel set answers the same bits** (a CPU kernel set answers the scalar definition's at every SIMD level):
/// the three seats alone and together at each kernel set of the machine, the integer products dispatched to it through
/// `encoder_kernels::at_kernel_set` and the attention and the `F16` product through the program's ISA, against the first
/// set (the scalar body).
///
/// **Mutation caught:** a kernel set's `Q4_0` unpack or its `Q8` quantiser reading another order, an attention body that
/// sums a sliding view in another order at one level.
#[test]
fn a_gemma4_program_answers_one_set_of_bits_at_every_kernel_set() {
    let (mut program, weights) = program();
    let mut answers: Vec<(String, Vec<Vec<Vec<u32>>>)> = Vec::new();
    for set in tenta_cpu_simd::Isa::configured().kernel_sets() {
        program.isa = set;
        let got = crate::encoder_kernels::at_kernel_set(set, || {
            let mut got = alone(&program, &weights);
            got.extend(together(&program, &weights));
            got
        });
        answers.push((format!("{set:?}"), got));
    }
    let (first, definition) = &answers[0];
    for (set, got) in &answers[1..] {
        assert!(got == definition, "{set} against {first}");
    }
}

/// **Owning layers packed into a shared row answer the bits of a layer a row** (ADR-0016 amendment of 2026-12-02, slice
/// 4, permanent): a small Gemma 4 of two sliding layers of 64 and one full of 128 (then a sliding and a full layer that
/// read layers 1 and 2) holds its pool in `tenta_pool_runtime::KvRows`' two rows of 128, the two sliding layers side by
/// side in row 0; the same program over a pool of a row a layer (three rows, each layer at offset 0, as slice 3 held it)
/// answers the same bits alone and in a batch of three.
///
/// **Mutation caught:** a layer's write or read at another offset of its row (the packed sliding layer at 0 overwrites
/// its neighbour), or a shared layer at a place other than its producer's.
#[test]
fn packed_rows_answer_the_bits_of_a_row_a_layer() {
    let mut packed_block = block();
    packed_block.layers = gemma4_layer_table(
        &[true, true, false, true, false],
        2,
        (&[256, 256, 256, 512, 512], &[1; 5], &[false; 5]),
        (64, 128),
    )
    .expect("the packed table");
    let (packed, weights) = program_of(packed_block.clone());
    assert_eq!(
        (packed.kv_layers, packed.kv_elements),
        (2, 128),
        "two rows of 128"
    );
    let places: Vec<(usize, usize)> = body_of(&packed)
        .layers
        .iter()
        .map(|layer| (layer.place.row, layer.place.offset))
        .collect();
    assert_eq!(places, [(0, 0), (0, 64), (1, 0), (0, 64), (1, 0)]);
    let (mut spread, spread_weights) = program_of(packed_block);
    assert_eq!(weights, spread_weights, "one seed, one arena");
    spread.kv_layers = 3;
    let owning = body(&mut spread).owning;
    for layer in &mut body(&mut spread).layers {
        layer.place = RowPlace {
            row: layer.producer,
            offset: 0,
            width: layer.place.width,
        };
    }
    assert_eq!(owning, 3);
    let solo = alone(&packed, &weights);
    assert_eq!(
        solo,
        alone(&spread, &weights),
        "packed against a row a layer, alone"
    );
    assert_eq!(
        together(&packed, &weights),
        together(&spread, &weights),
        "packed against a row a layer, in a batch"
    );
    assert_eq!(solo, together(&packed, &weights), "alone against a batch");
}

fn body_of(program: &DenseProgram) -> &Gemma4Body {
    program.gemma4.as_deref().expect("a Gemma 4 program")
}

/// **A visible position's `−∞` score is NaN in Gemma 4's attention, never a weight of zero** (ADR-0016 amendment of
/// 2026-12-02, the card's rule): two key heads of 256 over 40 positions, a key of `+∞` at position 17 of the first
/// meeting a query value of `−0.5`; at every ISA level the machine has, that head answers NaN in every element, the
/// other head's bits are those without the rule, and a clean head's bits are unchanged by it.
///
/// **Mutation caught.** The rule left out (the `−∞` score weighs zero) answers the first head's numbers.
#[test]
fn an_infinite_key_under_a_negative_query_answers_a_nan_head_and_leaves_the_rest() {
    const HEAD: usize = 256;
    const CONTEXT: usize = 40;
    let row = 2 * HEAD;
    let mut random = Rng(0x9e37_79b9_7f4a_7c15);
    let mut half = |count: usize| -> Vec<u16> {
        (0..count)
            .map(|_| tenta_quant::encode::f32_to_fp16(random.unit() * 0.8))
            .collect()
    };
    let clean_keys = half(CONTEXT * row);
    let values = half(CONTEXT * row);
    let mut keys = clean_keys.clone();
    keys[17 * row] = 0x7c00;
    let mut query: Vec<f32> = half(HEAD)
        .into_iter()
        .map(tenta_quant::fp16_to_f32)
        .collect();
    query[0] = -0.5;
    let attend = |isa: &Isa, keys: &[u16], offset: usize, rule: bool| -> Vec<f32> {
        let runs = [KvRun {
            first: 0,
            cells: keys,
        }];
        let value_runs = [KvRun {
            first: 0,
            cells: &values,
        }];
        let mut scores = vec![0.0_f32; CONTEXT];
        let mut result = vec![0.0_f32; HEAD];
        isa.dispatch(Attend {
            query: &query,
            gate: None,
            keys: KvView { runs: &runs, row },
            values: KvView {
                runs: &value_runs,
                row,
            },
            offset,
            context: CONTEXT,
            scale: 1.0,
            infinite_score_is_nan: rule,
            weights_in_half: false,
            scores: &mut scores,
            accumulator: &mut result,
        });
        result
    };
    let bits = |values: &[f32]| -> Vec<u32> { values.iter().map(|v| v.to_bits()).collect() };
    for level in Isa::detect().available_levels() {
        let isa = Isa::detect().restricted_to(level).expect("a level it has");
        let poisoned = attend(&isa, &keys, 0, true);
        assert!(poisoned.iter().all(|v| v.is_nan()), "{level:?}");
        assert!(
            attend(&isa, &keys, 0, false).iter().all(|v| v.is_finite()),
            "{level:?}: the infinite key weighs zero without the rule"
        );
        let other = attend(&isa, &keys, HEAD, true);
        assert!(other.iter().all(|v| v.is_finite()), "{level:?}");
        assert_eq!(bits(&other), bits(&attend(&isa, &keys, HEAD, false)));
        assert_eq!(
            bits(&attend(&isa, &clean_keys, 0, true)),
            bits(&attend(&isa, &clean_keys, 0, false)),
            "{level:?}"
        );
    }
}

/// **The oracle's own drift**: each Gemma 4 file's logits (E2B, then E4B, slice 9, then the 12B) at each of the drift's
/// twelve draws in each declared arithmetic (`gemma4_oracle::model_logits_drawn`: the norms' last-bit fault at three
/// phases in the exact arithmetic, then at nine patterns in the declared one; the largest is a row's drift, ADR-0016
/// amendment of 2026-12-05), against
/// the oracle's own, as a relative error to a row's largest magnitude, and whether any
/// greedy token moves; prompts of 1 and 8 tokens, and one of 530 with four decode tokens (the same tokens as AMD's card
/// check). A GPU's logits are held within twice the widest figure (`evidence/TF-P02-104/gemma4-amd-oracle-drift-20261202.md`,
/// `evidence/TF-P02-104/gemma4-e4b-cpu-oracle-20261204.md`). Reads the files present; run by hand.
#[test]
#[ignore = "reads the Gemma 4 files"]
fn the_oracles_own_drift_when_a_norms_last_bit_moves() {
    for file in [
        "bench/gemma-4-E2B_q4_0-it.gguf",
        "bench/gemma-4-E4B_q4_0-it.gguf",
        "bench/gemma-4-12b-it-qat-q4_0.gguf",
    ] {
        let path = tenta_test_models::path(file);
        if std::path::Path::new(path).is_file() {
            oracle_drift_of(file, path);
        } else {
            eprintln!("skipped: {file} is not present at {path}");
        }
    }
}

/// [`the_oracles_own_drift_when_a_norms_last_bit_moves`] over one file.
fn oracle_drift_of(name: &str, path: &str) {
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
    let schema = tenta_serving::ManifestProducer::decoder_binding_schema().expect("the schema");
    let binding = tenta_execution_artifact::BindingSchemaExpectation {
        id: schema.id().as_str().to_owned(),
        version: schema.version().get(),
        hash: schema.canonical_hash().clone(),
    };
    let metadata = tenta_serving::gemma4_artifact::gemma4_resident(ready.document(), &binding)
        .expect("the resident metadata")
        .metadata;
    let file = std::fs::read(path).expect("the file");
    let end = |span: u32| {
        metadata
            .sources
            .iter()
            .filter(|source| source.destination_span == span)
            .map(|source| (source.destination_offset + source.destination_length) as usize)
            .max()
            .unwrap_or(0)
    };
    let (mut weights, mut constants) = (vec![0_u8; end(0)], vec![0_u8; end(1)]);
    for source in &metadata.sources {
        let from = source.source_byte_offset as usize;
        let bytes = &file[from..from + source.source_byte_length as usize];
        let into = if source.destination_span == 0 {
            &mut weights
        } else {
            &mut constants
        };
        let at = source.destination_offset as usize;
        into[at..at + bytes.len()].copy_from_slice(bytes);
    }
    // the AMD card check's tokens
    let tokens = |count: usize, seed: u64| -> Vec<u32> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state % 200_000) as u32 + 100
            })
            .collect()
    };
    let argmax = |row: &[f32]| {
        row.iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |(best, value), (index, held)| {
                if *held > value {
                    (index, *held)
                } else {
                    (best, value)
                }
            })
            .0
    };
    for (length, decodes) in [(1_usize, 0_usize), (8, 0), (530, 4)] {
        let (prompt, decodes) = (tokens(length, 3), tokens(decodes, 5));
        let want = crate::gemma4_oracle::model_logits(
            &metadata, &constants, &weights, 2048, &prompt, &decodes,
        )
        .expect("the oracle");
        // a row's drift is the largest of its draws
        for arithmetic in crate::gemma4_oracle::DECLARED_ARITHMETIC
            .iter()
            .map(|(_, arithmetic)| *arithmetic)
            .fold(Vec::new(), |mut kinds, arithmetic| {
                if !kinds.contains(&arithmetic) {
                    kinds.push(arithmetic);
                }
                kinds
            })
        {
            let (mut worst, mut greedy_differing) = (0.0_f64, 0);
            for draw in 0..crate::gemma4_oracle::DRIFT_DRAWS {
                let got = crate::gemma4_oracle::model_logits_drawn(
                    &metadata, &constants, &weights, 2048, &prompt, &decodes, draw, arithmetic,
                )
                .expect("the oracle");
                for (got, want) in got.iter().zip(&want) {
                    let largest = want
                        .iter()
                        .fold(0.0_f64, |held, value| held.max(f64::from(*value).abs()));
                    let error = got
                        .iter()
                        .zip(want)
                        .map(|(got, want)| f64::from(*got - *want).abs())
                        .fold(0.0_f64, f64::max)
                        / largest;
                    worst = worst.max(error);
                    greedy_differing += usize::from(argmax(got) != argmax(want));
                }
            }
            println!(
                "gemma4_oracle_drift file={name} arithmetic={arithmetic:?} prompt={length} decodes={} worst_relative={worst:.3e} greedy_differing={greedy_differing}",
                decodes.len()
            );
        }
    }
}

/// **The exact affine product is its definition, token by token** (S5 of the release door): a plane of 4-bit codes at
/// group 64 (`F32` scales and biases, 162 rows: past one interleave group, a padded tail and a part tile of rows)
/// multiplied against eleven tokens (a part tile of tokens) equals an `f64` product of the same `fma(s, q, b)` values
/// within `2^-16` of the sum of the terms' sizes and, bit for bit, each (row, token)'s sixteen lanes over the columns in
/// order; a token alone answers the same bits as inside the eleven; and under half weights every weight is read once in
/// half.
///
/// **Mutation.** Read a row's steps in another order, put token `t`'s row at `o · tokens + t`, let a tile carry one
/// lane's sum into another (row, token), or let the half weights keep `f32`: an assertion fails.
#[test]
fn the_affine_product_is_its_definition_token_by_token() {
    use tenta_execution_artifact::{AffineScaleEncoding, AffineSource, write_affine_resident};
    let (rows, columns, tokens) = (162_usize, 256_usize, 11_usize);
    let layout = AffineResident::new(4, 64).expect("4 bits at group 64");
    let mut rng = 0x5eed_u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let words: Vec<u8> = (0..rows * columns / 2).map(|_| next() as u8).collect();
    let groups = rows * columns / 64;
    let scales: Vec<u8> = (0..groups)
        .flat_map(|_| (((next() % 1000) as f32 + 1.0) * 1e-4).to_le_bytes())
        .collect();
    let biases: Vec<u8> = (0..groups)
        .flat_map(|_| (((next() % 2000) as f32 - 1000.0) * 1e-4).to_le_bytes())
        .collect();
    let mut plane = vec![0_u8; layout.tensor_bytes(rows, columns).expect("bytes")];
    write_affine_resident(
        &AffineSource {
            layout,
            rows,
            columns,
            words: &words,
            scales: &scales,
            biases: &biases,
            encoding: AffineScaleEncoding::F32,
        },
        &mut plane,
    )
    .expect("the resident plane");
    let input: Vec<f32> = (0..tokens * columns)
        .map(|_| ((next() % 2001) as f32 - 1000.0) * 1e-3)
        .collect();
    let out =
        affine_product(false, layout, &plane, rows, columns, &input, tokens).expect("the product");
    assert_eq!(out.len(), tokens * rows);
    // the product's tiles change no bit: each (row, token) is its sixteen lanes over the columns in order
    for row in 0..rows {
        let weights =
            tenta_execution_artifact::read_affine_resident_row(layout, &plane, row, columns)
                .expect("a row");
        for token in 0..tokens {
            let mut acc = [0.0_f32; crate::dense_kernels::LANES];
            for (w, x) in weights.as_chunks::<16>().0.iter().zip(
                input[token * columns..(token + 1) * columns]
                    .as_chunks::<16>()
                    .0,
            ) {
                for lane in 0..16 {
                    let product = w[lane] * x[lane];
                    acc[lane] += product;
                }
            }
            assert_eq!(
                out[token * rows + row].to_bits(),
                crate::dense_kernels::reduce(&acc).to_bits(),
                "row {row} token {token}: the tile moved a bit"
            );
        }
    }
    for row in 0..rows {
        let weights =
            tenta_execution_artifact::read_affine_resident_row(layout, &plane, row, columns)
                .expect("a row");
        for token in 0..tokens {
            let x = &input[token * columns..(token + 1) * columns];
            let exact: f64 = weights
                .iter()
                .zip(x)
                .map(|(w, x)| f64::from(*w) * f64::from(*x))
                .sum();
            let size: f64 = weights
                .iter()
                .zip(x)
                .map(|(w, x)| (f64::from(*w) * f64::from(*x)).abs())
                .sum();
            let got = f64::from(out[token * rows + row]);
            assert!(
                (got - exact).abs() <= size * 2_f64.powi(-16),
                "row {row} token {token}: {got} against {exact}"
            );
        }
    }
    for token in 0..tokens {
        let alone = affine_product(
            false,
            layout,
            &plane,
            rows,
            columns,
            &input[token * columns..(token + 1) * columns],
            1,
        )
        .expect("one token");
        for row in 0..rows {
            assert_eq!(
                alone[row].to_bits(),
                out[token * rows + row].to_bits(),
                "row {row} token {token}"
            );
        }
    }
    let halved = affine_product(true, layout, &plane, rows, columns, &input[..columns], 1)
        .expect("half weights");
    let weights: Vec<f32> =
        tenta_execution_artifact::read_affine_resident_row(layout, &plane, 0, columns)
            .expect("row 0")
            .iter()
            .map(|w| tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(*w)))
            .collect();
    let mut acc = [0.0_f32; crate::dense_kernels::LANES];
    for (w, x) in weights
        .as_chunks::<16>()
        .0
        .iter()
        .zip(input[..columns].as_chunks::<16>().0)
    {
        for lane in 0..16 {
            let product = w[lane] * x[lane];
            acc[lane] += product;
        }
    }
    assert_eq!(
        halved[0].to_bits(),
        crate::dense_kernels::reduce(&acc).to_bits()
    );
}

/// **The affine row decoder answers the definition's values bit for bit** (`read_affine_resident_row`): every bit width
/// from 2 to 8 at groups 32, 64 and 128 where the layout admits them, over a plane of arbitrary bytes (64 rows, past one
/// interleave group, of 384 columns), every row.
///
/// **Mutation.** Read a chunk from the odd half first, a code from one byte alone, or a group's bias for its scale:
/// a value differs.
#[test]
fn the_affine_row_decoder_answers_the_definitions_values() {
    let (rows, columns) = (64_usize, 384_usize);
    let mut state = 0x9e37_79b9_u32;
    let mut checked = 0;
    for bits in 2..=8 {
        for group in [32, 64, 128] {
            let Ok(layout) = AffineResident::new(bits, group) else {
                continue;
            };
            let length = layout.tensor_bytes(rows, columns).expect("bytes");
            let plane: Vec<u8> = (0..length)
                .map(|index| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    // finite headers: a scale's and a bias's top byte kept small
                    if index % 4 == 3 {
                        (state as u8) & 0x3f
                    } else {
                        state as u8
                    }
                })
                .collect();
            let mut out = vec![0.0_f32; columns];
            for row in 0..rows {
                decode_affine_row(layout, &plane, row, columns, &mut out).expect("a row");
                let want = tenta_execution_artifact::read_affine_resident_row(
                    layout, &plane, row, columns,
                )
                .expect("the definition");
                for (column, (got, want)) in out.iter().zip(&want).enumerate() {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "bits {bits} group {group} row {row} column {column}"
                    );
                }
            }
            checked += 1;
        }
    }
    assert!(checked >= 7, "only {checked} settings were checked");
}

/// **Rounding to half is the definition's** (`tenta_quant`'s `f32_to_fp16` then `fp16_to_f32`): every `f32` whose bits
/// are a multiple of 997 (4.3 million values over every exponent, both signs, the ties and the binade edges among them),
/// and the edges themselves, answer the same bits.
///
/// **Mutation.** Round ties away from zero, or take the fast road in the top binade: a value differs.
#[test]
fn rounding_to_half_is_the_definitions() {
    let check = |bits: u32| {
        let value = f32::from_bits(bits);
        let want = tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(value));
        let got = rounded_to_half(value);
        assert!(
            got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
            "{bits:#010x}: {got} against {want}"
        );
    };
    for bits in (0..=u32::MAX).step_by(997) {
        check(bits);
    }
    for exponent in [112_u32, 113, 141, 142, 143] {
        for low in [
            0_u32, 0x0fff, 0x1000, 0x1001, 0x1fff, 0x2000, 0x3000, 0x7f_e000, 0x7f_f000, 0x7f_ffff,
        ] {
            check(exponent << 23 | low);
            check(1 << 31 | exponent << 23 | low);
        }
    }
}
