// =============================================================================
// File: device_tests.rs
// Description: The Flash-Next class-5 engine on the R9700 pair (TF-P02-138 F3b): each stream program on the card against its host definition, and, on the real converted file, the forward through both cards (a row's bits alone, in batches of two and four rows and cut into passes of any width), the teacher-forced logits the quality gate compares with the f32 oracle's, and greedy answers.
// Example: cargo test -p tenta-backend-amd --release --features amd stream::device_tests -- --ignored --nocapture --test-threads 1
// =============================================================================

//! **Card tests** (`#[ignore]`: each opens `/dev/kfd`, CLAUDE.md's one GPU process a card). The
//! program checks compare the card with the same arithmetic on the host; they agree to a few units
//! in the last place because the card's `exp`, `rcp` and `sqrt` are its own approximations (the
//! wave interpreter in `kernel-forge` holds the programs' orders exactly). The real-model tests read
//! the converted artifact at [`artifact_file`] and report SKIPPED when it is absent.

use std::path::Path;

use super::engine::{LogitRows, PassRow, StreamConfig, StreamEngine, StreamPlan, UNIT_BYTES};
use super::*;
use crate::discovery::Device;
use tenta_reference::gguf::{ReferenceGguf, ReferenceQuantization};

fn artifact_file() -> &'static str {
    tenta_test_models::path("qwen38-flash-next-tenta")
}
const FROZEN: &str = "qwen38-flash-next-quark-mxfp4.gguf";
const TABLE: &str = "qwen38-flash-next-ngram-q4_0.gguf";
/// The prompts (token ids, one prompt a line) and where the logits and answers go: the main
/// checkout's raw evidence, which git ignores.
fn prompts_file() -> &'static str {
    tenta_test_models::path("a49/f3b/prompts.txt")
}
fn out_file() -> &'static str {
    tenta_test_models::path("a49/f3b/out")
}

struct Values(u64);

impl Values {
    fn next(&mut self, scale: f32) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (((self.0 >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0) * scale
    }

    fn many(&mut self, count: usize, scale: f32) -> Vec<f32> {
        (0..count).map(|_| self.next(scale)).collect()
    }
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn close(card: &[f32], host: &[f32], tolerance: f32, what: &str) {
    assert_eq!(card.len(), host.len(), "{what}");
    let mut worst = 0.0_f32;
    for (index, (c, h)) in card.iter().zip(host).enumerate() {
        let error = (c - h).abs() / h.abs().max(1.0);
        assert!(
            error <= tolerance,
            "{what}: element {index} card {c} host {h} (relative {error})"
        );
        worst = worst.max(error);
    }
    println!("stream-program {what} worst={worst:.3e}");
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

#[test]
#[ignore = "opens the card"]
fn the_stream_programs_answer_their_host_definitions_on_the_card() {
    let mut runner =
        StreamRunner::open(NativeContext::open(Device::First).expect("card")).expect("runner");
    let mut values = Values(0x51);
    // the product, at 19 rows of 512 over 6 tokens
    let (o, k, t) = (19, 512, 6);
    let weights: Vec<u16> = values
        .many(o * k, 0.2)
        .into_iter()
        .map(|v| (v.to_bits() >> 16) as u16)
        .collect();
    let x = values.many(t * k, 1.5);
    let mut w = runner.device((o * k * 2) as u64).expect("w");
    w.write(
        0,
        &weights
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .expect("w");
    let mut xs = runner.device((t * k * 4) as u64).expect("x");
    xs.write(0, &bytes(&x)).expect("x");
    let y = runner.device((t * o * 4) as u64).expect("y");
    runner
        .run(&[product(y.va(), w.va(), xs.va(), o, k, t, k, o).expect("product")])
        .expect("product runs");
    let card = y.read_f32(0, t * o).expect("read");
    let host: Vec<f32> = (0..t)
        .flat_map(|token| (0..o).map(move |row| (token, row)))
        .map(|(token, row)| {
            (0..k)
                .map(|at| {
                    f32::from_bits(u32::from(weights[row * k + at]) << 16) * x[token * k + at]
                })
                .sum()
        })
        .collect();
    close(&card, &host, 1e-5, "product");
    // the grouped norm
    let (group, groups, rows) = (2560, 4, 3);
    let input = values.many(rows * group * groups, 3.0);
    let weight = values.many(group * groups, 1.0);
    let mut a = runner.device((input.len() * 4) as u64).expect("a");
    a.write(0, &bytes(&input)).expect("a");
    let mut wb = runner.device((weight.len() * 4) as u64).expect("w");
    wb.write(0, &bytes(&weight)).expect("w");
    let out = runner.device((input.len() * 4) as u64).expect("out");
    let strides = NormStrides {
        row: group * groups,
        group,
    };
    runner
        .run(&[norm(
            out.va(),
            a.va(),
            wb.va(),
            group,
            groups,
            rows,
            strides,
            strides,
            groups,
            1e-6,
            None,
        )
        .expect("norm")])
        .expect("norm runs");
    let card = out.read_f32(0, input.len()).expect("read");
    let mut host = Vec::with_capacity(input.len());
    for chunk in input.chunks(group).enumerate() {
        let (index, values) = chunk;
        let mean = values.iter().map(|v| v * v).sum::<f32>() / group as f32;
        let inverse = 1.0 / (mean + 1e-6).sqrt();
        let g = index % groups;
        host.extend(
            values
                .iter()
                .zip(&weight[g * group..(g + 1) * group])
                .map(|(v, w)| v * inverse * w),
        );
    }
    close(&card, &host, 1e-5, "norm");
    // the branch mean and the exchange's write
    let h = 2560;
    let u = values.many(rows * 4 * h, 3.0);
    let normed = values.many(rows * 4 * h, 2.0);
    let mut ub = runner.device((u.len() * 4) as u64).expect("u");
    ub.write(0, &bytes(&u)).expect("u");
    let mut nb = runner.device((normed.len() * 4) as u64).expect("n");
    nb.write(0, &bytes(&normed)).expect("n");
    let xb = runner.device((rows * h * 4) as u64).expect("x");
    runner
        .run(&[ops(
            STREAM_OP_MIX,
            h,
            rows,
            Operand::new(xb.va(), h),
            Operand::new(ub.va(), 4 * h),
            Operand::default(),
            Operand::new(nb.va(), 4 * h),
            [0; 3],
        )
        .expect("mix")])
        .expect("mix runs");
    let card = xb.read_f32(0, rows * h).expect("read");
    let host: Vec<f32> = (0..rows)
        .flat_map(|r| (0..h).map(move |j| (r, j)))
        .map(|(r, j)| {
            (0..4)
                .map(|b| sigmoid(u[r * 4 * h + b * h + j]) * normed[r * 4 * h + b * h + j])
                .sum::<f32>()
                * 0.25
        })
        .collect();
    close(&card, &host, 1e-5, "mix");
    // the attention over a cache of 600 positions, rows at 0, 255, 256 and 599
    let window = 600;
    let cache_values = values.many(window * STREAM_CACHE_POSITION, 1.0);
    let halves: Vec<u8> = cache_values
        .iter()
        .flat_map(|v| f16_bits(*v).to_le_bytes())
        .collect();
    let mut cache = runner.device(halves.len() as u64).expect("cache");
    cache.write(0, &halves).expect("cache");
    let positions = [0_u32, 255, 256, 599];
    let heads = 24;
    let q = values.many(positions.len() * heads * 512, 0.2);
    let mut qb = runner.device((q.len() * 4) as u64).expect("q");
    qb.write(0, &bytes(&q)).expect("q");
    let records: Vec<u8> = positions
        .iter()
        .flat_map(|p| [0_u32, *p])
        .flat_map(u32::to_le_bytes)
        .collect();
    let mut rb = runner.device(records.len() as u64).expect("records");
    rb.write(0, &records).expect("records");
    let ob = runner
        .device((positions.len() * heads * 256 * 4) as u64)
        .expect("out");
    runner
        .run(&[attention(
            ob.va(),
            qb.va(),
            cache.va(),
            rb.va(),
            2,
            12,
            heads * 512,
            512,
            positions.len(),
            STREAM_CACHE_POSITION,
            512,
        )
        .expect("attention")])
        .expect("attention runs");
    let card = ob.read_f32(0, positions.len() * heads * 256).expect("read");
    let half = |at: usize| f16_value(u16::from_le_bytes([halves[2 * at], halves[2 * at + 1]]));
    let mut host = Vec::new();
    for (r, p) in positions.iter().enumerate() {
        for head in 0..heads {
            let kv = head / 12;
            let query = &q[r * heads * 512 + head * 512..r * heads * 512 + head * 512 + 256];
            let scores: Vec<f64> = (0..=*p as usize)
                .map(|j| {
                    (0..256)
                        .map(|d| f64::from(query[d]) * f64::from(half(j * 1024 + kv * 256 + d)))
                        .sum::<f64>()
                        / 16.0
                })
                .collect();
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
            let total: f64 = weights.iter().sum();
            for d in 0..256 {
                let value: f64 = weights
                    .iter()
                    .enumerate()
                    .map(|(j, w)| w * f64::from(half(j * 1024 + 512 + kv * 256 + d)))
                    .sum();
                host.push((value / total) as f32);
            }
        }
    }
    close(&card, &host, 2e-4, "attention");
}

fn f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let magnitude = value.abs();
    if magnitude < 6.103_515_6e-5 {
        return sign | (magnitude / 5.960_464_5e-8).round() as u16;
    }
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x7f_ffff;
    let mut half = ((exponent as u32) << 10) | (mantissa >> 13);
    let rest = mantissa & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && half & 1 == 1) {
        half += 1;
    }
    sign | half as u16
}

fn f16_value(bits: u16) -> f32 {
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = f32::from(bits & 0x3ff);
    let magnitude = if exponent == 0 {
        mantissa * 5.960_464_5e-8
    } else {
        (1.0 + mantissa / 1024.0) * 2f32.powi(i32::from(exponent) - 15)
    };
    if bits & 0x8000 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

// ---- the real model ------------------------------------------------------------------------------

/// The converted `Q4_0` table file read in place (ADR-0068 §4.4's disk home): each shard's first
/// row's byte offset from the file's header, the rows read by sixteen threads a pass.
/// **The n-gram gate keeps a NaN** (Qwen4-35B-A3B's and Flash-Next's `StreamPleGate`): `u_b = sigmoid(ssqrt(K̂_b · Q_b /
/// sqrt(H))) · v` over two rows of four branches of 256, against its host definition; then one key element of row 1's
/// branch 2 made a NaN, and that branch's every element is a NaN while every other element keeps its bits; and one branch's
/// keys made zero, whose dot is exactly zero: its gate is `sigmoid(+0)`, every element exactly half its value.
///
/// **Mutation caught:** the signed root's floor taken as the maximum of the floor and a NaN (the gate a finite
/// `sigmoid(±sqrt(floor))`, the NaN gone from the branch), or the NaN's select reaching another branch or row.
#[test]
#[ignore = "opens the card"]
fn the_ngram_gate_keeps_a_nan() {
    let mut runner =
        StreamRunner::open(NativeContext::open(Device::First).expect("card")).expect("runner");
    let mut values = Values(0x61);
    let (hidden, branches, rows) = (256, 4, 2);
    let keys = values.many(rows * branches * hidden, 1.0);
    let queries = values.many(rows * branches * hidden, 1.0);
    let value = values.many(rows * hidden, 2.0);
    let run = |runner: &mut StreamRunner, keys: &[f32]| {
        let upload = |runner: &mut StreamRunner, data: &[f32]| {
            let mut buffer = runner.device((data.len() * 4) as u64).expect("buffer");
            buffer.write(0, &bytes(data)).expect("written");
            buffer
        };
        let (k, q, v) = (
            upload(runner, keys),
            upload(runner, &queries),
            upload(runner, &value),
        );
        let u = runner
            .device((rows * branches * hidden * 4) as u64)
            .expect("u");
        runner
            .run(&[ple_gate(u.va(), k.va(), q.va(), v.va(), hidden, branches, rows).expect("gate")])
            .expect("the gate runs");
        u.read_f32(0, rows * branches * hidden).expect("read")
    };
    // (the card's signed root: a NaN dot kept, a zero dot `+0`, so its gate `sigmoid(0)`, exactly one half)
    let host = |keys: &[f32]| -> Vec<f32> {
        (0..rows * branches)
            .flat_map(|at| {
                let (row, span) = (at / branches, at * hidden..(at + 1) * hidden);
                let g = keys[span.clone()]
                    .iter()
                    .zip(&queries[span])
                    .map(|(k, q)| k * q)
                    .sum::<f32>()
                    / (hidden as f32).sqrt();
                let g = if g.is_nan() {
                    g
                } else if g == 0.0 {
                    0.0
                } else {
                    g.abs().max(1e-6).sqrt().copysign(g)
                };
                let scale = sigmoid(g);
                value[row * hidden..(row + 1) * hidden]
                    .iter()
                    .map(move |v| scale * v)
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    let whole = run(&mut runner, &keys);
    close(&whole, &host(&keys), 1e-4, "ngram gate");
    // a zero dot: one branch's keys all zero, its gate exactly one half
    let zero_branch = 1;
    let mut zeroed = keys.clone();
    zeroed[zero_branch * hidden..(zero_branch + 1) * hidden].fill(0.0);
    let gated = run(&mut runner, &zeroed);
    close(&gated, &host(&zeroed), 1e-4, "ngram gate, a zero dot");
    for (at, got) in gated.iter().enumerate() {
        if at / hidden == zero_branch {
            // (row 0: its values are the first `hidden`)
            assert_eq!(
                got.to_bits(),
                (0.5 * value[at % hidden]).to_bits(),
                "element {at} of the zero dot's branch"
            );
        } else {
            assert_eq!(
                got.to_bits(),
                whole[at].to_bits(),
                "element {at} beside the zero dot"
            );
        }
    }
    let poisoned_branch = branches + 2;
    let mut poisoned = keys.clone();
    poisoned[poisoned_branch * hidden + 7] = f32::NAN;
    let gated = run(&mut runner, &poisoned);
    for (at, (nan, clean)) in gated.iter().zip(&whole).enumerate() {
        if at / hidden == poisoned_branch {
            assert!(nan.is_nan(), "element {at} of the NaN's branch is {nan}");
        } else {
            assert_eq!(
                nan.to_bits(),
                clean.to_bits(),
                "element {at} of another branch"
            );
        }
    }
}

fn table_file(path: &Path) -> tenta_ngram::TableFile {
    let header = ReferenceGguf::open(path).expect("the table file");
    let mut shards = vec![0_u64; 128];
    for name in header.tensor_names() {
        if let Some(index) = name
            .rsplit("shard_")
            .next()
            .and_then(|rest| rest.split('.').next())
            .and_then(|digits| digits.parse::<usize>().ok())
        {
            shards[index] = header.tensor(name).expect("a shard").file_offset;
        }
    }
    let file = std::fs::File::open(path).expect("the table file");
    tenta_ngram::TableFile::new(file, shards, 2_500_012, 90, 16)
}

/// A ggml `MXFP4` matrix (17-byte blocks: the E8M0 byte, element `j` in the low nibble and `j + 16`
/// in the high nibble of byte `j + 1`) into `mxfp4-unit-r16`.
fn relay_ggml(source: &[u8], rows: usize, columns: usize) -> Vec<u8> {
    let blocks = columns / 32;
    let mut codes = vec![0_u8; rows * columns];
    let mut scales = vec![0_u8; rows * blocks];
    for (index, block) in source.as_chunks::<17>().0.iter().enumerate() {
        scales[index] = block[0];
        for j in 0..16 {
            codes[index * 32 + j] = block[1 + j] & 15;
            codes[index * 32 + j + 16] = block[1 + j] >> 4;
        }
    }
    let mut out = vec![0_u8; tenta_w4a8::plane_bytes(rows, columns).expect("plane")];
    tenta_w4a8::pack_plane(&codes, &scales, rows, columns, &mut out).expect("pack");
    out
}

/// A `quark-unit/1` expert unit into its resident `mxfp4-unit-r16` form.
fn relay_unit(source: &[u8], hidden: usize, width: usize) -> Vec<u8> {
    let plane = |codes: &[u8], scales: &[u8]| -> (Vec<u8>, Vec<u8>) {
        let mut unpacked = Vec::with_capacity(codes.len() * 2);
        for byte in codes {
            unpacked.push(byte & 15);
            unpacked.push(byte >> 4);
        }
        (unpacked, scales.to_vec())
    };
    let (gate, gate_scales) = (width * hidden / 2, width * hidden / 32);
    let (down, down_scales) = (hidden * width / 2, hidden * width / 32);
    let mut at = 0;
    let mut take = |length: usize| {
        let piece = &source[at..at + length];
        at += length;
        piece
    };
    let (g, gs) = plane(take(gate), take(gate_scales));
    let (u, us) = plane(take(gate), take(gate_scales));
    let (d, ds) = plane(take(down), take(down_scales));
    let mut gate_up_codes = g;
    gate_up_codes.extend(u);
    let mut gate_up_scales = gs;
    gate_up_scales.extend(us);
    let mut out = vec![0_u8; UNIT_BYTES];
    let first = tenta_w4a8::plane_bytes(2 * width, hidden).expect("plane");
    tenta_w4a8::pack_plane(
        &gate_up_codes,
        &gate_up_scales,
        2 * width,
        hidden,
        &mut out[..first],
    )
    .expect("pack");
    let second = tenta_w4a8::plane_bytes(hidden, width).expect("plane");
    tenta_w4a8::pack_plane(&d, &ds, hidden, width, &mut out[first..first + second]).expect("pack");
    out
}

/// **Loads the converted artifact onto the pair**, `card_units` of each rank's experts on its card.
fn load_engine(plan: StreamPlan) -> Option<StreamEngine> {
    let artifact = Path::new(artifact_file());
    if !artifact.join(FROZEN).exists() {
        println!(
            "SKIPPED: {artifact_file} is absent",
            artifact_file = artifact_file()
        );
        return None;
    }
    let started = std::time::Instant::now();
    let file = ReferenceGguf::open(artifact.join(FROZEN)).expect("the frozen file");
    let shape = tenta_execution_artifact::flash_next_shape();
    let config = StreamConfig::of(&shape, 248_044, 10_000_000.0).expect("config");
    let cards = vec![
        NativeContext::open(Device::First).expect("card 0"),
        NativeContext::open(Device::Second).expect("card 1"),
    ];
    let mut loading = StreamEngine::open(config.clone(), plan, cards).expect("open");
    println!("stream homes={:?}", loading.homes());
    let names: Vec<String> = file.tensor_names().map(str::to_owned).collect();
    for name in &names {
        if name.starts_with("mtp.") || name.contains("ple_embedding") {
            continue;
        }
        let tensor = file.tensor(name).expect("tensor").clone();
        let rows = tensor.rows().expect("rows");
        let columns = tensor.columns().expect("columns");
        if name.ends_with(".expert_units") || name.ends_with(".shared_expert_unit") {
            let layer: usize = name
                .split('.')
                .nth(1)
                .and_then(|layer| layer.parse().ok())
                .expect("a layer");
            let raw = file.read_rows(&tensor, 0, rows).expect("units");
            let resident: Vec<Vec<u8>> = std::thread::scope(|scope| {
                let handles: Vec<_> = raw
                    .chunks(UNIT_BYTES)
                    .collect::<Vec<_>>()
                    .chunks(32)
                    .map(|batch| {
                        let batch = batch.to_vec();
                        scope.spawn(move || {
                            batch
                                .iter()
                                .map(|unit| relay_unit(unit, config.hidden, config.expert_width))
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|h| h.join().expect("relay"))
                    .collect()
            });
            if name.ends_with(".shared_expert_unit") {
                loading
                    .shared_unit(layer, &resident[0])
                    .expect("shared unit");
            } else {
                for (expert, unit) in resident.iter().enumerate() {
                    loading.unit(layer, expert, unit).expect("unit");
                }
            }
            continue;
        }
        let raw = file.read_rows(&tensor, 0, rows).expect("tensor bytes");
        if name == "embed_tokens.weight" {
            loading.embedding(raw);
        } else if tensor.quantization == ReferenceQuantization::Mxfp4 {
            loading.dense(name, relay_ggml(&raw, rows, columns));
        } else {
            loading.dense(name, raw);
        }
    }
    let table = table_file(&artifact.join(TABLE));
    // Flash-Next's table: its derivation (the converter's `I64` buffers are held to it), the `Q4_0` rows of 160
    let hash = tenta_ngram::NgramHash::derive(&tenta_ngram::NgramConfig::flash_next(), 248_044)
        .expect("Flash-Next's table");
    let ngram = tenta_ngram::NgramGather::new(hash, tenta_ngram::RowEncoding::Q4_0, 160)
        .expect("the gather");
    let engine = loading.seal(Box::new(table), ngram).expect("seal");
    println!(
        "stream loaded seconds={:.1}",
        started.elapsed().as_secs_f64()
    );
    Some(engine)
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (index, value) in row.iter().enumerate() {
        if *value > row[best] {
            best = index;
        }
    }
    best
}

fn prefill(
    engine: &mut StreamEngine,
    seat: usize,
    tokens: &[u32],
    chunk: usize,
    all: bool,
) -> Vec<Vec<f32>> {
    let mut rows = Vec::new();
    for piece in tokens.chunks(chunk) {
        let pass: Vec<PassRow> = piece
            .iter()
            .map(|token| PassRow {
                seat,
                token: *token,
            })
            .collect();
        let logits = if all { LogitRows::All } else { LogitRows::Last };
        rows.extend(engine.forward(&pass, logits).expect("prefill"));
    }
    rows
}

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|v| v.to_bits()).collect()
}

/// **The stream after 0, 1, 2, 3, 4 and 8 layers against the oracle's**, on the converted file: the
/// relative RMS error of each row's 10,240 values, printed (where a wrong program shows first).
fn layer_by_layer(engine: &mut StreamEngine, prompt: &[u32]) {
    let config_path = tenta_test_models::path("qwen38-flash-next-quark-mxfp4/config.json");
    let Ok(text) = std::fs::read_to_string(config_path) else {
        println!("SKIPPED layer-by-layer: {config_path} is absent");
        return;
    };
    let config = tenta_reference::qwen4_exp::Qwen4ExpConfig::from_json(
        &tenta_reference::safetensors::Json::parse(&text).expect("config"),
    )
    .expect("config");
    let store = tenta_reference::qwen4_exp_stream::ConvertedFlashNext::open(
        &Path::new(artifact_file()).join(FROZEN),
        &Path::new(artifact_file()).join(TABLE),
        config.hidden,
        config.expert_width,
    )
    .expect("store");
    for layers in [0, 1, 2, 3, 4, 8] {
        engine.reset(3).expect("reset");
        let rows: Vec<PassRow> = prompt
            .iter()
            .map(|token| PassRow {
                seat: 3,
                token: *token,
            })
            .collect();
        let card = engine.stream_after(&rows, layers).expect("engine stream");
        let started = std::time::Instant::now();
        let oracle = match tenta_reference::qwen4_exp::teacher_forced_streams(
            &config,
            &store,
            &[prompt.to_vec()],
            layers,
            &mut |_| {},
        ) {
            Ok(oracle) => oracle,
            Err(error) => {
                println!("stream layers={layers} the oracle refused: {error}");
                return;
            }
        };
        let mut worst = 0.0_f64;
        let mut mean = 0.0_f64;
        for (c, o) in card.iter().zip(&oracle[0]) {
            let error: f64 = c.iter().zip(o).map(|(c, o)| f64::from(c - o).powi(2)).sum();
            let norm: f64 = o.iter().map(|o| f64::from(*o).powi(2)).sum();
            let relative = (error / norm.max(1e-30)).sqrt();
            worst = worst.max(relative);
            mean += relative / card.len() as f64;
        }
        println!(
            "stream layers={layers} relative_rms mean={mean:.5} worst={worst:.5} oracle_seconds={:.1}",
            started.elapsed().as_secs_f64()
        );
    }
}

/// **The real model on the pair**: a row's bits alone, in batches of two and four rows and cut into
/// passes of any width (the one-path rule); the prompts' teacher-forced logits for the quality gate;
/// greedy answers, printed for reading; and the first timings.
#[test]
#[ignore = "opens both cards and reads the 100 GB artifact"]
fn flash_next_forward_on_the_pair() {
    forward_on_the_pair(true);
}

/// The same with the dense part replicated on both cards: the reference composition a failing
/// split is compared with.
#[test]
#[ignore = "opens both cards and reads the 100 GB artifact"]
fn flash_next_forward_replicated() {
    forward_on_the_pair(false);
}

fn forward_on_the_pair(tensor: bool) {
    let plan = StreamPlan {
        tensor,
        exchange_f32: false,
        seats: 4,
        window: 2048,
        max_rows: 256,
        card_units: if tensor {
            vec![10_700, 11_200]
        } else {
            vec![9_900, 10_500]
        },
    };
    println!("stream composition tensor={tensor}");
    let Some(mut engine) = load_engine(plan) else {
        return;
    };
    let prompt: Vec<u32> = (0..37).map(|i| 1_000 + 37 * i).collect();
    layer_by_layer(&mut engine, &prompt);
    // the one-path rule: the same 37 tokens alone in one pass, token by token, cut 5 + 32, and as
    // two and four seats of one batch, then four decode steps each
    let decode = [11_u32, 12, 13, 14];
    let alone = {
        engine.reset(0).expect("reset");
        let mut rows = prefill(&mut engine, 0, &prompt, 256, true);
        for token in decode {
            rows.extend(
                engine
                    .forward(&[PassRow { seat: 0, token }], LogitRows::All)
                    .expect("step"),
            );
        }
        rows
    };
    for (cut, what) in [(1, "token by token"), (5, "passes of five")] {
        engine.reset(1).expect("reset");
        let mut rows = prefill(&mut engine, 1, &prompt, cut, true);
        for token in decode {
            rows.extend(
                engine
                    .forward(&[PassRow { seat: 1, token }], LogitRows::All)
                    .expect("step"),
            );
        }
        for (index, (a, b)) in alone.iter().zip(&rows).enumerate() {
            assert_eq!(bits(a), bits(b), "row {index}, {what}");
        }
        println!("stream one-path {what}: {} rows equal", rows.len());
    }
    for seats in [2_usize, 4] {
        for seat in 0..seats {
            engine.reset(seat).expect("reset");
        }
        let pass: Vec<PassRow> = (0..seats)
            .flat_map(|seat| {
                prompt.iter().map(move |token| PassRow {
                    seat,
                    token: *token,
                })
            })
            .collect();
        let logits = engine
            .forward(&pass, LogitRows::All)
            .expect("batched prefill");
        for seat in 0..seats {
            for position in 0..prompt.len() {
                assert_eq!(
                    bits(&alone[position]),
                    bits(&logits[seat * prompt.len() + position]),
                    "seat {seat} of {seats}, position {position}"
                );
            }
        }
        for (step, token) in decode.iter().enumerate() {
            let pass: Vec<PassRow> = (0..seats)
                .map(|seat| PassRow {
                    seat,
                    token: *token,
                })
                .collect();
            let logits = engine.forward(&pass, LogitRows::All).expect("batched step");
            for (seat, row) in logits.iter().enumerate() {
                assert_eq!(
                    bits(&alone[prompt.len() + step]),
                    bits(row),
                    "step {step} seat {seat} of {seats}"
                );
            }
        }
        println!("stream one-path batch of {seats}: every row equal");
    }
    // the prompts: teacher-forced logits, then a greedy answer
    let Ok(text) = std::fs::read_to_string(prompts_file()) else {
        println!(
            "SKIPPED prompts: {prompts_file} is absent",
            prompts_file = prompts_file()
        );
        return;
    };
    std::fs::create_dir_all(out_file()).expect("out");
    for (index, line) in text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .enumerate()
    {
        let tokens: Vec<u32> = line
            .split_whitespace()
            .map(|t| t.parse().expect("a token id"))
            .collect();
        engine.reset(0).expect("reset");
        let started = std::time::Instant::now();
        let rows = prefill(&mut engine, 0, &tokens, 256, true);
        let seconds = started.elapsed().as_secs_f64();
        println!(
            "stream prompt={index} tokens={} prefill_seconds={seconds:.3} prefill_tok_s={:.1}",
            tokens.len(),
            tokens.len() as f64 / seconds
        );
        let mut file = Vec::with_capacity(rows.len() * rows[0].len() * 4);
        for row in &rows {
            file.extend(bytes(row));
        }
        std::fs::write(
            Path::new(out_file()).join(format!("engine-{index}.f32")),
            file,
        )
        .expect("write");
        let mut next = argmax(rows.last().expect("a row")) as u32;
        let mut answer = vec![next];
        let started = std::time::Instant::now();
        for _ in 0..320 {
            if engine.position(0) + 1 >= 2048 {
                break;
            }
            let row = engine
                .forward(
                    &[PassRow {
                        seat: 0,
                        token: next,
                    }],
                    LogitRows::All,
                )
                .expect("decode");
            next = argmax(&row[0]) as u32;
            answer.push(next);
            if next == 248_046 || next == 248_044 {
                break;
            }
        }
        let seconds = started.elapsed().as_secs_f64();
        println!(
            "stream answer={index} tokens={} decode_tok_s={:.2}",
            answer.len(),
            (answer.len() - 1) as f64 / seconds
        );
        std::fs::write(
            Path::new(out_file()).join(format!("answer-{index}.txt")),
            answer
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(" "),
        )
        .expect("write");
    }
}

/// `log_softmax` of a row, in `f64`.
fn log_softmax(row: &[f32]) -> Vec<f64> {
    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total: f64 = row
        .iter()
        .map(|v| (f64::from(*v) - f64::from(top)).exp())
        .sum();
    let log_total = total.ln() + f64::from(top);
    row.iter().map(|v| f64::from(*v) - log_total).collect()
}

/// **Quality against the f32 oracle** (ADR-0050 amendment of 2026-11-12 §11), teacher-forced logits
/// of every position of each prompt (`tenta-reference`'s `qwen4-exp-teacher-forced` example, the
/// same converted file, one walk of three rules): comparison **A** proper is the oracle with the
/// experts' inputs rounded as the W4A8 product rounds them (`oracle-w4a8-`) against the oracle with
/// `f32` inputs (`oracle-f32-`), beside the checkpoint's own W4A4 rounding (`oracle-w4a4-`); the
/// pair's runs (`engine-`, BF16 exchange; `engine-exact-`, the exact one) are held to the oracles.
/// Mean and p99 KL(reference ‖ candidate), top-1 agreement and top-5 overlap, and for the oracle's
/// rules the expert-selection flip rate of each layer. Host arithmetic over the runs' files; no card.
#[test]
#[ignore = "reads the runs' logits files"]
fn quality_against_the_oracle() {
    for (candidate, reference) in [
        ("oracle-w4a8-", "oracle-f32-"),
        ("oracle-w4a4-", "oracle-f32-"),
        ("engine-", "oracle-f32-"),
        ("engine-exact-", "oracle-f32-"),
        ("engine-", "oracle-w4a8-"),
        ("engine-exact-", "oracle-w4a8-"),
    ] {
        compare_logits(candidate, reference);
    }
    for (candidate, reference) in [("w4a8", "f32"), ("w4a4", "f32")] {
        flip_rates(candidate, reference);
    }
}

/// **The expert-selection flip rate of each layer** between two oracle runs (`routes-<rule>-<i>.u32`:
/// layer-major, ten expert ids a position): the share of positions whose chosen set differs, and the
/// share of chosen experts not in the reference's set.
fn flip_rates(candidate: &str, reference: &str) {
    const LAYERS: usize = 48;
    const TOP_K: usize = 10;
    let (mut differs, mut swapped, mut positions) =
        (vec![0_usize; LAYERS], vec![0_usize; LAYERS], 0);
    for index in 0.. {
        let read = |rule: &str| {
            std::fs::read(Path::new(out_file()).join(format!("routes-{rule}-{index}.u32")))
        };
        let (Ok(c), Ok(r)) = (read(candidate), read(reference)) else {
            break;
        };
        assert_eq!(
            c.len(),
            r.len(),
            "prompt {index}: the runs' routes differ in length"
        );
        let words = |bytes: &[u8]| -> Vec<u32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect()
        };
        let (c, r) = (words(&c), words(&r));
        let rows = c.len() / (LAYERS * TOP_K);
        for layer in 0..LAYERS {
            for row in 0..rows {
                let at = (layer * rows + row) * TOP_K;
                let (mine, theirs) = (&c[at..at + TOP_K], &r[at..at + TOP_K]);
                let missing = mine.iter().filter(|e| !theirs.contains(e)).count();
                differs[layer] += usize::from(missing > 0);
                swapped[layer] += missing;
            }
        }
        positions += rows;
    }
    if positions == 0 {
        println!(
            "SKIPPED: no paired {candidate} and {reference} routes in {out_file}",
            out_file = out_file()
        );
        return;
    }
    let share = |count: usize, of: usize| count as f64 / of as f64;
    for layer in 0..LAYERS {
        println!(
            "flips {candidate} against {reference} layer={layer} positions_differing={:.4} \
             experts_swapped={:.4}",
            share(differs[layer], positions),
            share(swapped[layer], positions * TOP_K)
        );
    }
    println!(
        "flips {candidate} against {reference} positions={positions} positions_differing={:.4} \
         experts_swapped={:.4} (every layer)",
        share(differs.iter().sum(), positions * LAYERS),
        share(swapped.iter().sum(), positions * LAYERS * TOP_K)
    );
}

fn compare_logits(prefix: &str, reference: &str) {
    let vocabulary = 248_320;
    let mut divergences = Vec::new();
    let (mut agree, mut overlap, mut positions) = (0_usize, 0_f64, 0_usize);
    for index in 0.. {
        let engine = Path::new(out_file()).join(format!("{prefix}{index}.f32"));
        let oracle = Path::new(out_file()).join(format!("{reference}{index}.f32"));
        let (Ok(engine), Ok(oracle)) = (std::fs::read(engine), std::fs::read(oracle)) else {
            break;
        };
        let read = |bytes: &[u8]| -> Vec<f32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        };
        let (engine, oracle) = (read(&engine), read(&oracle));
        assert_eq!(
            engine.len(),
            oracle.len(),
            "prompt {index}: the runs' positions differ"
        );
        let mut prompt_kl = 0.0;
        let rows = engine.len() / vocabulary;
        for (e, o) in engine.chunks(vocabulary).zip(oracle.chunks(vocabulary)) {
            let (le, lo) = (log_softmax(e), log_softmax(o));
            let kl: f64 = lo.iter().zip(&le).map(|(o, e)| o.exp() * (o - e)).sum();
            divergences.push(kl);
            prompt_kl += kl;
            if argmax(e) == argmax(o) {
                agree += 1;
            }
            let top = |row: &[f32]| {
                let mut order: Vec<usize> = (0..row.len()).collect();
                order.sort_by(|a, b| row[*b].total_cmp(&row[*a]));
                order.truncate(5);
                order
            };
            let (te, to) = (top(e), top(o));
            overlap += te.iter().filter(|t| to.contains(t)).count() as f64 / 5.0;
            positions += 1;
        }
        println!(
            "quality {prefix} against {reference} prompt={index} positions={rows} mean_kl={:.6}",
            prompt_kl / rows as f64
        );
    }
    if positions == 0 {
        println!(
            "SKIPPED: no paired {prefix} and {reference} logits in {out_file}",
            out_file = out_file()
        );
        return;
    }
    divergences.sort_by(f64::total_cmp);
    let mean = divergences.iter().sum::<f64>() / positions as f64;
    let p99 = divergences[(positions * 99 / 100).min(positions - 1)];
    println!(
        "quality {prefix} against {reference} positions={positions} mean_kl={mean:.6} \
         p99_kl={p99:.6} top1={:.4} top5_overlap={:.4}",
        agree as f64 / positions as f64,
        overlap / positions as f64
    );
}

/// **First speed numbers** (diagnostic, through this engine's own harness, not the serving path):
/// time to first token and prompt rate of a 2,048- and an 8,192-token prompt (the quality prompts'
/// tokens repeated; past 2,051 positions the attention is dense, not the model's sparse selection,
/// so only the timing is meant), then one client's decode rate, and the experts read from host
/// memory a token.
#[test]
#[ignore = "opens both cards and reads the 100 GB artifact"]
fn flash_next_first_numbers() {
    let plan = StreamPlan {
        tensor: true,
        exchange_f32: false,
        seats: 2,
        window: 8_448,
        max_rows: 256,
        card_units: vec![10_600, 11_100],
    };
    let Some(mut engine) = load_engine(plan) else {
        return;
    };
    let text = std::fs::read_to_string(prompts_file()).unwrap_or_default();
    let mut source: Vec<u32> = text
        .split_whitespace()
        .filter_map(|token| token.parse().ok())
        .collect();
    if source.is_empty() {
        source = (0..997).map(|i| 1_000 + 37 * i).collect();
    }
    for length in [2_048_usize, 8_192] {
        let prompt: Vec<u32> = source.iter().copied().cycle().take(length).collect();
        engine.reset(0).expect("reset");
        let before = engine.counters();
        let started = std::time::Instant::now();
        let last = prefill(&mut engine, 0, &prompt, 256, false);
        let seconds = started.elapsed().as_secs_f64();
        let after = engine.counters();
        println!(
            "stream numbers prefill tokens={length} ttft_seconds={seconds:.3} prefill_tok_s={:.1} \
             host_slots_per_pass={:.1} slots_per_pass={:.1} card_seconds={:.3} host_seconds={:.3} \
             segments={}",
            length as f64 / seconds,
            (after.host_slots - before.host_slots) as f64 / length.div_ceil(256) as f64,
            (after.slots - before.slots) as f64 / length.div_ceil(256) as f64,
            after.card_seconds - before.card_seconds,
            after.host_seconds - before.host_seconds,
            after.segments - before.segments,
        );
        let mut next = argmax(last.last().expect("a row")) as u32;
        let before = engine.counters();
        let started = std::time::Instant::now();
        let steps = 64;
        for _ in 0..steps {
            let row = engine
                .forward(
                    &[PassRow {
                        seat: 0,
                        token: next,
                    }],
                    LogitRows::All,
                )
                .expect("decode");
            next = argmax(&row[0]) as u32;
        }
        let seconds = started.elapsed().as_secs_f64();
        let after = engine.counters();
        println!(
            "stream numbers decode context={length} tok_s={:.2} host_experts_per_token={:.2} \
             experts_per_token={:.2} card_ms_per_token={:.2} host_ms_per_token={:.2}",
            steps as f64 / seconds,
            (after.host_pairs - before.host_pairs) as f64 / steps as f64,
            (after.pairs - before.pairs) as f64 / steps as f64,
            (after.card_seconds - before.card_seconds) * 1e3 / steps as f64,
            (after.host_seconds - before.host_seconds) * 1e3 / steps as f64,
        );
    }
    println!("stream homes={:?}", engine.homes());
}

/// **Where the cards' time goes** (`--diagnostics gpu-stamps`, diagnostic): the device stamps of a
/// 2,048- and an 8,192-token prompt (passes of 256 rows) and of 32 decode steps after each, every
/// interval labelled `stage/program` and summed a rank (`tenta gpu_stamp` lines on stderr, a report a
/// phase). The stamps add a small dispatch behind every dispatch, so the totals run above the
/// unstamped figures.
#[test]
#[ignore = "opens both cards and reads the 100 GB artifact"]
fn flash_next_profile() {
    crate::diagnostics::gpu_stamps();
    let plan = StreamPlan {
        tensor: true,
        exchange_f32: false,
        seats: 2,
        window: 8_448,
        max_rows: 256,
        card_units: vec![10_600, 11_100],
    };
    let Some(mut engine) = load_engine(plan) else {
        return;
    };
    let text = std::fs::read_to_string(prompts_file()).unwrap_or_default();
    let mut source: Vec<u32> = text
        .split_whitespace()
        .filter_map(|token| token.parse().ok())
        .collect();
    if source.is_empty() {
        source = (0..997).map(|i| 1_000 + 37 * i).collect();
    }
    engine.report_stamps();
    for length in [2_048_usize, 8_192] {
        let prompt: Vec<u32> = source.iter().copied().cycle().take(length).collect();
        engine.reset(0).expect("reset");
        let started = std::time::Instant::now();
        let last = prefill(&mut engine, 0, &prompt, 256, false);
        eprintln!(
            "stream profile phase=prefill tokens={length} seconds={:.3}",
            started.elapsed().as_secs_f64()
        );
        engine.report_stamps();
        let mut next = argmax(last.last().expect("a row")) as u32;
        let started = std::time::Instant::now();
        for _ in 0..32 {
            let row = engine
                .forward(
                    &[PassRow {
                        seat: 0,
                        token: next,
                    }],
                    LogitRows::All,
                )
                .expect("decode");
            next = argmax(&row[0]) as u32;
        }
        eprintln!(
            "stream profile phase=decode context={length} steps=32 seconds={:.3}",
            started.elapsed().as_secs_f64()
        );
        engine.report_stamps();
    }
}

/// **The quality prompts' teacher-forced logits under the exact exchange** (`--exchange-precision
/// f32`: the ranks' partials added as they are), beside the default BF16 exchange's files, so the
/// gate's figure can be read with and without the exchange's rounding; and the stream after the
/// first layers against the oracle's.
#[test]
#[ignore = "opens both cards and reads the 100 GB artifact"]
fn flash_next_teacher_forced_exact_exchange() {
    let plan = StreamPlan {
        tensor: true,
        exchange_f32: true,
        seats: 4,
        window: 2048,
        max_rows: 256,
        card_units: vec![10_700, 11_200],
    };
    let Some(mut engine) = load_engine(plan) else {
        return;
    };
    let prompt: Vec<u32> = (0..37).map(|i| 1_000 + 37 * i).collect();
    layer_by_layer(&mut engine, &prompt);
    let Ok(text) = std::fs::read_to_string(prompts_file()) else {
        println!(
            "SKIPPED prompts: {prompts_file} is absent",
            prompts_file = prompts_file()
        );
        return;
    };
    for (index, line) in text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .enumerate()
    {
        let tokens: Vec<u32> = line
            .split_whitespace()
            .map(|t| t.parse().expect("a token id"))
            .collect();
        engine.reset(0).expect("reset");
        let rows = prefill(&mut engine, 0, &tokens, 256, true);
        let mut file = Vec::with_capacity(rows.len() * rows[0].len() * 4);
        for row in &rows {
            file.extend(bytes(row));
        }
        std::fs::write(
            Path::new(out_file()).join(format!("engine-exact-{index}.f32")),
            file,
        )
        .expect("write");
        println!("stream exact prompt={index} tokens={}", tokens.len());
    }
}

/// The twenty quality prompts of the ADR-0050 amendment §11 (token ids, one prompt a line: the
/// three above first, then chat, code, Polish and English prose and long documents, 508 to 1,582
/// tokens) and where their runs go (the main checkout's raw evidence, which git ignores).
fn prompts_twenty_file() -> &'static str {
    tenta_test_models::path("a49/f3e/prompts20.txt")
}
fn out_twenty_file() -> &'static str {
    tenta_test_models::path("a49/f3e/out")
}

/// **The twenty prompts under the BF16 exchange**: every position's teacher-forced logits
/// (`engine-bf16-<i>.f32`) and a 320-token greedy answer each (`answer-<i>.txt`).
#[test]
#[ignore = "opens both cards and reads the 100 GB artifact"]
fn flash_next_twenty_prompts() {
    twenty_prompts(false);
}

/// **The twenty prompts under the exact exchange** (`--exchange-precision f32`): the teacher-forced
/// logits alone (`engine-exact-<i>.f32`), the rounding the exchange adds measured beside the BF16
/// run's.
#[test]
#[ignore = "opens both cards and reads the 100 GB artifact"]
fn flash_next_twenty_prompts_exact_exchange() {
    twenty_prompts(true);
}

fn twenty_prompts(exchange_f32: bool) {
    let plan = StreamPlan {
        tensor: true,
        exchange_f32,
        seats: 1,
        window: 2048,
        max_rows: 256,
        card_units: vec![10_700, 11_200],
    };
    let Ok(text) = std::fs::read_to_string(prompts_twenty_file()) else {
        println!(
            "SKIPPED prompts: {prompts_twenty_file} is absent",
            prompts_twenty_file = prompts_twenty_file()
        );
        return;
    };
    let Some(mut engine) = load_engine(plan) else {
        return;
    };
    std::fs::create_dir_all(out_twenty_file()).expect("out");
    let name = if exchange_f32 { "exact" } else { "bf16" };
    for (index, line) in text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .enumerate()
    {
        let tokens: Vec<u32> = line
            .split_whitespace()
            .map(|t| t.parse().expect("a token id"))
            .collect();
        engine.reset(0).expect("reset");
        let started = std::time::Instant::now();
        let rows = prefill(&mut engine, 0, &tokens, 256, true);
        let seconds = started.elapsed().as_secs_f64();
        let mut file = Vec::with_capacity(rows.len() * rows[0].len() * 4);
        for row in &rows {
            file.extend(bytes(row));
        }
        std::fs::write(
            Path::new(out_twenty_file()).join(format!("engine-{name}-{index}.f32")),
            file,
        )
        .expect("write");
        println!(
            "stream twenty {name} prompt={index} tokens={} prefill_seconds={seconds:.3}",
            tokens.len()
        );
        if exchange_f32 {
            continue;
        }
        let mut next = argmax(rows.last().expect("a row")) as u32;
        let mut answer = vec![next];
        let started = std::time::Instant::now();
        for _ in 0..320 {
            if engine.position(0) + 1 >= 2048 {
                break;
            }
            let row = engine
                .forward(
                    &[PassRow {
                        seat: 0,
                        token: next,
                    }],
                    LogitRows::All,
                )
                .expect("decode");
            next = argmax(&row[0]) as u32;
            answer.push(next);
            if next == 248_046 || next == 248_044 {
                break;
            }
        }
        println!(
            "stream twenty answer={index} tokens={} decode_tok_s={:.2}",
            answer.len(),
            (answer.len() - 1) as f64 / started.elapsed().as_secs_f64()
        );
        std::fs::write(
            Path::new(out_twenty_file()).join(format!("answer-{index}.txt")),
            answer
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(" "),
        )
        .expect("write");
    }
}

/// **The twenty prompts' quality** (host arithmetic over the runs' files, no card): each run against
/// the `f32` oracle (`oracle-f32-<i>.f32`), and the runs against each other, so the distance a
/// product's rounding order moves is read beside the distance the exchange's rounding moves. The
/// window scripts rename each binary's runs `<binary>-<exchange>-<i>.f32`.
#[test]
#[ignore = "reads the runs' logits files"]
fn quality_twenty_prompts() {
    for (candidate, reference) in [
        ("landed-bf16-", "oracle-f32-"),
        ("landed-exact-", "oracle-f32-"),
        ("new-bf16-", "oracle-f32-"),
        ("new-exact-", "oracle-f32-"),
        ("landed-exact-", "landed-bf16-"),
        ("new-exact-", "new-bf16-"),
        ("new-bf16-", "landed-bf16-"),
        ("new-exact-", "landed-exact-"),
    ] {
        compare_twenty(candidate, reference);
    }
}

fn compare_twenty(prefix: &str, reference: &str) {
    let vocabulary = 248_320;
    let read = |path: std::path::PathBuf| -> Option<Vec<f32>> {
        let bytes = std::fs::read(path).ok()?;
        Some(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
        )
    };
    let mut divergences = Vec::new();
    let (mut agree, mut overlap) = (0_usize, 0_f64);
    let mut per_prompt = Vec::new();
    for index in 0..20 {
        let (Some(candidate), Some(oracle)) = (
            read(Path::new(out_twenty_file()).join(format!("{prefix}{index}.f32"))),
            read(Path::new(out_twenty_file()).join(format!("{reference}{index}.f32"))),
        ) else {
            println!("SKIPPED: {prefix}{index} or {reference}{index} is absent");
            return;
        };
        assert_eq!(candidate.len(), oracle.len(), "prompt {index}: positions");
        let rows: Vec<(f64, bool, f64)> = std::thread::scope(|scope| {
            let handles: Vec<_> = candidate
                .chunks(vocabulary)
                .zip(oracle.chunks(vocabulary))
                .collect::<Vec<_>>()
                .chunks(64)
                .map(|pairs| {
                    let pairs = pairs.to_vec();
                    scope.spawn(move || {
                        pairs
                            .iter()
                            .map(|(c, o)| {
                                let (lc, lo) = (log_softmax(c), log_softmax(o));
                                let kl: f64 =
                                    lo.iter().zip(&lc).map(|(o, c)| o.exp() * (o - c)).sum();
                                let top = |row: &[f32]| {
                                    let mut order: Vec<usize> = (0..row.len()).collect();
                                    order.select_nth_unstable_by(4, |a, b| {
                                        row[*b].total_cmp(&row[*a])
                                    });
                                    order.truncate(5);
                                    order
                                };
                                let (tc, to) = (top(c), top(o));
                                let shared =
                                    tc.iter().filter(|t| to.contains(t)).count() as f64 / 5.0;
                                (kl, argmax(c) == argmax(o), shared)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("rows"))
                .collect()
        });
        let mean = rows.iter().map(|r| r.0).sum::<f64>() / rows.len() as f64;
        per_prompt.push(mean);
        for (kl, same, shared) in rows {
            divergences.push(kl);
            agree += usize::from(same);
            overlap += shared;
        }
    }
    let positions = divergences.len();
    let mut sorted = divergences.clone();
    sorted.sort_by(f64::total_cmp);
    let mean = divergences.iter().sum::<f64>() / positions as f64;
    // the spread over prompts: the standard error of the prompts' means
    let prompts = per_prompt.len() as f64;
    let prompt_mean = per_prompt.iter().sum::<f64>() / prompts;
    let spread = (per_prompt
        .iter()
        .map(|m| (m - prompt_mean).powi(2))
        .sum::<f64>()
        / (prompts - 1.0))
        .sqrt()
        / prompts.sqrt();
    println!(
        "quality20 {prefix} against {reference} positions={positions} mean_kl={mean:.6} \
         p99_kl={:.6} top1={:.4} top5_overlap={:.4} prompt_mean_kl={prompt_mean:.6} \
         prompt_standard_error={spread:.6} per_prompt={}",
        sorted[(positions * 99 / 100).min(positions - 1)],
        agree as f64 / positions as f64,
        overlap / positions as f64,
        per_prompt
            .iter()
            .map(|m| format!("{m:.4}"))
            .collect::<Vec<_>>()
            .join(",")
    );
}
