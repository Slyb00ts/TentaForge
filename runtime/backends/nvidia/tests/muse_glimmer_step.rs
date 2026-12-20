// =============================================================================
// File: muse_glimmer_step.rs
// Description: Muse Glimmer 1.5 30B stepped by the dense engine on an NVIDIA card (the GB10's sm_121a; Meta's INT4 Q4_K
//              GGUF under per-token INT8 activations): the head preparation's bits against its host definition; the
//              greedy tokens of the oracle's chat goldens, a near-tie exempt, the worst capped logit difference printed;
//              the INT8 road's quality guard over the oracle's quality texts;
//              a row's bits alone and inside passes of 8 and 32 seats, prompt and decode; a verify pass of a host-made
//              greedy draft, one seat and eight, each row its solo decode's bits; the architecture's frozen digests and
//              their writer; a diagnostic timing of a decode step by its rows after a 1K context.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test muse_glimmer_step -- --ignored --test-threads=1
// =============================================================================

#![cfg(any(target_os = "linux", windows))]

use std::io::{Read, Seek, SeekFrom};
use std::sync::{Arc, Mutex};
use tenta_backend_nvidia::dense::DenseEngine;
use tenta_backend_nvidia::driver::{Arg, Card, Driver};
use tenta_backend_nvidia::emitter::kernels::muse_glimmer_kernels::{
    MUSE_GLIMMER_HEAD, MUSE_GLIMMER_PAIRS_INTERLEAVED, head_prep_launch_config,
    head_prep_reference, muse_glimmer_head_prep_f32,
};
use tenta_backend_nvidia::engine::{EngineLimits, StepRow};
use tenta_backend_nvidia::kernel::Target;
use tenta_execution_artifact::{BindingSchemaExpectation, ResidentMetadata};
use tenta_reference::muse_glimmer::{
    ORACLE_STEPS, ORACLE_SYSTEM, ORACLE_TURNS, QUALITY_INT8_RATIO, QUALITY_ORACLE_EXACT_NLL,
    QUALITY_TEXTS,
};
use tenta_schedule::shared_kv::RowsRead;

#[path = "support/seat_history.rs"]
mod seat_history;

/// **Meta's INT4 release as `Q4_K`**, the oracle's reference file (`muse_glimmer_oracle.rs` in `tenta-reference`).
const MODEL: &str = "muse-glimmer/meta-gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";

/// **The oracle's set the greedy tokens are held to**: Meta's file under per-token INT8 activations with a
/// half-precision attention (each query, key and value read in half, as the card's pool holds them; the oracle's
/// `AttentionOperands::Half`).
const GOLDEN_SET: &str = "int4-q4_k-int8-half-kv";

/// **A step the greedy rule exempts**: the golden's two highest capped logits under this gap apart (the coordinator's
/// ruling of 2026-12-19).
const NEAR_TIE: f32 = 1.0;

// the INT8 quality guard's figures are `tenta_reference::muse_glimmer`'s (ADR-0050 amendment of 2026-12-19); the GB10
// builds no exact road (`MUSE_GLIMMER_EXACT_REFUSED`), so its INT8 road is held to the oracle's exact figure until it does

/// The seats a test steps: one alone and a pass of 32 beside it.
const SEATS: usize = 33;

/// Blocks a seat's lane: 256 positions, past every chat prompt and its 32 greedy steps.
const MAX_BLOCKS: usize = 16;

/// The widest pass: a chat prompt whole (148 to 153 rows), and the batch tests' 128 rows.
const MAX_ROWS: usize = 160;

/// The golden prompt `index`: the oracle's system turn and its user turn (`tenta_reference::muse_glimmer`).
fn chat(index: usize) -> Vec<u32> {
    ORACLE_SYSTEM
        .iter()
        .chain(ORACLE_TURNS[index])
        .copied()
        .collect()
}

/// **The image a load of Meta's file carries**: its resident metadata (the serving crate's, the `decode-v1` binding) and
/// its weights and constants spans, every source's bytes read from the file as stored.
struct Image {
    metadata: ResidentMetadata,
    weights: Vec<u8>,
    constants: Vec<u8>,
}

impl Image {
    fn read() -> Self {
        use tenta_model_formats::{
            GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, GgufReadOutcome,
        };
        let path = tenta_test_models::path(MODEL);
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
        let binding = BindingSchemaExpectation {
            id: schema.id().as_str().to_owned(),
            version: schema.version().get(),
            hash: schema.canonical_hash().clone(),
        };
        let metadata =
            tenta_serving::muse_glimmer_artifact::muse_glimmer_resident(ready.document(), &binding)
                .expect("the resident metadata")
                .metadata;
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
        let mut file = std::fs::File::open(path).expect("the file");
        for source in &metadata.sources {
            let mut bytes = vec![0_u8; source.source_byte_length as usize];
            file.seek(SeekFrom::Start(source.source_byte_offset))
                .expect("seek");
            file.read_exact(&mut bytes).expect("the source's bytes");
            let into = if source.destination_span == 0 {
                &mut weights
            } else {
                &mut constants
            };
            let at = source.destination_offset as usize;
            let written = tenta_execution_artifact::write_resident_tensor(
                source,
                &bytes,
                &mut into[at..at + source.destination_length as usize],
            )
            .expect("the resident record");
            assert_eq!(written as u64, source.destination_length, "{}", source.name);
        }
        Self {
            metadata,
            weights,
            constants,
        }
    }

    /// The image, read once for every test of the run (15.7 GB).
    fn held() -> Arc<Self> {
        static HELD: Mutex<Option<Arc<Image>>> = Mutex::new(None);
        let mut held = HELD
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(held.get_or_insert_with(|| Arc::new(Self::read())))
    }

    /// **The engine of [`SEATS`] seats**, each region (a seat's lane, `seat * lanes + lane`) its own run of
    /// [`MAX_BLOCKS`] blocks from origin 0, every row of a pass's logits kept.
    fn engine(&self, card: &Arc<Card>) -> DenseEngine {
        self.engine_of(card, (SEATS, MAX_BLOCKS, MAX_ROWS), MAX_ROWS)
    }

    /// **The engine of `seats` seats of `max_blocks` blocks a lane and passes of `max_rows` rows**, laid out as
    /// [`Self::engine`]'s, `kept` rows of a pass's logits kept.
    fn engine_of(
        &self,
        card: &Arc<Card>,
        (seats, max_blocks, max_rows): (usize, usize, usize),
        kept: usize,
    ) -> DenseEngine {
        let lanes = tenta_pool_runtime::KvRows::of(&self.metadata.shape)
            .expect("the rows")
            .lanes()
            .lanes()
            .len();
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * lanes * max_blocks,
            max_blocks,
            max_rows,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = DenseEngine::from_muse_glimmer(
            card,
            &self.metadata,
            (&self.weights, &self.constants),
            limits,
        )
        .expect("the engine");
        engine.keep_logits_for(kept).expect("the rows' logits");
        for region in 0..seats * lanes {
            let blocks: Vec<u32> = (0..max_blocks)
                .map(|block| (region * max_blocks + block) as u32)
                .collect();
            engine
                .set_table_row(region, &blocks)
                .expect("the table row");
        }
        engine
    }

    /// The file's final soft-cap, which the host applies to a pick's row (the goldens' logits are capped).
    fn soft_cap(&self) -> f32 {
        f32::from_bits(
            self.metadata
                .muse_glimmer
                .as_ref()
                .expect("the Muse Glimmer block")
                .soft_cap_bits,
        )
    }
}

fn card() -> Arc<Card> {
    Driver::load().expect("driver").open(0).expect("card")
}

fn target(card: &Card) -> Target {
    Target::of_capability(card.info().compute_capability).expect("a known card")
}

fn rows_of(slot: u32, tokens: &[u32], first: usize) -> Vec<StepRow> {
    tokens
        .iter()
        .enumerate()
        .map(|(index, &token)| StepRow {
            slot,
            token,
            position: (first + index) as u32,
        })
        .collect()
}

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

/// The index of the largest value, the lowest among equals, never a NaN.
fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (index, &value) in row.iter().enumerate() {
        if !value.is_nan() && (row[best].is_nan() || value > row[best]) {
            best = index;
        }
    }
    best
}

/// FNV-1a over a row's bits.
fn digest(row: &[f32]) -> u64 {
    row.iter()
        .flat_map(|value| value.to_bits().to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
}

/// `count` token ids drawn from `seed` among the vocabulary's ordinary rows, after the beginning of text.
fn random_prompt(seed: u32, count: usize) -> Vec<u32> {
    let mut state = seed;
    std::iter::once(200_000)
        .chain((1..count).map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            1_000 + state % 150_000
        }))
        .collect()
}

/// **One golden line**: the step's picked token and its eight highest capped logits, highest first.
struct Golden {
    token: u32,
    top: Vec<(u32, f32)>,
}

/// The lines of `set`, `[prompt][step]`.
fn goldens(set: &str) -> Vec<Vec<Golden>> {
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../evidence/TF-P02-141/muse-glimmer-oracle-goldens.txt");
    let text = std::fs::read_to_string(&file)
        .unwrap_or_else(|error| panic!("{}: {error}", file.display()));
    let mut prompts: Vec<Vec<Golden>> = Vec::new();
    for line in text.lines() {
        let mut words = line.split_whitespace();
        if words.next() != Some(set) {
            continue;
        }
        let number =
            |word: Option<&str>| -> usize { word.expect("a word").parse().expect("a number") };
        let (prompt, step) = (number(words.next()), number(words.next()));
        let token = number(words.next()) as u32;
        let top = words
            .map(|pair| {
                let (id, logit) = pair.split_once(':').expect("id:logit");
                (id.parse().expect("an id"), logit.parse().expect("a logit"))
            })
            .collect();
        if prompts.len() <= prompt {
            prompts.resize_with(prompt + 1, Vec::new);
        }
        assert_eq!(prompts[prompt].len(), step, "{set}'s steps in order");
        prompts[prompt].push(Golden { token, top });
    }
    assert!(
        !prompts.is_empty(),
        "no line of {set} in {}",
        file.display()
    );
    prompts
}

/// **The head preparation is its host definition's bits** (ignored: a card): random q|k|v rows of two query heads over one
/// key/value head, three rows at positions 3, 17 and 40, rotating (both pair layouts) and not; each prepared query head is
/// [`head_prep_reference`] rounded to half, and each key and value head the same at its place of the pool.
#[test]
#[ignore = "a card"]
fn the_head_preparation_is_its_definitions_bits() {
    let card = card();
    let ptx = muse_glimmer_head_prep_f32(target(&card)).expect("the kernel");
    let module = card.load_ptx(ptx.image.text()).expect("module");
    let function = module.function(&ptx.descriptor.name).expect("function");
    let head = MUSE_GLIMMER_HEAD as usize;
    let (q_heads, kv_heads, m) = (2_usize, 1_usize, 3_usize);
    // a plane row: the queries, the keys, the values, then 64 columns of the gate the preparation never reads
    let plane_row = (q_heads + 2 * kv_heads) * head + 64;
    let positions = [3_u32, 17, 40];
    let max_blocks = 4_usize;
    let pitch = kv_heads * head;
    let block_bytes = 16 * pitch * 2;
    let mut state = 0x2545_f491_u32;
    let mut draw = |scale: f32| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state as f32 / u32::MAX as f32 - 0.5) * scale
    };
    let planes: Vec<f32> = (0..m * plane_row).map(|_| draw(8.0)).collect();
    let q_gain: Vec<f32> = (0..head).map(|_| 3.87 + draw(0.5)).collect();
    let k_gain: Vec<f32> = (0..head).map(|_| 1.0 + draw(0.5)).collect();
    let angles: Vec<f32> = positions
        .iter()
        .flat_map(|&position| {
            let frequencies: Vec<f64> = (0..head / 2)
                .map(|i| 500_000_f64.powf(-2.0 * i as f64 / head as f64))
                .collect();
            let (cosines, sines): (Vec<f32>, Vec<f32>) = frequencies
                .iter()
                .map(|frequency| {
                    let (sine, cosine) = (f64::from(position) * frequency).sin_cos();
                    (cosine as f32, sine as f32)
                })
                .unzip();
            cosines.into_iter().chain(sines)
        })
        .collect();
    // row r's blocks: its own run of `max_blocks` from block `r * max_blocks`
    let table: Vec<u32> = (0..(m * max_blocks) as u32).collect();
    let floats =
        |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let words =
        |values: &[u32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let upload = |bytes: &[u8]| {
        let buffer = card.alloc(bytes.len().max(16)).expect("alloc");
        buffer.write(bytes).expect("write");
        buffer
    };
    let (planes_d, q_gain_d, k_gain_d, angles_d) = (
        upload(&floats(&planes)),
        upload(&floats(&q_gain)),
        upload(&floats(&k_gain)),
        upload(&floats(&angles)),
    );
    let (table_d, positions_d, origins_d) = (
        upload(&words(&table)),
        upload(&words(&positions)),
        upload(&words(&[0, 0, 0])),
    );
    let half_to_f32 = |bits: u16| -> f32 {
        let sign = if bits & 0x8000 != 0 { -1.0_f32 } else { 1.0 };
        let exponent = i32::from((bits >> 10) & 0x1f);
        let mantissa = f32::from(bits & 0x3ff);
        sign * if exponent == 0 {
            mantissa * 2_f32.powi(-24)
        } else {
            (1.0 + mantissa / 1024.0) * 2_f32.powi(exponent - 15)
        }
    };
    for (rotates, pairs) in [
        (1_u32, MUSE_GLIMMER_PAIRS_INTERLEAVED),
        (1, tenta_execution_artifact::MUSE_GLIMMER_PAIRS_HALVES),
        (0, MUSE_GLIMMER_PAIRS_INTERLEAVED),
    ] {
        let q_out = card.alloc(m * q_heads * head * 2).expect("alloc");
        let pool_bytes = m * max_blocks * block_bytes;
        let (k_pool, v_pool) = (upload(&vec![0; pool_bytes]), upload(&vec![0; pool_bytes]));
        let config =
            head_prep_launch_config(m as u32, q_heads as u32, kv_heads as u32).expect("the launch");
        function
            .launch(
                config.grid,
                config.block,
                config.dynamic_shared_bytes,
                &[
                    Arg::Ptr(&planes_d),
                    Arg::Ptr(&q_gain_d),
                    Arg::Ptr(&k_gain_d),
                    Arg::Ptr(&angles_d),
                    Arg::Ptr(&q_out),
                    Arg::Ptr(&k_pool),
                    Arg::Ptr(&v_pool),
                    Arg::Ptr(&table_d),
                    Arg::Ptr(&positions_d),
                    Arg::Ptr(&origins_d),
                    Arg::U32(q_heads as u32),
                    Arg::U32(kv_heads as u32),
                    Arg::U32(plane_row as u32),
                    Arg::U32(pitch as u32),
                    Arg::U32(head as u32),
                    Arg::U32(pitch as u32),
                    Arg::U32(max_blocks as u32),
                    Arg::U32(rotates),
                    Arg::U32(pairs),
                    Arg::U32(1e-5_f32.to_bits()),
                ],
                None,
            )
            .expect("launch");
        card.synchronize().expect("sync");
        let read = |buffer: &tenta_backend_nvidia::driver::DeviceBuffer, bytes: usize| {
            let mut host = vec![0_u8; bytes];
            buffer.read(&mut host).expect("read");
            host.as_chunks::<2>()
                .0
                .iter()
                .map(|pair| u16::from_le_bytes(*pair))
                .collect::<Vec<u16>>()
        };
        let (queries, keys, values) = (
            read(&q_out, m * q_heads * head * 2),
            read(&k_pool, pool_bytes),
            read(&v_pool, pool_bytes),
        );
        let mut checked = 0;
        for row in 0..m {
            let turn = &angles[row * head..(row + 1) * head];
            let angles_of = (rotates != 0).then_some(turn);
            let position = positions[row] as usize;
            // the place of the row's position: its block of the row's run, its slot, then the head
            let place = (row * max_blocks + position / 16) * 16 * pitch + (position % 16) * pitch;
            for index in 0..q_heads + 2 * kv_heads {
                let at = row * plane_row + index * head;
                let source = &planes[at..at + head];
                let (want, got): (Vec<f32>, Vec<u16>) = if index < q_heads {
                    (
                        head_prep_reference(source, Some(&q_gain), angles_of, pairs, 1e-5),
                        queries[(row * q_heads + index) * head..][..head].to_vec(),
                    )
                } else if index < q_heads + kv_heads {
                    let key = index - q_heads;
                    (
                        head_prep_reference(source, Some(&k_gain), angles_of, pairs, 1e-5),
                        keys[place + key * head..][..head].to_vec(),
                    )
                } else {
                    let value = index - q_heads - kv_heads;
                    (
                        head_prep_reference(source, None, None, pairs, 1e-5),
                        values[place + value * head..][..head].to_vec(),
                    )
                };
                for (element, (&want, &got)) in want.iter().zip(&got).enumerate() {
                    let want_bits = tenta_backend_nvidia::vision::f16_bits(want).expect("a half");
                    assert_eq!(
                        got,
                        want_bits,
                        "rotates {rotates} pairs {pairs}: row {row} head {index} element {element}: {} against {want}",
                        half_to_f32(got)
                    );
                    checked += 1;
                }
            }
        }
        println!(
            "rotates {rotates} pairs {pairs}: {checked} prepared elements are the definition's bits"
        );
    }
}

/// **Greedy tokens answer the oracle's INT8 goldens** (ignored: a card and Meta's file): each of the three chat prompts
/// whole, then 32 decode steps fed the golden's tokens; at every step the card's pick is the golden's, except where the
/// golden's two highest capped logits or the card's own two highest are under [`NEAR_TIE`] apart (counted and printed;
/// the coordinator's rule of 2026-12-19 for every backend's INT8 road: a device cannot hold a pick it ties on). The
/// GB10's case that set it: prompt 0, step 30 of `int4-q4_k-int8-half-kv`, the golden's gap 1.66 (it picks 200022), the
/// card's own 0.037 (8.5565 against 8.5192, it picks 200008). Printed, not held: the worst
/// difference of a golden's eight capped logits from the card's (capped by the file's soft-cap as the host caps a pick's
/// row), and the mean negative log-likelihood of the golden's tokens on the card.
#[test]
#[ignore = "a card and Meta's INT4 Q4_K file"]
fn greedy_tokens_answer_the_int8_goldens() {
    let image = Image::held();
    let card = card();
    let mut engine = image.engine(&card);
    let cap = image.soft_cap();
    let set = goldens(GOLDEN_SET);
    assert!(
        set.iter().all(|lines| lines.len() == ORACLE_STEPS + 1),
        "{GOLDEN_SET}'s steps"
    );
    let (mut held, mut exempt, mut differ_in_tie) = (0, 0, 0);
    let mut misses = Vec::new();
    let mut worst = (0.0_f32, 0, 0, 0);
    // the worst over the golden's two highest, the logits a pick reads
    let mut worst_top = (0.0_f32, 0, 0, 0);
    for (prompt, lines) in set.iter().enumerate() {
        let tokens = chat(prompt);
        engine
            .step_prompt(&rows_of(0, &tokens, 0), tokens.len())
            .expect("the prompt");
        let mut row = engine.logits(tokens.len() - 1).expect("the prompt's row");
        let mut nll = 0.0_f64;
        for (step, golden) in lines.iter().enumerate() {
            assert!(
                row.iter().all(|value| value.is_finite()),
                "prompt {prompt} step {step}: a row with no number"
            );
            let capped: Vec<f32> = row
                .iter()
                .map(|&value| tenta_numerics::tenta_soft_cap(value, cap))
                .collect();
            for (rank, &(id, logit)) in golden.top.iter().enumerate() {
                let difference = (capped[id as usize] - logit).abs();
                if difference > worst.0 {
                    worst = (difference, prompt, step, id);
                }
                if rank < 2 && difference > worst_top.0 {
                    worst_top = (difference, prompt, step, id);
                }
            }
            if step == 0 {
                // the prompt row's eight highest on the card, beside the golden's line
                let mut order: Vec<usize> = (0..capped.len()).collect();
                order.sort_by(|a, b| capped[*b].total_cmp(&capped[*a]).then(a.cmp(b)));
                let card: Vec<String> = order[..8]
                    .iter()
                    .map(|&id| format!("{id}:{:.4}", capped[id]))
                    .collect();
                println!(
                    "prompt {prompt} step 0: the card's eight highest {}",
                    card.join(" ")
                );
            }
            let gap = golden.top[0].1 - golden.top[1].1;
            let pick = argmax(&row) as u32;
            // the card's own gap: its pick's capped logit over its second highest
            let own_gap = {
                let second = capped
                    .iter()
                    .enumerate()
                    .filter(|(id, _)| *id != pick as usize)
                    .map(|(_, value)| *value)
                    .fold(f32::NEG_INFINITY, f32::max);
                capped[pick as usize] - second
            };
            if gap < NEAR_TIE || own_gap < NEAR_TIE {
                exempt += 1;
                if pick != golden.token {
                    differ_in_tie += 1;
                    println!(
                        "prompt {prompt} step {step}: a near-tie (the golden's gap {gap:.4}, the card's {own_gap:.4}), the card picks {pick}, the golden {}",
                        golden.token
                    );
                }
            } else {
                if pick == golden.token {
                    held += 1;
                } else {
                    // the card's capped logits of both picks beside the golden's
                    let theirs = |id: u32| {
                        golden
                            .top
                            .iter()
                            .find(|(named, _)| *named == id)
                            .map_or_else(|| "-".to_owned(), |(_, logit)| format!("{logit:.4}"))
                    };
                    misses.push(format!(
                        "prompt {prompt} step {step}: the card picks {pick} where {GOLDEN_SET} picks {} (gap {gap:.4}); \
                         the card {pick}:{:.4} {}:{:.4}, the golden {pick}:{} {}:{}",
                        golden.token,
                        capped[pick as usize],
                        golden.token,
                        capped[golden.token as usize],
                        theirs(pick),
                        golden.token,
                        theirs(golden.token)
                    ));
                }
            }
            // the golden's pick's log-likelihood on the card's capped row
            let peak = capped.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = capped
                .iter()
                .map(|&value| f64::from(value - peak).exp())
                .sum();
            nll += f64::from(peak - capped[golden.token as usize]) + sum.ln();
            if step + 1 < lines.len() {
                let position = tokens.len() + step;
                engine
                    .step(&rows_of(0, &[golden.token], position), 1)
                    .expect("a decode step");
                row = engine.logits(0).expect("the decode's row");
            }
        }
        let mean = nll / lines.len() as f64;
        println!(
            "prompt {prompt}: {} rows, the mean negative log-likelihood of {GOLDEN_SET}'s tokens on the card {mean:.5}",
            lines.len()
        );
    }
    println!(
        "{GOLDEN_SET}: {held} picks held, {} differ, {exempt} near-ties under {NEAR_TIE} exempt ({differ_in_tie} picked otherwise); \
         the worst capped logit difference {:.6} (prompt {}, step {}, token {}), over the two highest {:.6} (prompt {}, \
         step {}, token {})",
        misses.len(),
        worst.0,
        worst.1,
        worst.2,
        worst.3,
        worst_top.0,
        worst_top.1,
        worst_top.2,
        worst_top.3
    );
    // the oracle's own spread for scale: the exact set against this one, over the ids both lines name, where both fed the
    // same tokens so far
    let exact = goldens("int4-q4_k");
    let mut spread = (0.0_f32, 0, 0, 0);
    for (prompt, (lines, exact_lines)) in set.iter().zip(&exact).enumerate() {
        for (step, (line, exact_line)) in lines.iter().zip(exact_lines).enumerate() {
            for &(id, logit) in &line.top {
                if let Some(&(_, other)) = exact_line.top.iter().find(|(other, _)| *other == id) {
                    let difference = (logit - other).abs();
                    if difference > spread.0 {
                        spread = (difference, prompt, step, id);
                    }
                }
            }
            if line.token != exact_line.token {
                break;
            }
        }
    }
    println!(
        "for scale, the oracle's int4-q4_k against {GOLDEN_SET} over the ids both name, up to their first different \
         pick: worst {:.6} (prompt {}, step {}, token {})",
        spread.0, spread.1, spread.2, spread.3
    );
    for miss in &misses {
        println!("{miss}");
    }
    assert!(
        misses.is_empty(),
        "{} picks past a near-tie differ from {GOLDEN_SET}",
        misses.len()
    );
}

/// **A row's bits are the same alone and inside a pass of 8 and of 32 seats** (ignored: a card and Meta's file), prompt
/// and decode: a prompt of 16 rows (8 seats) and of 4 rows (32 seats) on seat 0 alone, every row read, against the same
/// prompt on a seat in the middle of a pass of that many seats each with its own prompt (128 rows, every row read); then
/// two decode steps of seat 0 alone against the same seat's rows in a decode pass of all of them. A pass of 4 rows or
/// fewer reads the products' own rows tile, wider ones the quantiser's codes at the pass's tiling: every road the same
/// bits.
#[test]
#[ignore = "a card and Meta's INT4 Q4_K file"]
fn a_rows_bits_are_the_same_alone_and_in_passes_of_8_and_32() {
    let image = Image::held();
    let card = card();
    let mut engine = image.engine(&card);
    for seats in [8_usize, 32] {
        let length = 128 / seats;
        let prompts: Vec<Vec<u32>> = (0..seats)
            .map(|seat| random_prompt(71 + seat as u32, length))
            .collect();
        let middle = seats / 2;
        // alone: seat 0 the middle seat's prompt, then two decodes
        let decodes = [4_242_u32, 77_777];
        engine
            .step_reading(&rows_of(0, &prompts[middle], 0), length, RowsRead::Every)
            .expect("the prompt alone");
        let alone: Vec<Vec<u32>> = (0..length)
            .map(|row| bits(&engine.logits(row).expect("a prompt row")))
            .collect();
        let mut alone_decodes = Vec::new();
        for (step, &token) in decodes.iter().enumerate() {
            engine
                .step(&rows_of(0, &[token], length + step), 1)
                .expect("a decode alone");
            alone_decodes.push(bits(&engine.logits(0).expect("the decode's row")));
        }
        // the pass: seats 1..=seats, the middle one (seat middle + 1) the same prompt and decodes
        let rows: Vec<StepRow> = prompts
            .iter()
            .enumerate()
            .flat_map(|(at, prompt)| rows_of(at as u32 + 1, prompt, 0))
            .collect();
        engine
            .step_reading(&rows, length, RowsRead::Every)
            .expect("the prompt pass");
        for (row, want) in alone.iter().enumerate() {
            let got = bits(&engine.logits(middle * length + row).expect("a pass row"));
            assert!(
                got == *want,
                "{seats} seats: prompt row {row} differs from its row alone"
            );
        }
        for (step, &token) in decodes.iter().enumerate() {
            let rows: Vec<StepRow> = (0..seats)
                .map(|at| StepRow {
                    slot: at as u32 + 1,
                    token: if at == middle {
                        token
                    } else {
                        1_000 + (at * 37 + step) as u32
                    },
                    position: (length + step) as u32,
                })
                .collect();
            engine.step(&rows, 1).expect("a decode pass");
            let got = bits(&engine.logits(middle).expect("the pass's row"));
            assert!(
                got == alone_decodes[step],
                "{seats} seats: decode {step} differs from its row alone"
            );
        }
        println!("{seats} seats: {length} prompt rows and 2 decode rows are their bits alone");
    }
}

/// **A prompt chunk's bits are its own alone and inside the packed passes a Muse Glimmer call runs** (ignored: a card and
/// Meta's file). The serving host packs a chunk of each of eight seats into one call (`MUSE_GLIMMER_CALL_ROWS`, 2,048
/// rows; TF-P02-141, eight own 1K clients) and the device runs its equal chunks as passes of the rows its buffers hold:
/// a 256-row chunk written alone on seat 0 answers its last row, and then one decode row, with the same bits as the same
/// chunk in the middle of a pass of 4 x 256 rows and of 8 x 256 rows (seats 1 to 8, every other seat its own prompt),
/// and as that seat's decode row in a decode pass of every seat.
#[test]
#[ignore = "a card and Meta's INT4 Q4_K file"]
fn a_chunk_is_its_bits_alone_and_in_packed_passes_of_4_and_8_chunks() {
    const CHUNK: usize = 256;
    const CHUNKS: usize = 8;
    let image = Image::held();
    let card = card();
    // nine seats of 512 positions, passes of eight chunks, a seat's last row read
    let mut engine = image.engine_of(&card, (CHUNKS + 1, 32, CHUNKS * CHUNK), CHUNKS);
    let prompts: Vec<Vec<u32>> = (0..CHUNKS)
        .map(|seat| random_prompt(301 + seat as u32, CHUNK))
        .collect();
    let decode = 4_242_u32;
    for seats in [4_usize, CHUNKS] {
        let middle = seats / 2;
        engine
            .step_prompt(&rows_of(0, &prompts[middle], 0), CHUNK)
            .expect("the chunk alone");
        let alone = bits(&engine.logits(CHUNK - 1).expect("the chunk's last row"));
        engine
            .step(&rows_of(0, &[decode], CHUNK), 1)
            .expect("a decode alone");
        let alone_decode = bits(&engine.logits(0).expect("the decode's row"));
        let rows: Vec<StepRow> = prompts[..seats]
            .iter()
            .enumerate()
            .flat_map(|(at, prompt)| rows_of(at as u32 + 1, prompt, 0))
            .collect();
        engine.step_prompt(&rows, CHUNK).expect("the packed pass");
        let packed = bits(
            &engine
                .logits(middle * CHUNK + CHUNK - 1)
                .expect("the middle chunk's last row"),
        );
        assert!(
            packed == alone,
            "{seats} x {CHUNK}: the chunk's last row differs from its row alone"
        );
        let rows: Vec<StepRow> = (0..seats)
            .map(|at| StepRow {
                slot: at as u32 + 1,
                token: if at == middle {
                    decode
                } else {
                    1_000 + (at * 37) as u32
                },
                position: CHUNK as u32,
            })
            .collect();
        engine.step(&rows, 1).expect("a decode pass");
        let got = bits(&engine.logits(middle).expect("the pass's row"));
        assert!(
            got == alone_decode,
            "{seats} x {CHUNK}: the decode after the chunk differs from its row alone"
        );
        println!("{seats} x {CHUNK}: the chunk's last row and its decode are their bits alone");
    }
}

/// The host's greedy pick of a row: the capped row's largest value.
fn greedy_pick(row: &[f32], cap: f32) -> u32 {
    let capped: Vec<f32> = row
        .iter()
        .map(|&value| tenta_numerics::tenta_soft_cap(value, cap))
        .collect();
    argmax(&capped) as u32
}

/// **One seat's greedy run alone**: `prompt` written on `slot`, then `steps` decode rows of one row each, every pick the
/// capped row's greedy pick; answers the picks (the prompt's pick first, `steps + 1` of them) and each decode row's bits.
fn greedy_alone(
    engine: &mut DenseEngine,
    cap: f32,
    slot: u32,
    prompt: &[u32],
    steps: usize,
) -> (Vec<u32>, Vec<Vec<u32>>) {
    let pick = |row: &[f32]| greedy_pick(row, cap);
    engine
        .step_prompt(&rows_of(slot, prompt, 0), prompt.len())
        .expect("the prompt alone");
    let mut picks = vec![pick(
        &engine.logits(prompt.len() - 1).expect("the prompt's row"),
    )];
    let mut rows = Vec::with_capacity(steps);
    for step in 0..steps {
        engine
            .step(&rows_of(slot, &[picks[step]], prompt.len() + step), 1)
            .expect("a decode alone");
        let row = engine.logits(0).expect("the decode's row");
        picks.push(pick(&row));
        rows.push(bits(&row));
    }
    (picks, rows)
}

/// **A verify pass is the solo decode, bit for bit, and accepts a seat's own greedy tokens** (ignored: a card and Meta's
/// file). Group 22's verify on the dense engine (`StepEngine::verify_step`, `dense_step.rs`) lays a run of `tokens` at
/// `first` out as one decode row a token, `(slot, tokens[i], first + i)`, every run of the call in one
/// [`DenseEngine::step`] of one row a seat; this test lays the host-made draft out the same way. One seat: a chat
/// prompt's 32 greedy tokens alone, then the prompt on a second seat and its picks fed back as one run of 32 rows; then
/// eight seats, each its own prompt of its own length and 16 greedy tokens alone, verified together as eight runs of 16
/// rows (128 rows, the call's most, `verify_call_rows`). Every verify row's bits are the solo decode row's, so every
/// drafted token is accepted and the last row's pick is the solo run's next.
#[test]
#[ignore = "a card and Meta's INT4 Q4_K file"]
fn a_verify_pass_is_the_solo_decode_and_accepts_its_own_greedy_draft() {
    let image = Image::held();
    let card = card();
    let mut engine = image.engine(&card);
    let cap = image.soft_cap();
    let verify = |engine: &mut DenseEngine, runs: &[(u32, usize, &[u32])]| {
        let rows: Vec<StepRow> = runs
            .iter()
            .flat_map(|&(slot, first, tokens)| rows_of(slot, tokens, first))
            .collect();
        engine.step(&rows, 1).expect("the verify pass");
        rows.len()
    };
    // one seat, a run of 32
    let prompt = chat(0);
    let steps = 32;
    let (picks, alone) = greedy_alone(&mut engine, cap, 0, &prompt, steps);
    engine
        .step_prompt(&rows_of(1, &prompt, 0), prompt.len())
        .expect("the prompt again");
    verify(&mut engine, &[(1, prompt.len(), &picks[..steps])]);
    for (row, want) in alone.iter().enumerate() {
        let logits = engine.logits(row).expect("a verify row");
        assert!(
            bits(&logits) == *want,
            "one seat: verify row {row} differs from its solo decode"
        );
        assert_eq!(
            greedy_pick(&logits, cap),
            picks[row + 1],
            "one seat: row {row}'s pick"
        );
    }
    println!(
        "one seat: {steps} verify rows at {} are the solo decode's bits, {steps} of {steps} drafted tokens accepted",
        prompt.len()
    );
    // eight seats of 16 rows each, verified in one pass of 128 rows
    let (seats, steps) = (8_usize, 16);
    let mut solo = Vec::new();
    for seat in 0..seats {
        let prompt = random_prompt(301 + seat as u32, 24 + 13 * seat);
        let (picks, alone) = greedy_alone(&mut engine, cap, 2 + seat as u32, &prompt, steps);
        solo.push((prompt, picks, alone));
    }
    for (seat, (prompt, _, _)) in solo.iter().enumerate() {
        let slot = (2 + seats + seat) as u32;
        engine
            .step_prompt(&rows_of(slot, prompt, 0), prompt.len())
            .expect("a prompt again");
    }
    let runs: Vec<(u32, usize, &[u32])> = solo
        .iter()
        .enumerate()
        .map(|(seat, (prompt, picks, _))| {
            ((2 + seats + seat) as u32, prompt.len(), &picks[..steps])
        })
        .collect();
    let rows = verify(&mut engine, &runs);
    assert_eq!(rows, seats * steps);
    for (seat, (prompt, picks, alone)) in solo.iter().enumerate() {
        for (row, want) in alone.iter().enumerate() {
            let logits = engine.logits(seat * steps + row).expect("a verify row");
            assert_eq!(
                greedy_pick(&logits, cap),
                picks[row + 1],
                "seat {seat} row {row}'s pick"
            );
            assert!(
                bits(&logits) == *want,
                "{seats} seats: seat {seat} (prompt of {}) verify row {row} differs from its solo decode",
                prompt.len()
            );
        }
    }
    println!(
        "{seats} seats: {rows} verify rows in one pass are their solo decodes' bits, {steps} of {steps} drafted tokens \
         accepted on every seat"
    );
}

/// **The INT8 road's quality guard** (ignored: a card and Meta's file): each of [`QUALITY_TEXTS`] teacher forced through
/// passes of 128 rows, every row read, the mean negative log-likelihood of each next token under the capped row; the
/// mean over the three texts is at most [`QUALITY_ORACLE_EXACT_NLL`] times [`QUALITY_INT8_RATIO`]. Every row of a pass
/// is its bits alone ([`a_rows_bits_are_the_same_alone_and_in_passes_of_8_and_32`]), so the figure is the decode
/// road's too.
#[test]
#[ignore = "a card and Meta's INT4 Q4_K file"]
fn the_int8_road_holds_the_quality_guard() {
    let image = Image::held();
    let card = card();
    let mut engine = image.engine(&card);
    let cap = image.soft_cap();
    let pass = 128;
    let mut nll = Vec::new();
    for text in QUALITY_TEXTS {
        let mut total = 0.0_f64;
        for first in (0..text.len() - 1).step_by(pass) {
            let width = pass.min(text.len() - 1 - first);
            engine
                .step_reading(
                    &rows_of(0, &text[first..first + width], first),
                    width,
                    RowsRead::Every,
                )
                .expect("a pass");
            for row in 0..width {
                let logits: Vec<f32> = engine
                    .logits(row)
                    .expect("a row")
                    .iter()
                    .map(|&value| tenta_numerics::tenta_soft_cap(value, cap))
                    .collect();
                let most = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum: f64 = logits
                    .iter()
                    .map(|&logit| f64::from(logit - most).exp())
                    .sum();
                let next = text[first + row + 1] as usize;
                total += f64::from(most) + sum.ln() - f64::from(logits[next]);
            }
        }
        nll.push(total / (text.len() - 1) as f64);
    }
    let mean = nll.iter().sum::<f64>() / nll.len() as f64;
    let bound = QUALITY_ORACLE_EXACT_NLL * QUALITY_INT8_RATIO;
    println!(
        "muse-glimmer quality {} int8: mean_nll english={:.5} polish={:.5} python={:.5} mean={mean:.5} (bound {bound:.5}: \
         the oracle's exact {QUALITY_ORACLE_EXACT_NLL} times {QUALITY_INT8_RATIO})",
        target(&card).key(),
        nll[0],
        nll[1],
        nll[2]
    );
    assert!(
        mean <= bound,
        "the INT8 road's mean NLL {mean} passes the oracle's exact {QUALITY_ORACLE_EXACT_NLL} times {QUALITY_INT8_RATIO}"
    );
}

/// **The architecture's golden digests** (ignored: a card and Meta's file): the first chat prompt whole and 24 greedy
/// decode steps, every row finite, each row's FNV-1a digest of its bits against
/// `evidence/TF-P02-141/muse-glimmer-int8-digests-<architecture>.txt`; [`write_the_int8_digests`] writes it.
#[test]
#[ignore = "a card and Meta's INT4 Q4_K file"]
fn the_int8_digests_match_the_architectures_golden() {
    digests(false);
}

/// **Writes the architecture's golden digests** of [`the_int8_digests_match_the_architectures_golden`] (ignored: run by
/// name, once, where a kernel's numerics change by decision).
#[test]
#[ignore = "writes the golden digests: a card and Meta's INT4 Q4_K file"]
fn write_the_int8_digests() {
    digests(true);
}

fn digests(writing: bool) {
    let card = card();
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../../evidence/TF-P02-141/muse-glimmer-int8-digests-{}.txt",
        target(&card).key()
    ));
    let image = Image::held();
    let mut engine = image.engine(&card);
    let tokens = chat(0);
    engine
        .step_prompt(&rows_of(0, &tokens, 0), tokens.len())
        .expect("the prompt");
    let mut rows = vec![engine.logits(tokens.len() - 1).expect("the prompt's row")];
    let mut fed = Vec::new();
    for step in 0..24 {
        let token = argmax(rows.last().expect("a row")) as u32;
        fed.push(token);
        engine
            .step(&rows_of(0, &[token], tokens.len() + step), 1)
            .expect("a decode step");
        rows.push(engine.logits(0).expect("the decode's row"));
    }
    drop(engine);
    let mut lines = Vec::new();
    for (step, row) in rows.iter().enumerate() {
        assert!(
            row.iter().all(|value| value.is_finite()),
            "row {step} is not finite"
        );
        let token = fed.get(step).map_or_else(|| "-".to_owned(), u32::to_string);
        lines.push(if step == 0 {
            format!(
                "muse-glimmer-int8 prompt {} pick {token} {:016x}",
                tokens.len(),
                digest(row)
            )
        } else {
            format!(
                "muse-glimmer-int8 decode {} pick {token} {:016x}",
                step - 1,
                digest(row)
            )
        });
    }
    let distinct: std::collections::HashSet<u64> = rows.iter().map(|row| digest(row)).collect();
    assert_eq!(distinct.len(), rows.len(), "two rows give the same digest");
    let text = lines.join("\n") + "\n";
    if writing {
        std::fs::write(&file, text).expect("the golden file");
        println!("wrote {}", file.display());
    } else {
        let golden = std::fs::read_to_string(&file)
            .unwrap_or_else(|error| panic!("{}: {error}", file.display()));
        assert_eq!(text, golden, "the digests differ from {}", file.display());
        println!("{} rows match {}", rows.len(), file.display());
    }
}

/// **A seat's bits are its own beside any burst and after it, whatever the pools and step buffers held** (ignored: a card
/// and Meta's file; TF-P02-141, `evidence/TF-P02-141/gb10-muse-glimmer-history-bits-20261220.md`): the shared body
/// ([`seat_history::seats_own_their_bits`]) over nine seats of 96 blocks and passes of four chunks.
#[test]
#[ignore = "a card and Meta's INT4 Q4_K file"]
fn a_seats_bits_are_its_own_beside_and_after_a_packed_burst() {
    let image = Image::held();
    let card = card();
    let cap = image.soft_cap();
    let failures = seat_history::seats_own_their_bits(
        "Muse Glimmer",
        &|| image.engine_of(&card, (9, 96, seat_history::PASS_ROWS), 4),
        &random_prompt,
        &|row| greedy_pick(row, cap),
    );
    assert!(failures.is_empty(), "{failures:#?}");
}

/// **Diagnostic: a decode step's time by its rows** (ignored: a card and Meta's file; TF-P02-141, the eight-row decode,
/// `evidence/TF-P02-141/gb10-muse-glimmer-eight-row-decode-20261220.md`): eight seats each written a 1K prompt, then
/// decode passes of the first `m` seats, `m` from one to eight, three warm steps and 40 timed a count, each step's wall
/// time from its queue to its settle. Labelled diagnostic: never a gate or a cell figure.
#[test]
#[ignore = "a diagnostic: a card and Meta's INT4 Q4_K file"]
fn decode_step_time_by_rows_after_1k() {
    const CONTEXT: usize = 1024;
    const SEATS: usize = 8;
    const WARM: usize = 3;
    const TIMED: usize = 40;
    let image = Image::held();
    let card = card();
    let mut engine = image.engine_of(&card, (SEATS, 96, 512), SEATS);
    for seat in 0..SEATS {
        let prompt = random_prompt(301 + seat as u32, CONTEXT);
        for (chunk, tokens) in prompt.chunks(512).enumerate() {
            engine
                .step_prompt(&rows_of(seat as u32, tokens, chunk * 512), tokens.len())
                .expect("a prompt chunk");
        }
    }
    let mut position = [CONTEXT; SEATS];
    for m in 1..=SEATS {
        let mut times = Vec::with_capacity(TIMED);
        for step in 0..WARM + TIMED {
            let rows: Vec<StepRow> = (0..m)
                .map(|seat| StepRow {
                    slot: seat as u32,
                    token: 1_000 + (seat * 37 + step) as u32,
                    position: position[seat] as u32,
                })
                .collect();
            let start = std::time::Instant::now();
            engine.step(&rows, 1).expect("a decode pass");
            let took = start.elapsed().as_secs_f64() * 1e3;
            for at in position.iter_mut().take(m) {
                *at += 1;
            }
            if step >= WARM {
                times.push(took);
            }
        }
        times.sort_by(f64::total_cmp);
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        println!(
            "m={m}: median {:.2} ms, mean {mean:.2}, min {:.2}, max {:.2} ({TIMED} steps)",
            times[times.len() / 2],
            times[0],
            times[times.len() - 1]
        );
    }
}
