// =============================================================================
// File: batch_invariance.rs
// Description: A row's bits do not depend on its batch. For the dense engine (Bielik 7B) and the hybrid engine
//              (Qwen 3.8 27B, Q4_K_M and MXFP4, eight layers) every sequence is run alone, and the same sequences are
//              then run as 2, 4 and 8 (and, for the padded decode graphs, 3 to 16) concurrent seats, entering and
//              leaving a step at different times, in either row order: every row's logits hash must equal the solo
//              run's at every step. Prompts are cut into chunks of several widths, alone and with other seats in the
//              call, and one prompt is cut several ways (the GEMM family changes with the pass width); a recurrent
//              model's prompt is cut on group origins of its prompt delta rule (multiples of 16 positions, the rule
//              its engine refuses any other start by), a dense model's anywhere. A recurrent model's prompt and
//              decode rows run different delta rules (a token is a prompt token or a decode token, never both), so
//              its one-token prompt pass is held to the tail inside a wider prompt pass, not to a decode step.
//              The `synthetic_*` tests (random Q4_K weights, no model file, every flash head width) guard coverage,
//              determinism and row-versus-batch independence, NOT the attention summation order: the int8-quantised
//              activations absorb its differences. The order guard is the kernel-level `flash_order` test in
//              `src/emitter/kernels/paged_flash_split.rs`.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia
//          --test batch_invariance -- --ignored --nocapture --test-threads=1
// Environment: TENTA_BIELIK, TENTA_QWEN_Q4K, TENTA_QWEN_MXFP4 name the model files (a missing file fails its test).
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use std::cell::Cell;
use std::path::Path;
use std::sync::Arc;

use tenta_backend_nvidia::dense::{DenseEngine, DenseShape};
use tenta_backend_nvidia::driver::{Card, Driver};
use tenta_backend_nvidia::emitter::kernels::paged_flash_decode::paged_flash_decode_effective_split;
use tenta_backend_nvidia::emitter::kernels::recurrence::StateFormat;
use tenta_backend_nvidia::engine::{
    CUDA_POOL_BLOCK_POSITIONS, Engine, EngineError, EngineLimits, GgufSource, KQuantWeight,
    MixedRun, StepRow, WeightKind, WeightSource,
};
use tenta_backend_nvidia::kernel::Target;
use tenta_backend_nvidia::loader::GgufFile;
use tenta_backend_nvidia::tp::{ExchangeWire, TensorGroup};

fn bielik_file() -> &'static str {
    tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf")
}
fn qwen_q4k_file() -> &'static str {
    tenta_test_models::path("bench/Qwen3.8-27B-Q4_K_M.gguf")
}
fn qwen_mxfp4_file() -> &'static str {
    tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf")
}
fn qwen35_08b_file() -> &'static str {
    tenta_test_models::cached("qwen3.5-0.8b-q4km/Qwen3.5-0.8B-Q4_K_M.gguf")
}
fn qwen35_4b_file() -> &'static str {
    tenta_test_models::cached("qwen3.5-4b-q4km/Qwen3.5-4B-Q4_K_M.gguf")
}

const LAYERS: usize = 8;
const SEATS: usize = 32;
const PADDED_COUNTS: [u32; 8] = [3, 8, 9, 11, 13, 21, 25, 32];
const PROMPT_LEN: usize = 300;
const MAX_POSITIONS: usize = 720;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn tokens(seed: u64, len: usize, vocabulary: u64) -> Vec<u32> {
    let mut rng = Rng(seed);
    (0..len)
        .map(|_| 1 + (rng.next() % (vocabulary - 1)) as u32)
        .collect()
}

/// The bits of a logits row, folded to one word; a row holding a NaN or an infinity is refused, so no digest of a broken
/// run is ever compared or frozen as a golden.
fn fingerprint(logits: &[f32]) -> u64 {
    assert!(
        logits.iter().all(|value| value.is_finite()),
        "a logits row holds a non-finite value"
    );
    logits.iter().fold(0xcbf2_9ce4_8422_2325, |hash, value| {
        (hash ^ u64::from(value.to_bits())).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// `len` tokens that are pairwise different (a drawn token already in the sequence is drawn again). A repeated token
/// makes the attention of the later step a weighted mean of equal value rows, which is that row whatever the context
/// is, so a step could not tell its context from the earlier step's and two steps could share a row bit for bit.
fn distinct_tokens(seed: u64, len: usize, vocabulary: u64) -> Vec<u32> {
    assert!(
        (len as u64) < vocabulary,
        "fewer tokens than the sequence needs"
    );
    let mut rng = Rng(seed);
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let token = 1 + (rng.next() % (vocabulary - 1)) as u32;
        if seen.insert(token) {
            out.push(token);
        }
    }
    out
}

/// The engine calls a family answers; the tests are written once over them.
trait RowInvarianceSubject {
    fn set_table(&mut self, slot: usize, row: &[u32]);
    fn reset(&mut self, slot: usize);
    fn decode(&mut self, rows: &[StepRow]);
    fn chunk(&mut self, rows: &[StepRow], width: usize, prompt: bool);
    fn row_fingerprint(&self, row: usize) -> u64;
    /// Pads decode steps to the engine's recorded counts (`true`) or records every count exactly; false if the
    /// engine has no such choice.
    fn pad_graphs(&mut self, padded: bool) -> Option<usize>;
    fn half_prompt(&mut self, on: bool) -> bool;
    /// Whether the subject runs a recurrence, whose prompt starts on a group origin (16 positions).
    fn recurrent(&self) -> bool {
        false
    }
}

impl RowInvarianceSubject for DenseEngine {
    fn set_table(&mut self, slot: usize, row: &[u32]) {
        self.set_table_row(slot, row).unwrap();
    }
    fn reset(&mut self, _slot: usize) {}
    fn decode(&mut self, rows: &[StepRow]) {
        self.step(rows, 1).unwrap();
    }
    fn chunk(&mut self, rows: &[StepRow], width: usize, prompt: bool) {
        if prompt {
            self.step_prompt(rows, width).unwrap();
        } else {
            self.step(rows, width).unwrap();
        }
    }
    fn row_fingerprint(&self, row: usize) -> u64 {
        fingerprint(&self.logits(row).unwrap())
    }
    fn pad_graphs(&mut self, _padded: bool) -> Option<usize> {
        None
    }
    fn half_prompt(&mut self, on: bool) -> bool {
        self.set_half_prompt_attention(on).is_ok()
    }
}

impl RowInvarianceSubject for Engine {
    fn set_table(&mut self, slot: usize, row: &[u32]) {
        self.set_table_row(slot, row).unwrap();
    }
    fn reset(&mut self, slot: usize) {
        self.reset_slot(slot).unwrap();
    }
    fn decode(&mut self, rows: &[StepRow]) {
        self.step(rows, 1).unwrap();
    }
    fn chunk(&mut self, rows: &[StepRow], width: usize, prompt: bool) {
        if prompt {
            self.step_prompt(rows, width, false).unwrap();
        } else {
            self.step(rows, width).unwrap();
        }
    }
    fn row_fingerprint(&self, row: usize) -> u64 {
        fingerprint(&self.logits(row).unwrap())
    }
    fn pad_graphs(&mut self, padded: bool) -> Option<usize> {
        if padded {
            self.set_graph_counts(&PADDED_COUNTS).unwrap();
        } else {
            self.set_graph_counts(&[]).unwrap();
        }
        Some(self.record_decode_graphs(SEATS).unwrap())
    }
    fn half_prompt(&mut self, on: bool) -> bool {
        self.set_half_prompt_attention(on).is_ok()
    }
    fn recurrent(&self) -> bool {
        Engine::recurrent(self)
    }
}

fn open_card() -> Arc<Card> {
    Driver::load().unwrap().open(0).expect("open card 0")
}

fn limits() -> EngineLimits {
    limits_of(SEATS, MAX_POSITIONS, PROMPT_LEN.max(SEATS * 33))
}

fn limits_of(seats: usize, positions: usize, max_rows: usize) -> EngineLimits {
    paged_limits_of(seats, 0, positions, max_rows)
}

fn paged_limits_of(
    seats: usize,
    state_pages: usize,
    positions: usize,
    max_rows: usize,
) -> EngineLimits {
    let max_blocks = positions.div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
    EngineLimits {
        seats,
        pool_blocks: seats * max_blocks,
        max_blocks,
        max_rows,
        verify_lanes: 0,
        state_pages,
        attention_accumulate: None,
    }
}

fn identity_tables(subject: &mut dyn RowInvarianceSubject) {
    identity_tables_of(subject, SEATS, limits().max_blocks);
}

fn identity_tables_of(subject: &mut dyn RowInvarianceSubject, seats: usize, max_blocks: usize) {
    for slot in 0..seats {
        let row: Vec<u32> = (0..max_blocks)
            .map(|b| (slot * max_blocks + b) as u32)
            .collect();
        subject.set_table(slot, &row);
    }
}

fn step_row(slot: usize, token: u32, position: usize) -> StepRow {
    StepRow {
        slot: slot as u32,
        token,
        position: position as u32,
    }
}

/// Every sequence alone, one token a step: its logits fingerprint at every step.
fn solo_decode(subject: &mut dyn RowInvarianceSubject, sequences: &[Vec<u32>]) -> Vec<Vec<u64>> {
    sequences
        .iter()
        .enumerate()
        .map(|(slot, sequence)| {
            subject.reset(slot);
            sequence
                .iter()
                .enumerate()
                .map(|(position, &token)| {
                    subject.decode(&[step_row(slot, token, position)]);
                    subject.row_fingerprint(0)
                })
                .collect()
        })
        .collect()
}

/// The first `seats` sequences as concurrent seats, seat `i` entering at step `enter(i)`: every row's fingerprint
/// against the solo run's.
fn concurrent_decode(
    subject: &mut dyn RowInvarianceSubject,
    sequences: &[Vec<u32>],
    solo: &[Vec<u64>],
    seats: usize,
    stagger: usize,
    reversed: bool,
    label: &str,
) {
    for slot in 0..seats {
        subject.reset(slot);
    }
    let end = (0..seats)
        .map(|i| i * stagger + sequences[i].len())
        .max()
        .unwrap();
    for step in 0..end {
        let mut rows: Vec<StepRow> = (0..seats)
            .filter(|&i| step >= i * stagger && step - i * stagger < sequences[i].len())
            .map(|i| {
                let position = step - i * stagger;
                step_row(i, sequences[i][position], position)
            })
            .collect();
        if reversed {
            rows.reverse();
        }
        if rows.is_empty() {
            continue;
        }
        subject.decode(&rows);
        for (r, row) in rows.iter().enumerate() {
            let slot = row.slot as usize;
            assert_eq!(
                subject.row_fingerprint(r),
                solo[slot][row.position as usize],
                "{label}: {seats} seats, stagger {stagger}, reversed {reversed}: seat {slot} position {} \
                 of a step of {} rows",
                row.position,
                rows.len()
            );
        }
    }
}

/// The engine's pass width in rows: a decode step of more rows is cut into calls of this many (the plugin does it
/// in `ServedModel::decode_then`), and every row must be the row it is alone whichever call carries it.
const PASS_ROWS: usize = tenta_backend_nvidia::engine::PASS_LOGIT_ROWS;

/// `seats` seats of one short sequence each, every one alone first, then all together cut into calls of at most
/// `PASS_ROWS` rows (`seats` = 128 is one call, 200 two, with the second call's rows at other positions of the logits
/// than their step's), in either row order and with the seats entering a step apart: every row's fingerprint equals the
/// solo run's.
fn many_seats_match_solo(
    subject: &mut dyn RowInvarianceSubject,
    vocabulary: u64,
    label: &str,
    seats: usize,
    max_blocks: usize,
) {
    identity_tables_of(subject, seats, max_blocks);
    let sequences: Vec<Vec<u32>> = (0..seats)
        .map(|i| tokens(101 + i as u64, 6 + i % 3, vocabulary))
        .collect();
    let solo = solo_decode(subject, &sequences);
    let calls = Cell::new(0_usize);
    for (stagger, reversed) in [(0, false), (0, true), (1, false)] {
        for slot in 0..seats {
            subject.reset(slot);
        }
        let end = (0..seats)
            .map(|i| i * stagger / 16 + sequences[i].len())
            .max()
            .unwrap();
        for step in 0..end {
            let mut rows: Vec<StepRow> = (0..seats)
                .filter(|&i| {
                    let start = i * stagger / 16;
                    step >= start && step - start < sequences[i].len()
                })
                .map(|i| {
                    let position = step - i * stagger / 16;
                    step_row(i, sequences[i][position], position)
                })
                .collect();
            if reversed {
                rows.reverse();
            }
            for call in rows.chunks(PASS_ROWS) {
                calls.set(calls.get() + 1);
                subject.decode(call);
                for (r, row) in call.iter().enumerate() {
                    let slot = row.slot as usize;
                    assert_eq!(
                        subject.row_fingerprint(r),
                        solo[slot][row.position as usize],
                        "{label}: {seats} seats, stagger {stagger}, reversed {reversed}: seat {slot} \
                         position {} in a call of {} rows of a step of {}",
                        row.position,
                        call.len(),
                        rows.len()
                    );
                }
            }
        }
    }
    assert!(
        seats <= PASS_ROWS || calls.get() > 3 * 6,
        "{label}: a step of {seats} rows was never cut into calls"
    );
}

fn decode_rows_match_solo(subject: &mut dyn RowInvarianceSubject, vocabulary: u64, label: &str) {
    identity_tables(subject);
    let sequences: Vec<Vec<u32>> = (0..SEATS)
        .map(|i| tokens(11 + i as u64, 24 + 2 * i, vocabulary))
        .collect();
    for padded in [false, true] {
        let exact = subject.pad_graphs(false);
        if padded && exact.is_none() {
            break;
        }
        let solo = solo_decode(subject, &sequences);
        if padded {
            let recorded = subject.pad_graphs(true).unwrap();
            assert_eq!(
                recorded,
                PADDED_COUNTS.len(),
                "{label}: the padded decode graphs were not recorded (graphs off, or no room on the card)"
            );
        }
        let name = format!("{label} graphs padded {padded}");
        for seats in [2, 3, 4, 5, 8, 9, 12, 16, 17, 22, 26, 32] {
            for (stagger, reversed) in [(0, false), (0, true), (2, false)] {
                concurrent_decode(subject, &sequences, &solo, seats, stagger, reversed, &name);
            }
        }
    }
}

/// `seats` equal prompts cut into chunks of `width`, in one call a chunk; the last row of every chunk and the decode
/// steps after it against the same cut of one seat alone.
fn chunked_prompts_match_solo(
    subject: &mut dyn RowInvarianceSubject,
    vocabulary: u64,
    label: &str,
    prompt: bool,
) {
    identity_tables(subject);
    subject.pad_graphs(false);
    // a recurrent model's chunks start on group origins
    let (length, widths): (usize, &[usize]) = if subject.recurrent() {
        (96, &[16, 32, 48])
    } else {
        (66, &[2, 6, 11, 22, 33])
    };
    let prompts: Vec<Vec<u32>> = (0..8)
        .map(|i| tokens(101 + i as u64, length + 6, vocabulary))
        .collect();
    let run =
        |subject: &mut dyn RowInvarianceSubject, seats: &[usize], width: usize| -> Vec<Vec<u64>> {
            let mut seen = vec![Vec::new(); seats.len()];
            for &slot in seats {
                subject.reset(slot);
            }
            for first in (0..length).step_by(width) {
                let rows: Vec<StepRow> = seats
                    .iter()
                    .flat_map(|&slot| {
                        let prompts = &prompts;
                        (0..width).map(move |t| step_row(slot, prompts[slot][first + t], first + t))
                    })
                    .collect();
                subject.chunk(&rows, width, prompt);
                for (k, fingerprints) in seen.iter_mut().enumerate() {
                    fingerprints.push(subject.row_fingerprint(k * width + width - 1));
                }
            }
            for t in length..length + 6 {
                let rows: Vec<StepRow> = seats
                    .iter()
                    .map(|&slot| step_row(slot, prompts[slot].get(t).copied().unwrap(), t))
                    .collect();
                subject.decode(&rows);
                for (k, fingerprints) in seen.iter_mut().enumerate() {
                    fingerprints.push(subject.row_fingerprint(k));
                }
            }
            seen
        };
    for &width in widths {
        let solo: Vec<Vec<u64>> = (0..8)
            .map(|slot| run(subject, &[slot], width).remove(0))
            .collect();
        for seats in [2usize, 4, 8] {
            let slots: Vec<usize> = (0..seats).collect();
            let together = run(subject, &slots, width);
            for (k, got) in together.iter().enumerate() {
                assert_eq!(
                    got, &solo[k],
                    "{label} (prompt kernels {prompt}): chunks of {width}, {seats} seats, seat {k}"
                );
            }
        }
    }
}

/// One prompt of `PROMPT_LEN` tokens cut several ways: the last chunk's last row and the next decode step answer the
/// same bits whatever the cut.
fn prompt_cuts_agree(
    subject: &mut dyn RowInvarianceSubject,
    vocabulary: u64,
    label: &str,
    prompt: bool,
) {
    identity_tables(subject);
    subject.pad_graphs(false);
    let text = tokens(555, PROMPT_LEN + 1, vocabulary);
    let anywhere: [&[usize]; 8] = [
        &[299, 1],
        &[1, 299],
        &[300],
        &[256, 44],
        &[129, 171],
        &[64, 64, 64, 64, 44],
        &[100, 100, 100],
        &[33, 267],
    ];
    // a recurrent model's prompt is cut on group origins only (every piece but the last a multiple of 16)
    let on_origins: [&[usize]; 8] = [
        &[288, 12],
        &[16, 284],
        &[300],
        &[256, 44],
        &[128, 172],
        &[64, 64, 64, 64, 44],
        &[96, 96, 108],
        &[32, 268],
    ];
    let cuts = if subject.recurrent() {
        on_origins
    } else {
        anywhere
    };
    let mut reference: Option<(u64, u64)> = None;
    for cut in cuts {
        subject.reset(0);
        let mut first = 0;
        for &width in cut {
            let rows: Vec<StepRow> = (first..first + width)
                .map(|p| step_row(0, text[p], p))
                .collect();
            subject.chunk(&rows, width, prompt);
            first += width;
        }
        let last = subject.row_fingerprint(cut[cut.len() - 1] - 1);
        subject.decode(&[step_row(0, text[PROMPT_LEN], PROMPT_LEN)]);
        let next = subject.row_fingerprint(0);
        match reference {
            None => reference = Some((last, next)),
            Some(expected) => assert_eq!(
                (last, next),
                expected,
                "{label} (prompt kernels {prompt}): the prompt cut as {cut:?}"
            ),
        }
    }
}

/// **The model file a test opens, or `None` after a skip line naming it**, where this machine lacks it: a test of a
/// model that is not here returns (a skip, read as one by the end-run scripts), and a file that is here but does not
/// open still fails the test.
fn open_model(path: &str) -> Option<GgufFile> {
    model_is_here(path).then(|| GgufFile::open(path).unwrap_or_else(|e| panic!("{path}: {e:?}")))
}

/// Whether the model file `path` is on this machine; where it is not, the test's skip line names it.
fn model_is_here(path: &str) -> bool {
    let here = std::path::Path::new(path).is_file();
    if !here {
        eprintln!("SKIPPED: {path} is not here");
    }
    here
}

fn dense(e4m3: bool) -> Option<(DenseEngine, u64)> {
    let path = std::env::var("TENTA_BIELIK").unwrap_or_else(|_| bielik_file().to_owned());
    let mut file = open_model(&path)?;
    let mut engine =
        DenseEngine::from_gguf(&open_card(), &mut file, limits(), Some(LAYERS)).unwrap();
    if e4m3 {
        engine.set_kv_e4m3().unwrap();
    }
    Some((engine, 32_000))
}

fn hybrid(variable: &str, default: &str, e4m3: bool) -> Option<(Engine, u64)> {
    let path = std::env::var(variable).unwrap_or_else(|_| default.to_owned());
    let mut file = open_model(&path)?;
    let card = open_card();
    let engine = if e4m3 {
        let shape = Engine::shape_of(&file).unwrap();
        Engine::from_source_in_kv(
            &card,
            &shape,
            &mut GgufSource(&mut file),
            limits(),
            Some(LAYERS),
            StateFormat::F32,
            true,
        )
        .unwrap()
    } else {
        Engine::from_gguf(&card, &mut file, limits(), Some(LAYERS)).unwrap()
    };
    Some((engine, 240_000))
}

/// `half_prompt`: whether the engine must accept the half-probability prompt attention (`None`: either answer is
/// allowed, and the prompt pass with it runs only if it is accepted).
fn all_checks(
    subject: &mut dyn RowInvarianceSubject,
    vocabulary: u64,
    label: &str,
    half_prompt: Option<bool>,
) {
    decode_rows_match_solo(subject, vocabulary, label);
    for prompt in [false, true] {
        if prompt {
            let accepted = subject.half_prompt(true);
            if let Some(expected) = half_prompt {
                assert_eq!(
                    accepted, expected,
                    "{label}: the half-probability prompt attention"
                );
            }
            if !accepted {
                eprintln!(
                    "{label}: the half-probability prompt attention is not built; its pass is not run"
                );
                continue;
            }
        }
        chunked_prompts_match_solo(subject, vocabulary, label, prompt);
        prompt_cuts_agree(subject, vocabulary, label, prompt);
        if prompt {
            subject.half_prompt(false);
        }
    }
}

/// Coverage, determinism and row-versus-batch fixture, NOT a summation-order guard (see the file header). A llama model of random Q4_K weights (two layers, 16 query heads over 2 key heads of the given width, so the decode split is the fine 64 positions and every prompt crosses splits): the flash
/// attention's head widths need no file.
struct SyntheticDense {
    shape: DenseShape,
}

impl SyntheticDense {
    fn new(head_dim: u32) -> Self {
        Self {
            shape: DenseShape {
                layers: 2,
                hidden: 512,
                q_heads: 16,
                kv_heads: 2,
                head_dim,
                rope_base: 10_000.0,
                eps: 1e-5,
                feed_forward: 768,
                vocabulary: 512,
            },
        }
    }
}

impl WeightSource for SyntheticDense {
    fn scalar(&mut self, _name: &str) -> Result<Option<f32>, EngineError> {
        Ok(None)
    }
    fn mxfp4(
        &mut self,
        name: &str,
    ) -> Result<tenta_backend_nvidia::engine::Mxfp4Weight, EngineError> {
        Err(EngineError(format!("{name}: no MXFP4 here")))
    }
    fn kind(&mut self, _name: &str) -> Result<WeightKind, EngineError> {
        Ok(WeightKind::Q4K)
    }
    fn kquant(&mut self, name: &str) -> Result<KQuantWeight, EngineError> {
        let s = &self.shape;
        let (attention, kv) = (s.q_heads * s.head_dim, s.kv_heads * s.head_dim);
        let (k, n) = match name.rsplit('.').nth(1).unwrap_or(name) {
            "token_embd" | "output" => (s.hidden, s.vocabulary),
            "attn_q" => (s.hidden, attention),
            "attn_k" | "attn_v" => (s.hidden, kv),
            "attn_output" => (attention, s.hidden),
            "ffn_gate" | "ffn_up" => (s.hidden, s.feed_forward),
            "ffn_down" => (s.feed_forward, s.hidden),
            other => return Err(EngineError(format!("{name}: no tensor {other}"))),
        };
        let mut rng = Rng(name.bytes().fold(0x9e37_79b9_7f4a_7c15, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        }));
        let blocks = n as usize * (k as usize / 256);
        let mut raw = Vec::with_capacity(blocks * 144);
        for _ in 0..blocks {
            // d and dmin are small finite halves; the scales and the 4-bit codes are random bytes
            for _ in 0..2 {
                let half = 0x1c00 + (rng.next() % 0x800) as u16;
                raw.extend_from_slice(&half.to_le_bytes());
            }
            raw.extend((0..140).map(|_| rng.next() as u8));
        }
        Ok(KQuantWeight { raw, k, n })
    }
    fn bf16(&mut self, name: &str) -> Result<Vec<u8>, EngineError> {
        Err(EngineError(format!("{name}: no BF16 here")))
    }
    fn f32s(&mut self, _name: &str) -> Result<Vec<u8>, EngineError> {
        Ok((0..self.shape.hidden)
            .flat_map(|_| 1.0f32.to_le_bytes())
            .collect())
    }
}

/// [`synthetic_dense`] over a served window of `positions` and `seats` seats.
fn synthetic_dense_window(head_dim: u32, positions: usize, seats: usize) -> DenseEngine {
    let mut source = SyntheticDense::new(head_dim);
    let shape = source.shape;
    DenseEngine::from_source_kv(
        &open_card(),
        &shape,
        &mut source,
        limits_of(seats, positions, 8 * seats),
        None,
        false,
    )
    .unwrap_or_else(|e| panic!("width {head_dim}: {e}"))
}

fn synthetic_dense(head_dim: u32, e4m3: bool) -> (DenseEngine, u64) {
    let mut source = SyntheticDense::new(head_dim);
    let shape = source.shape;
    let engine =
        DenseEngine::from_source_kv(&open_card(), &shape, &mut source, limits(), None, e4m3)
            .unwrap_or_else(|e| panic!("width {head_dim}: {e}"));
    (engine, u64::from(shape.vocabulary))
}

const FLASH_WIDTHS: [u32; 10] = [64, 80, 96, 112, 128, 144, 160, 192, 224, 256];

#[test]
#[ignore = "opens card 0"]
fn synthetic_dense_rows_do_not_depend_on_their_batch_at_every_flash_width() {
    for width in FLASH_WIDTHS {
        let (mut engine, vocabulary) = synthetic_dense(width, false);
        all_checks(
            &mut engine,
            vocabulary,
            &format!("synthetic-d{width}"),
            None,
        );
    }
}

#[test]
#[ignore = "opens card 0"]
fn synthetic_dense_rows_over_the_e4m3_cache_do_not_depend_on_their_batch() {
    for width in FLASH_WIDTHS {
        let (mut engine, vocabulary) = synthetic_dense(width, true);
        all_checks(
            &mut engine,
            vocabulary,
            &format!("synthetic-e4m3-d{width}"),
            None,
        );
    }
}

#[test]
#[ignore = "opens card 0"]
fn synthetic_dense_decode_row_in_a_prompt_pass_equals_a_decode_step_at_every_flash_width() {
    for width in FLASH_WIDTHS {
        let (mut engine, vocabulary) = synthetic_dense(width, false);
        decode_row_in_a_prompt_pass(&mut engine, vocabulary, &format!("synthetic-d{width}"));
    }
}

/// The name the golden files give an architecture: `sm86`, `sm121a` (the `a` suffix the GB10's PTX target carries).
fn architecture(major: u32, minor: u32) -> String {
    if (major, minor) == (12, 1) {
        "sm121a".to_owned()
    } else {
        format!("sm{major}{minor}")
    }
}

/// Run it with `--exact`: the name is a substring of `solo_digests_match_the_architectures_golden`, and two tests on card 0 at once
/// contend for it.
#[test]
#[ignore = "opens card 0"]
fn synthetic_solo_digests_match_the_architectures_golden() {
    let (major, minor) = Driver::load()
        .unwrap()
        .compute_capability(0)
        .expect("the compute capability of card 0");
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../../evidence/TF-P02-104/solo-digests-widths-{}.txt",
        architecture(major, minor)
    ));
    let writing = std::env::var_os("TENTA_WRITE_DIGESTS").is_some();
    if !writing && !file.exists() {
        eprintln!(
            "SKIPPED: no golden digests for sm_{major}{minor} ({}); write them with TENTA_WRITE_DIGESTS=1",
            file.display()
        );
        return;
    }
    let mut lines = Vec::new();
    for width in FLASH_WIDTHS {
        let (mut engine, vocabulary) = synthetic_dense(width, false);
        lines.extend(golden_lines(
            &mut engine,
            vocabulary,
            &format!("synthetic-d{width}"),
        ));
    }
    for width in FLASH_WIDTHS {
        let (mut engine, vocabulary) = synthetic_dense(width, true);
        lines.extend(golden_lines(
            &mut engine,
            vocabulary,
            &format!("synthetic-e4m3-d{width}"),
        ));
    }
    // the widths' first decode steps differ from one another (a model whose rows came out alike would pin nothing)
    let firsts: Vec<&str> = lines
        .iter()
        .filter(|line| line.contains(" decode 0 "))
        .filter_map(|line| line.rsplit(' ').next())
        .collect();
    let distinct: std::collections::HashSet<&&str> = firsts.iter().collect();
    assert_eq!(
        distinct.len(),
        firsts.len(),
        "two synthetic models give the same first decode digest"
    );
    let text = lines.join("\n") + "\n";
    if writing {
        std::fs::write(&file, text).unwrap();
    } else {
        let golden = std::fs::read_to_string(&file).unwrap();
        assert_eq!(text, golden, "the digests differ from {}", file.display());
    }
}

const MANY_SEATS: [usize; 4] = [128, 129, 200, 256];
const WIDE_POSITIONS: usize = 64;

#[test]
#[ignore = "opens card 0"]
fn synthetic_dense_rows_of_many_seats_do_not_depend_on_their_batch() {
    for seats in MANY_SEATS {
        let mut source = SyntheticDense::new(128);
        let shape = source.shape;
        let wide = limits_of(seats, WIDE_POSITIONS, PROMPT_LEN);
        let mut engine =
            DenseEngine::from_source_kv(&open_card(), &shape, &mut source, wide, None, false)
                .unwrap();
        many_seats_match_solo(
            &mut engine,
            u64::from(shape.vocabulary),
            "synthetic-dense",
            seats,
            wide.max_blocks,
        );
    }
}

#[test]
#[ignore = "opens card 0 and reads the Qwen 3.8 27B Q4_K_M file"]
fn hybrid_rows_of_many_seats_do_not_depend_on_their_batch() {
    let path = std::env::var("TENTA_QWEN_Q4K").unwrap_or_else(|_| qwen_q4k_file().to_owned());
    if !model_is_here(&path) {
        return;
    }
    for seats in MANY_SEATS {
        let mut file = GgufFile::open(&path).unwrap_or_else(|e| panic!("{path}: {e:?}"));
        let wide = limits_of(seats, WIDE_POSITIONS, PROMPT_LEN);
        let mut engine = Engine::from_gguf(&open_card(), &mut file, wide, Some(LAYERS)).unwrap();
        many_seats_match_solo(&mut engine, 240_000, "hybrid-q4k", seats, wide.max_blocks);
    }
}

/// **Prompt chunks packed into one pass answer their solo bits at every pass width** (the pass of 256 rows that runs one
/// chunk a call, and the 512- and 1,024-row passes that pack the chunks of several seats). Six seats with prompts of 300,
/// 290, 261, 130, 77 and 40 tokens, cut in chunks of 256, for the family the sm_86 wide-pass rule selects (Qwen 3.5 0.8B) and the 4B, which a wider table entry would select: each seat alone through the prompt kernels on a 256-row engine
/// gives the reference fingerprint of every chunk's last row and of the next decode steps; the same seats packed
/// greedily into passes of `pass` rows (one chunk a seat a call) on an engine of that width, then decoded together as one
/// mixed pass, must answer the same bits.
///
/// **Mutation.** Make the delta-rule chain's grid depend on the seats of the pass, or let the pass width choose a product
/// family: this fails at the width that changed.
#[test]
#[ignore = "opens card 0 and reads the Qwen 3.5 0.8B and 4B Q4_K_M files"]
fn hybrid_chunks_packed_into_one_pass_answer_their_solo_bits_at_every_pass_width() {
    for path in [qwen35_08b_file(), qwen35_4b_file()] {
        packed_chunks_match_solo_at_every_pass_width(path);
    }
}

fn packed_chunks_match_solo_at_every_pass_width(path: &str) {
    if !model_is_here(path) {
        return;
    }
    const CHUNK: usize = 256;
    const DECODES: usize = 3;
    let lengths = [300usize, 290, 261, 130, 77, 40];
    let seats = lengths.len();
    let prompts: Vec<Vec<u32>> = lengths
        .iter()
        .enumerate()
        .map(|(i, &length)| tokens(701 + i as u64, length + DECODES, 240_000))
        .collect();
    let cuts = |length: usize| -> Vec<(usize, usize)> {
        (0..length)
            .step_by(CHUNK)
            .map(|first| (first, CHUNK.min(length - first)))
            .collect()
    };
    let open = |max_rows: usize| {
        let mut file = GgufFile::open(path).unwrap_or_else(|e| panic!("{path}: {e:?}"));
        let limits = limits_of(seats, MAX_POSITIONS, max_rows);
        let mut engine = Engine::from_gguf(&open_card(), &mut file, limits, Some(LAYERS)).unwrap();
        identity_tables_of(&mut engine, seats, limits.max_blocks);
        engine
    };

    let mut alone = open(CHUNK);
    let mut solo: Vec<Vec<u64>> = Vec::new();
    for slot in 0..seats {
        alone.reset_slot(slot).unwrap();
        let mut seen = Vec::new();
        for (first, width) in cuts(lengths[slot]) {
            let rows: Vec<StepRow> = (first..first + width)
                .map(|p| step_row(slot, prompts[slot][p], p))
                .collect();
            alone.step_prompt(&rows, width, false).unwrap();
            seen.push(fingerprint(&alone.logits(width - 1).unwrap()));
        }
        for step in 0..DECODES {
            let p = lengths[slot] + step;
            alone
                .step(&[step_row(slot, prompts[slot][p], p)], 1)
                .unwrap();
            seen.push(fingerprint(&alone.logits(0).unwrap()));
        }
        solo.push(seen);
    }
    drop(alone);

    for pass in [CHUNK, 512, 1024] {
        let mut engine = open(pass);
        for slot in 0..seats {
            engine.reset_slot(slot).unwrap();
        }
        let mut queue: Vec<(usize, usize, usize, usize)> = Vec::new();
        let depth = cuts(lengths[0]).len();
        for index in 0..depth {
            for (slot, &length) in lengths.iter().enumerate() {
                if let Some(&(first, width)) = cuts(length).get(index) {
                    queue.push((slot, index, first, width));
                }
            }
        }
        let mut got: Vec<Vec<u64>> = vec![Vec::new(); seats];
        let mut calls = 0;
        let mut at = 0;
        while at < queue.len() {
            let mut call: Vec<(usize, usize, usize, usize)> = Vec::new();
            let mut rows = 0;
            while let Some(&item) = queue.get(at) {
                if rows + item.3 > pass || call.iter().any(|taken| taken.0 == item.0) {
                    break;
                }
                rows += item.3;
                call.push(item);
                at += 1;
            }
            let runs: Vec<MixedRun<'_>> = call
                .iter()
                .map(|&(slot, _, first, width)| MixedRun {
                    slot: slot as u32,
                    first: first as u32,
                    tokens: &prompts[slot][first..first + width],
                    decode: false,
                })
                .collect();
            let mut end = 0;
            let heads: Vec<u32> = call
                .iter()
                .map(|item| {
                    end += item.3;
                    (end - 1) as u32
                })
                .collect();
            engine.step_runs(&runs, &heads).unwrap();
            for (k, item) in call.iter().enumerate() {
                got[item.0].push(fingerprint(&engine.logits(k).unwrap()));
            }
            calls += 1;
        }
        if pass > CHUNK {
            assert!(calls < queue.len(), "pass {pass}: no call held two chunks");
        }
        for step in 0..DECODES {
            let tokens_of: Vec<[u32; 1]> = (0..seats)
                .map(|slot| [prompts[slot][lengths[slot] + step]])
                .collect();
            let runs: Vec<MixedRun<'_>> = (0..seats)
                .map(|slot| MixedRun {
                    slot: slot as u32,
                    first: (lengths[slot] + step) as u32,
                    tokens: &tokens_of[slot],
                    decode: true,
                })
                .collect();
            let heads: Vec<u32> = (0..seats as u32).collect();
            engine.step_runs(&runs, &heads).unwrap();
            for (slot, seen) in got.iter_mut().enumerate() {
                seen.push(fingerprint(&engine.logits(slot).unwrap()));
            }
        }
        for slot in 0..seats {
            assert_eq!(
                got[slot], solo[slot],
                "pass of {pass} rows: seat {slot} ({} tokens) differs from its solo run",
                lengths[slot]
            );
        }
    }
}

/// **Recurrent state pages**: sixteen seats over four pages. Each group of four seats takes its pages at its first step
/// (no reset: a page used by an earlier group is zeroed when it is taken again), steps together in either row order and
/// gives its pages back; every row's fingerprint equals the same seat alone on an engine with a page a seat. A fifth
/// live seat is refused by name, and the pool's free count follows takes and gives.
///
/// **Mutation.** Do not zero a page taken again (`zero_if_dirty` behind `RecurrentPagePool::take`), or translate the
/// `slots` array with the seat's id: this fails.
#[test]
#[ignore = "opens card 0 and reads the Qwen 3.8 27B Q4_K_M file"]
fn hybrid_rows_over_fewer_state_pages_than_seats_are_the_rows_they_are_alone() {
    let path = std::env::var("TENTA_QWEN_Q4K").unwrap_or_else(|_| qwen_q4k_file().to_owned());
    if !model_is_here(&path) {
        return;
    }
    let seats = 16;
    let open = |pages| {
        let mut file = GgufFile::open(&path).unwrap_or_else(|e| panic!("{path}: {e:?}"));
        let wide = paged_limits_of(seats, pages, 64, PROMPT_LEN);
        (
            Engine::from_gguf(&open_card(), &mut file, wide, Some(LAYERS)).unwrap(),
            wide.max_blocks,
        )
    };
    let (mut alone, max_blocks) = open(0);
    identity_tables_of(&mut alone, seats, max_blocks);
    let sequences: Vec<Vec<u32>> = (0..seats)
        .map(|i| tokens(301 + i as u64, 10 + i % 3, 240_000))
        .collect();
    let solo = solo_decode(&mut alone, &sequences);
    drop(alone);
    let (mut paged, max_blocks) = open(4);
    identity_tables_of(&mut paged, seats, max_blocks);
    assert_eq!(paged.state_pages_free(), (4, 4));
    let groups = [[3, 9, 12, 1], [0, 15, 4, 7], [2, 5, 6, 8], [10, 11, 13, 14]];
    for (turn, group) in groups.iter().enumerate() {
        let end = group.iter().map(|&i| sequences[i].len()).max().unwrap();
        for step in 0..end {
            let mut rows: Vec<StepRow> = group
                .iter()
                .filter(|&&i| step < sequences[i].len())
                .map(|&i| step_row(i, sequences[i][step], step))
                .collect();
            if turn % 2 == 1 {
                rows.reverse();
            }
            if step == 1 && turn == 0 {
                let fifth = [step_row(5, 1, 0)];
                let refused = paged.step(&fifth, 1);
                assert!(
                    refused.is_err_and(|e| e.0.contains("recurrent state page")),
                    "a fifth live seat was not refused by name"
                );
            }
            paged.step(&rows, 1).unwrap();
            for (r, row) in rows.iter().enumerate() {
                assert_eq!(
                    fingerprint(&paged.logits(r).unwrap()),
                    solo[row.slot as usize][row.position as usize],
                    "turn {turn}: seat {} position {} over four pages",
                    row.slot,
                    row.position
                );
            }
        }
        assert_eq!(paged.state_pages_free(), (4, 0));
        for &i in group {
            paged.release_state_page(i);
        }
        assert_eq!(paged.state_pages_free(), (4, 4));
    }
}

#[test]
#[ignore = "opens card 0 and reads the Bielik 7B file"]
fn dense_rows_do_not_depend_on_their_batch() {
    let Some((mut engine, vocabulary)) = dense(false) else {
        return;
    };
    all_checks(&mut engine, vocabulary, "dense f16 cache", Some(true));
}

#[test]
#[ignore = "opens card 0 and reads the Bielik 7B file"]
fn dense_rows_over_the_e4m3_cache_do_not_depend_on_their_batch() {
    let Some((mut engine, vocabulary)) = dense(true) else {
        return;
    };
    all_checks(&mut engine, vocabulary, "dense e4m3 cache", None);
}

#[test]
#[ignore = "opens card 0 and reads the Qwen 3.8 27B Q4_K_M file"]
fn hybrid_kquant_rows_do_not_depend_on_their_batch() {
    let Some((mut engine, vocabulary)) = hybrid("TENTA_QWEN_Q4K", qwen_q4k_file(), false) else {
        return;
    };
    all_checks(&mut engine, vocabulary, "hybrid Q4_K_M", Some(true));
}

#[test]
#[ignore = "opens card 0 and reads the Qwen 3.8 27B MXFP4 file"]
fn hybrid_mxfp4_rows_do_not_depend_on_their_batch() {
    let Some((mut engine, vocabulary)) = hybrid("TENTA_QWEN_MXFP4", qwen_mxfp4_file(), false)
    else {
        return;
    };
    all_checks(&mut engine, vocabulary, "hybrid MXFP4", Some(true));
}

#[test]
#[ignore = "opens card 0 and reads the Qwen 3.8 27B MXFP4 file"]
fn hybrid_rows_over_the_e4m3_cache_do_not_depend_on_their_batch() {
    let Some((mut engine, vocabulary)) = hybrid("TENTA_QWEN_MXFP4", qwen_mxfp4_file(), true) else {
        return;
    };
    all_checks(&mut engine, vocabulary, "hybrid MXFP4 e4m3 cache", None);
}

/// A decode row answers the same bits alone as a decode step and as a one-token chunk of a prompt pass (how a mixed
/// round carries it), over several seats at once.
fn decode_row_in_a_prompt_pass(
    subject: &mut dyn RowInvarianceSubject,
    vocabulary: u64,
    label: &str,
) {
    identity_tables(subject);
    subject.pad_graphs(false);
    assert!(
        subject.half_prompt(true),
        "{label}: the half-probability prompt attention"
    );
    // past every split of the decode attention (256 positions a split, 64 on a small key-head count)
    let length = 700usize;
    let text: Vec<Vec<u32>> = (0..4)
        .map(|i| tokens(900 + i, length + 1, vocabulary))
        .collect();
    let fill = |subject: &mut dyn RowInvarianceSubject, seats: usize| {
        for (slot, text) in text.iter().enumerate().take(seats) {
            subject.reset(slot);
            for first in (0..length).step_by(350) {
                let rows: Vec<StepRow> = (first..first + 350)
                    .map(|p| step_row(slot, text[p], p))
                    .collect();
                subject.chunk(&rows, 350, true);
            }
        }
    };
    let last: Vec<Vec<StepRow>> = (1..=4)
        .map(|seats| {
            (0..seats)
                .map(|slot| step_row(slot, text[slot][length], length))
                .collect()
        })
        .collect();
    for seats in [1usize, 2, 4] {
        fill(subject, seats);
        subject.decode(&last[seats - 1]);
        let decoded: Vec<u64> = (0..seats).map(|k| subject.row_fingerprint(k)).collect();
        fill(subject, seats);
        subject.chunk(&last[seats - 1], 1, true);
        for (k, expected) in decoded.iter().enumerate() {
            assert_eq!(
                subject.row_fingerprint(k),
                *expected,
                "{label}: a decode row in a one-token prompt pass of {seats} seats, seat {k}"
            );
        }
    }
}

/// **A recurrent model's one-token prompt pass is a prompt row**: with the half-probability prompt attention on, every
/// seat of 1, 2 or 4 filled to 704 positions (two prompt passes of 352, on group origins) answers its next token in one
/// one-token prompt pass of all the seats bit for bit as the same token at the end of its own 353-row prompt pass, the prompt delta rule's
/// groups and the prompt attention being a function of the row alone; the decode step's per-token rule is another
/// algorithm (the documented exception), so it is not the reference here.
fn prompt_tail_in_a_one_token_pass(
    subject: &mut dyn RowInvarianceSubject,
    vocabulary: u64,
    label: &str,
) {
    identity_tables(subject);
    subject.pad_graphs(false);
    assert!(
        subject.half_prompt(true),
        "{label}: the half-probability prompt attention"
    );
    // past every split of the decode attention (256 positions a split, 64 on a small key-head count)
    let length = 704usize;
    let text: Vec<Vec<u32>> = (0..4)
        .map(|i| tokens(900 + i, length + 1, vocabulary))
        .collect();
    let prompt =
        |subject: &mut dyn RowInvarianceSubject, slot: usize, first: usize, width: usize| {
            let rows: Vec<StepRow> = (first..first + width)
                .map(|p| step_row(slot, text[slot][p], p))
                .collect();
            subject.chunk(&rows, width, true);
        };
    // each seat's next token at the end of a 353-row prompt pass
    let wide: Vec<u64> = (0..4)
        .map(|slot| {
            subject.reset(slot);
            prompt(subject, slot, 0, 352);
            prompt(subject, slot, 352, 353);
            subject.row_fingerprint(352)
        })
        .collect();
    for seats in [1usize, 2, 4] {
        for slot in 0..seats {
            subject.reset(slot);
            prompt(subject, slot, 0, 352);
            prompt(subject, slot, 352, 352);
        }
        let tail: Vec<StepRow> = (0..seats)
            .map(|slot| step_row(slot, text[slot][length], length))
            .collect();
        subject.chunk(&tail, 1, true);
        for (k, expected) in wide.iter().take(seats).enumerate() {
            assert_eq!(
                subject.row_fingerprint(k),
                *expected,
                "{label}: a one-token prompt pass of {seats} seats, seat {k}, against the tail of a 353-row pass"
            );
        }
    }
}

#[test]
#[ignore = "opens card 0 and reads the Bielik 7B file"]
fn dense_decode_row_in_a_prompt_pass_equals_a_decode_step() {
    let Some((mut engine, vocabulary)) = dense(false) else {
        return;
    };
    decode_row_in_a_prompt_pass(&mut engine, vocabulary, "dense f16 cache");
}

#[test]
#[ignore = "opens card 0 and reads the Qwen 3.8 27B Q4_K_M file"]
fn hybrid_prompt_tail_in_a_one_token_pass_equals_the_tail_of_a_wider_pass() {
    let Some((mut engine, vocabulary)) = hybrid("TENTA_QWEN_Q4K", qwen_q4k_file(), false) else {
        return;
    };
    prompt_tail_in_a_one_token_pass(&mut engine, vocabulary, "hybrid Q4_K_M");
}

#[test]
#[ignore = "opens card 0 and reads the Bielik 7B file"]
fn dense_e4m3_decode_row_in_a_prompt_pass_equals_a_decode_step() {
    let Some((mut engine, vocabulary)) = dense(true) else {
        return;
    };
    decode_row_in_a_prompt_pass(&mut engine, vocabulary, "dense e4m3 cache");
}

#[test]
#[ignore = "opens card 0 and reads the Qwen 3.8 27B MXFP4 file"]
fn hybrid_e4m3_prompt_tail_in_a_one_token_pass_equals_the_tail_of_a_wider_pass() {
    let Some((mut engine, vocabulary)) = hybrid("TENTA_QWEN_MXFP4", qwen_mxfp4_file(), true) else {
        return;
    };
    prompt_tail_in_a_one_token_pass(&mut engine, vocabulary, "hybrid MXFP4 e4m3 cache");
}

/// Prints the logits rows of the golden request's decode steps 1 and 5 on the synthetic 64-wide model, bit for bit, and
/// whether the rows, the steps' tokens and the fingerprints agree: tells a fingerprint collision from equal rows.
#[test]
#[ignore = "opens card 0"]
fn synthetic_golden_steps_one_and_five_rows() {
    let (mut engine, vocabulary) = synthetic_dense(64, false);
    identity_tables(&mut engine);
    engine.pad_graphs(false);
    let sequence = distinct_tokens(31_337, 48, vocabulary);
    engine.reset(0);
    let mut rows: Vec<Vec<f32>> = Vec::new();
    for (position, &token) in sequence.iter().enumerate().take(6) {
        engine.decode(&[step_row(0, token, position)]);
        let row = engine.logits(0).unwrap();
        eprintln!(
            "step {position} token {token} fingerprint {:016x}",
            fingerprint(&row)
        );
        rows.push(row);
    }
    for step in [1, 5] {
        let bits: Vec<String> = rows[step]
            .iter()
            .map(|value| format!("{:08x}", value.to_bits()))
            .collect();
        eprintln!("row {step}: {}", bits.join(" "));
    }
    let differing = rows[1]
        .iter()
        .zip(&rows[5])
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    eprintln!(
        "tokens equal: {}; rows 1 and 5 bit-equal: {}; differing values: {differing} of {}",
        sequence[1] == sequence[5],
        differing == 0,
        rows[1].len()
    );
}

/// The fingerprints of a fixed request run alone: 48 decode steps of one sequence, then one prompt of 130 tokens in a
/// chunk of 130 followed by 6 decode steps.
fn golden_lines(
    subject: &mut dyn RowInvarianceSubject,
    vocabulary: u64,
    label: &str,
) -> Vec<String> {
    identity_tables(subject);
    subject.pad_graphs(false);
    let sequence = distinct_tokens(31_337, 48, vocabulary);
    let mut lines: Vec<String> = solo_decode(subject, &[sequence])[0]
        .iter()
        .enumerate()
        .map(|(step, hash)| format!("{label} decode {step} {hash:016x}"))
        .collect();
    let text = tokens(4242, 136, vocabulary);
    subject.reset(0);
    let rows: Vec<StepRow> = (0..130).map(|p| step_row(0, text[p], p)).collect();
    subject.chunk(&rows, 130, true);
    lines.push(format!(
        "{label} prompt 130 {:016x}",
        subject.row_fingerprint(129)
    ));
    for (p, &token) in text.iter().enumerate().skip(130) {
        subject.decode(&[step_row(0, token, p)]);
        lines.push(format!(
            "{label} prompt-decode {p} {:016x}",
            subject.row_fingerprint(0)
        ));
    }
    let digests: Vec<&str> = lines
        .iter()
        .filter(|line| line.contains(" decode "))
        .filter_map(|line| line.rsplit(' ').next())
        .collect();
    let distinct: std::collections::HashSet<&&str> = digests.iter().collect();
    assert_eq!(
        distinct.len(),
        digests.len(),
        "{label}: two decode steps of the golden request give the same digest"
    );
    lines
}

/// The solo digests of the fixed request on this card against the golden file of its architecture
/// (`evidence/TF-P02-104/solo-digests-sm<major><minor>.txt`): a row's bits are the same on every card of one architecture,
/// not across architectures (the matrix unit of sm_86 adds a 16-deep product as two truncating groups of eight, the
/// GB10's as one of sixteen: `examples/arch_numerics_probe.rs`). `TENTA_WRITE_DIGESTS=1` writes the file instead of
/// reading it; an architecture without a file is a named skip. Run it with `--exact`: the filter
/// `solo_digests_match_the_architectures_golden` also selects `synthetic_solo_digests_match_the_architectures_golden`, and two
/// tests on card 0 at once contend for it.
#[test]
#[ignore = "opens card 0 and reads the Bielik 7B and Qwen 3.8 27B files"]
fn solo_digests_match_the_architectures_golden() {
    let (major, minor) = Driver::load()
        .unwrap()
        .compute_capability(0)
        .expect("the compute capability of card 0");
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../../evidence/TF-P02-104/solo-digests-{}.txt",
        architecture(major, minor)
    ));
    let writing = std::env::var_os("TENTA_WRITE_DIGESTS").is_some();
    if !writing && !file.exists() {
        eprintln!(
            "SKIPPED: no golden digests for sm_{major}{minor} ({}); write them with TENTA_WRITE_DIGESTS=1",
            file.display()
        );
        return;
    }
    let Some((mut dense_engine, dense_vocabulary)) = dense(false) else {
        return;
    };
    let mut lines = golden_lines(&mut dense_engine, dense_vocabulary, "dense-f16");
    drop(dense_engine);
    let Some((mut quantised, vocabulary)) = hybrid("TENTA_QWEN_Q4K", qwen_q4k_file(), false) else {
        return;
    };
    lines.extend(golden_lines(&mut quantised, vocabulary, "hybrid-q4km"));
    drop(quantised);
    let Some((mut mxfp4, vocabulary)) = hybrid("TENTA_QWEN_MXFP4", qwen_mxfp4_file(), false) else {
        return;
    };
    lines.extend(golden_lines(&mut mxfp4, vocabulary, "hybrid-mxfp4"));
    let text = lines.join("\n") + "\n";
    if writing {
        std::fs::write(&file, text).unwrap();
    } else {
        let golden = std::fs::read_to_string(&file).unwrap();
        assert_eq!(
            text,
            golden,
            "the solo digests differ from {}",
            file.display()
        );
    }
}

/// A prompt far past the positions where the decode attention doubles its split (the cap of splits of the rank's key heads),
/// cut several ways: the tiles across a doubling run the decode attention row by row, the others in tiles at their rows'
/// split, and every cut leaves the same bits behind (the decode step after it reads every key and value the prompt wrote).
#[test]
#[ignore = "opens card 0 and reads the Qwen 3.8 27B Q4_K_M file"]
fn a_prompt_past_the_doubled_split_answers_the_same_bits_whatever_its_cut() {
    const LENGTH: usize = 132_400;
    let path = std::env::var("TENTA_QWEN_Q4K").unwrap_or_else(|_| qwen_q4k_file().to_owned());
    if !model_is_here(&path) {
        return;
    }
    let mut file = GgufFile::open(&path).unwrap_or_else(|e| panic!("{path}: {e:?}"));
    let max_blocks = (LENGTH + 1).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
    let limits = EngineLimits {
        seats: 1,
        pool_blocks: max_blocks,
        max_blocks,
        max_rows: 600,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let mut engine = Engine::from_gguf(&open_card(), &mut file, limits, Some(LAYERS)).unwrap();
    let row: Vec<u32> = (0..max_blocks as u32).collect();
    engine.set_table_row(0, &row).unwrap();
    let text = tokens(2024, LENGTH + 1, 240_000);
    // chunk widths summing to LENGTH
    let cut = |width: usize, tail: usize| -> Vec<usize> {
        let mut widths = vec![width; (LENGTH - tail) / width];
        let rest = (LENGTH - tail) % width;
        if rest > 0 {
            widths.push(rest);
        }
        if tail > 0 {
            widths.push(tail);
        }
        widths
    };
    let mut reference: Option<u64> = None;
    // every cut on a group origin of the prompt delta rule (a multiple of 16)
    for (label, widths) in [
        ("496", cut(496, 0)),
        ("336", cut(336, 0)),
        ("496+16", cut(496, 16)),
    ] {
        engine.reset_slot(0).unwrap();
        let mut first = 0;
        for width in widths {
            let rows: Vec<StepRow> = (first..first + width)
                .map(|p| step_row(0, text[p], p))
                .collect();
            engine.step_prompt(&rows, width, true).unwrap();
            first += width;
        }
        assert_eq!(first, LENGTH);
        engine
            .step(&[step_row(0, text[LENGTH], LENGTH)], 1)
            .unwrap();
        let next = fingerprint(&engine.logits(0).unwrap());
        match reference {
            None => reference = Some(next),
            Some(expected) => assert_eq!(next, expected, "the prompt cut in chunks of {label}"),
        }
    }
}

/// **The decode attention's grid follows the launch's longest row, never the served window**: one seat decoded alone
/// over 300 positions in engines whose windows are 720, 8,192 and 32,768 positions launches the same grid at every
/// step (the splits of the row, rounded up to a power of two: 1, 2, 4, 8 of 64 positions), and the logits of every
/// step are the same bits whatever the window. The decode graph is retargeted at each doubling, so the run also covers
/// the update in place.
#[test]
#[ignore = "opens card 0"]
fn the_decode_grid_follows_the_longest_row_and_not_the_window() {
    let sequence = tokens(77, 300, 512);
    let mut reference: Option<(Vec<u64>, Vec<u32>)> = None;
    for positions in [720, 8_192, 32_768] {
        let mut engine = synthetic_dense_window(128, positions, 2);
        let max_blocks = positions.div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        identity_tables_of(&mut engine, 2, max_blocks);
        let mut prints = Vec::new();
        let mut grids = Vec::new();
        for (position, &token) in sequence.iter().enumerate() {
            engine.decode(&[step_row(0, token, position)]);
            prints.push(engine.row_fingerprint(0));
            grids.push(engine.launched_decode_grid());
        }
        if grids.iter().all(|&grid| grid == 0) {
            eprintln!("the one-row attention is not built for this card: skipped");
            return;
        }
        // the splits of the longest row at the card's own rule (2 key heads: 64 positions on sm_86, 256 on the GB10)
        let target = if Driver::load().unwrap().compute_capability(0).ok() == Some((12, 1)) {
            Target::Sm121a
        } else {
            Target::Sm86
        };
        let expected: Vec<u32> = (0..sequence.len() as u32)
            .map(|p| {
                (p + 1)
                    .div_ceil(paged_flash_decode_effective_split(target, 2, p + 1))
                    .next_power_of_two()
            })
            .collect();
        assert_eq!(
            grids, expected,
            "window {positions}: the grid is not the longest row's"
        );
        match &reference {
            None => reference = Some((prints, grids)),
            Some((bits, shape)) => {
                assert_eq!(&grids, shape, "window {positions}: another grid");
                assert_eq!(&prints, bits, "window {positions}: other bits");
            }
        }
    }
}

/// Rows of different lengths in one launch: three seats entering 280 steps apart over a window of 4,096 positions share
/// launches whose grid is the longest row's (the grid itself is asserted by the window test above), and every row is the
/// row it is alone (alone, its grid is its own).
#[test]
#[ignore = "opens card 0"]
fn rows_of_different_lengths_in_one_decode_launch_are_the_rows_they_are_alone() {
    let positions = 4_096;
    let mut engine = synthetic_dense_window(128, positions, 4);
    let max_blocks = positions.div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
    identity_tables_of(&mut engine, 4, max_blocks);
    let sequences: Vec<Vec<u32>> = (0..3).map(|i| tokens(5 + i, 700, 512)).collect();
    let solo = solo_decode(&mut engine, &sequences);
    for (stagger, reversed) in [(280, false), (280, true), (97, false)] {
        concurrent_decode(
            &mut engine,
            &sequences,
            &solo,
            3,
            stagger,
            reversed,
            "mixed lengths",
        );
    }
}

/// The logits of 300 decode steps of one seat over windows of 720, 8,192 and 32,768 positions are the bits the decode
/// attention gave when its grid was the window's (`window_grid_digest`, taken with the grid forced to the plan's):
/// the grid is launch geometry, not numerics. The pinned digest is per architecture, as the solo goldens are (bits are
/// equal within an architecture, not across). An architecture without a pin still holds the three windows to one digest;
/// its pin is `SKIPPED` as a missing golden file is, with the match arm to add (sm_89's was taken on the K-quant product
/// before 2026-12-25 and no RTX 4090 was at hand to take the new one).
#[test]
#[ignore = "opens card 0"]
fn decode_steps_keep_the_bits_they_had_when_the_grid_was_the_windows() {
    let (major, minor) = Driver::load()
        .unwrap()
        .compute_capability(0)
        .expect("the compute capability of card 0");
    let architecture = architecture(major, minor);
    // (taken again 2026-12-25 with the K-quant block's term in three operations)
    let pinned: Option<u64> = match architecture.as_str() {
        "sm86" => Some(0x1fa5_944c_b09d_ecdd),
        "sm121a" => Some(0xefc5_3043_9907_c15a),
        _ => None,
    };
    let mut held = pinned;
    let sequence = tokens(77, 300, 512);
    for positions in [720, 8_192, 32_768] {
        let mut engine = synthetic_dense_window(128, positions, 2);
        let max_blocks = positions.div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        identity_tables_of(&mut engine, 2, max_blocks);
        let digest = sequence.iter().enumerate().fold(
            0xcbf2_9ce4_8422_2325_u64,
            |hash, (position, &token)| {
                engine.decode(&[step_row(0, token, position)]);
                (hash ^ engine.row_fingerprint(0)).wrapping_mul(0x0000_0100_0000_01b3)
            },
        );
        println!("window {positions}: {digest:#018x}");
        let expected = *held.get_or_insert(digest);
        assert_eq!(digest, expected, "window {positions} on {architecture}");
    }
    if let (None, Some(digest)) = (pinned, held) {
        eprintln!(
            "SKIPPED: no decode-grid digest is pinned for {architecture}; to pin the one this card measured, add the arm \
             `\"{architecture}\" => Some({digest:#018x}),` to `pinned` in this test"
        );
    }
}

/// The hybrid engine's decode graphs are recorded at the seal (a padded count, here 3) before any length is known; the
/// first decode steps retarget them to the longest row's grid, whatever the window: one seat decoded alone over 300
/// positions (the 4 key heads of the Qwen file split at 256) launches grid 1 and then 2, in windows of 720 and 8,192
/// positions, and every step is the same bits in both.
#[test]
#[ignore = "opens card 0 and reads the Qwen 3.8 27B Q4_K_M file"]
fn the_hybrid_decode_grid_follows_the_longest_row_and_not_the_window() {
    let path = std::env::var("TENTA_QWEN_Q4K").unwrap_or_else(|_| qwen_q4k_file().to_owned());
    if !model_is_here(&path) {
        return;
    }
    let sequence = tokens(78, 300, 240_000);
    let mut reference: Option<Vec<u64>> = None;
    for positions in [720, 8_192] {
        let mut file = GgufFile::open(&path).unwrap_or_else(|e| panic!("{path}: {e:?}"));
        let mut engine = Engine::from_gguf(
            &open_card(),
            &mut file,
            paged_limits_of(4, 4, positions, 64),
            Some(LAYERS),
        )
        .unwrap();
        engine.set_graph_counts(&[3]).unwrap();
        assert_eq!(engine.record_decode_graphs(4).unwrap(), 1, "the warm graph");
        let max_blocks = positions.div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        identity_tables_of(&mut engine, 4, max_blocks);
        engine.reset(0);
        let mut prints = Vec::new();
        for (position, &token) in sequence.iter().enumerate() {
            engine.decode(&[step_row(0, token, position)]);
            prints.push(engine.row_fingerprint(0));
            if engine.launched_decode_grid() == 0 {
                eprintln!("the one-row attention is not built for this card: skipped");
                return;
            }
            let expected = if position < 256 { 1 } else { 2 };
            assert_eq!(
                engine.launched_decode_grid(),
                expected,
                "window {positions}, position {position}"
            );
        }
        match &reference {
            None => reference = Some(prints),
            Some(bits) => assert_eq!(&prints, bits, "window {positions}: other bits"),
        }
    }
}

/// What a tensor group of the cards `TENTA_GROUP_CARDS` (default `0,1`) answers for six prompts of 40 to 1,500 tokens and two
/// decode steps each: per seat the last prompt row's logits hash, the two decode rows' hashes and the hash of the seat's whole
/// state. The prompts are cut in chunks of `chunk` rows and, with `pack`, the chunks of several seats share a call of up to
/// `max_rows` rows; the engine is built for `max_rows` rows a pass.
fn group_prompt_answers(path: &str, max_rows: usize, chunk: usize, pack: bool) -> Vec<[u64; 4]> {
    const DECODES: usize = 2;
    let lengths = [1500usize, 1200, 700, 300, 130, 40];
    let seats = lengths.len();
    let prompts: Vec<Vec<u32>> = lengths
        .iter()
        .enumerate()
        .map(|(i, &length)| tokens(901 + i as u64, length + DECODES, 240_000))
        .collect();
    let cards: Vec<u32> = std::env::var("TENTA_GROUP_CARDS")
        .unwrap_or_else(|_| "0,1".to_owned())
        .split(',')
        .map(|card| {
            card.trim()
                .parse()
                .expect("TENTA_GROUP_CARDS: card ordinals")
        })
        .collect();
    let driver = Driver::load().unwrap();
    let opened: Vec<Arc<Card>> = cards
        .iter()
        .map(|&card| driver.open(card).expect("open a card of the group"))
        .collect();
    let limits = limits_of(seats, 1600, max_rows);
    let mut group =
        TensorGroup::<Engine>::load(&opened, Path::new(path), limits, Some(LAYERS)).unwrap();
    for slot in 0..seats {
        let table: Vec<u32> = (0..limits.max_blocks)
            .map(|b| (slot * limits.max_blocks + b) as u32)
            .collect();
        group.set_table_row(slot, &table).unwrap();
        group.reset_slot(slot).unwrap();
    }
    let mut queue: Vec<(usize, usize, usize)> = Vec::new();
    let order: Vec<usize> = (0..seats).collect();
    let depth = lengths[0].div_ceil(chunk);
    if pack {
        for index in 0..depth {
            for &slot in &order {
                let first = index * chunk;
                if first < lengths[slot] {
                    queue.push((slot, first, chunk.min(lengths[slot] - first)));
                }
            }
        }
    } else {
        for &slot in &order {
            for first in (0..lengths[slot]).step_by(chunk) {
                queue.push((slot, first, chunk.min(lengths[slot] - first)));
            }
        }
    }
    let mut answers = vec![[0_u64; 4]; seats];
    let mut calls = 0;
    let mut at = 0;
    while at < queue.len() {
        let mut call: Vec<(usize, usize, usize)> = Vec::new();
        let mut rows = 0;
        while let Some(&item) = queue.get(at) {
            if rows + item.2 > max_rows || call.iter().any(|taken| taken.0 == item.0) {
                break;
            }
            if !call.is_empty() && !pack {
                break;
            }
            rows += item.2;
            call.push(item);
            at += 1;
        }
        let runs: Vec<MixedRun<'_>> = call
            .iter()
            .map(|&(slot, first, width)| MixedRun {
                slot: slot as u32,
                first: first as u32,
                tokens: &prompts[slot][first..first + width],
                decode: false,
            })
            .collect();
        let mut end = 0;
        let heads: Vec<u32> = call
            .iter()
            .map(|item| {
                end += item.2;
                (end - 1) as u32
            })
            .collect();
        group.step_runs(&runs, &heads).unwrap();
        for (k, &(slot, first, width)) in call.iter().enumerate() {
            if first + width == lengths[slot] {
                answers[slot][0] = fingerprint(&group.logits(k).unwrap());
            }
        }
        calls += 1;
    }
    if pack && max_rows > chunk {
        assert!(
            calls < queue.len(),
            "max_rows {max_rows}: no call held two chunks"
        );
    }
    for step in 0..DECODES {
        let tokens_of: Vec<[u32; 1]> = (0..seats)
            .map(|slot| [prompts[slot][lengths[slot] + step]])
            .collect();
        let runs: Vec<MixedRun<'_>> = (0..seats)
            .map(|slot| MixedRun {
                slot: slot as u32,
                first: (lengths[slot] + step) as u32,
                tokens: &tokens_of[slot],
                decode: true,
            })
            .collect();
        let heads: Vec<u32> = (0..seats as u32).collect();
        group.step_runs(&runs, &heads).unwrap();
        for (slot, answer) in answers.iter_mut().enumerate() {
            answer[1 + step] = fingerprint(&group.logits(slot).unwrap());
        }
    }
    for (slot, answer) in answers.iter_mut().enumerate() {
        answer[3] = group
            .snapshot_slot(slot)
            .unwrap()
            .iter()
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
            });
    }
    answers
}

/// **A tensor group's prompt cut in passes of 256 rows or in a wide pass gives the same bytes**: six prompts of 40 to 1,500
/// tokens of the Qwen 3.8 27B MXFP4 (eight layers) on a group of the cards `TENTA_GROUP_CARDS`, run alone in chunks of 256 rows
/// on an engine of 256, then in chunks of 512 and 1,024 rows on an engine of that width, and packed (the chunks of several seats
/// in one call) on engines of 512 and 1,024 rows: every seat's last prompt row, its two decode rows and its whole state (every
/// recurrent page and its window) hash alike. This is the engine the wide-pass rule of a group (`WIDE_PASSES`,
/// `group_card_fraction`) builds.
///
/// **Mutation.** Let the delta-rule chunk grid, the prompt attention's key split or the exchange's row tile depend on the pass
/// width or on the rows of the call: this fails at the width that changed.
#[test]
#[ignore = "opens the cards of TENTA_GROUP_CARDS (default 0,1) and reads the Qwen 3.8 27B MXFP4 file"]
fn hybrid_tensor_group_prompts_cut_in_passes_of_256_or_wide_give_the_same_bytes() {
    let path = std::env::var("TENTA_QWEN_MXFP4").unwrap_or_else(|_| qwen_mxfp4_file().to_owned());
    let reference = group_prompt_answers(&path, 256, 256, false);
    for (max_rows, chunk, pack) in [
        (512, 512, false),
        (1024, 1024, false),
        (512, 256, true),
        (1024, 256, true),
    ] {
        let got = group_prompt_answers(&path, max_rows, chunk, pack);
        assert_eq!(
            got, reference,
            "pass of {max_rows} rows, chunks of {chunk}, packed {pack}"
        );
    }
}

/// **A hybrid prompt balanced at its tail answers its bits under every cut on the 256 grid, and from a seat restored at
/// every grid point** (ADR-0055 amendment of 2026-12-15, the proof `tenta`'s `backend::tail_balance` row rests on): the
/// hybrid engine over Qwen 3.8 27B MXFP4 W4A4 and Q4_K_M, eight layers, one card (the NVFP4 + FP8 release loads only
/// through the producer; its product kernels are held to one answer at every tile by `nvfp4_gemm_identity` and
/// `fp8_gemm_identity`, and its recurrence, convolution and attention are these). A 2,086-token prompt is run cold in the balanced passes 1,024, 512 and 550 (the tail
/// cut at 1,536, `tenta_schedule::planner::balanced_tail_cut` under the row's floor 240 and grid 256): its last prompt row,
/// two decode rows and whole state are the reference. The same prompt run on the pinned grid (1,024, 1,024, 38), and on
/// that grid with one more cut at each 256 point, answers the same. Then, for every 256 point `p` up to 2,048 (the chunk
/// point the balance drops among them), a seat is run cold in the balanced passes to the pass that reaches `p`, its page
/// at `p` read (a pass's end, or the boundary its staging kept inside the pass), written into an empty seat that shares
/// the first `p / 16` cache blocks, and continued from `p` as the flow cuts a hit there: it answers the reference.
///
/// **Mutation.** Run the balanced tail's second pass from a position off the delta rule's groups, or read the staging of
/// another boundary: the restored seat differs from the reference.
#[test]
#[ignore = "opens card 0 and reads the Qwen 3.8 27B MXFP4 and Q4_K_M files"]
fn a_hybrid_prompt_balanced_at_its_tail_answers_every_grid_cut_and_restore_alike() {
    let mxfp4 = std::env::var("TENTA_QWEN_MXFP4").unwrap_or_else(|_| qwen_mxfp4_file().to_owned());
    let q4k = std::env::var("TENTA_QWEN_Q4K").unwrap_or_else(|_| qwen_q4k_file().to_owned());
    for path in [mxfp4, q4k] {
        balanced_tail_cuts_agree(&path);
        eprintln!("{path}: every cut and restore answers the balanced run");
    }
}

/// [`a_hybrid_prompt_balanced_at_its_tail_answers_every_grid_cut_and_restore_alike`] over one model file.
fn balanced_tail_cuts_agree(path: &str) {
    const TOTAL: usize = 2086;
    const DECODES: usize = 2;
    const GRID: usize = 256;
    const CHUNK: usize = 1024;
    const CUT: usize = 1536;
    let Some(mut file) = open_model(path) else {
        return;
    };
    let seats = 4;
    let limits = limits_of(seats, TOTAL + DECODES + 32, CHUNK);
    let mut engine = Engine::from_gguf(&open_card(), &mut file, limits, Some(LAYERS)).unwrap();
    assert!(engine.interior_snapshots(), "the engine keeps no staging");
    let text = tokens(2086, TOTAL + DECODES, 240_000);
    let table = |slot: usize| -> Vec<u32> {
        (0..limits.max_blocks)
            .map(|b| (slot * limits.max_blocks + b) as u32)
            .collect()
    };
    let hash = |bytes: &[u8]| {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
        })
    };
    let rows_of = |slot: usize, first: usize, width: usize| -> Vec<StepRow> {
        (first..first + width)
            .map(|p| step_row(slot, text[p], p))
            .collect()
    };
    // the passes of a run from `from` to each of `ends`, the last pass's last row's logits kept
    let run = |engine: &mut Engine, slot: usize, from: usize, ends: &[usize]| -> u64 {
        let mut first = from;
        let mut last = 0;
        for &end in ends {
            let width = end - first;
            engine
                .step_prompt(&rows_of(slot, first, width), width, false)
                .unwrap();
            last = fingerprint(&engine.logits(width - 1).unwrap());
            first = end;
        }
        last
    };
    let finish = |engine: &mut Engine, slot: usize, last: u64| -> [u64; 4] {
        let mut answer = [last, 0, 0, 0];
        for step in 0..DECODES {
            let p = TOTAL + step;
            engine.step(&[step_row(slot, text[p], p)], 1).unwrap();
            answer[1 + step] = fingerprint(&engine.logits(0).unwrap());
        }
        answer[3] = hash(&engine.snapshot_slot(slot).unwrap());
        answer
    };
    let fresh = |engine: &mut Engine, slot: usize| {
        engine.set_table_row(slot, &table(slot)).unwrap();
        engine.reset_slot(slot).unwrap();
    };
    // the flow's cuts of a run from `from` under the tail cut: the chunk point 2,048 is dropped
    let balanced = |from: usize| -> Vec<usize> {
        [CHUNK, CUT, TOTAL]
            .into_iter()
            .filter(|end| *end > from)
            .collect()
    };
    fresh(&mut engine, 0);
    let last = run(&mut engine, 0, 0, &balanced(0));
    let reference = finish(&mut engine, 0, last);

    // the pinned grid, and the pinned grid with one more cut at every grid point
    let mut cuts: Vec<Vec<usize>> = vec![vec![CHUNK, 2 * CHUNK, TOTAL]];
    for point in (GRID..TOTAL).step_by(GRID) {
        let mut ends = vec![CHUNK, 2 * CHUNK, TOTAL, point];
        ends.sort_unstable();
        ends.dedup();
        cuts.push(ends);
    }
    for ends in &cuts {
        fresh(&mut engine, 1);
        let last = run(&mut engine, 1, 0, ends);
        assert_eq!(
            finish(&mut engine, 1, last),
            reference,
            "the prompt cut at {ends:?} differs from its balanced run"
        );
    }

    // a seat restored at every grid point, continued as the flow cuts a hit there
    for point in (GRID..=2 * CHUNK).step_by(GRID) {
        fresh(&mut engine, 3);
        let mut first = 0;
        let page = loop {
            let end = balanced(first)[0];
            let width = end - first;
            engine
                .step_prompt(&rows_of(3, first, width), width, false)
                .unwrap();
            if end == point {
                break engine.snapshot_slot(3).unwrap();
            }
            if end > point {
                let rows = (point - first) as u32;
                assert_eq!(engine.interior_rows(3, point as u64), Some(rows));
                break engine.snapshot_interior(3, rows).unwrap();
            }
            first = end;
        };
        let shared = point / CUDA_POOL_BLOCK_POSITIONS as usize;
        let mut row = table(2);
        row[..shared].copy_from_slice(&table(3)[..shared]);
        engine.set_table_row(2, &row).unwrap();
        engine.reset_slot(2).unwrap();
        engine.restore_slot(2, &page).unwrap();
        let last = run(&mut engine, 2, point, &balanced(point));
        assert_eq!(
            finish(&mut engine, 2, last),
            reference,
            "a seat restored at {point} differs from the balanced cold run"
        );
    }
}

/// **The snapshots a tensor group keeps inside a wide prompt pass are the pages of cold prefix runs, and a prefix restored from one
/// continues to the cold run's bytes.** One 1,024-row pass of seat 0 on a group of the cards `TENTA_GROUP_CARDS` (Qwen 3.8 27B
/// MXFP4, eight layers) leaves the recurrent state and window at 256, 512 and 768 rows in the ranks' staging; each page (every
/// rank's share, in rank order) must equal, byte for byte, the state of a seat that ran exactly that many rows in passes of
/// 256. Then the page at 512 is written into an empty seat that shares seat 0's first 32 cache blocks, the prompt is continued
/// from position 512 in passes of 256, and its last prompt row, two decode rows and whole state hash like the same prompt run
/// cold in passes of 256 from position 0. A pass that is not a lone seat's, or follows another step, keeps no page.
///
/// **Mutation.** Copy a boundary's state one segment late or early in the capture (`launch_delta_segments`' callback), take the
/// window of another boundary, or let a rank skip its staging: the page of that boundary differs from the cold run's.
#[test]
#[ignore = "opens the cards of TENTA_GROUP_CARDS (default 0,1) and reads the Qwen 3.8 27B MXFP4 file"]
fn hybrid_tensor_group_pages_inside_a_wide_pass_are_cold_prefix_pages_and_restore_to_cold_bytes() {
    const TOTAL: usize = 1100;
    const DECODES: usize = 2;
    let path = std::env::var("TENTA_QWEN_MXFP4").unwrap_or_else(|_| qwen_mxfp4_file().to_owned());
    let text = tokens(951, TOTAL + DECODES, 240_000);
    let cards: Vec<u32> = std::env::var("TENTA_GROUP_CARDS")
        .unwrap_or_else(|_| "0,1".to_owned())
        .split(',')
        .map(|card| {
            card.trim()
                .parse()
                .expect("TENTA_GROUP_CARDS: card ordinals")
        })
        .collect();
    let driver = Driver::load().unwrap();
    let opened: Vec<Arc<Card>> = cards
        .iter()
        .map(|&card| driver.open(card).expect("open a card of the group"))
        .collect();
    let seats = 6;
    let limits = limits_of(seats, 1600, 1024);
    let mut group =
        TensorGroup::<Engine>::load(&opened, Path::new(&path), limits, Some(LAYERS)).unwrap();
    let table = |slot: usize| -> Vec<u32> {
        (0..limits.max_blocks)
            .map(|b| (slot * limits.max_blocks + b) as u32)
            .collect()
    };
    for slot in 0..seats {
        group.set_table_row(slot, &table(slot)).unwrap();
        group.reset_slot(slot).unwrap();
    }
    assert!(group.interior_snapshots(), "the group keeps no staging");
    let rows_of = |slot: usize, first: usize, width: usize| -> Vec<StepRow> {
        (first..first + width)
            .map(|p| step_row(slot, text[p], p))
            .collect()
    };
    let hash = |bytes: &[u8]| {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
        })
    };

    // seat 0: one pass of 1,024 rows; read its three boundary pages before any other step
    group
        .step_prompt(&rows_of(0, 0, 1024), 1024, false)
        .unwrap();
    let mut inside = Vec::new();
    for boundary in [256_u32, 512, 768] {
        assert_eq!(group.interior_rows(0, u64::from(boundary)), Some(boundary));
        inside.push(group.snapshot_interior(0, boundary).unwrap());
    }
    // a boundary the pass did not make, and the pass's own end, are misses
    assert_eq!(group.interior_rows(0, 1024), None);
    assert_eq!(group.interior_rows(0, 100), None);

    // cold prefixes of exactly that many rows, in passes of 256, on seats 1 to 3
    for (k, boundary) in [256_usize, 512, 768].into_iter().enumerate() {
        let slot = 1 + k;
        for first in (0..boundary).step_by(256) {
            group
                .step_prompt(&rows_of(slot, first, 256), 256, true)
                .unwrap();
        }
        assert_eq!(
            group.snapshot_slot(slot).unwrap(),
            inside[k],
            "the page {boundary} rows into the wide pass is not the state of a cold prefix of {boundary} rows"
        );
    }
    // another step has dropped the staging
    assert_eq!(group.interior_rows(0, 512), None);

    // restore the page at 512 into seat 4 (cache blocks 0..31 are seat 0's), continue to TOTAL rows
    let shared = 512 / CUDA_POOL_BLOCK_POSITIONS as usize;
    let mut row = table(4);
    row[..shared].copy_from_slice(&table(0)[..shared]);
    group.set_table_row(4, &row).unwrap();
    group.reset_slot(4).unwrap();
    group.restore_slot(4, &inside[1]).unwrap();
    let run = |group: &mut TensorGroup<Engine>, slot: usize, from: usize| -> [u64; 4] {
        let mut answer = [0_u64; 4];
        let mut first = from;
        while first < TOTAL {
            let width = 256.min(TOTAL - first);
            group
                .step_prompt(&rows_of(slot, first, width), width, false)
                .unwrap();
            answer[0] = fingerprint(&group.logits(width - 1).unwrap());
            first += width;
        }
        for step in 0..DECODES {
            let p = TOTAL + step;
            group.step(&[step_row(slot, text[p], p)], 1).unwrap();
            answer[1 + step] = fingerprint(&group.logits(0).unwrap());
        }
        answer[3] = hash(&group.snapshot_slot(slot).unwrap());
        answer
    };
    let restored = run(&mut group, 4, 512);
    group.reset_slot(5).unwrap();
    let cold = run(&mut group, 5, 0);
    assert_eq!(
        restored, cold,
        "a prefix restored from a page inside a wide pass differs from the cold run"
    );
}

/// A pair's prompt chunk is always a prompt step ([`TensorGroup::step_prompt`], as the plugin steps every prompt), the
/// half-probability prompt attention its own switch ([`RowInvarianceSubject::half_prompt`]): a pair's decode rows take
/// their own road (each rank's columns of the attention output's product, the partials all-reduced), so a prompt chunk
/// of one row stepped as a decode row would be a decode token, never a prompt token's bits.
impl RowInvarianceSubject for TensorGroup<DenseEngine> {
    fn set_table(&mut self, slot: usize, row: &[u32]) {
        self.set_table_row(slot, row).unwrap();
    }
    fn reset(&mut self, slot: usize) {
        self.reset_slot(slot).unwrap();
    }
    fn decode(&mut self, rows: &[StepRow]) {
        self.step(rows, 1).unwrap();
    }
    fn chunk(&mut self, rows: &[StepRow], width: usize, _prompt: bool) {
        self.step_prompt(rows, width, false).unwrap();
    }
    fn row_fingerprint(&self, row: usize) -> u64 {
        fingerprint(&self.logits(row).unwrap())
    }
    fn pad_graphs(&mut self, _padded: bool) -> Option<usize> {
        None
    }
    fn half_prompt(&mut self, on: bool) -> bool {
        self.set_half_prompt_attention(on).is_ok()
    }
}

/// The cards of a two-card group test: `TENTA_GROUP_CARDS` (card ordinals, `0,1` by default), opened.
fn group_cards() -> Vec<Arc<Card>> {
    let driver = Driver::load().unwrap();
    std::env::var("TENTA_GROUP_CARDS")
        .unwrap_or_else(|_| "0,1".to_owned())
        .split(',')
        .map(|card| {
            let ordinal = card
                .trim()
                .parse()
                .expect("TENTA_GROUP_CARDS: card ordinals");
            driver.open(ordinal).expect("open a card of the group")
        })
        .collect()
}

/// Bielik 7B as a dense tensor group on a pair exchanging `wire`, `layers` of its layers (`None`: every layer, each
/// rank then held to the residency rule's ranges), or `None` after a skip line where the file is not here.
fn dense_pair(wire: ExchangeWire, layers: Option<usize>) -> Option<TensorGroup<DenseEngine>> {
    let path = std::env::var("TENTA_BIELIK").unwrap_or_else(|_| bielik_file().to_owned());
    if !model_is_here(&path) {
        return None;
    }
    Some(
        TensorGroup::<DenseEngine>::load(
            &group_cards(),
            Path::new(&path),
            limits(),
            layers,
            Some(wire),
        )
        .unwrap(),
    )
}

/// **A dense tensor group's rows do not depend on their batch, at both wires**: Bielik 7B (eight layers) on a pair, its
/// attended columns gathered and its down projection all-reduced, exchanging BF16 (the default) and `f32`: every
/// sequence alone, then 2 to 32 seats entering and leaving, prompts cut into chunks of several widths alone and beside
/// other seats, one prompt cut several ways, with the f32-probability and the half-probability prompt attention.
#[test]
#[ignore = "opens cards 0 and 1 (or TENTA_GROUP_CARDS) and reads the Bielik 7B file"]
fn dense_tensor_group_rows_do_not_depend_on_their_batch() {
    for wire in [ExchangeWire::Bf16, ExchangeWire::F32] {
        let Some(mut group) = dense_pair(wire, Some(LAYERS)) else {
            return;
        };
        all_checks(
            &mut group,
            32_000,
            &format!("dense pair {}", wire.name()),
            Some(true),
        );
    }
}

/// **The dense tensor group's solo digests against the golden of its architecture, group size and wire**
/// (`evidence/TF-P02-104/solo-digests-dense-pair-<wire>-sm<major><minor>.txt`): the fixed request of
/// [`golden_lines`] on Bielik 7B whole (every layer, each rank held to the residency rule's bytes) on a pair, at each
/// wire. A group's bits are its own (the down projection's sums cross the wire), so they have files of their own;
/// `TENTA_WRITE_DIGESTS=1` writes them instead of reading them, and an architecture without a file is a named skip.
#[test]
#[ignore = "opens cards 0 and 1 (or TENTA_GROUP_CARDS) and reads the Bielik 7B file"]
fn dense_tensor_group_solo_digests_match_the_golden() {
    let (major, minor) = Driver::load()
        .unwrap()
        .compute_capability(0)
        .expect("the compute capability of card 0");
    let writing = std::env::var_os("TENTA_WRITE_DIGESTS").is_some();
    for wire in [ExchangeWire::Bf16, ExchangeWire::F32] {
        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../../../evidence/TF-P02-104/solo-digests-dense-pair-{}-{}.txt",
            wire.name(),
            architecture(major, minor)
        ));
        if !writing && !file.exists() {
            eprintln!(
                "SKIPPED: no golden digests for the dense pair over {} on sm_{major}{minor} ({}); write them with \
                 TENTA_WRITE_DIGESTS=1",
                wire.name(),
                file.display()
            );
            continue;
        }
        let Some(mut group) = dense_pair(wire, None) else {
            return;
        };
        let text = golden_lines(&mut group, 32_000, &format!("dense-pair-{}", wire.name()))
            .join("\n")
            + "\n";
        if writing {
            std::fs::write(&file, text).unwrap();
        } else {
            let golden = std::fs::read_to_string(&file).unwrap();
            assert_eq!(
                text,
                golden,
                "the solo digests differ from {}",
                file.display()
            );
        }
    }
}
