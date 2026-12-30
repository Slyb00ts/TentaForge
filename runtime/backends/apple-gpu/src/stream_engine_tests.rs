// =============================================================================
// File: stream_engine_tests.rs
// Description: Qwen4-35B-A3B's MLX release on the Metal Stream program (TF-P02-140 phase 3, slice 5): the release landed
//              as a load lands it, its greedy tokens against the CPU oracle's teacher-forced logits, a decode row's bits
//              alone and in a batch of seats, and a short continuation decoded to text.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib stream_engine -- --ignored
// =============================================================================

//! **What is held.** The release is read through the release door (`tenta_model_formats::read_release`), its resident
//! metadata is the serving crate's (`qwen4exp_resident`), and its sources land through the program's own landing
//! (`StreamWeights`, the bytes a load's weights writes carry) into the arena the engine reads; the vector arena is the
//! landed constants. The host's side rows are the serving crate's (`side_rows_of_document` over the release's bytes),
//! staged before each pass as group 50 stages them. The oracle is `tenta_reference::qwen4_exp::teacher_forced` over the
//! release's safetensors (its n-gram table read a row at a time from the same bytes), teacher-forced on the engine's
//! own tokens: each greedy pick is the oracle's argmax at that position.

use super::*;
use crate::engine::ArenaView;
use crate::hybrid::HybridEngine;
use crate::placement::{CacheKind, SeatPlan};
use crate::platform::Pick;
use std::sync::Arc;
use tenta_execution_artifact::BindingSchemaExpectation;
use tenta_reference::qwen4_exp::{
    Experts, Qwen4ExpConfig, Qwen4ExpError, Qwen4ExpStore, RowFetch, TableValues, teacher_forced,
};
use tenta_reference::safetensors::ReferenceSafetensors;

/// The MLX release under the test-models directory.
const RELEASE: &str = "mlx/Qwen4-35B-A3B-oQ4e-mtp";

/// The window each seat is cut for.
const SEAT_WINDOW: usize = 1_024;

/// The oracle test's seats: a (the prompt and the greedy steps), b, c, d and e (the rows alone and in batches).
const SEATS: usize = 7;

/// The decode steps after each prompt.
const DECODES: usize = 8;

/// The layer-by-layer check's cut of its prompt: a pass of 32 rows beside a shorter one.
const PROMPT_PASS: usize = 32;

/// The prompt: a sentence to continue.
const TEXT: &str = "The three primary colours of light are red, green and blue. A screen makes every colour it shows \
                    from small dots of these three, each lit at its own strength. When all three are mixed at full \
                    strength, the light the eye sees is";

/// **The release's bytes, shared** by the engine's side rows and the oracle's table reads.
#[derive(Clone)]
struct Shared(Arc<tenta_model_formats::ReleaseFiles>);

impl tenta_ngram::PositionalRead for Shared {
    fn read_exact_at(&self, into: &mut [u8], at: u64) -> std::io::Result<()> {
        self.0.read_exact_at(into, at)
    }
}

/// **The oracle's n-gram rows read one at a time** from the release's table tensor (its parts laid back to back, then
/// decoded by the table's row encoding).
struct TableRowsOf {
    files: Shared,
    parts: Vec<(u64, usize)>,
    encoding: tenta_ngram::RowEncoding,
    width: usize,
}

impl RowFetch for TableRowsOf {
    fn row(&self, row: u64) -> Result<Vec<f32>, Qwen4ExpError> {
        let mut bytes = Vec::new();
        for &(zero, stride) in &self.parts {
            let mut part = vec![0_u8; stride];
            tenta_ngram::PositionalRead::read_exact_at(
                &self.files,
                &mut part,
                zero + row * stride as u64,
            )
            .map_err(|error| Qwen4ExpError::Config(format!("a table row: {error}")))?;
            bytes.extend(part);
        }
        let mut values = vec![0.0_f32; self.width];
        self.encoding
            .decode(&bytes, &mut values)
            .map_err(|error| Qwen4ExpError::Config(format!("a table row: {error}")))?;
        Ok(values)
    }
}

/// **The release as the oracle's store**: every tensor the reader's, the n-gram table fetched a row at a time.
struct ReleaseStore {
    file: ReferenceSafetensors,
    table: Arc<TableRowsOf>,
}

impl ReleaseStore {
    /// The release's name of an oracle's tensor: the MLX release keeps the text model under `language_model.`.
    fn named(&self, name: &str) -> String {
        let own = format!("language_model.{name}");
        if Qwen4ExpStore::has(&self.file, &own) {
            own
        } else {
            name.to_owned()
        }
    }

    /// **A stack of experts' MLX affine weights `[experts, rows, columns]`** as `f32`: the stack's rows dequantized as
    /// one matrix of `experts · rows` rows (the codes, scales and biases are row-major either way).
    fn stack(&self, name: &str, rows: usize, columns: usize) -> Result<Vec<f32>, Qwen4ExpError> {
        let failed = |error: String| Qwen4ExpError::Config(format!("`{name}`: {error}"));
        let base = name.strip_suffix(".weight").unwrap_or(name);
        let words = self.file.tensor(name).map_err(|e| failed(e.to_string()))?;
        let [experts, stored_rows, word_columns] = words.shape[..] else {
            return Err(failed(format!("a stack of shape {:?}", words.shape)));
        };
        assert_eq!(stored_rows, rows, "{name}'s rows");
        let scales_name = format!("{base}.scales");
        let scale_columns = self
            .file
            .tensor(&scales_name)
            .map_err(|e| failed(e.to_string()))?
            .shape[2];
        let affine = tenta_reference::mlx::Affine::of_shapes(columns, word_columns, scale_columns)
            .map_err(|e| failed(e.to_string()))?;
        let codes: Vec<u32> = self
            .file
            .bytes(name)
            .map_err(|e| failed(e.to_string()))?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        let shape = [experts, rows, scale_columns];
        let scales = self
            .file
            .read(&scales_name, &shape)
            .map_err(|e| failed(e.to_string()))?;
        let biases = self
            .file
            .read(&format!("{base}.biases"), &shape)
            .map_err(|e| failed(e.to_string()))?;
        tenta_reference::mlx::dequantize(&codes, &scales, &biases, affine, experts * rows, columns)
            .map_err(|e| failed(e.to_string()))
    }
}

impl Qwen4ExpStore for ReleaseStore {
    fn read(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, Qwen4ExpError> {
        let named = self.named(name);
        // A convolution the oracle reads as `[channels, 1, kernel]` is stored `[channels, kernel, 1]`: the same order.
        if let ([channels, 1, kernel], true) = (shape, name.ends_with("conv1d.weight")) {
            return Qwen4ExpStore::read(&self.file, &named, &[*channels, *kernel, 1]);
        }
        Qwen4ExpStore::read(&self.file, &named, shape)
    }

    fn experts(
        &self,
        prefix: &str,
        experts: usize,
        width: usize,
        hidden: usize,
    ) -> Result<Experts, Qwen4ExpError> {
        let stack = self.named(&format!("{prefix}.switch_mlp.gate_proj.weight"));
        let at = stack.trim_end_matches(".gate_proj.weight").to_owned();
        let gate = self.stack(&format!("{at}.gate_proj.weight"), width, hidden)?;
        let up = self.stack(&format!("{at}.up_proj.weight"), width, hidden)?;
        let down = self.stack(&format!("{at}.down_proj.weight"), hidden, width)?;
        let one = width * hidden;
        let mut gate_up = Vec::with_capacity(2 * experts * one);
        for expert in 0..experts {
            gate_up.extend_from_slice(&gate[expert * one..(expert + 1) * one]);
            gate_up.extend_from_slice(&up[expert * one..(expert + 1) * one]);
        }
        Ok(Experts::Whole { gate_up, down })
    }

    fn has(&self, name: &str) -> bool {
        Qwen4ExpStore::has(&self.file, &self.named(name))
    }

    fn integers(&self, name: &str, length: usize) -> Result<Vec<i64>, Qwen4ExpError> {
        Qwen4ExpStore::integers(&self.file, &self.named(name), length)
    }

    fn table(
        &self,
        _prefix: &str,
        _rows: usize,
        per_head: usize,
        _parts: usize,
    ) -> Result<TableValues, Qwen4ExpError> {
        assert_eq!(per_head, self.table.width, "the table's row width");
        Ok(TableValues::Fetched(self.table.clone()))
    }
}

/// **The release's tokens as text** (`tiktoken.model`: a base64 token and its rank a line): a crude encoder (the
/// lowest-ranked pair merged first over each word with its leading space) and the exact decoder.
struct Tiktoken {
    ranks: std::collections::HashMap<Vec<u8>, u32>,
    tokens: std::collections::HashMap<u32, Vec<u8>>,
}

fn base64(text: &str) -> Vec<u8> {
    let value = |c: u8| -> u32 {
        match c {
            b'A'..=b'Z' => u32::from(c - b'A'),
            b'a'..=b'z' => u32::from(c - b'a') + 26,
            b'0'..=b'9' => u32::from(c - b'0') + 52,
            b'+' => 62,
            b'/' => 63,
            _ => 0,
        }
    };
    let digits: Vec<u8> = text.bytes().filter(|c| *c != b'=').collect();
    let mut out = Vec::new();
    for chunk in digits.chunks(4) {
        let mut word = 0_u32;
        for (i, c) in chunk.iter().enumerate() {
            word |= value(*c) << (18 - 6 * i);
        }
        let bytes = word.to_be_bytes();
        out.extend_from_slice(&bytes[1..chunk.len()]);
    }
    out
}

impl Tiktoken {
    fn read(directory: &std::path::Path) -> Option<Self> {
        let text = std::fs::read_to_string(directory.join("tiktoken.model")).ok()?;
        let mut ranks = std::collections::HashMap::new();
        let mut tokens = std::collections::HashMap::new();
        for line in text.lines() {
            let mut fields = line.split_whitespace();
            let (Some(token), Some(rank)) = (fields.next(), fields.next()) else {
                continue;
            };
            let (bytes, rank) = (base64(token), rank.parse::<u32>().ok()?);
            ranks.insert(bytes.clone(), rank);
            tokens.insert(rank, bytes);
        }
        Some(Self { ranks, tokens })
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        let mut words: Vec<Vec<u8>> = Vec::new();
        for (index, word) in text.split(' ').enumerate() {
            let mut bytes = if index == 0 { Vec::new() } else { vec![b' '] };
            bytes.extend_from_slice(word.as_bytes());
            if !bytes.is_empty() {
                words.push(bytes);
            }
        }
        let mut ids = Vec::new();
        for word in words {
            let mut parts: Vec<Vec<u8>> = word.iter().map(|byte| vec![*byte]).collect();
            loop {
                let best = parts
                    .windows(2)
                    .enumerate()
                    .filter_map(|(at, pair)| {
                        let joined = [pair[0].as_slice(), pair[1].as_slice()].concat();
                        self.ranks.get(&joined).map(|rank| (*rank, at))
                    })
                    .min();
                let Some((_, at)) = best else { break };
                let next = parts.remove(at + 1);
                parts[at].extend(next);
            }
            ids.extend(parts.iter().map(|part| self.ranks[part]));
        }
        ids
    }

    fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids
            .iter()
            .flat_map(|id| self.tokens.get(id).cloned().unwrap_or_default())
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// The index of the largest value, the lowest among equals, never a NaN.
fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (index, value) in row.iter().enumerate() {
        if *value > row[best] {
            best = index;
        }
    }
    best
}

/// **The landed release**: its metadata, the engine's arena and constants, the side rows' document and the bytes.
struct Landed {
    metadata: tenta_execution_artifact::ResidentMetadata,
    arena: MetalBuffer,
    constants: Vec<u8>,
    document: tenta_model_formats::GgufDocument,
    files: Shared,
}

/// **A device buffer as a stream program's arena** (`tenta_pool_runtime::weights::ArenaBuffer`), written in place.
struct DeviceArena(MetalBuffer);

impl tenta_pool_runtime::weights::ArenaBuffer for DeviceArena {
    fn length(&self) -> u64 {
        self.0.as_bytes().len() as u64
    }

    fn read(&self, at: usize, length: usize) -> Option<&[u8]> {
        self.0.as_bytes().get(at..at.checked_add(length)?)
    }

    fn write(&mut self, at: usize, bytes: &[u8]) -> std::io::Result<()> {
        at.checked_add(bytes.len())
            .and_then(|end| self.0.as_bytes_mut().get_mut(at..end))
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "a write past the buffer")
            })?
            .copy_from_slice(bytes);
        Ok(())
    }
}

fn land(device: &MetalDevice, directory: &std::path::Path) -> Landed {
    let started = std::time::Instant::now();
    let (document, files) = tenta_model_formats::read_release(directory).expect("the release");
    let files = Shared(Arc::new(files));
    let schema = tenta_serving::ManifestProducer::stream_decoder_binding_schema().expect("schema");
    let binding = BindingSchemaExpectation {
        id: schema.id().as_str().to_owned(),
        version: schema.version().get(),
        hash: schema.canonical_hash().clone(),
    };
    let metadata = tenta_serving::qwen4exp_artifact::qwen4exp_resident(&document, &binding)
        .expect("the resident metadata")
        .metadata;
    let program = crate::stream_program::stream_program_plan(&metadata).expect("the plan");
    let bytes = usize::try_from(program.weights_bytes().expect("bytes")).expect("a usize");
    let vectors_at = usize::try_from(program.vectors_at()).expect("a usize");
    // the program's arena is one buffer of the device, landed in place as a load lands it: the release is held once
    let mut weights = crate::stream_program::StreamWeights::new(
        &program,
        &metadata,
        DeviceArena(device.allocate(bytes).expect("the program's arena")),
    )
    .expect("the program's arena");
    const PIECE: u64 = 64 << 20;
    let mut sources: Vec<_> = metadata
        .sources
        .iter()
        .filter(|source| source.destination_span == 0 && source.destination_length > 0)
        .collect();
    sources.sort_by_key(|source| source.destination_offset);
    for source in sources {
        let mut first = 0_u64;
        while first < source.source_byte_length {
            let length = PIECE.min(source.source_byte_length - first);
            let mut piece = vec![0_u8; length as usize];
            files
                .0
                .read_exact_at(&mut piece, source.source_byte_offset + first)
                .expect("the release's bytes");
            weights
                .land(source.destination_offset + first, &piece)
                .unwrap_or_else(|refusal| panic!("{}: {refusal:?}", source.name));
            first += length;
        }
    }
    assert!(weights.whole(), "every destination landed");
    let DeviceArena(arena) = weights.into_arena().expect("the arena");
    let constants = arena.as_bytes()[vectors_at..bytes].to_vec();
    eprintln!(
        "landed {} bytes of planes and {} of vectors in {:.1} s",
        vectors_at,
        constants.len(),
        started.elapsed().as_secs_f64()
    );
    Landed {
        metadata,
        arena,
        constants,
        document,
        files,
    }
}

/// **One pass's side rows staged** on the engine from the host's records (group 50's road), committed after the pass.
fn staged(
    side: &mut tenta_pool_runtime::side_rows::NgramSideRows,
    engine: &mut HybridEngine,
    keys: &[tenta_device::plugin::repr::SideRowKey],
) -> tenta_pool_runtime::side_rows::PendingHistories {
    let staged = side.stage(keys).expect("the side rows");
    engine.stage_side_rows(staged.rows).expect("staged");
    staged.histories
}

fn key(seat: usize, token: u32, position: usize) -> tenta_device::plugin::repr::SideRowKey {
    tenta_device::plugin::repr::SideRowKey {
        slot: seat as u32,
        token,
        position: position as u64,
    }
}

/// **oMLX's own distance from the oracle** at each of the oracle test's steps (KL, worst |d|): mlx-vlm's bf16 model on the
/// same weights, teacher-forced on the bf16 road's greedy picks of the served prompt (the ADR-0050 amendment of
/// 2026-12-13, its table).
const OMLX_BOUNDS: [(f64, f32); 8] = [
    (0.02146, 1.473),
    (0.00253, 2.492),
    (0.01211, 1.514),
    (0.04654, 1.824),
    (0.05717, 1.721),
    (0.03482, 1.991),
    (0.04052, 2.153),
    (0.03454, 1.539),
];

/// **How far under the oracle's top a pick may stand** (logits): the bf16 road moves a pair by up to a quarter logit, as
/// oMLX's does (the ADR-0050 amendment of 2026-12-13).
const FLIP_MARGIN: f32 = 0.25;

/// **How far under the oracle's top the exact opt-out road's pick may stand** (`--prompt-precision exact`, the
/// coordinator's ruling of 2026-12-14): its step 6 is a near-tie at 0.2577 (369 against 4774), so the exact road's flip
/// limit is 0.26 while the served default keeps [`FLIP_MARGIN`]; both are held to oMLX's envelope.
const EXACT_FLIP_MARGIN: f32 = 0.26;

/// **The served default road of Qwen4-35B-A3B on the Apple GPU** (the host's `backend::apple_bf16_prompt`): the bf16
/// activation road and its `f32` recurrent state (the ADR-0050 amendment of 2026-12-13). The bit tests of this file run
/// it; the exact road (`--prompt-precision exact`) is the oracle test's other half.
const SERVED_ROAD_BF16: bool = true;

/// **The widest prompt word the host offers Qwen4-35B-A3B's seats on the Apple GPU** (`tenta`'s
/// `backend::APPLE_WIDE_PASS_WORDS`, the ADR-0050 amendment of 2026-12-13): the packed tests pack under it.
const SERVED_WORD: u64 = 4_096;

/// **Qwen4-35B-A3B on the Metal Stream program's served default road answers the oracle within oMLX's envelope, a
/// decode row's bits alone and in a batch of seats, and a coherent continuation** (the bf16 activation road, the ADR-0050
/// amendment of 2026-12-13, the owner's envelope bar): over the steps the most KL, most worst |d| and mean worst |d|
/// against the oracle no larger than oMLX's own on the same weights (`OMLX_BOUNDS`), a pick off the oracle's argmax only
/// within `FLIP_MARGIN` of its top. The lone order's rows and the batch order's hold this device class's golden digests,
/// each road its own file (`evidence/TF-P02-140/qwen4-35b-a3b-lone-row-digests-apple-<class>.txt`,
/// `qwen4-35b-a3b-digests-apple-<class>.txt`).
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
fn qwen4_35b_a3b_answers_the_oracles_tokens_on_the_stream_program() {
    oracle_road(SERVED_ROAD_BF16);
}

/// **The exact prompt road** (`--prompt-precision exact`: `f32` activations, `f32` expert operands, the half recurrent
/// state, as served): rows of numbers, a row's bits its own alone and in a batch, oMLX's envelope over every step, and
/// every pick the oracle's argmax or within `EXACT_FLIP_MARGIN` of its top (the coordinator's ruling of 2026-12-14: its
/// step 6 is a near-tie at 0.2577). No golden is kept.
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
fn qwen4_35b_a3b_exact_prompt_answers_the_oracles_tokens() {
    oracle_road(false);
}

/// The oracle test on the exact prompt road or, under `bf16`, on the served bf16
/// activation road (its `f32` recurrent state, oMLX's envelope and the goldens of the served default).
#[allow(clippy::too_many_lines)]
fn oracle_road(bf16: bool) {
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    if !directory.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: {RELEASE} is not under the test-models directory\n"
        );
        return;
    }
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let prompt = tokenizer.encode(TEXT);
    let landed = land(device, &directory);
    let vocabulary = landed.metadata.shape.vocabulary;
    // **the kernels' code, resident before the reading**: Metal keeps a compiled source's code for the process, so an
    // engine compiled after an earlier one (an earlier test of this process) takes none. The code is compiled here
    // first, held through the measurement, and counted as what the process's first compile took, alone or after
    // another test
    let hand_layout = crate::kernels::hand_layout_of(device).expect("the layout probe");
    let _code = crate::stream_kernels::StreamKernels::compile(device, hand_layout)
        .expect("the Stream kernels");
    let code_held = crate::stream_kernels::StreamKernels::first_compile_held()
        .expect("the process's first compile measured") as u64;
    let before_the_engine = device.device_allocated_bytes();
    let mut engine = HybridEngine::new(
        device,
        &landed.metadata,
        &landed.constants,
        0,
        SeatPlan {
            seats: SEATS,
            window: SEAT_WINDOW,
            pool_blocks: SEATS * SEAT_WINDOW / crate::placement::METAL_BLOCK_POSITIONS as usize,
            cache: CacheKind::Half,
            budget: None,
            account_cap: 0,
            owner: 0,
            recurrent_state_f32: bf16,
        },
        None,
    )
    .expect("the engine");
    // the served road's expert operands (`PlatformEngine::set_prompt_exact`): bf16 on the bf16 road, `f32` under
    // `--prompt-precision exact`
    engine.set_expert_operands(if bf16 {
        crate::kernels::ExpertOperands::Bf16
    } else {
        crate::kernels::ExpertOperands::Exact
    });
    // **the pass scratch as a load cuts it, against the working set's price** (passes of the load's prompt pass over
    // the window): the engine's kept scratch is the priced part, page for page, and no pass grows it
    let chunk = crate::placement::METAL_PROMPT_PASS;
    engine.cut_pass_scratch(device, chunk).expect("the cut");
    let program = crate::stream_program::stream_program_plan(&landed.metadata)
        .and_then(|program| program.with_recurrent_state(bf16))
        .expect("the plan");
    let shape = crate::placement::shape_repr(&landed.metadata.shape);
    let page = crate::ffi::page_bytes() as u64;
    let held = crate::stream_program::stream_held(
        &program,
        shape.rotary_dim as usize,
        (chunk, chunk),
        SEAT_WINDOW as u64,
    )
    .expect("the held figures");
    let priced = crate::placement::stream_working_set(
        crate::placement::PoolMode::OneBudget,
        &shape,
        SEATS as u64,
        SEAT_WINDOW as u64,
        chunk,
        page,
        &held,
    )
    .expect("the priced working set");
    assert_eq!(
        engine.pass_scratch_bytes() as u64,
        priced.pass_scratch_bytes,
        "the cut is the price"
    );
    // what the engine holds outside its pool's caches and seats' states (records of `P` under one budget), against the
    // priced parts: the pass scratch, and the code (the vector arena, the block table, the pick buffers)
    let held_without_the_pool = (device.device_allocated_bytes() - before_the_engine) as u64
        - engine.cache_bytes()
        + code_held;
    let parts = priced.pass_scratch_bytes + priced.code_bytes;
    eprintln!(
        "stream vram_parts (engine test, not served): pass_scratch={} code={} parts={parts} \
         held_without_the_pool={held_without_the_pool} gap={}",
        priced.pass_scratch_bytes,
        priced.code_bytes,
        i128::from(held_without_the_pool) - i128::from(parts)
    );
    let gap = i128::from(held_without_the_pool) - i128::from(parts);
    assert!(
        gap.unsigned_abs() <= u128::from(priced.allocations * page),
        "a gap of {gap} bytes past a page a part"
    );
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    let mut side =
        tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
            .expect("the side rows");
    let mut seats = Vec::new();
    for _ in 0..SEATS {
        let seat = engine
            .acquire(device)
            .expect("acquired")
            .expect("a free seat");
        engine
            .reserve(device, seat, prompt.len() + DECODES + 4)
            .expect("the promise");
        seats.push(seat);
    }
    let (a, b, c, d, e) = (seats[0], seats[1], seats[2], seats[3], seats[4]);
    let (f, g) = (seats[5], seats[6]);
    // the served default (plan role 23): a pass of one decode row runs its MLX affine products in its own order
    engine.set_lone_decode_row(true);
    // seat a: the prompt as the server runs it (chunks of the load's prompt pass, each marked a prompt chunk's, so the
    // whole prompt takes the prompt road: its routed tiles and, by default, the bf16 activations), then DECODES greedy
    // steps, each its own pass
    let started = std::time::Instant::now();
    let mut held = 0_usize;
    let mut answers = None;
    engine.set_prompt_rows(true);
    for pass in prompt.chunks(crate::placement::METAL_PROMPT_PASS as usize) {
        let keys: Vec<_> = pass
            .iter()
            .enumerate()
            .map(|(offset, token)| key(a, *token, held + offset))
            .collect();
        let histories = staged(&mut side, &mut engine, &keys);
        answers = Some(
            engine
                .step_from(device, &arena, a, held, pass, pass.len(), Pick::Logits)
                .expect("a prompt pass"),
        );
        side.commit(histories);
        held += pass.len();
    }
    engine.set_prompt_rows(false);
    let prompt_seconds = started.elapsed().as_secs_f64();
    let first_row = answers.expect("answers").rows;
    assert_eq!(first_row.len(), vocabulary);
    assert!(
        first_row.iter().all(|value| value.is_finite()),
        "finite logits"
    );
    let mut generated = vec![argmax(&first_row) as u32];
    let mut engine_rows = vec![first_row];
    let started = std::time::Instant::now();
    for _ in 1..DECODES {
        let token = *generated.last().expect("a token");
        let histories = staged(&mut side, &mut engine, &[key(a, token, held)]);
        let answer = engine
            .step_batch(device, &arena, &[(a, held, token)], &[Pick::Logits])
            .expect("a decode step");
        side.commit(histories);
        held += 1;
        generated.push(argmax(&answer.rows) as u32);
        engine_rows.push(answer.rows);
    }
    let decode_seconds = started.elapsed().as_secs_f64();
    // **the roads the program does not run answer their misses, and a refused pass moves no seat**: no seat or prefix
    // image (its QSA index lanes are not carried), a park that gives nothing, and a verify refused before it encodes
    // leaves seat a where it stood (the next steps below read it there)
    assert!(
        matches!(engine.transfer_shape(), Err(crate::refusal::AppleRefusal::NotComputed(reason))
            if reason == crate::hybrid::stream::STREAM_IMAGES_NOT_CARRIED),
        "no transfer shape"
    );
    assert!(
        engine.park_state(a, held).expect("a park").is_none(),
        "a park is a miss"
    );
    let last = *generated.last().expect("a token");
    assert!(
        engine
            .verify_batch(
                device,
                &arena,
                &[(a, held, &[last, last][..])],
                &[Pick::Logits, Pick::Logits]
            )
            .is_err(),
        "a verify is refused"
    );
    assert_eq!(
        engine.seat_figures(a).expect("figures").held_positions,
        held as u64
    );
    assert!(!engine.verify_pending(a));
    let text = tokenizer.decode(&generated);
    eprintln!(
        "prompt {} tokens in {prompt_seconds:.2} s ({:.1} tokens/s, diagnostic), {} decode steps in {decode_seconds:.2} \
         s ({:.1} tokens/s, diagnostic)\nprompt: {TEXT:?}\ngreedy: {generated:?}\ntext: {text:?}",
        prompt.len(),
        prompt.len() as f64 / prompt_seconds,
        DECODES - 1,
        (DECODES - 1) as f64 / decode_seconds,
    );
    // **A decode row alone and in a batch**: seats b to g take the prompt alone (the same passes as a); c's first
    // decode row runs alone in its own order, as a's did (role 23). b's runs beside a's in one pass with role 23 on (the
    // served default: a pass of two rows is never a lone row's, and its expert products run over the codes), and f's and
    // g's beside each other so: the three rows' bits are equal. d's runs alone under `--decode-precision exact` and e's
    // beside c's with role 23 off: those two rows' bits are equal.
    engine.set_prompt_rows(true);
    for &seat in &[b, c, d, e, f, g] {
        let mut at = 0_usize;
        for pass in prompt.chunks(crate::placement::METAL_PROMPT_PASS as usize) {
            let keys: Vec<_> = pass
                .iter()
                .enumerate()
                .map(|(offset, token)| key(seat, *token, at + offset))
                .collect();
            let histories = staged(&mut side, &mut engine, &keys);
            engine
                .step_from(device, &arena, seat, at, pass, pass.len(), Pick::Logits)
                .expect("a prompt pass");
            side.commit(histories);
            at += pass.len();
        }
    }
    engine.set_prompt_rows(false);
    let token = generated[0];
    let at = prompt.len();
    let histories = staged(&mut side, &mut engine, &[key(c, token, at)]);
    let alone = engine
        .step_batch(device, &arena, &[(c, at, token)], &[Pick::Logits])
        .expect("c alone")
        .rows;
    side.commit(histories);
    // role 23 still on: the pass of two rows takes the batch's order (the golden's rows)
    let histories = staged(
        &mut side,
        &mut engine,
        &[key(a, generated[DECODES - 1], held), key(b, token, at)],
    );
    let batch = engine
        .step_batch(
            device,
            &arena,
            &[(a, held, generated[DECODES - 1]), (b, at, token)],
            &[Pick::Logits, Pick::Logits],
        )
        .expect("a and b in one pass")
        .rows;
    side.commit(histories);
    // f and g side by side through seat a's tokens: every decode step a pass of two rows
    let mut served_rows = Vec::new();
    for (step, token) in generated[..DECODES - 1].iter().enumerate() {
        let at = prompt.len() + step;
        let histories = staged(
            &mut side,
            &mut engine,
            &[key(f, *token, at), key(g, *token, at)],
        );
        let mut twins = engine
            .step_batch(
                device,
                &arena,
                &[(f, at, *token), (g, at, *token)],
                &[Pick::Logits, Pick::Logits],
            )
            .expect("f and g in one pass")
            .rows;
        side.commit(histories);
        let twin = twins.split_off(vocabulary);
        assert!(
            twins
                .iter()
                .zip(&twin)
                .all(|(left, right)| left.to_bits() == right.to_bits()),
            "step {step}: the twins of one pass answer one row's bits"
        );
        served_rows.push(twins);
    }
    engine.set_lone_decode_row(false);
    let histories = staged(&mut side, &mut engine, &[key(d, token, at)]);
    let exact_alone = engine
        .step_batch(device, &arena, &[(d, at, token)], &[Pick::Logits])
        .expect("d alone")
        .rows;
    side.commit(histories);
    // d goes on through seat a's tokens in the exact order: what the rows of f and g are held to
    let mut exact_rows = vec![exact_alone.clone()];
    for (step, token) in generated[..DECODES - 1].iter().enumerate().skip(1) {
        let at = prompt.len() + step;
        let histories = staged(&mut side, &mut engine, &[key(d, *token, at)]);
        let answer = engine
            .step_batch(device, &arena, &[(d, at, *token)], &[Pick::Logits])
            .expect("a decode step in the exact order");
        side.commit(histories);
        exact_rows.push(answer.rows);
    }
    // role 23 off: e beside c (c one lone step past its prompt)
    let histories = staged(
        &mut side,
        &mut engine,
        &[key(c, generated[1], at + 1), key(e, token, at)],
    );
    let exact_batch = engine
        .step_batch(
            device,
            &arena,
            &[(c, at + 1, generated[1]), (e, at, token)],
            &[Pick::Logits, Pick::Logits],
        )
        .expect("c and e in one pass")
        .rows;
    side.commit(histories);
    assert_eq!(
        engine.pass_scratch_bytes() as u64,
        priced.pass_scratch_bytes,
        "no pass grew the scratch"
    );
    let bits = |row: &[f32]| row.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    assert_eq!(batch.len(), 2 * vocabulary);
    assert!(
        engine_rows
            .iter()
            .chain([&alone, &exact_alone, &batch, &exact_batch])
            .chain(&served_rows)
            .chain(&exact_rows)
            .all(|row| row.iter().all(|value| value.is_finite())),
        "a row of numbers"
    );
    assert_eq!(
        bits(&served_rows[0]),
        bits(&batch[vocabulary..]),
        "a decode row's bits in two passes of several rows with role 23 on"
    );
    // the order over the codes is lossy to the exact one, never equal by accident of a road not taken
    if crate::kernels::hand_layout_of(device).expect("the layout probe") {
        assert_ne!(
            bits(&exact_alone),
            bits(&batch[vocabulary..]),
            "the expert products over the codes ran"
        );
    }
    assert_eq!(
        bits(&exact_alone),
        bits(&exact_batch[vocabulary..]),
        "a decode row's bits alone (exact) and in a batch with role 23 off"
    );
    assert_eq!(
        bits(&alone),
        bits(&engine_rows[1]),
        "seat c's first decode row and seat a's, each in its own order"
    );
    // the lone order is lossy to the batch's, never equal by accident of a road not taken
    assert_ne!(bits(&alone), bits(&exact_alone), "the lone order ran");
    // **The oracle**, teacher-forced on the engine's own tokens
    let store = release_store(&landed, &directory);
    let config = Qwen4ExpConfig::from_json(store.file.config()).expect("the configuration");
    let mut sequence = prompt.clone();
    sequence.extend_from_slice(&generated[..DECODES - 1]);
    let started = std::time::Instant::now();
    let oracle = teacher_forced(&config, &store, &[sequence], &mut |layer| {
        eprintln!(
            "oracle layer {layer} at {:.0} s",
            started.elapsed().as_secs_f64()
        );
    })
    .expect("the oracle")
    .remove(0);
    // **The rule**: every row is a row of numbers and a row's bits are its own alone and in a batch (both held above);
    // against the oracle, every step scored before any is judged: on both roads (the ADR-0050 amendment of 2026-12-13, the
    // owner's envelope bar) the most KL, the most worst |d| and the mean worst |d| over the steps are no larger than
    // oMLX's own over its steps on the same weights (`OMLX_BOUNDS`), and a greedy pick may differ from the oracle's
    // argmax only where the oracle puts it within `FLIP_MARGIN` logits of its own top on the served bf16 road,
    // `EXACT_FLIP_MARGIN` on the exact opt-out road.
    let log_softmax = |row: &[f32]| -> Vec<f64> {
        let peak = row
            .iter()
            .fold(f64::NEG_INFINITY, |peak, value| peak.max(f64::from(*value)));
        let sum: f64 = row
            .iter()
            .map(|value| (f64::from(*value) - peak).exp())
            .sum();
        row.iter()
            .map(|value| f64::from(*value) - peak - sum.ln())
            .collect()
    };
    let (mut most_kl, mut most_worst, mut worst_sum) = (0.0_f64, 0.0_f32, 0.0_f32);
    // every step is scored before any is judged
    let margin = if bf16 { FLIP_MARGIN } else { EXACT_FLIP_MARGIN };
    let mut misses = Vec::new();
    for (step, (row, picked)) in engine_rows.iter().zip(&generated).enumerate() {
        let want = &oracle[prompt.len() - 1 + step];
        let peak = want
            .iter()
            .fold(0.0_f32, |peak, value| peak.max(value.abs()));
        let worst = row
            .iter()
            .zip(want)
            .fold(0.0_f32, |worst, (got, want)| worst.max((got - want).abs()));
        let oracle_pick = argmax(want);
        let (own, theirs) = (log_softmax(row), log_softmax(want));
        let kl: f64 = theirs
            .iter()
            .zip(&own)
            .map(|(o, c)| o.exp() * (o - c))
            .sum();
        let flip = want[oracle_pick] - want[*picked as usize];
        eprintln!(
            "step {step}: engine {picked} oracle {oracle_pick} (under its top by {flip:.4}), worst |d| {worst:.4} of peak {peak:.2}, KL {kl:.5}"
        );
        if flip >= margin {
            misses.push(format!(
                "step {step}: the engine's pick {picked} stands {flip:.4} logits under the oracle's {oracle_pick}"
            ));
        }
        most_kl = most_kl.max(kl);
        most_worst = most_worst.max(worst);
        worst_sum += worst;
    }
    let mean_worst = worst_sum / engine_rows.len() as f32;
    eprintln!(
        "envelope: most KL {most_kl:.5}, most worst |d| {most_worst:.4}, mean worst |d| {mean_worst:.4}"
    );
    {
        let omlx_kl = OMLX_BOUNDS
            .iter()
            .fold(0.0_f64, |most, (kl, _)| most.max(*kl));
        let omlx_worst = OMLX_BOUNDS
            .iter()
            .fold(0.0_f32, |most, (_, worst)| most.max(*worst));
        let omlx_mean =
            OMLX_BOUNDS.iter().map(|(_, worst)| worst).sum::<f32>() / OMLX_BOUNDS.len() as f32;
        eprintln!(
            "oMLX's envelope: most KL {omlx_kl:.5}, most worst |d| {omlx_worst:.4}, mean worst |d| {omlx_mean:.4}"
        );
        assert!(
            most_kl <= omlx_kl && most_worst <= omlx_worst && mean_worst <= omlx_mean,
            "the road's envelope passes oMLX's"
        );
        assert!(misses.is_empty(), "flips past {margin}: {misses:?}");
    }
    // **The several-row order against the exact one and the oracle** (role 23 on, seat f's rows): that its bits differ from
    // the exact order's says the products over the codes ran, this says they are right. Over the words the reference gives
    // at least `LIKELY`, no log probability lies further from the exact order's than `SERVED_FROM_EXACT` and from the
    // oracle's than `SERVED_FROM_ORACLE`, and where the reference's first word stands further than that above its second,
    // the greedy pick is that word. All steps but one stand within `SERVED_NEAR_EXACT` of the exact order.
    let mut strays = Vec::new();
    let mut apart = 0;
    for (step, (row, exact)) in served_rows.iter().zip(&exact_rows).enumerate() {
        let (own, picked) = (log_softmax(row), argmax(row));
        for (name, reference, bound) in [
            ("exact order", exact, SERVED_FROM_EXACT),
            ("oracle", &oracle[prompt.len() + step], SERVED_FROM_ORACLE),
        ] {
            let (theirs, top) = (log_softmax(reference), argmax(reference));
            let likely = own.iter().zip(&theirs).filter(|(_, o)| **o >= LIKELY.ln());
            let far = likely.fold(0.0_f64, |far, (c, o)| far.max((c - o).abs()));
            let others = theirs.iter().enumerate().filter(|(word, _)| *word != top);
            let second = others.fold(f64::NEG_INFINITY, |second, (_, value)| second.max(*value));
            let gap = theirs[top] - second;
            eprintln!(
                "several rows, step {step}: an output row lies {far:.4} from the {name}, pick {picked} of {top}, whose margin is {gap:.4}"
            );
            apart += usize::from(name == "exact order" && far > SERVED_NEAR_EXACT);
            if far > bound || (gap > bound && picked != top) {
                strays.push(format!(
                    "step {step}: {far:.4} from the {name}, pick {picked} of {top}"
                ));
            }
        }
    }
    assert!(strays.is_empty(), "rows past their bounds: {strays:?}");
    assert!(apart <= 1, "{apart} steps apart from the exact order");
    // **The goldens of this device class** (bits are equal within a device class, not across): seat a's rows, its
    // decode rows each alone in its own order (role 23: the read split by branch, and the routed block and the dense in-
    // and out-projections in MLX's `qmv` order, the ADR-0050 amendments of 2026-12-12 and 2026-12-14; the head and the
    // n-gram products in the 2026-12-07 order), against
    // `qwen4-35b-a3b-lone-row-digests-apple-<class>.txt`; the rows of the batch's order (d's decode row alone under
    // `--decode-precision exact`, and a and b in one pass) against `qwen4-35b-a3b-digests-apple-<class>.txt` (a's row
    // there reads the history its lone steps wrote, so it moves with the lone order; d's never does; the two rows of the
    // pass moved with the ADR-0050 amendment of 2026-12-27, the expert products over the codes)
    if !bf16 {
        return;
    }
    let class = crate::capability::opened_device_class().expect("a device with matrix units");
    let mut lone_lines = Vec::new();
    for (step, (row, picked)) in engine_rows.iter().zip(&generated).enumerate() {
        lone_lines.push(if step == 0 {
            format!(
                "qwen4-35b-a3b prompt {} pick {picked} {:016x}",
                prompt.len(),
                digest(row)
            )
        } else {
            format!(
                "qwen4-35b-a3b decode {} pick {picked} {:016x}",
                step - 1,
                digest(row)
            )
        });
    }
    let exact_lines = vec![
        format!("qwen4-35b-a3b decode 0 alone {:016x}", digest(&exact_alone)),
        format!(
            "qwen4-35b-a3b decode {} beside decode 0 {:016x}",
            DECODES - 1,
            digest(&batch[..vocabulary])
        ),
        format!(
            "qwen4-35b-a3b decode 0 beside decode {} {:016x}",
            DECODES - 1,
            digest(&batch[vocabulary..])
        ),
    ];
    let mut absent = Vec::new();
    for (name, lines) in [
        ("qwen4-35b-a3b-lone-row-digests", lone_lines),
        ("qwen4-35b-a3b-digests", exact_lines),
    ] {
        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../../../evidence/TF-P02-140/{name}-apple-{class}.txt"
        ));
        let text = lines.join("\n") + "\n";
        match std::fs::read_to_string(&file) {
            Ok(golden) => assert_eq!(text, golden, "the digests differ from {}", file.display()),
            Err(_) => {
                println!("{}:\n{text}", file.display());
                absent.push(file.display().to_string());
            }
        }
    }
    assert!(
        absent.is_empty(),
        "no golden file for device class `{class}`: {absent:?} absent; freeze each from the lines printed above"
    );
}

/// The FNV-1a digest of a row's bits (the Gemma 4 goldens' own).
fn digest(row: &[f32]) -> u64 {
    row.iter()
        .flat_map(|value| value.to_bits().to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
}

/// **The oracle's store over the landed release** (the test's two checks share it).
fn release_store(landed: &Landed, directory: &std::path::Path) -> ReleaseStore {
    let block = landed.metadata.routed_stream.as_ref().expect("the block");
    let table = block.table_tensor().expect("the table tensor").clone();
    let width = block.stream.table_width;
    ReleaseStore {
        file: ReferenceSafetensors::open(directory).expect("the safetensors"),
        table: Arc::new(TableRowsOf {
            files: landed.files.clone(),
            parts: table.parts(width).expect("the table's parts"),
            encoding: table.encoding,
            width,
        }),
    }
}

/// **The engine's stream against the oracle's, layer by layer and pass by pass** (a diagnostic for a pass that answers
/// other tokens): the prompt run on a fresh seat in passes of each width, the last pass stopped before layer `L`, its
/// rows' stream against `teacher_forced_streams` after `L` layers.
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
fn qwen4_35b_a3b_stream_follows_the_oracle_layer_by_layer() {
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    if !directory.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: {RELEASE} is not under the test-models directory\n"
        );
        return;
    }
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let prompt = tokenizer.encode(TEXT);
    let landed = land(device, &directory);
    let runs: [(usize, usize); 3] = [(3, prompt.len()), (40, prompt.len()), (40, PROMPT_PASS)];
    let mut engine = HybridEngine::new(
        device,
        &landed.metadata,
        &landed.constants,
        0,
        SeatPlan {
            seats: runs.len(),
            window: 256,
            pool_blocks: runs.len() * 256 / crate::placement::METAL_BLOCK_POSITIONS as usize,
            cache: CacheKind::Half,
            budget: None,
            account_cap: 0,
            owner: 0,
            recurrent_state_f32: true,
        },
        None,
    )
    .expect("the engine");
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    let mut side =
        tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
            .expect("the side rows");
    let store = release_store(&landed, &directory);
    let config = Qwen4ExpConfig::from_json(store.file.config()).expect("the configuration");
    let width = config.stream_width();
    let mut oracle: std::collections::HashMap<usize, Vec<Vec<f32>>> =
        std::collections::HashMap::new();
    let routes = tenta_reference::qwen4_exp::teacher_forced_runs(
        &config,
        &store,
        std::slice::from_ref(&prompt),
        &[config.expert_activations],
        &mut |_| {},
    )
    .expect("the oracle's routes")
    .remove(0)
    .routes;
    let top_k = config.top_k;
    for &(cut, chunk) in &runs {
        let seat = engine
            .acquire(device)
            .expect("acquired")
            .expect("a free seat");
        engine
            .reserve(device, seat, prompt.len() + 4)
            .expect("the promise");
        let mut held = 0;
        let mut last = 0;
        for pass in prompt.chunks(chunk) {
            let final_pass = held + pass.len() == prompt.len();
            engine.cut_stream_before(final_pass.then_some(cut));
            let keys: Vec<_> = pass
                .iter()
                .enumerate()
                .map(|(at, token)| key(seat, *token, held + at))
                .collect();
            let histories = staged(&mut side, &mut engine, &keys);
            engine
                .step_from(device, &arena, seat, held, pass, pass.len(), Pick::Logits)
                .expect("a pass");
            side.commit(histories);
            last = held;
            held += pass.len();
        }
        engine.cut_stream_before(None);
        let rows = prompt.len() - last;
        let got = engine.last_stream(rows, width);
        let want = oracle.entry(cut).or_insert_with(|| {
            tenta_reference::qwen4_exp::teacher_forced_streams(
                &config,
                &store,
                std::slice::from_ref(&prompt),
                cut,
                &mut |_| {},
            )
            .expect("the oracle")
            .remove(0)
        });
        let chosen = engine.last_routes(rows * top_k);
        for row in 0..rows {
            let mut own: Vec<u32> = chosen[row * top_k..(row + 1) * top_k].to_vec();
            own.sort_unstable();
            let want = &routes[cut - 1][last + row];
            if &own != want {
                eprintln!(
                    "  layer {} row {}: engine routes {own:?}, the oracle's {want:?}",
                    cut - 1,
                    last + row
                );
            }
        }
        let mut worst_row = (0.0_f32, 0, 0.0_f32);
        for row in 0..rows {
            let want = &want[last + row];
            let got = &got[row * width..(row + 1) * width];
            let peak = want
                .iter()
                .fold(0.0_f32, |peak, value| peak.max(value.abs()));
            let worst = got
                .iter()
                .zip(want)
                .fold(0.0_f32, |worst, (got, want)| worst.max((got - want).abs()));
            if worst > 0.01 * peak.max(1.0) {
                eprintln!(
                    "  before layer {cut}, row {}: worst |d| {worst:.5} of peak {peak:.3}",
                    last + row
                );
            }
            if worst > worst_row.0 || worst.is_nan() {
                worst_row = (worst, last + row, peak);
            }
        }
        eprintln!(
            "passes of {chunk}, before layer {cut}: the last pass's rows {last}..{}: worst |d| {:.5} at row {} of peak {:.3}",
            prompt.len(),
            worst_row.0,
            worst_row.1,
            worst_row.2
        );
    }
}

/// The prompt expert products' operands a rate or a profile runs (the served default).
const RATE_OPERANDS: crate::kernels::ExpertOperands = crate::kernels::ExpertOperands::Bf16;

/// The decode steps a rate or a profile reads, after its prompt.
const RATE_DECODES: usize = 64;

/// **One seat of the release's engine for a rate** (diagnostic): a seat cut for `window` positions, its pass scratch at
/// the load's prompt pass, the prompt run in passes of that width. Answers the engine, the seat, where it stands and the
/// first greedy token, and prints the prompt's rate.
fn rate_seat(
    device: &MetalDevice,
    landed: &Landed,
    arena: &ArenaView<'_>,
    side: &mut tenta_pool_runtime::side_rows::NgramSideRows,
    prompt: &[u32],
    window: usize,
) -> (HybridEngine, usize, usize, u32) {
    road_seat(
        device,
        landed,
        arena,
        side,
        (prompt, crate::placement::METAL_PROMPT_PASS),
        window,
        RATE_OPERANDS,
    )
}

/// [`rate_seat`] with the prompt expert products' operands named (`--prompt-precision exact` is
/// [`crate::kernels::ExpertOperands::Exact`]).
fn road_seat(
    device: &MetalDevice,
    landed: &Landed,
    arena: &ArenaView<'_>,
    side: &mut tenta_pool_runtime::side_rows::NgramSideRows,
    (prompt, pass): (&[u32], u64),
    window: usize,
    operands: crate::kernels::ExpertOperands,
) -> (HybridEngine, usize, usize, u32) {
    let mut engine = HybridEngine::new(
        device,
        &landed.metadata,
        &landed.constants,
        0,
        SeatPlan {
            seats: 1,
            window,
            pool_blocks: window / crate::placement::METAL_BLOCK_POSITIONS as usize,
            cache: CacheKind::Half,
            budget: None,
            account_cap: 0,
            owner: 0,
            // the served road's state: `f32` on the bf16 road, half on the exact one (`LoadPrecision::stream_state_f32`)
            recurrent_state_f32: matches!(operands, crate::kernels::ExpertOperands::Bf16),
        },
        None,
    )
    .expect("the engine");
    // the served default: a lone decode row in its own order (`lone-decode-row`, role 23)
    engine.set_lone_decode_row(true);
    engine.set_expert_operands(operands);
    engine.cut_pass_scratch(device, pass).expect("the cut");
    // the load's touch of the arena, as the executor's cut runs it
    engine.touch_arena(device, arena).expect("the arena bound");
    let chunk = pass as usize;
    let seat = engine
        .acquire(device)
        .expect("acquired")
        .expect("a free seat");
    engine
        .reserve(device, seat, window - 8)
        .expect("the promise");
    let started = std::time::Instant::now();
    let mut held = 0_usize;
    let mut answers = None;
    let (mut staging, mut spans) = (0.0_f64, 0.0_f64);
    let keyed: Vec<Vec<_>> = prompt
        .chunks(chunk)
        .scan(held, |at, pass| {
            let keys = pass
                .iter()
                .enumerate()
                .map(|(offset, token)| key(seat, *token, *at + offset))
                .collect();
            *at += pass.len();
            Some(keys)
        })
        .collect();
    for (at, pass) in prompt.chunks(chunk).enumerate() {
        let staged_at = std::time::Instant::now();
        let histories = staged(side, &mut engine, &keyed[at]);
        // the next pass's rows read ahead while this one runs, as the served chunk run reads the run after it
        if let Some(next) = keyed.get(at + 1) {
            side.read_ahead(next, &histories);
        }
        staging += staged_at.elapsed().as_secs_f64();
        answers = Some(
            engine
                .step_from(device, arena, seat, held, pass, pass.len(), Pick::Greedy)
                .expect("a prompt pass"),
        );
        spans += crate::pool_view::ArenaHost::pool(&engine).occupancy(seat) as f64 / 1e9;
        side.commit(histories);
        held += pass.len();
    }
    let seconds = started.elapsed().as_secs_f64();
    let first = answers.expect("answers").picks[0].token;
    eprintln!(
        "STREAMRATE prompt of {} tokens: {seconds:.3} s, {:.1} tokens/s (rested, diagnostic, not HTTP); device spans \
         {spans:.3} s, side rows staged {staging:.3} s",
        prompt.len(),
        prompt.len() as f64 / seconds
    );
    (engine, seat, held, first)
}

/// `count` greedy decode steps of `seat` from `token` at `held`: each step's wall and device milliseconds, and the
/// tokens picked.
fn rate_decode(
    device: &MetalDevice,
    engine: &mut HybridEngine,
    arena: &ArenaView<'_>,
    side: &mut tenta_pool_runtime::side_rows::NgramSideRows,
    (seat, held, token): (usize, &mut usize, &mut u32),
    count: usize,
) -> (Vec<f64>, Vec<f64>, Vec<u32>) {
    let (mut walls, mut devices, mut tokens) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..count {
        let started = std::time::Instant::now();
        let histories = staged(side, engine, &[key(seat, *token, *held)]);
        let answer = engine
            .step_batch(device, arena, &[(seat, *held, *token)], &[Pick::Greedy])
            .expect("a decode step");
        side.commit(histories);
        walls.push(started.elapsed().as_secs_f64() * 1e3);
        devices.push(crate::pool_view::ArenaHost::pool(&*engine).occupancy(seat) as f64 / 1e6);
        *held += 1;
        // an ablated step may pick no token; the token before it is fed again
        if answer.picks[0].token != u32::MAX {
            *token = answer.picks[0].token;
        }
        tokens.push(*token);
    }
    (walls, devices, tokens)
}

/// **Qwen4-35B-A3B's texts on the two prompt roads** (diagnostic, never a gate, not HTTP): the half operands of the
/// prompt expert products (the default) against `f32` ones (`--prompt-precision exact`), the text repeated to 8,192,
/// 32,768 and 131,072 tokens, and a needle (a number said once 20 % in, asked at the end) past 64K, each answered by
/// [`ROAD_DECODES`] greedy tokens on both roads. Prints `ROADTEXT` lines and how many leading tokens the roads share.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib qwen4_35b_a3b_prompt_roads_texts -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
fn qwen4_35b_a3b_prompt_roads_texts() {
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    if !directory.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: {RELEASE} is not under the test-models directory\n"
        );
        return;
    }
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let prompt = tokenizer.encode(TEXT);
    let landed = land(device, &directory);
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    let mut side =
        tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
            .expect("the side rows");
    let repeated =
        |length: usize| -> Vec<u32> { prompt.iter().copied().cycle().take(length).collect() };
    // the needle: a number said once a fifth of the way in, the sentence begun again at the end
    let needle = tokenizer.encode(" The number written on the blue door is 48213.");
    let ask = tokenizer.encode(" The number written on the blue door is");
    let mut haystack = repeated(14_000);
    haystack.extend(&needle);
    haystack.extend(repeated(56_000));
    haystack.extend(&ask);
    let cases: [(&str, Vec<u32>); 4] = [
        ("8K", repeated(8_192)),
        ("32K", repeated(32_768)),
        ("128K", repeated(131_072)),
        ("needle", haystack),
    ];
    for (label, tokens) in &cases {
        let window = (tokens.len() + 1_024).next_multiple_of(1_024);
        let mut answers = Vec::new();
        for operands in [
            crate::kernels::ExpertOperands::Bf16,
            crate::kernels::ExpertOperands::Exact,
        ] {
            let (mut engine, seat, mut held, mut token) = road_seat(
                device,
                &landed,
                &arena,
                &mut side,
                (tokens, crate::placement::METAL_PROMPT_PASS),
                window,
                operands,
            );
            let first = token;
            let (_, _, decoded) = rate_decode(
                device,
                &mut engine,
                &arena,
                &mut side,
                (seat, &mut held, &mut token),
                ROAD_DECODES - 1,
            );
            drop(engine);
            let mut text = vec![first];
            text.extend(&decoded);
            eprintln!(
                "ROADTEXT {label} ({} tokens) {operands:?}: {:?}",
                tokens.len(),
                tokenizer.decode(&text)
            );
            answers.push(text);
        }
        let shared = answers[0]
            .iter()
            .zip(&answers[1])
            .take_while(|(half, exact)| half == exact)
            .count();
        eprintln!("ROADTEXT {label}: the roads share {shared} of {ROAD_DECODES} tokens");
    }
}

/// The characters of code [`code_text`] reads for a 32K-token prompt (this file's crude encoder takes about 75,000).
const CODE_CHARACTERS: usize = 160_000;

/// **This crate's own sources as a prompt's text**: `src/hybrid/*.rs`, then `src/*.rs`, each set in name order, joined
/// until `characters` are read: a prompt whose routes and side rows are a served code prompt's, not a repeated sentence's.
fn code_text(characters: usize) -> String {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut text = String::new();
    for directory in [root.join("hybrid"), root] {
        let mut files: Vec<_> = std::fs::read_dir(&directory)
            .expect("the sources")
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|extension| extension == "rs"))
            .collect();
        files.sort();
        for file in files {
            text.push_str(&std::fs::read_to_string(&file).expect("a source"));
            if text.len() >= characters {
                return text;
            }
        }
    }
    text
}

/// The greedy tokens [`qwen4_35b_a3b_prompt_roads_texts`] reads after each prompt.
const ROAD_DECODES: usize = 32;

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

/// **Qwen4-35B-A3B's rates on the Stream program, and a decode step's families in place** (diagnostic, never a gate,
/// not HTTP): a 1,024-, an 8,192- and a 32,768-token prompt (the text repeated) in passes of 512, the last also in passes
/// of 256, and 32,768 tokens of code ([`code_text`]) in passes of 512 and of 256, each long prompt followed by
/// [`RATE_DECODES`] greedy decode steps (a decode past 2,048 positions attends the indexer's selection, as a served turn
/// does); then the 49-token prompt and its decode steps (wall and device time a step, the tokens printed so two builds'
/// texts compare). After 32K and after the 49 tokens the same steps run with each family of kernels left out
/// ([`crate::device::ABLATED`]), every family twice in alternation: the difference from the whole step's device time is
/// what the family costs in place.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib qwen4_35b_a3b_stream_rates -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
#[allow(clippy::too_many_lines)]
fn qwen4_35b_a3b_stream_rates() {
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    if !directory.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: {RELEASE} is not under the test-models directory\n"
        );
        return;
    }
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let prompt = tokenizer.encode(TEXT);
    let landed = land(device, &directory);
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    let mut side =
        tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
            .expect("the side rows");
    // the long prompt first (a warm-up of every pipeline), then the short one whose decode is read
    let long: Vec<u32> = prompt.iter().copied().cycle().take(1_024).collect();
    let (engine, ..) = rate_seat(device, &landed, &arena, &mut side, &long, 2_048);
    drop(engine);
    // past the indexer's budget of 512 blocks: each row attends a selection of its blocks, not all of them
    // a decode after a long prompt reads the indexer's selection (2,048 positions past 2,048), as a served turn does
    let longer: Vec<u32> = prompt.iter().copied().cycle().take(8_192).collect();
    let (mut engine, seat, mut held, mut token) =
        rate_seat(device, &landed, &arena, &mut side, &longer, 10_240);
    let (walls, devices, _) = rate_decode(
        device,
        &mut engine,
        &arena,
        &mut side,
        (seat, &mut held, &mut token),
        RATE_DECODES,
    );
    eprintln!(
        "STREAMRATE decode after 8,192 of {RATE_DECODES} steps: wall median {:.3} ms ({:.1} tokens/s), device median \
         {:.3} ms (rested, diagnostic, not HTTP)",
        median(&walls),
        1e3 / median(&walls),
        median(&devices),
    );
    drop(engine);
    let longest: Vec<u32> = prompt.iter().copied().cycle().take(32_768).collect();
    let (mut engine, seat, mut held, mut token) =
        rate_seat(device, &landed, &arena, &mut side, &longest, 33_792);
    let (walls, devices, _) = rate_decode(
        device,
        &mut engine,
        &arena,
        &mut side,
        (seat, &mut held, &mut token),
        RATE_DECODES,
    );
    eprintln!(
        "STREAMRATE decode after 32,768 of {RATE_DECODES} steps: wall median {:.3} ms ({:.1} tokens/s), device median \
         {:.3} ms (rested, diagnostic, not HTTP)",
        median(&walls),
        1e3 / median(&walls),
        median(&devices),
    );
    ablate(
        "32K",
        device,
        &mut engine,
        &arena,
        &mut side,
        (seat, &mut held, &mut token),
    );
    drop(engine);
    // the same prompt in the passes of 256 a served load cuts where its class has no 512 row (`APPLE_512_PASS_TESTED`)
    let (engine, ..) = road_seat(
        device,
        &landed,
        &arena,
        &mut side,
        (&longest, 256),
        33_792,
        RATE_OPERANDS,
    );
    drop(engine);
    // a prompt of code (this crate's own sources), not a repeated sentence: its routes and side rows are a served prompt's
    let code: Vec<u32> = tokenizer
        .encode(&code_text(CODE_CHARACTERS))
        .into_iter()
        .take(32_768)
        .collect();
    eprintln!(
        "STREAMRATE the code prompt: {} tokens, the first {} characters of the sources",
        code.len(),
        tokenizer.decode(&code).len()
    );
    for pass in [crate::placement::METAL_PROMPT_PASS, 256] {
        let (mut engine, seat, mut held, mut token) = road_seat(
            device,
            &landed,
            &arena,
            &mut side,
            (&code, pass),
            33_792,
            RATE_OPERANDS,
        );
        let (walls, devices, _) = rate_decode(
            device,
            &mut engine,
            &arena,
            &mut side,
            (seat, &mut held, &mut token),
            RATE_DECODES,
        );
        eprintln!(
            "STREAMRATE decode after {} tokens of code (passes of {pass}) of {RATE_DECODES} steps: wall median {:.3} ms \
             ({:.1} tokens/s), device median {:.3} ms (rested, diagnostic, not HTTP)",
            code.len(),
            median(&walls),
            1e3 / median(&walls),
            median(&devices),
        );
        drop(engine);
    }
    let (mut engine, seat, mut held, mut token) =
        rate_seat(device, &landed, &arena, &mut side, &prompt, 2_048);
    let first = token;
    let (walls, devices, tokens) = rate_decode(
        device,
        &mut engine,
        &arena,
        &mut side,
        (seat, &mut held, &mut token),
        RATE_DECODES,
    );
    let mut text = vec![first];
    text.extend(&tokens);
    eprintln!(
        "STREAMRATE decode of {RATE_DECODES} steps: wall median {:.3} ms ({:.1} tokens/s), device median {:.3} ms, \
         wall mean {:.1} tokens/s (rested, diagnostic, not HTTP)\ntokens: {text:?}\ntext: {:?}",
        median(&walls),
        1e3 / median(&walls),
        median(&devices),
        RATE_DECODES as f64 * 1e3 / walls.iter().sum::<f64>(),
        tokenizer.decode(&text)
    );
    ablate(
        "49",
        device,
        &mut engine,
        &arena,
        &mut side,
        (seat, &mut held, &mut token),
    );
}

/// **Each family of a decode step's kernels left out, in place** ([`crate::device::ABLATED`], every family twice in
/// alternation): the difference from the whole step's device time is what the family costs (diagnostic).
fn ablate(
    label: &str,
    device: &MetalDevice,
    engine: &mut HybridEngine,
    arena: &ArenaView<'_>,
    side: &mut tenta_pool_runtime::side_rows::NgramSideRows,
    (seat, held, token): (usize, &mut usize, &mut u32),
) {
    // each family left out, in place
    // each family left out, in place, by the beginnings of its kernels' names
    let families: [(&str, &[&str]); 15] = [
        ("whole step", &[]),
        ("HC read, down", &["stream_read_down_by_branch"]),
        ("HC read, up", &["stream_read_up_by_branch"]),
        ("in-projection with conv", &["stream_lone_rows_conv"]),
        ("lone rows", &["stream_lone_rows_affine"]),
        ("routed gate_up", &["stream_lone_route_gate_up"]),
        ("down combine", &["stream_lone_down_combine"]),
        ("router", &["stream_lone_route_logits", "stream_route"]),
        ("head", &["vec_decode_affine_lone_row_b6"]),
        ("n-gram products", &["vec_decode_affine_lone_row_b8"]),
        ("GDN", &["stream_gdn_step"]),
        (
            "attention",
            &[
                "stream_masked_",
                "stream_attn_prep",
                "sigmoid_gate",
                "stream_kv_append",
            ],
        ),
        ("QSA indexer", &["stream_qsa_"]),
        ("n-gram layer", &["stream_ngram_"]),
        (
            "norms and mixes",
            &[
                "stream_norm",
                "stream_write_norm",
                "stream_mix_",
                "stream_combine",
            ],
        ),
    ];
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); families.len()];
    for _ in 0..2 {
        for (at, (_, names)) in families.iter().enumerate() {
            crate::device::ABLATED.with(|ablated| {
                *ablated.borrow_mut() = names.iter().map(|name| (*name).to_owned()).collect();
            });
            let (_, devices, _) = rate_decode(
                device,
                engine,
                arena,
                side,
                (seat, &mut *held, &mut *token),
                12,
            );
            times[at].extend(devices);
        }
    }
    crate::device::ABLATED.with(|ablated| ablated.borrow_mut().clear());
    let whole = median(&times[0]);
    for (at, (family, _)) in families.iter().enumerate() {
        let here = median(&times[at]);
        eprintln!(
            "STREAMABLATION after {label} {family}: device median {here:.3} ms, the family in place {:.3} ms",
            whole - here
        );
    }
}

/// **Where a Qwen4-35B-A3B decode step spends its device time, by kernel** (`--diagnostics apple-profile`, diagnostic,
/// never a gate): the 49-token prompt, then [`RATE_DECODES`] greedy decode steps, and a 32,768-token prompt and as many
/// decode steps after it, the table printed after each. Every
/// dispatch is its own command buffer under the instrument, so the sum is not a served time. Run it alone.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib qwen4_35b_a3b_stream_profile_by_kernel -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
fn qwen4_35b_a3b_stream_profile_by_kernel() {
    if let Err(fixed) = crate::diagnostics::set(crate::diagnostics::AppleDiagnostics {
        profile: Some(None),
        ..crate::diagnostics::AppleDiagnostics::default()
    }) {
        eprintln!("SKIPPED: run alone: the process's diagnostics are fixed ({fixed})");
        return;
    }
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    if !directory.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: {RELEASE} is not under the test-models directory\n"
        );
        return;
    }
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let prompt = tokenizer.encode(TEXT);
    let landed = land(device, &directory);
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    let mut side =
        tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
            .expect("the side rows");
    let long: Vec<u32> = prompt.iter().copied().cycle().take(1_024).collect();
    let (engine, ..) = rate_seat(device, &landed, &arena, &mut side, &long, 2_048);
    drop(engine);
    crate::device::profile_report("Qwen4-35B-A3B prompt of 1,024 tokens in passes of 512");
    let longer: Vec<u32> = prompt.iter().copied().cycle().take(8_192).collect();
    let (engine, ..) = rate_seat(device, &landed, &arena, &mut side, &longer, 10_240);
    drop(engine);
    crate::device::profile_report("Qwen4-35B-A3B prompt of 8,192 tokens in passes of 512");
    let (mut engine, seat, mut held, mut token) =
        rate_seat(device, &landed, &arena, &mut side, &prompt, 2_048);
    crate::device::profile_report("Qwen4-35B-A3B prompt of 49 tokens");
    rate_decode(
        device,
        &mut engine,
        &arena,
        &mut side,
        (seat, &mut held, &mut token),
        RATE_DECODES,
    );
    crate::device::profile_report(&format!("Qwen4-35B-A3B {RATE_DECODES} decode steps"));
    drop(engine);
    // past the indexer's budget: every decode row attends its selection of 2,048 positions
    let longest: Vec<u32> = prompt.iter().copied().cycle().take(32_768).collect();
    let (mut engine, seat, mut held, mut token) =
        rate_seat(device, &landed, &arena, &mut side, &longest, 33_792);
    crate::device::profile_report("Qwen4-35B-A3B prompt of 32,768 tokens in passes of 512");
    rate_decode(
        device,
        &mut engine,
        &arena,
        &mut side,
        (seat, &mut held, &mut token),
        RATE_DECODES,
    );
    crate::device::profile_report(&format!(
        "Qwen4-35B-A3B {RATE_DECODES} decode steps after 32,768"
    ));
}

/// **Where a Qwen4-35B-A3B decode step's time goes, after 1K and after 32K** (`--diagnostics step-clock`, diagnostic,
/// never a gate): 128 greedy decode steps after each prompt, the step clock's means printed after each set (device span,
/// the command buffers' own spans, the device's idle time before a step, the host's encode and wait). Run it alone.
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
fn qwen4_35b_a3b_stream_step_clock() {
    if let Err(fixed) = crate::diagnostics::set(crate::diagnostics::AppleDiagnostics {
        step_clock: true,
        ..crate::diagnostics::AppleDiagnostics::default()
    }) {
        eprintln!("SKIPPED: run alone: the process's diagnostics are fixed ({fixed})");
        return;
    }
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    if !directory.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: {RELEASE} is not under the test-models directory\n"
        );
        return;
    }
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let prompt = tokenizer.encode(TEXT);
    let landed = land(device, &directory);
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    let mut side =
        tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
            .expect("the side rows");
    for (label, length) in [("1K", 1_024_usize), ("32K", 32_768)] {
        let tokens: Vec<u32> = prompt.iter().copied().cycle().take(length).collect();
        let (mut engine, seat, mut held, mut token) =
            rate_seat(device, &landed, &arena, &mut side, &tokens, length + 1_024);
        // the prompt's own commands first: 128 decode steps make the clock's next print theirs alone
        let (walls, devices, _) = rate_decode(
            device,
            &mut engine,
            &arena,
            &mut side,
            (seat, &mut held, &mut token),
            256,
        );
        eprintln!(
            "STREAMCLOCK decode after {label}: wall median {:.3} ms, device median {:.3} ms (diagnostic, not HTTP)",
            median(&walls[128..]),
            median(&devices[128..]),
        );
        drop(engine);
    }
}

/// **A prompt pass cut at its layers' ends answers the uncut bits** (ABI 80, ADR-0013 amendment of 2026-12-10 on a
/// prompt pass cut by its layers; AMD's twin is `plugin::qwen4_card_tests::qwen4_prompt_pass_cut_at_its_layers_answers_the_uncut_bits`).
/// A 200-row prompt chunk after a 128-row prefix runs whole on seat a and cut on seat d under a budget of one
/// millisecond, another seat's (c's) decode row stepped between every two segments. The cut chunk's row is a's bit for
/// bit, c's decode rows are b's (the same prompt and tokens, no cut beside them), and d's first decode row after the
/// chunk is a's (the walked record copied back whole). Then a cut of the chunk on a fresh seat is given up after three
/// segments by the same chunk run whole (the road a lone prompt takes once its decoders are gone): its row is a's too,
/// and its seat's record was never touched by the segments before.
///
/// **Mutation.** Copy the walked record back before the last layer, skip the copy in, or keep `STREAM` alone between the
/// segments (not `NORMED`): a row's bits differ.
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
#[allow(clippy::too_many_lines)]
fn qwen4_35b_a3b_prompt_pass_cut_at_its_layers_answers_the_uncut_bits() {
    const PREFIX: usize = 128;
    const CHUNK: usize = 200;
    const DECODE_TOKEN: u32 = 279;
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    if !directory.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: {RELEASE} is not under the test-models directory\n"
        );
        return;
    }
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let mut prompt = Vec::new();
    while prompt.len() < PREFIX + CHUNK {
        prompt.extend(tokenizer.encode(TEXT));
    }
    prompt.truncate(PREFIX + CHUNK);
    let landed = land(device, &directory);
    let mut engine = HybridEngine::new(
        device,
        &landed.metadata,
        &landed.constants,
        0,
        SeatPlan {
            seats: 5,
            window: SEAT_WINDOW,
            pool_blocks: 5 * SEAT_WINDOW / crate::placement::METAL_BLOCK_POSITIONS as usize,
            cache: CacheKind::Half,
            budget: None,
            account_cap: 0,
            owner: 0,
            recurrent_state_f32: SERVED_ROAD_BF16,
        },
        None,
    )
    .expect("the engine");
    engine.set_lone_decode_row(true);
    engine
        .cut_pass_scratch(device, crate::placement::METAL_PROMPT_PASS)
        .expect("the cut");
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    let mut side =
        tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
            .expect("the side rows");
    let mut seats = Vec::new();
    for _ in 0..5 {
        let seat = engine
            .acquire(device)
            .expect("acquired")
            .expect("a free seat");
        engine
            .reserve(device, seat, PREFIX + CHUNK + 64)
            .expect("the promise");
        seats.push(seat);
    }
    let (a, b, c, d, e) = (seats[0], seats[1], seats[2], seats[3], seats[4]);
    let keys = |seat: usize, from: usize, tokens: &[u32]| -> Vec<_> {
        tokens
            .iter()
            .enumerate()
            .map(|(offset, token)| key(seat, *token, from + offset))
            .collect()
    };
    let bits = |row: &[f32]| row.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    // one prompt pass run whole (no budget)
    let whole = |engine: &mut HybridEngine,
                 side: &mut tenta_pool_runtime::side_rows::NgramSideRows,
                 seat: usize,
                 from: usize,
                 tokens: &[u32]| {
        let histories = staged(side, engine, &keys(seat, from, tokens));
        engine.set_prompt_rows(true);
        let answer = engine
            .step_from(
                device,
                &arena,
                seat,
                from,
                tokens,
                tokens.len(),
                Pick::Logits,
            )
            .expect("a prompt pass");
        engine.set_prompt_rows(false);
        side.commit(histories);
        answer.rows
    };
    let decode = |engine: &mut HybridEngine,
                  side: &mut tenta_pool_runtime::side_rows::NgramSideRows,
                  seat: usize,
                  at: usize| {
        let histories = staged(side, engine, &[key(seat, DECODE_TOKEN, at)]);
        let rows = engine
            .step_batch(device, &arena, &[(seat, at, DECODE_TOKEN)], &[Pick::Logits])
            .expect("a decode step")
            .rows;
        side.commit(histories);
        rows
    };
    let (prefix, chunk) = prompt.split_at(PREFIX);
    // the references: a's chunk whole and its next decode row; b's decode rows with no cut beside them
    whole(&mut engine, &mut side, a, 0, prefix);
    let reference = whole(&mut engine, &mut side, a, PREFIX, chunk);
    let reference_next = decode(&mut engine, &mut side, a, PREFIX + CHUNK);
    for seat in [b, c] {
        whole(&mut engine, &mut side, seat, 0, prefix);
    }
    let mut decodes_b = Vec::new();
    for step in 0..48 {
        decodes_b.push(decode(&mut engine, &mut side, b, PREFIX + step));
    }
    // d's chunk cut at every layer's end it can be, c's decode row between every two segments
    whole(&mut engine, &mut side, d, 0, prefix);
    let mut decodes_c = Vec::new();
    let began = engine.cut_segments_run();
    let cut_row = loop {
        let histories = staged(&mut side, &mut engine, &keys(d, PREFIX, chunk));
        engine.set_prompt_rows(true);
        engine.set_prompt_cut(Some(std::time::Duration::from_millis(1)));
        let answer = engine.step_from(device, &arena, d, PREFIX, chunk, chunk.len(), Pick::Logits);
        engine.set_prompt_cut(None);
        engine.set_prompt_rows(false);
        match answer {
            Ok(answer) => {
                side.commit(histories);
                break answer.rows;
            }
            Err(crate::refusal::AppleRefusal::PromptPassCut) => {
                assert!(engine.holds_a_cut(), "a cut is held between two segments");
                assert_eq!(
                    engine.seat_figures(d).expect("figures").held_positions,
                    PREFIX as u64,
                    "a cut committed nothing"
                );
                assert!(
                    decodes_c.len() < decodes_b.len(),
                    "more segments than decodes"
                );
                decodes_c.push(decode(&mut engine, &mut side, c, PREFIX + decodes_c.len()));
            }
            Err(refusal) => panic!("a cut pass refused: {refusal}"),
        }
    };
    let segments = engine.cut_segments_run() - began;
    eprintln!(
        "the cut pass ran {segments} segments, {} decode rows between them",
        decodes_c.len()
    );
    assert!(segments > 2, "the pass was cut ({segments} segments)");
    assert!(!engine.holds_a_cut(), "the last segment ends the cut");
    assert_eq!(
        bits(&cut_row),
        bits(&reference),
        "the cut prompt row is the uncut one"
    );
    for (step, (cut_beside, alone)) in decodes_c.iter().zip(&decodes_b).enumerate() {
        assert_eq!(
            bits(cut_beside),
            bits(alone),
            "decode row {step} beside the cut is its own"
        );
    }
    assert_eq!(
        bits(&decode(&mut engine, &mut side, d, PREFIX + CHUNK)),
        bits(&reference_next),
        "the record the cut walked is the seat's after its last segment"
    );
    // a cut given up after three segments: the same chunk run whole from its first layer answers the uncut row
    whole(&mut engine, &mut side, e, 0, prefix);
    for _ in 0..3 {
        let _histories = staged(&mut side, &mut engine, &keys(e, PREFIX, chunk));
        engine.set_prompt_rows(true);
        engine.set_prompt_cut(Some(std::time::Duration::from_millis(1)));
        let answer = engine.step_from(device, &arena, e, PREFIX, chunk, chunk.len(), Pick::Logits);
        engine.set_prompt_cut(None);
        engine.set_prompt_rows(false);
        assert!(
            matches!(answer, Err(crate::refusal::AppleRefusal::PromptPassCut)),
            "a segment cut"
        );
    }
    assert!(engine.holds_a_cut());
    let again = whole(&mut engine, &mut side, e, PREFIX, chunk);
    assert!(!engine.holds_a_cut(), "a pass run whole gave the cut up");
    assert_eq!(
        bits(&again),
        bits(&reference),
        "the chunk again from its first layer"
    );
    assert_eq!(
        bits(&decode(&mut engine, &mut side, e, PREFIX + CHUNK)),
        bits(&reference_next),
        "the given-up segments never touched the seat's record"
    );
}

/// **Qwen4-35B-A3B's prompt gives the same rows cut in passes of 256 or 512** (the row of
/// `tenta::backend::APPLE_512_PASS_TESTED` for the MLX release): a 2,600-token prompt (past the indexer's 2,048-position
/// budget, so the selection runs) written in passes of 512, of 256, and of 320 then 512, as a served prompt is written
/// (prompt rows marked); the last prompt row and the next eight decode rows are the same bits on every cut, so the
/// recurrent records, the n-gram histories and the paged keys each cut leaves are the same. The passes of 512 run once
/// more with every pass before the last answering nothing (`Pick::Nothing`, as a served prompt's are), so each leaves
/// its last layer's tail unrun (item 6 of TF-P02-140: no query, attention, output product, routed block or final read):
/// the same bits, so the tail writes nothing a later step reads. Passes of 511 then 512 run twice, answering and
/// answering nothing before the last: the first pass ends inside an indexer block (its ring's open slots written, where
/// a pass ending on a four-token edge writes none), and the seat's whole record after it (every recurrent place, the
/// rings' open slots among them) is the same bytes on the two.
/// Mutation: a pass under 512 rows run in a decode row's order (`stream_pass`'s `prompt_pass` asking 512 rows) fails it;
/// so does the tail left unrun before the last layer's indexer lane and ring are written (the 511-token roads' record check first).
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib qwen4_35b_a3b_a_prompt_cut_in_passes_of_256_or_512_gives_the_same_rows -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
fn qwen4_35b_a3b_a_prompt_cut_in_passes_of_256_or_512_gives_the_same_rows() {
    const LENGTH: usize = 2_600;
    const DECODES: usize = 8;
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    if !directory.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: {RELEASE} is not under the test-models directory\n"
        );
        return;
    }
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let prompt: Vec<u32> = tokenizer
        .encode(TEXT)
        .into_iter()
        .cycle()
        .take(LENGTH)
        .collect();
    let landed = land(device, &directory);
    eprintln!(
        "the release's layout (its row of APPLE_512_PASS_TESTED): {}",
        tenta_model_formats::layout_digest(&landed.document)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    let mut side =
        tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
            .expect("the side rows");
    let bits = |row: &[f32]| row.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    // the passes of a cut: `first` rows, then passes of `pass` rows to the prompt's end
    let cut = |first: usize, pass: usize| -> Vec<usize> {
        let mut passes = vec![first.min(LENGTH)];
        let mut at = passes[0];
        while at < LENGTH {
            passes.push(pass.min(LENGTH - at));
            at += passes[passes.len() - 1];
        }
        passes
    };
    let mut answers: Vec<(String, Vec<Vec<u32>>)> = Vec::new();
    // the seat's record after the first pass of the 511-token roads, answering and not
    let mut open_block_records: Vec<Vec<(bool, Vec<u8>)>> = Vec::new();
    for (label, passes, headless) in [
        ("512", cut(512, 512), false),
        ("256", cut(256, 256), false),
        ("320 then 512", cut(320, 512), false),
        ("512 answering nothing before the last", cut(512, 512), true),
        ("511 then 512", cut(511, 512), false),
        (
            "511 then 512 answering nothing before the last",
            cut(511, 512),
            true,
        ),
    ] {
        let headless_before =
            crate::platform::HEADLESS_PASSES.load(std::sync::atomic::Ordering::Relaxed);
        let mut engine = HybridEngine::new(
            device,
            &landed.metadata,
            &landed.constants,
            0,
            SeatPlan {
                seats: 1,
                window: LENGTH + 512,
                pool_blocks: (LENGTH + 512) / crate::placement::METAL_BLOCK_POSITIONS as usize,
                cache: CacheKind::Half,
                budget: None,
                account_cap: 0,
                owner: 0,
                recurrent_state_f32: SERVED_ROAD_BF16,
            },
            None,
        )
        .expect("the engine");
        engine.set_lone_decode_row(true);
        engine.set_expert_operands(RATE_OPERANDS);
        engine
            .cut_pass_scratch(device, crate::placement::METAL_PROMPT_PASS)
            .expect("the cut");
        engine.touch_arena(device, &arena).expect("the arena bound");
        let seat = engine
            .acquire(device)
            .expect("acquired")
            .expect("a free seat");
        engine
            .reserve(device, seat, LENGTH + 256)
            .expect("the promise");
        let mut held = 0_usize;
        let mut rows = Vec::new();
        let mut token = 0_u32;
        for pass in &passes {
            let tokens = &prompt[held..held + pass];
            let keys: Vec<_> = tokens
                .iter()
                .enumerate()
                .map(|(offset, token)| key(seat, *token, held + offset))
                .collect();
            let histories = staged(&mut side, &mut engine, &keys);
            engine.set_prompt_rows(true);
            let last = held + pass == LENGTH;
            let pick = if headless && !last {
                Pick::Nothing
            } else {
                Pick::Logits
            };
            let answer = engine
                .step_from(device, &arena, seat, held, tokens, *pass, pick)
                .expect("a prompt pass");
            engine.set_prompt_rows(false);
            side.commit(histories);
            if held == 0 && *pass == 511 {
                open_block_records.push(engine.stream_record_bytes(seat));
            }
            held += pass;
            if held == LENGTH {
                token = argmax(&answer.rows) as u32;
                rows.push(bits(&answer.rows));
            }
        }
        // the next decode rows, each fed the greedy pick of the row before
        for _ in 0..DECODES {
            let histories = staged(&mut side, &mut engine, &[key(seat, token, held)]);
            let answer = engine
                .step_batch(device, &arena, &[(seat, held, token)], &[Pick::Logits])
                .expect("a decode step");
            side.commit(histories);
            token = argmax(&answer.rows) as u32;
            rows.push(bits(&answer.rows));
            held += 1;
        }
        let headless_passes = crate::platform::HEADLESS_PASSES
            .load(std::sync::atomic::Ordering::Relaxed)
            - headless_before;
        if headless {
            assert_eq!(
                headless_passes as usize,
                passes.len() - 1,
                "every pass before the last answers nothing"
            );
        }
        eprintln!(
            "passes {label}: {} passes, {headless_passes} answering nothing, last token {token}",
            passes.len()
        );
        answers.push((label.to_owned(), rows));
        drop(engine);
    }
    assert_eq!(open_block_records.len(), 2, "both 511-token roads");
    assert!(
        open_block_records[0] == open_block_records[1],
        "a 511-token pass answering nothing leaves the record (the rings' open slots among it) the answering pass leaves"
    );
    let (_, reference) = &answers[0];
    for (label, rows) in &answers[1..] {
        for (index, (row, expected)) in rows.iter().zip(reference).enumerate() {
            assert!(
                row == expected,
                "passes of {label}: row {index} (0 the last prompt row) differs from passes of 512"
            );
        }
    }
}

/// **Every prompt row takes one numerical road whatever its pass's width, its tail's length or a prefix before it** (the
/// default road and the bf16 activation road, ADR-0050 amendment of 2026-12-13, each on its own): prompts of 256 and 512 tokens plus tails of 1, 17 and 31 rows
/// (each tail under the matrix units' 32-row floor) are written in passes of 512, in passes of 256, and as 256 rows then
/// the rest in one pass (the passes a prefix hit at 256 leaves), each marked a prompt chunk's as the server marks it, each
/// on its own engine. The last prompt row and the next four greedy decode rows are the same bits on every road.
/// Mutation: the bf16 road taken only by a pass of 32 rows or more (the floor the review's H2 found) fails it.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib qwen4_35b_a3b_a_prompts_rows_take_one_road_at_any_pass_width -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
fn qwen4_35b_a3b_a_prompts_rows_take_one_road_at_any_pass_width() {
    const DECODES: usize = 4;
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    if !directory.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: {RELEASE} is not under the test-models directory\n"
        );
        return;
    }
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let landed = land(device, &directory);
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    let mut side =
        tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
            .expect("the side rows");
    let bits = |row: &[f32]| row.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    // the passes of a road: `first` rows, then passes of `pass` rows to the prompt's end
    let cut = |length: usize, first: usize, pass: usize| -> Vec<usize> {
        let mut passes = vec![first.min(length)];
        let mut at = passes[0];
        while at < length {
            passes.push(pass.min(length - at));
            at += passes[passes.len() - 1];
        }
        passes
    };
    for (bf16, base) in [false, true]
        .into_iter()
        .flat_map(|bf16| [256_usize, 512].map(|base| (bf16, base)))
    {
        for tail in [1_usize, 17, 31] {
            let length = base + tail;
            let prompt: Vec<u32> = tokenizer
                .encode(TEXT)
                .into_iter()
                .cycle()
                .take(length)
                .collect();
            let mut roads: Vec<(&str, Vec<usize>)> = vec![
                ("passes of 512", cut(length, 512, 512)),
                ("passes of 256", cut(length, 256, 256)),
            ];
            if length - 256 <= 512 {
                roads.push(("256 then the rest", cut(length, 256, 512)));
            }
            let mut answers: Vec<(&str, Vec<Vec<u32>>)> = Vec::new();
            for (label, passes) in roads {
                let mut engine = HybridEngine::new(
                    device,
                    &landed.metadata,
                    &landed.constants,
                    0,
                    SeatPlan {
                        seats: 1,
                        window: length + 512,
                        pool_blocks: (length + 512)
                            / crate::placement::METAL_BLOCK_POSITIONS as usize,
                        cache: CacheKind::Half,
                        budget: None,
                        account_cap: 0,
                        owner: 0,
                        recurrent_state_f32: bf16,
                    },
                    None,
                )
                .expect("the engine");
                engine.set_lone_decode_row(true);
                engine.set_expert_operands(RATE_OPERANDS);
                engine
                    .cut_pass_scratch(device, crate::placement::METAL_PROMPT_PASS)
                    .expect("the cut");
                engine.touch_arena(device, &arena).expect("the arena bound");
                let seat = engine
                    .acquire(device)
                    .expect("acquired")
                    .expect("a free seat");
                engine
                    .reserve(device, seat, length + 256)
                    .expect("the promise");
                let mut held = 0_usize;
                let mut rows = Vec::new();
                let mut token = 0_u32;
                for pass in &passes {
                    let tokens = &prompt[held..held + pass];
                    let keys: Vec<_> = tokens
                        .iter()
                        .enumerate()
                        .map(|(offset, token)| key(seat, *token, held + offset))
                        .collect();
                    let histories = staged(&mut side, &mut engine, &keys);
                    engine.set_prompt_rows(true);
                    let answer = engine
                        .step_from(device, &arena, seat, held, tokens, *pass, Pick::Logits)
                        .expect("a prompt pass");
                    engine.set_prompt_rows(false);
                    side.commit(histories);
                    held += pass;
                    if held == length {
                        token = argmax(&answer.rows) as u32;
                        rows.push(bits(&answer.rows));
                    }
                }
                for _ in 0..DECODES {
                    let histories = staged(&mut side, &mut engine, &[key(seat, token, held)]);
                    let answer = engine
                        .step_batch(device, &arena, &[(seat, held, token)], &[Pick::Logits])
                        .expect("a decode step");
                    side.commit(histories);
                    token = argmax(&answer.rows) as u32;
                    rows.push(bits(&answer.rows));
                    held += 1;
                }
                eprintln!(
                    "bf16 road {bf16}, {length} tokens, {label} {passes:?}: last token {token}"
                );
                answers.push((label, rows));
                drop(engine);
            }
            let (first, reference) = &answers[0];
            for (label, rows) in &answers[1..] {
                for (index, (row, expected)) in rows.iter().zip(reference).enumerate() {
                    assert!(
                        row == expected,
                        "bf16 road {bf16}, {length} tokens: {label}'s row {index} (0 the last prompt row) differs from {first}'s"
                    );
                }
            }
        }
    }
}

/// **Qwen4-35B-A3B's decode rows past the indexer's budget are their own bits alone and in batches of 2 and 8**: eight
/// seats each take a distinct prompt of code ([`code_text`], 2,300 to 2,930 tokens, past the 2,048 positions the
/// indexer selects, so every decode row attends its selection through `stream_masked_attention_f16`), written in the
/// load's prompt passes, marked as a served prompt's. Then [`SELECTED_DECODES`] greedy decode steps run three ways, each
/// on its own engine whose seats took the same prompts: every seat alone (`--decode-precision exact`, no lone-row order),
/// the seats in pairs, in threes (3, 3 and 2), all eight in one pass. Every row is finite and each seat's rows are the
/// same bits on the four. A pass of several seats runs the seats forms (each attention and recurrent launch once over
/// every run, a run's records by their addresses), a seat alone each run's own launches, so the test holds the one to
/// the other. Then the pairs, the threes and the eight again with role 23 on, the served default, whose expert products run
/// over the codes in an order of their own (the ADR-0050 amendment of 2026-12-27): the same bits on the three.
/// Mutation: the masked attention walking 16 SIMD groups where the pass holds more than one row (32 where it holds one)
/// fails it.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib qwen4_35b_a3b_selected_decode_rows_are_their_own_alone_and_in_batches_of_two_and_eight -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
fn qwen4_35b_a3b_selected_decode_rows_are_their_own_alone_and_in_batches_of_two_and_eight() {
    const SEATS: usize = 8;
    const WINDOW: usize = 3_584;
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    if !directory.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: {RELEASE} is not under the test-models directory\n"
        );
        return;
    }
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let code = tokenizer.encode(&code_text(CODE_CHARACTERS));
    // seat `s`: 2,300 + 90 s tokens from token 3,000 s of the sources, each a distinct text and length
    let prompts: Vec<&[u32]> = (0..SEATS)
        .map(|seat| &code[3_000 * seat..3_000 * seat + 2_300 + 90 * seat])
        .collect();
    assert!(
        prompts
            .iter()
            .all(|prompt| prompt.len() + SELECTED_DECODES < WINDOW - 256),
        "every prompt and its decode within the window"
    );
    let landed = land(device, &directory);
    let vocabulary = landed.metadata.shape.vocabulary;
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    let chunk = crate::placement::METAL_PROMPT_PASS as usize;
    // each way's rows: `rows[seat][step]` as bits
    let mut ways: Vec<(&str, Vec<Vec<Vec<u32>>>)> = Vec::new();
    for (label, batch, served) in [
        ("alone", 1_usize, false),
        ("pairs", 2, false),
        ("threes", 3, false),
        ("eight", SEATS, false),
        ("served pairs", 2, true),
        ("served threes", 3, true),
        ("served eight", SEATS, true),
    ] {
        let mut side =
            tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
                .expect("the side rows");
        let mut engine = HybridEngine::new(
            device,
            &landed.metadata,
            &landed.constants,
            0,
            SeatPlan {
                seats: SEATS,
                window: WINDOW,
                pool_blocks: SEATS * WINDOW / crate::placement::METAL_BLOCK_POSITIONS as usize,
                cache: CacheKind::Half,
                budget: None,
                account_cap: 0,
                owner: 0,
                recurrent_state_f32: SERVED_ROAD_BF16,
            },
            None,
        )
        .expect("the engine");
        // off is `--decode-precision exact`: one order for every pass; on, a pass of several rows has the served one
        engine.set_lone_decode_row(served);
        engine.set_expert_operands(RATE_OPERANDS);
        engine
            .cut_pass_scratch(device, crate::placement::METAL_PROMPT_PASS)
            .expect("the cut");
        engine.touch_arena(device, &arena).expect("the arena bound");
        let mut seats = Vec::new();
        let mut held = Vec::new();
        let mut tokens = Vec::new();
        for prompt in &prompts {
            let seat = engine
                .acquire(device)
                .expect("acquired")
                .expect("a free seat");
            engine
                .reserve(device, seat, prompt.len() + 256)
                .expect("the promise");
            let mut at = 0_usize;
            let mut last = Vec::new();
            for pass in prompt.chunks(chunk) {
                let keys: Vec<_> = pass
                    .iter()
                    .enumerate()
                    .map(|(offset, token)| key(seat, *token, at + offset))
                    .collect();
                let histories = staged(&mut side, &mut engine, &keys);
                engine.set_prompt_rows(true);
                last = engine
                    .step_from(device, &arena, seat, at, pass, pass.len(), Pick::Logits)
                    .expect("a prompt pass")
                    .rows;
                engine.set_prompt_rows(false);
                side.commit(histories);
                at += pass.len();
            }
            seats.push(seat);
            held.push(at);
            tokens.push(argmax(&last) as u32);
        }
        let mut rows = vec![Vec::new(); SEATS];
        for group in (0..SEATS).collect::<Vec<_>>().chunks(batch) {
            for _ in 0..SELECTED_DECODES {
                let keys: Vec<_> = group
                    .iter()
                    .map(|&s| key(seats[s], tokens[s], held[s]))
                    .collect();
                let step: Vec<_> = group
                    .iter()
                    .map(|&s| (seats[s], held[s], tokens[s]))
                    .collect();
                let histories = staged(&mut side, &mut engine, &keys);
                let answer = engine
                    .step_batch(device, &arena, &step, &vec![Pick::Logits; group.len()])
                    .expect("a decode step")
                    .rows;
                side.commit(histories);
                assert_eq!(answer.len(), group.len() * vocabulary);
                for (index, &s) in group.iter().enumerate() {
                    let row = &answer[index * vocabulary..(index + 1) * vocabulary];
                    assert!(
                        row.iter().all(|value| value.is_finite()),
                        "{label}: seat {s}'s row of numbers"
                    );
                    tokens[s] = argmax(row) as u32;
                    held[s] += 1;
                    rows[s].push(row.iter().map(|value| value.to_bits()).collect::<Vec<_>>());
                }
            }
        }
        eprintln!("{label}: the seats' positions {held:?}, their last tokens {tokens:?}");
        ways.push((label, rows));
        drop(engine);
    }
    for own in [&ways[..4], &ways[4..]] {
        let (first, reference) = &own[0];
        for (label, rows) in &own[1..] {
            for seat in 0..SEATS {
                for step in 0..SELECTED_DECODES {
                    assert!(
                        rows[seat][step] == reference[seat][step],
                        "{label}: seat {seat}'s decode row {step} (at {} positions) differs from {first}'s",
                        prompts[seat].len() + step
                    );
                }
            }
        }
    }
}

/// The least probability of the oracle's words whose log probability a pass of several rows is held to.
const LIKELY: f64 = 1e-3;

/// **How far a pass of several rows may lie from the exact order** in the log probability of a word that order gives at least
/// [`LIKELY`], role 23 on (the expert products over the codes, the ADR-0050 amendment of 2026-12-27). Measured on one M5
/// Max over the fourteen steps of the two prompt roads: 0.342 at most, on the one step whose pick differed too (the exact
/// order's first word led by 0.055 there).
const SERVED_FROM_EXACT: f64 = 0.5;

/// How far all steps of a run but one may lie from it: the thirteen others lay 0.0054 away at most.
const SERVED_NEAR_EXACT: f64 = 0.02;

/// The same from the oracle: 1.14 at most over those steps, where a lone row, in an order of its own, lay as far (1.15).
const SERVED_FROM_ORACLE: f64 = 1.5;

/// The decode steps of [`qwen4_35b_a3b_selected_decode_rows_are_their_own_alone_and_in_batches_of_two_and_eight`].
const SELECTED_DECODES: usize = 4;

/// **An engine of the program for the wide-pass tests**: `seats` seats of `window` positions, `--decode-precision`'s
/// default (a lone decode row in its own order) and the bf16 prompt expert operands, offered `wide` (`prompt-pass`
/// `parameters[2]`) before its scratch is cut at it.
fn wide_engine(
    device: &MetalDevice,
    landed: &Landed,
    arena: &ArenaView<'_>,
    seats: usize,
    window: usize,
    wide: Option<u64>,
) -> HybridEngine {
    let mut engine = HybridEngine::new(
        device,
        &landed.metadata,
        &landed.constants,
        0,
        SeatPlan {
            seats,
            window,
            pool_blocks: seats * window / crate::placement::METAL_BLOCK_POSITIONS as usize,
            cache: CacheKind::Half,
            budget: None,
            account_cap: 0,
            owner: 0,
            recurrent_state_f32: SERVED_ROAD_BF16,
        },
        None,
    )
    .expect("the engine");
    engine.set_lone_decode_row(true);
    engine.set_expert_operands(RATE_OPERANDS);
    engine.set_wide_pass(wide).expect("the wide word");
    engine
        .cut_pass_scratch(device, crate::placement::METAL_PROMPT_PASS)
        .expect("the cut");
    engine.touch_arena(device, arena).expect("the arena bound");
    engine
}

/// **The pass scratch the working set prices for `wide`** (`stream_program::stream_held` at the widest pass over
/// `window` positions, each buffer in whole pages), the figure `plan_working_set_bytes` adds to the plan's parts.
fn priced_scratch(landed: &Landed, wide: Option<u64>, window: usize) -> u64 {
    let program = crate::stream_program::stream_program_plan(&landed.metadata)
        .and_then(|program| program.with_recurrent_state(SERVED_ROAD_BF16))
        .expect("the plan");
    let shape = crate::placement::shape_repr(&landed.metadata.shape);
    let chunk = crate::placement::METAL_PROMPT_PASS;
    let held = crate::stream_program::stream_held(
        &program,
        usize::try_from(shape.rotary_dim).expect("a usize"),
        (chunk, wide.map_or(chunk, |wide| wide.max(chunk))),
        window as u64,
    )
    .expect("the held parts");
    let page = crate::ffi::page_bytes() as u64;
    held.pass_scratch
        .iter()
        .map(|bytes| crate::placement::charged(*bytes, page))
        .sum()
}

/// **One greedy decode row of `seat` alone** (its side row staged and committed), its bits and its pick.
fn decode_alone(
    device: &MetalDevice,
    arena: &ArenaView<'_>,
    engine: &mut HybridEngine,
    side: &mut tenta_pool_runtime::side_rows::NgramSideRows,
    (seat, held, token): (usize, usize, u32),
) -> (Vec<u32>, u32) {
    let histories = staged(side, engine, &[key(seat, token, held)]);
    let answer = engine
        .step_batch(device, arena, &[(seat, held, token)], &[Pick::Logits])
        .expect("a decode step");
    side.commit(histories);
    assert!(
        answer.rows.iter().all(|value| value.is_finite()),
        "seat {seat}'s decode row at {held} is a row of numbers"
    );
    (
        answer.rows.iter().map(|value| value.to_bits()).collect(),
        argmax(&answer.rows) as u32,
    )
}

/// **Qwen4-35B-A3B's rows do not depend on the wide pass** (`prompt-pass` `parameters[2]`,
/// `stream_program::STREAM_WIDE_PASS_WORDS`): a lone prompt of 12,500 code tokens run in passes of 512 (the reference, no
/// wide word), joined in the wide passes of 2,048, 4,096 and 8,192 (`step_wide`, the scratch cut at the word), and cut
/// 320, then 4,096 or 8,192, then the rest (the scratch at 8,192); the last prompt row and the next eight greedy decode
/// rows of every cut are the reference's bits and every one is finite, so the recurrent state, the key/value writes and
/// the index lanes are too. Prints the scratch each word holds beside what the working set prices (asserted equal) and
/// each cut's prompt time (diagnostic). Mutation: the router given `prompt_pass && rows <= 512` (a wide pass's router in
/// a decode row's order) fails it.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib qwen4_35b_a3b_rows_bits_do_not_depend_on_the_wide_pass -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
fn qwen4_35b_a3b_rows_bits_do_not_depend_on_the_wide_pass() {
    const LENGTH: usize = 12_500;
    const WINDOW: usize = 13_056;
    enum Road {
        Passes(Vec<usize>),
        Wide,
    }
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    if !directory.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: {RELEASE} is not under the test-models directory\n"
        );
        return;
    }
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let code = tokenizer.encode(&code_text(CODE_CHARACTERS));
    assert!(
        code.len() >= LENGTH,
        "the code prompt holds {LENGTH} tokens"
    );
    let prompt = &code[..LENGTH];
    let landed = land(device, &directory);
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    let rest = |first: usize, second: usize| vec![first, second, LENGTH - first - second];
    let ways: [(&str, Option<u64>, Road); 6] = [
        (
            "passes of 512",
            None,
            Road::Passes(prompt.chunks(512).map(<[u32]>::len).collect()),
        ),
        ("wide 2,048", Some(2_048), Road::Wide),
        ("wide 4,096", Some(4_096), Road::Wide),
        ("wide 8,192", Some(8_192), Road::Wide),
        (
            "320, 4,096, the rest",
            Some(8_192),
            Road::Passes(rest(320, 4_096)),
        ),
        (
            "320, 8,192, the rest",
            Some(8_192),
            Road::Passes(rest(320, 8_192)),
        ),
    ];
    let mut answers: Vec<(&str, Vec<Vec<u32>>)> = Vec::new();
    for (label, wide, road) in ways {
        let mut side =
            tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
                .expect("the side rows");
        let mut engine = wide_engine(device, &landed, &arena, 1, WINDOW, wide);
        let held_bytes = engine.pass_scratch_bytes() as u64;
        let priced = priced_scratch(&landed, wide, WINDOW);
        eprintln!(
            "{label}: the pass scratch holds {held_bytes} bytes, the working set prices {priced} (wide word {wide:?})"
        );
        assert_eq!(
            held_bytes, priced,
            "{label}: the scratch the engine holds is the scratch the working set prices"
        );
        let seat = engine
            .acquire(device)
            .expect("acquired")
            .expect("a free seat");
        engine
            .reserve(device, seat, LENGTH + 256)
            .expect("the promise");
        let started = std::time::Instant::now();
        let last = match road {
            Road::Passes(passes) => {
                let mut held = 0_usize;
                let mut last = Vec::new();
                for pass in passes {
                    let tokens = &prompt[held..held + pass];
                    let keys: Vec<_> = tokens
                        .iter()
                        .enumerate()
                        .map(|(offset, token)| key(seat, *token, held + offset))
                        .collect();
                    let histories = staged(&mut side, &mut engine, &keys);
                    let pick = if held + pass == LENGTH {
                        Pick::Logits
                    } else {
                        Pick::Nothing
                    };
                    engine.set_prompt_rows(true);
                    let answer = engine
                        .step_from(device, &arena, seat, held, tokens, pass, pick)
                        .expect("a prompt pass");
                    engine.set_prompt_rows(false);
                    side.commit(histories);
                    held += pass;
                    last = answer.rows;
                }
                last
            }
            Road::Wide => {
                let keys: Vec<_> = prompt
                    .iter()
                    .enumerate()
                    .map(|(offset, token)| key(seat, *token, offset))
                    .collect();
                let histories = staged(&mut side, &mut engine, &keys);
                engine.set_prompt_rows(true);
                let answer = engine
                    .step_wide(
                        device,
                        &arena,
                        seat,
                        0,
                        prompt,
                        crate::placement::METAL_PROMPT_PASS as usize,
                        Pick::Logits,
                    )
                    .expect("a wide prompt");
                engine.set_prompt_rows(false);
                side.commit(histories);
                answer.rows
            }
        };
        let seconds = started.elapsed().as_secs_f64();
        assert!(
            !last.is_empty() && last.iter().all(|value| value.is_finite()),
            "{label}: the last prompt row is a row of numbers"
        );
        let mut rows = vec![last.iter().map(|value| value.to_bits()).collect::<Vec<_>>()];
        let mut token = argmax(&last) as u32;
        for step in 0..DECODES {
            let (bits, next) = decode_alone(
                device,
                &arena,
                &mut engine,
                &mut side,
                (seat, LENGTH + step, token),
            );
            rows.push(bits);
            token = next;
        }
        eprintln!(
            "{label}: prompt of {LENGTH} tokens in {seconds:.2} s (diagnostic, {:.0} tokens a second), last token \
             {token}",
            LENGTH as f64 / seconds
        );
        answers.push((label, rows));
        drop(engine);
    }
    let (_, reference) = &answers[0];
    for (label, rows) in &answers[1..] {
        for (index, (row, expected)) in rows.iter().zip(reference).enumerate() {
            assert!(
                row == expected,
                "{label}: row {index} (0 the last prompt row) differs from passes of 512"
            );
        }
    }
}

/// **Several seats' prompt chunks packed in one pass answer each seat's own bits** (`step_prompts`, the executor's road
/// for a `prefill_rows` call of several prompt chunks): four seats of the wide word 2,048, their chunks of different
/// lengths at different positions, packed out of seat order so no run starts on a tile edge: C a 300-token tail at
/// position 1,024 (after its own two passes of 512), A a fresh 512 answered by its device pick, D a fresh 200 that
/// decides nothing, B a 512 at position 512 (after its own first pass). Against each chunk alone in its own pass
/// (`step_from` marked a prompt's): every deciding row's bits (A's pick token and value), and then each seat's next
/// eight greedy decode rows, each alone, bit for bit, so every seat's recurrent state and key/value writes are its own
/// too. Mutation: the packed pass kept on a decode row's road (`prompt_pass` false for several runs) fails it.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib qwen4_35b_a3b_packed_prompt_rows_are_each_seats_own -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
fn qwen4_35b_a3b_packed_prompt_rows_are_each_seats_own() {
    const WINDOW: usize = 2_048;
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    if !directory.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: {RELEASE} is not under the test-models directory\n"
        );
        return;
    }
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let code = tokenizer.encode(&code_text(CODE_CHARACTERS));
    let landed = land(device, &directory);
    let vocabulary = landed.metadata.shape.vocabulary;
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    // each seat's text, the passes it runs alone before the packed one, the chunk packed, and its pick
    let (a, b, c, d) = (
        &code[0..512],
        &code[3_000..4_024],
        &code[6_000..7_324],
        &code[9_000..9_200],
    );
    struct Seat<'p> {
        name: &'static str,
        before: Vec<&'p [u32]>,
        chunk: &'p [u32],
        pick: Pick,
    }
    let plans = [
        Seat {
            name: "A",
            before: vec![],
            chunk: a,
            pick: Pick::Greedy,
        },
        Seat {
            name: "B",
            before: vec![&b[..512]],
            chunk: &b[512..],
            pick: Pick::Logits,
        },
        Seat {
            name: "C",
            before: vec![&c[..512], &c[512..1_024]],
            chunk: &c[1_024..],
            pick: Pick::Logits,
        },
        Seat {
            name: "D",
            before: vec![],
            chunk: d,
            pick: Pick::Nothing,
        },
    ];
    // the packed pass's order: C, A, D, B
    let packed_order = [2_usize, 0, 3, 1];
    // each way's rows of a seat: its chunk's answer (logits bits, or its pick's token and value), then its decode rows
    let mut ways: Vec<(&str, Vec<Vec<Vec<u32>>>)> = Vec::new();
    for (label, packed) in [("alone", false), ("packed", true)] {
        let mut side =
            tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
                .expect("the side rows");
        let mut engine = wide_engine(
            device,
            &landed,
            &arena,
            plans.len(),
            WINDOW,
            Some(SERVED_WORD),
        );
        let mut seats = Vec::new();
        for _ in &plans {
            let seat = engine
                .acquire(device)
                .expect("acquired")
                .expect("a free seat");
            engine
                .reserve(device, seat, WINDOW - 256)
                .expect("the promise");
            seats.push(seat);
        }
        // the passes before, each alone
        let mut held = vec![0_usize; plans.len()];
        for (index, plan) in plans.iter().enumerate() {
            for pass in &plan.before {
                let keys: Vec<_> = pass
                    .iter()
                    .enumerate()
                    .map(|(offset, token)| key(seats[index], *token, held[index] + offset))
                    .collect();
                let histories = staged(&mut side, &mut engine, &keys);
                engine.set_prompt_rows(true);
                engine
                    .step_from(
                        device,
                        &arena,
                        seats[index],
                        held[index],
                        pass,
                        pass.len(),
                        Pick::Nothing,
                    )
                    .expect("a prompt pass before");
                engine.set_prompt_rows(false);
                side.commit(histories);
                held[index] += pass.len();
            }
        }
        // each seat's chunk answer: logits bits, or [token, value] of its pick, or nothing
        let mut chunk_rows: Vec<Vec<u32>> = vec![Vec::new(); plans.len()];
        let mut next: Vec<u32> = plans
            .iter()
            .map(|plan| {
                // a seat whose chunk decides nothing decodes from its prompt's next code token
                let at = code
                    .windows(plan.chunk.len())
                    .position(|window| window == plan.chunk)
                    .expect("the chunk's place");
                code[at + plan.chunk.len()]
            })
            .collect();
        let mut read = |index: usize, answer: &crate::platform::PassAnswers, row: usize| match plans
            [index]
            .pick
        {
            Pick::Greedy => {
                let pick = answer.picks[row];
                chunk_rows[index] = vec![pick.token, pick.value];
                next[index] = pick.token;
            }
            Pick::Logits => {
                let logits = &answer.rows[row * vocabulary..(row + 1) * vocabulary];
                assert!(
                    logits.iter().all(|value| value.is_finite()),
                    "{label}: seat {}'s chunk row is a row of numbers",
                    plans[index].name
                );
                chunk_rows[index] = logits.iter().map(|value| value.to_bits()).collect();
                next[index] = argmax(logits) as u32;
            }
            _ => {}
        };
        if packed {
            let keys: Vec<_> = packed_order
                .iter()
                .flat_map(|&index| {
                    plans[index]
                        .chunk
                        .iter()
                        .enumerate()
                        .map(move |(offset, token)| (index, offset, *token))
                })
                .map(|(index, offset, token)| key(seats[index], token, held[index] + offset))
                .collect();
            let histories = staged(&mut side, &mut engine, &keys);
            let runs: Vec<(usize, usize, &[u32], Pick)> = packed_order
                .iter()
                .map(|&index| {
                    (
                        seats[index],
                        held[index],
                        plans[index].chunk,
                        plans[index].pick,
                    )
                })
                .collect();
            engine.set_prompt_rows(true);
            let answer = engine
                .step_prompts(device, &arena, &runs)
                .expect("the packed prompt pass");
            engine.set_prompt_rows(false);
            side.commit(histories);
            // the deciding runs' answers in run order: the logits rows, then the greedy picks, each its own list
            let (mut row, mut pick) = (0_usize, 0_usize);
            for &index in &packed_order {
                match plans[index].pick {
                    Pick::Logits => {
                        read(index, &answer, row);
                        row += 1;
                    }
                    Pick::Greedy => {
                        read(index, &answer, pick);
                        pick += 1;
                    }
                    _ => {}
                }
            }
            assert_eq!(
                answer.rows.len(),
                row * vocabulary,
                "{label}: the logits rows"
            );
            assert_eq!(answer.picks.len(), pick, "{label}: the picks");
        } else {
            for &index in &packed_order {
                let chunk = plans[index].chunk;
                let keys: Vec<_> = chunk
                    .iter()
                    .enumerate()
                    .map(|(offset, token)| key(seats[index], *token, held[index] + offset))
                    .collect();
                let histories = staged(&mut side, &mut engine, &keys);
                engine.set_prompt_rows(true);
                let answer = engine
                    .step_from(
                        device,
                        &arena,
                        seats[index],
                        held[index],
                        chunk,
                        chunk.len(),
                        plans[index].pick,
                    )
                    .expect("a prompt chunk alone");
                engine.set_prompt_rows(false);
                side.commit(histories);
                read(index, &answer, 0);
            }
        }
        for (index, plan) in plans.iter().enumerate() {
            held[index] += plan.chunk.len();
        }
        let mut rows: Vec<Vec<Vec<u32>>> = chunk_rows.into_iter().map(|row| vec![row]).collect();
        for index in 0..plans.len() {
            let mut token = next[index];
            for _ in 0..DECODES {
                let (bits, picked) = decode_alone(
                    device,
                    &arena,
                    &mut engine,
                    &mut side,
                    (seats[index], held[index], token),
                );
                rows[index].push(bits);
                held[index] += 1;
                token = picked;
            }
        }
        eprintln!("{label}: the seats' positions {held:?}");
        ways.push((label, rows));
        drop(engine);
    }
    let (_, reference) = &ways[0];
    let (_, packed) = &ways[1];
    for (index, plan) in plans.iter().enumerate() {
        for (step, (row, expected)) in packed[index].iter().zip(&reference[index]).enumerate() {
            assert!(
                row == expected,
                "seat {}: row {step} (0 its chunk's answer) of the packed pass differs from its chunk alone",
                plan.name
            );
        }
    }
}

/// **A packed prompt pass cut at its layers' ends answers the uncut bits** (ABI 82, ADR-0013 amendment of 2026-12-11 on a
/// packed call's cut): the four seats of [`qwen4_35b_a3b_packed_prompt_rows_are_each_seats_own`] (A a fresh 512 answered
/// by its device pick, B a 512 at position 512, C a 300-token tail at 1,024, D a fresh 200 that decides nothing), packed
/// C, A, D, B in one pass of the wide word 2,048, run each alone (the reference), packed whole, and packed under a budget
/// with every segment cut at 1, 4 and 13 layers, a fifth seat's (E's) greedy decode row stepped between every two
/// segments (so the active seat moves between them); and a packed cut given up after three segments by the same call
/// run whole. Every way's deciding rows (A's pick token and value, B's and C's logits bits) and each seat's next eight
/// greedy decode rows, each alone, are the reference's bit for bit, so every run's record the cut walked was copied back
/// whole and no seat's own record was touched before the last segment; E's decode rows beside the cuts are its own
/// alone (the reference's first rows). The pass scratch the engine holds, the four walked records with it, is the
/// working set's price.
///
/// **Mutation (run).** Copy only the first run's record into its walked copy at the first segment: seat B's chunk row
/// differs at `Cut(1)`.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib qwen4_35b_a3b_packed_prompt_pass_cut_at_its_layers_answers_the_uncut_bits -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
#[allow(clippy::too_many_lines, clippy::type_complexity)]
fn qwen4_35b_a3b_packed_prompt_pass_cut_at_its_layers_answers_the_uncut_bits() {
    const WINDOW: usize = 2_048;
    const E_PROMPT: usize = 128;
    const E_DECODES: usize = 48;
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Way {
        Alone,
        Packed,
        Cut(usize),
        GivenUp,
    }
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    if !directory.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: {RELEASE} is not under the test-models directory\n"
        );
        return;
    }
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let code = tokenizer.encode(&code_text(CODE_CHARACTERS));
    let landed = land(device, &directory);
    let vocabulary = landed.metadata.shape.vocabulary;
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    let (a, b, c, d, e) = (
        &code[0..512],
        &code[3_000..4_024],
        &code[6_000..7_324],
        &code[9_000..9_200],
        &code[12_000..12_000 + E_PROMPT],
    );
    // each seat's passes alone before the packed one, the chunk packed, and its pick
    let plans: [(&str, Vec<&[u32]>, &[u32], Pick); 4] = [
        ("A", vec![], a, Pick::Greedy),
        ("B", vec![&b[..512]], &b[512..], Pick::Logits),
        (
            "C",
            vec![&c[..512], &c[512..1_024]],
            &c[1_024..],
            Pick::Logits,
        ),
        ("D", vec![], d, Pick::Nothing),
    ];
    let packed_order = [2_usize, 0, 3, 1];
    let ways = [
        Way::Alone,
        Way::Packed,
        Way::Cut(1),
        Way::Cut(4),
        Way::Cut(13),
        Way::GivenUp,
    ];
    // each way: each seat's chunk answer then its decode rows; E's decode rows
    let mut results: Vec<(Way, Vec<Vec<Vec<u32>>>, Vec<Vec<u32>>)> = Vec::new();
    for way in ways {
        let mut side =
            tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
                .expect("the side rows");
        let mut engine = wide_engine(
            device,
            &landed,
            &arena,
            plans.len() + 1,
            WINDOW,
            Some(SERVED_WORD),
        );
        // the records the cut walks, one a run of the wide word's four chunks of 512, are the working set's price
        let (held_bytes, priced) = (
            engine.pass_scratch_bytes() as u64,
            priced_scratch(&landed, Some(SERVED_WORD), WINDOW),
        );
        assert_eq!(
            held_bytes, priced,
            "{way:?}: the scratch held is the scratch priced"
        );
        if way == Way::Alone {
            let program = crate::stream_program::stream_program_plan(&landed.metadata)
                .and_then(|program| program.with_recurrent_state(SERVED_ROAD_BF16))
                .expect("the plan");
            let record = program.seat.recurrent.iter().sum::<u64>()
                + program.seat.history
                + program.seat.rings;
            eprintln!(
                "the pass scratch holds {held_bytes} bytes, priced {priced}; a walked record {record} bytes, {} of them",
                crate::stream_program::cut_walked_records(
                    crate::placement::METAL_PROMPT_PASS,
                    SERVED_WORD
                )
            );
        }
        let mut seats = Vec::new();
        for _ in 0..=plans.len() {
            let seat = engine
                .acquire(device)
                .expect("acquired")
                .expect("a free seat");
            engine
                .reserve(device, seat, WINDOW - 256)
                .expect("the promise");
            seats.push(seat);
        }
        let seat_e = seats[plans.len()];
        // a prompt pass of `tokens` from `from` on `seat`, alone, marked a prompt's
        let alone = |engine: &mut HybridEngine,
                     side: &mut tenta_pool_runtime::side_rows::NgramSideRows,
                     (seat, from, tokens, pick): (usize, usize, &[u32], Pick)| {
            let keys: Vec<_> = tokens
                .iter()
                .enumerate()
                .map(|(offset, token)| key(seat, *token, from + offset))
                .collect();
            let histories = staged(side, engine, &keys);
            engine.set_prompt_rows(true);
            let answer = engine
                .step_from(device, &arena, seat, from, tokens, tokens.len(), pick)
                .expect("a prompt pass alone");
            engine.set_prompt_rows(false);
            side.commit(histories);
            answer
        };
        // E's prompt, then each seat's passes before
        alone(&mut engine, &mut side, (seat_e, 0, e, Pick::Nothing));
        let mut held = vec![0_usize; plans.len()];
        for (index, (_, before, _, _)) in plans.iter().enumerate() {
            for pass in before {
                alone(
                    &mut engine,
                    &mut side,
                    (seats[index], held[index], pass, Pick::Nothing),
                );
                held[index] += pass.len();
            }
        }
        let mut e_rows: Vec<Vec<u32>> = Vec::new();
        let mut e_token = code[12_000 + E_PROMPT];
        let mut answers: Vec<Option<crate::platform::PassAnswers>> =
            (0..plans.len()).map(|_| None).collect();
        if way == Way::Alone {
            for &index in &packed_order {
                let (_, _, chunk, pick) = plans[index];
                answers[index] = Some(alone(
                    &mut engine,
                    &mut side,
                    (seats[index], held[index], chunk, pick),
                ));
            }
            // E's reference rows, alone
            for _ in 0..E_DECODES {
                let (bits, picked) = decode_alone(
                    device,
                    &arena,
                    &mut engine,
                    &mut side,
                    (seat_e, E_PROMPT + e_rows.len(), e_token),
                );
                e_rows.push(bits);
                e_token = picked;
            }
        } else {
            let keys: Vec<_> = packed_order
                .iter()
                .flat_map(|&index| {
                    plans[index]
                        .2
                        .iter()
                        .enumerate()
                        .map(move |(offset, token)| (index, offset, *token))
                })
                .map(|(index, offset, token)| key(seats[index], token, held[index] + offset))
                .collect();
            let runs: Vec<(usize, usize, &[u32], Pick)> = packed_order
                .iter()
                .map(|&index| (seats[index], held[index], plans[index].2, plans[index].3))
                .collect();
            let (budget, layers, most) = match way {
                Way::Cut(layers) => (
                    Some(std::time::Duration::from_millis(1)),
                    Some(layers),
                    usize::MAX,
                ),
                Way::GivenUp => (Some(std::time::Duration::from_millis(1)), Some(5), 3),
                _ => (None, None, usize::MAX),
            };
            engine.set_cut_segment_layers(layers);
            let began = engine.cut_segments_run();
            let mut segments = 0_usize;
            let answer = loop {
                let histories = staged(&mut side, &mut engine, &keys);
                engine.set_prompt_rows(true);
                engine.set_prompt_cut(if segments < most { budget } else { None });
                let answer = engine.step_prompts(device, &arena, &runs);
                engine.set_prompt_cut(None);
                engine.set_prompt_rows(false);
                match answer {
                    Ok(answer) => {
                        side.commit(histories);
                        break answer;
                    }
                    Err(crate::refusal::AppleRefusal::PromptPassCut) => {
                        segments += 1;
                        assert!(
                            engine.holds_a_cut(),
                            "{way:?}: a cut is held between two segments"
                        );
                        for (index, _) in plans.iter().enumerate() {
                            assert_eq!(
                                engine
                                    .seat_figures(seats[index])
                                    .expect("figures")
                                    .held_positions,
                                held[index] as u64,
                                "{way:?}: a cut committed nothing"
                            );
                        }
                        assert!(
                            e_rows.len() < E_DECODES,
                            "{way:?}: more segments than E's decodes"
                        );
                        let (bits, picked) = decode_alone(
                            device,
                            &arena,
                            &mut engine,
                            &mut side,
                            (seat_e, E_PROMPT + e_rows.len(), e_token),
                        );
                        e_rows.push(bits);
                        e_token = picked;
                    }
                    Err(refusal) => panic!("{way:?}: the packed pass refused: {refusal}"),
                }
            };
            engine.set_cut_segment_layers(None);
            assert!(
                !engine.holds_a_cut(),
                "{way:?}: no cut is held after the call"
            );
            let ran = engine.cut_segments_run() - began;
            eprintln!(
                "{way:?}: {segments} cut segments, {ran} segments run, {} E decode rows",
                e_rows.len()
            );
            match way {
                Way::Packed => assert_eq!(ran, 0, "the packed pass ran whole"),
                Way::Cut(layers) => assert!(
                    segments > 0 && ran == segments + 1,
                    "{way:?}: cut at {layers} layers a segment ({segments} cuts, {ran} segments)"
                ),
                Way::GivenUp => assert_eq!(segments, 3, "three segments before the call ran whole"),
                Way::Alone => {}
            }
            // the deciding runs' answers in run order: logits rows, then picks
            let (mut row, mut pick) = (0_usize, 0_usize);
            for &index in &packed_order {
                let single = match plans[index].3 {
                    Pick::Logits => {
                        let rows = answer.rows[row * vocabulary..(row + 1) * vocabulary].to_vec();
                        row += 1;
                        crate::platform::PassAnswers {
                            rows,
                            vocabulary,
                            ..Default::default()
                        }
                    }
                    Pick::Greedy => {
                        let picks = vec![answer.picks[pick]];
                        pick += 1;
                        crate::platform::PassAnswers {
                            picks,
                            vocabulary,
                            ..Default::default()
                        }
                    }
                    _ => crate::platform::PassAnswers::default(),
                };
                answers[index] = Some(single);
            }
        }
        // each seat's chunk answer (its logits bits, or its pick's token and value), then its eight decode rows alone
        let mut rows: Vec<Vec<Vec<u32>>> = Vec::new();
        for (index, (name, _, chunk, pick)) in plans.iter().enumerate() {
            let answer = answers[index].take().expect("an answer");
            let (first, next) = match pick {
                Pick::Greedy => {
                    let p = answer.picks[0];
                    (vec![p.token, p.value], p.token)
                }
                Pick::Logits => {
                    assert!(
                        answer.rows.iter().all(|value| value.is_finite()),
                        "{way:?}: seat {name}'s chunk row is a row of numbers"
                    );
                    (
                        answer.rows.iter().map(|value| value.to_bits()).collect(),
                        argmax(&answer.rows) as u32,
                    )
                }
                _ => {
                    let at = code
                        .windows(chunk.len())
                        .position(|window| window == *chunk)
                        .expect("the chunk's place");
                    (Vec::new(), code[at + chunk.len()])
                }
            };
            held[index] += chunk.len();
            let mut seat_rows = vec![first];
            let mut token = next;
            for _ in 0..DECODES {
                let (bits, picked) = decode_alone(
                    device,
                    &arena,
                    &mut engine,
                    &mut side,
                    (seats[index], held[index], token),
                );
                seat_rows.push(bits);
                held[index] += 1;
                token = picked;
            }
            rows.push(seat_rows);
        }
        results.push((way, rows, e_rows));
        drop(engine);
    }
    let (_, reference, e_reference) = &results[0];
    for (way, rows, e_rows) in &results[1..] {
        for (index, (name, ..)) in plans.iter().enumerate() {
            for (step, (row, expected)) in rows[index].iter().zip(&reference[index]).enumerate() {
                assert!(
                    row == expected,
                    "{way:?}: seat {name}'s row {step} (0 its chunk's answer) differs from its chunk alone"
                );
            }
        }
        for (step, (row, expected)) in e_rows.iter().zip(e_reference).enumerate() {
            assert!(
                row == expected,
                "{way:?}: E's decode row {step} beside the cut differs from its own alone"
            );
        }
    }
}

/// **What one wide pass of 2,048 rows costs against four passes of 512, by position** (diagnostic, never a gate): one
/// seat of a 126,976-position window, offered the wide word 2,048, advanced in passes of 2,048 to positions 0, 16,384,
/// 65,536 and 120,832; at each, one pass of 2,048 rows, then four of 512 over the next 2,048 positions, each timed by the
/// wall clock of its call (`profile` false), or each set's isolated device time by kernel under `--diagnostics
/// apple-profile` (`profile` true, every dispatch its own command buffer).
fn wide_cost_by_position(profile: bool) {
    cost_at_positions(profile, 126_976, &[0, 16_384, 65_536, 120_832], &[512]);
}

/// [`wide_cost_by_position`]'s passes at `positions` of a `window`-position seat: at each, one pass of 2,048 rows, then
/// 2,048 rows in passes of each of `narrow`'s rows in turn, each set labelled by the position it starts at.
#[allow(clippy::too_many_lines)]
fn cost_at_positions(profile: bool, window: usize, positions: &[usize], narrow: &[usize]) {
    if profile
        && let Err(fixed) = crate::diagnostics::set(crate::diagnostics::AppleDiagnostics {
            profile: Some(None),
            ..crate::diagnostics::AppleDiagnostics::default()
        })
    {
        eprintln!("SKIPPED: run alone: the process's diagnostics are fixed ({fixed})");
        return;
    }
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    if !directory.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: {RELEASE} is not under the test-models directory\n"
        );
        return;
    }
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let code: Vec<u32> = tokenizer
        .encode(&code_text(CODE_CHARACTERS))
        .into_iter()
        .cycle()
        .take(window - 256)
        .collect();
    let landed = land(device, &directory);
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    let mut side =
        tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
            .expect("the side rows");
    let mut engine = wide_engine(device, &landed, &arena, 1, window, Some(2_048));
    let seat = engine
        .acquire(device)
        .expect("acquired")
        .expect("a free seat");
    engine
        .reserve(device, seat, window - 256)
        .expect("the promise");
    let mut held = 0_usize;
    let pass = |engine: &mut HybridEngine, side: &mut _, held: &mut usize, rows: usize| {
        let tokens = &code[*held..*held + rows];
        let keys: Vec<_> = tokens
            .iter()
            .enumerate()
            .map(|(offset, token)| key(seat, *token, *held + offset))
            .collect();
        let histories = staged(side, engine, &keys);
        engine.set_prompt_rows(true);
        let started = std::time::Instant::now();
        engine
            .step_from(device, &arena, seat, *held, tokens, rows, Pick::Nothing)
            .expect("a prompt pass");
        let seconds = started.elapsed().as_secs_f64();
        engine.set_prompt_rows(false);
        side.commit(histories);
        *held += rows;
        seconds
    };
    for &position in positions {
        while held < position {
            let rows = 2_048.min(position - held);
            pass(&mut engine, &mut side, &mut held, rows);
        }
        crate::device::profile_clear();
        let at = held;
        let wide = pass(&mut engine, &mut side, &mut held, 2_048);
        crate::device::profile_report(&format!("one pass of 2,048 rows at {at}"));
        let mut line = format!("WIDECOST at {at}: one pass of 2,048 {:.1} ms", wide * 1e3);
        for &rows in narrow {
            let at = held;
            let seconds: f64 = (0..2_048 / rows)
                .map(|_| pass(&mut engine, &mut side, &mut held, rows))
                .sum();
            crate::device::profile_report(&format!(
                "{} passes of {rows} rows at {at}",
                2_048 / rows
            ));
            line += &format!(
                ", {} of {rows} from {at} {:.1} ms",
                2_048 / rows,
                seconds * 1e3
            );
        }
        eprintln!(
            "{line} (diagnostic, wall of the calls{})",
            if profile { ", under the profile" } else { "" }
        );
    }
}

/// [`wide_cost_by_position`] by the calls' wall clock (diagnostic).
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib qwen4_35b_a3b_wide_pass_cost_by_position -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
fn qwen4_35b_a3b_wide_pass_cost_by_position() {
    wide_cost_by_position(false);
}

/// **The selected prompt attention's walks by band** (diagnostic, never a gate): [`wide_cost_by_position`]'s passes under
/// `--diagnostics apple-profile` from 0 to 24,576, in passes of 2,048, 512 and 128 rows (a packed pass's run of
/// one of four seats), where a row's walk (`kernels::SELECTED_LIST_FROM`) is chosen; built
/// once with each cut-over, the two walks' kernel times per band give it. Run it alone.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib qwen4_35b_a3b_selected_walk_cost_by_band -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
fn qwen4_35b_a3b_selected_walk_cost_by_band() {
    cost_at_positions(true, 36_864, &[0, 6_144, 12_288, 18_432], &[512, 128]);
}

/// [`wide_cost_by_position`] by kernel under `--diagnostics apple-profile` (diagnostic). Run it alone.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib qwen4_35b_a3b_wide_pass_cost_by_kernel -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
fn qwen4_35b_a3b_wide_pass_cost_by_kernel() {
    wide_cost_by_position(true);
}

/// **An engine of the program for the verify and drafter tests**: `seats` seats of [`DRAFT_WINDOW`] positions under
/// `--decode-precision exact` (a lone decode row runs the batch's tile, so a verify row is its plain step's bits), its
/// scratch cut at the prompt pass, offered `wide` before the cut.
fn verify_engine(
    device: &MetalDevice,
    landed: &Landed,
    arena: &ArenaView<'_>,
    seats: usize,
    wide: Option<u64>,
) -> HybridEngine {
    verify_engine_of(device, landed, arena, (seats, DRAFT_WINDOW, None), wide)
}

/// [`verify_engine`] of `seats` seats of `window` positions, under the pool's one `budget` where it names one.
fn verify_engine_of(
    device: &MetalDevice,
    landed: &Landed,
    arena: &ArenaView<'_>,
    (seats, window, budget): (usize, usize, Option<u64>),
    wide: Option<u64>,
) -> HybridEngine {
    let mut engine = HybridEngine::new(
        device,
        &landed.metadata,
        &landed.constants,
        0,
        SeatPlan {
            seats,
            window,
            pool_blocks: seats * window / crate::placement::METAL_BLOCK_POSITIONS as usize,
            cache: CacheKind::Half,
            budget,
            account_cap: 0,
            owner: 0,
            recurrent_state_f32: SERVED_ROAD_BF16,
        },
        None,
    )
    .expect("the engine");
    engine.set_lone_decode_row(false);
    engine.set_wide_pass(wide).expect("the wide word");
    engine
        .cut_pass_scratch(device, crate::placement::METAL_PROMPT_PASS)
        .expect("the cut");
    engine.touch_arena(device, arena).expect("the arena bound");
    engine
}

/// The window of [`verify_engine`]'s seats.
const DRAFT_WINDOW: usize = 4_096;

/// **`prompt` written on `seat` from zero in passes of the prompt pass** (prompt rows marked), the host's side rows
/// staged and committed for each.
fn write_prompt(
    device: &MetalDevice,
    arena: &ArenaView<'_>,
    engine: &mut HybridEngine,
    side: &mut tenta_pool_runtime::side_rows::NgramSideRows,
    seat: usize,
    prompt: &[u32],
) {
    let chunk = crate::placement::METAL_PROMPT_PASS as usize;
    let mut at = 0_usize;
    for pass in prompt.chunks(chunk) {
        let keys: Vec<_> = pass
            .iter()
            .enumerate()
            .map(|(offset, token)| key(seat, *token, at + offset))
            .collect();
        let histories = staged(side, engine, &keys);
        engine.set_prompt_rows(true);
        engine
            .step_from(device, arena, seat, at, pass, pass.len(), Pick::Logits)
            .expect("a prompt pass");
        engine.set_prompt_rows(false);
        side.commit(histories);
        at += pass.len();
    }
}

/// One plain decode step of `seat` taking `token` at `at`: its row's bits.
fn plain_step(
    device: &MetalDevice,
    arena: &ArenaView<'_>,
    engine: &mut HybridEngine,
    side: &mut tenta_pool_runtime::side_rows::NgramSideRows,
    (seat, at, token): (usize, usize, u32),
) -> Vec<u32> {
    let histories = staged(side, engine, &[key(seat, token, at)]);
    let rows = engine
        .step_batch(device, arena, &[(seat, at, token)], &[Pick::Logits])
        .expect("a decode step")
        .rows;
    side.commit(histories);
    rows.iter().map(|value| value.to_bits()).collect()
}

/// **Whether two records of a Stream seat standing at `held` positions are one**: every recurrent place's bytes, and of
/// an attention layer's ring the open block's slots alone (a closed block's slot is written again before it is read: a
/// run writes the last open block's slots, a plain step its own).
fn records_agree(
    left: &[(bool, Vec<u8>)],
    right: &[(bool, Vec<u8>)],
    held: usize,
) -> Option<usize> {
    let open = (held % tenta_schedule::qsa::BLOCK_POSITIONS) * tenta_schedule::qsa::INDEX_WIDTH * 4;
    left.iter().zip(right).position(|((ring, a), (_, b))| {
        if *ring {
            a[..open] != b[..open]
        } else {
            a != b
        }
    })
}

/// **A verify pass of the Metal Stream program is its seat's plain decode steps, and a commit of `j` kept rows leaves
/// the record `j` plain steps leave** (TF-P02-140, AMD's `qwen4_card_tests` rule for the routed-stream verify): Qwen4-35B-A3B
/// under `--decode-precision exact`, eight rows (the DFlash 2 drafter's block) verified after a 2,101-token prompt
/// (past the indexer's 2,050 positions, so the selection runs) alone, and beside a 700-token prompt's seat in one pass;
/// for every `j` from 0 to 8 each verify row is the plain step's bits, the record after the commit (the recurrent layers'
/// states and windows, the n-gram history, each ring's open slots) is byte for byte the one after `j` plain steps, the
/// seat stands at its prompt and `j`, and its next plain step (the draft's token `j`) answers the plain row `j`.
/// With role 23 on (the served default) the rows and records are held to the plain steps of a pass of two rows, whose
/// expert products run over the codes as a verify's do (the ADR-0050 amendment of 2026-12-27).
///
/// Mutations, each seen to fail once: the replay without its value-head order (`with_order` dropped: a recurrent
/// layer's state after a commit of 1), the rings' replay left out (`stream_replay`'s `qsa_ring`: an open ring slot after a
/// commit of 1), the history's left out (its `ngram_keep`: the history after a commit of 1). (A verify's `rows_mode` is
/// not caught: eight rows are under the matrix product's floor and take the decode tile either way.)
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib qwen4_35b_a3b_verify_rows_and_commits_are_plain_steps -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
#[allow(clippy::too_many_lines)]
fn qwen4_35b_a3b_verify_rows_and_commits_are_plain_steps() {
    const ROWS: usize = 8;
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    if !directory.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: {RELEASE} is not under the test-models directory\n"
        );
        return;
    }
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let code = tokenizer.encode(&code_text(CODE_CHARACTERS));
    let long: &[u32] = &code[..2_101];
    let short: &[u32] = &code[3_000..3_700];
    let long_draft: &[u32] = &code[5_000..5_000 + ROWS];
    let short_draft: &[u32] = &code[6_000..6_000 + ROWS];
    let landed = land(device, &directory);
    let vocabulary = landed.metadata.shape.vocabulary;
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    let mut engine = verify_engine(device, &landed, &arena, 3, None);
    let mut side =
        tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
            .expect("the side rows");
    let seat_of = |engine: &mut HybridEngine,
                   side: &mut tenta_pool_runtime::side_rows::NgramSideRows,
                   prompt: &[u32]| {
        let seat = engine
            .acquire(device)
            .expect("acquired")
            .expect("a free seat");
        engine
            .reserve(device, seat, prompt.len() + 64)
            .expect("the promise");
        write_prompt(device, &arena, engine, side, seat, prompt);
        seat
    };
    let give_back = |engine: &mut HybridEngine,
                     side: &mut tenta_pool_runtime::side_rows::NgramSideRows,
                     seat: usize| {
        engine.release(device, seat).expect("released");
        engine.retire(device, seat).expect("retired");
        side.release(seat as u32);
    };
    // the references: each prompt's eight plain steps, its rows and its record after each
    let mut references = Vec::new();
    for (prompt, draft) in [(long, long_draft), (short, short_draft)] {
        let seat = seat_of(&mut engine, &mut side, prompt);
        let mut records = vec![engine.stream_record_bytes(seat)];
        let mut rows = Vec::new();
        for (offset, token) in draft.iter().enumerate() {
            rows.push(plain_step(
                device,
                &arena,
                &mut engine,
                &mut side,
                (seat, prompt.len() + offset, *token),
            ));
            records.push(engine.stream_record_bytes(seat));
        }
        give_back(&mut engine, &mut side, seat);
        references.push((rows, records));
    }
    let verify = |engine: &mut HybridEngine,
                  side: &mut tenta_pool_runtime::side_rows::NgramSideRows,
                  runs: &[(usize, usize, &[u32])]| {
        let keys: Vec<_> = runs
            .iter()
            .flat_map(|&(seat, first, tokens)| {
                tokens
                    .iter()
                    .enumerate()
                    .map(move |(offset, token)| key(seat, *token, first + offset))
            })
            .collect();
        let rows = side.stage_verify(&keys).expect("the verify's side rows");
        engine.stage_side_rows(rows).expect("staged");
        let total: usize = runs.iter().map(|run| run.2.len()).sum();
        let answer = engine
            .verify_batch(device, &arena, runs, &vec![Pick::Logits; total])
            .expect("a verify pass")
            .rows;
        assert_eq!(answer.len(), total * vocabulary);
        answer
            .chunks_exact(vocabulary)
            .map(|row| row.iter().map(|value| value.to_bits()).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    let commit = |engine: &mut HybridEngine,
                  side: &mut tenta_pool_runtime::side_rows::NgramSideRows,
                  seat: usize,
                  kept: usize| {
        engine
            .commit_verified(device, seat, kept)
            .expect("the commit");
        side.commit_kept(seat as u32, kept);
    };
    type Reference = (Vec<Vec<u32>>, Vec<Vec<(bool, Vec<u8>)>>);
    let check = |references: &[Reference],
                 engine: &mut HybridEngine,
                 seat: usize,
                 prompt: usize,
                 which: usize,
                 kept: usize,
                 how: &str| {
        let (_, records) = &references[which];
        assert_eq!(
            engine.seat_figures(seat).expect("figures").held_positions,
            (prompt + kept) as u64,
            "{how}: the seat stands at its prompt and {kept}"
        );
        if let Some(place) = records_agree(
            &engine.stream_record_bytes(seat),
            &records[kept],
            prompt + kept,
        ) {
            panic!(
                "{how}: recurrent place {place} after a commit of {kept} is not {kept} plain steps'"
            );
        }
    };
    for kept in 0..=ROWS {
        // alone
        let seat = seat_of(&mut engine, &mut side, long);
        let rows = verify(&mut engine, &mut side, &[(seat, long.len(), long_draft)]);
        for (row, (got, want)) in rows.iter().zip(&references[0].0).enumerate() {
            assert!(
                got == want,
                "alone: verify row {row} is not its plain step's"
            );
        }
        commit(&mut engine, &mut side, seat, kept);
        check(&references, &mut engine, seat, long.len(), 0, kept, "alone");
        if kept < ROWS {
            let next = plain_step(
                device,
                &arena,
                &mut engine,
                &mut side,
                (seat, long.len() + kept, long_draft[kept]),
            );
            assert!(
                next == references[0].0[kept],
                "alone: the step after a commit of {kept} is not plain row {kept}"
            );
        }
        give_back(&mut engine, &mut side, seat);
        // beside another seat in one pass, the other keeping `ROWS - kept`
        let (first, second) = (
            seat_of(&mut engine, &mut side, long),
            seat_of(&mut engine, &mut side, short),
        );
        let rows = verify(
            &mut engine,
            &mut side,
            &[
                (first, long.len(), long_draft),
                (second, short.len(), short_draft),
            ],
        );
        for (row, got) in rows.iter().enumerate() {
            let want = if row < ROWS {
                &references[0].0[row]
            } else {
                &references[1].0[row - ROWS]
            };
            assert!(
                got == want,
                "batch: verify row {row} is not its plain step's"
            );
        }
        commit(&mut engine, &mut side, first, kept);
        commit(&mut engine, &mut side, second, ROWS - kept);
        check(
            &references,
            &mut engine,
            first,
            long.len(),
            0,
            kept,
            "batch",
        );
        check(
            &references,
            &mut engine,
            second,
            short.len(),
            1,
            ROWS - kept,
            "batch beside",
        );
        give_back(&mut engine, &mut side, first);
        give_back(&mut engine, &mut side, second);
        eprintln!("kept {kept}: rows and records are the plain steps', alone and in a batch");
    }
    // **role 23 on** (the served default): a verify is never a lone decode row, so its rows and the records its commits
    // leave are those of the plain steps of a pass of two rows, whose expert products run over the codes too, alone and
    // beside another seat
    engine.set_lone_decode_row(true);
    let mut served = [
        (Vec::new(), Vec::new()),
        (Vec::<Vec<u32>>::new(), Vec::new()),
    ];
    let pair = [
        seat_of(&mut engine, &mut side, long),
        seat_of(&mut engine, &mut side, short),
    ];
    for (own, seat) in served.iter_mut().zip(pair) {
        own.1.push(engine.stream_record_bytes(seat));
    }
    for offset in 0..ROWS {
        let step = [
            (pair[0], long.len() + offset, long_draft[offset]),
            (pair[1], short.len() + offset, short_draft[offset]),
        ];
        let histories = staged(
            &mut side,
            &mut engine,
            &step.map(|(seat, at, token)| key(seat, token, at)),
        );
        let rows = engine
            .step_batch(device, &arena, &step, &[Pick::Logits, Pick::Logits])
            .expect("a step of two rows")
            .rows;
        side.commit(histories);
        for ((own, row), seat) in served
            .iter_mut()
            .zip(rows.chunks_exact(vocabulary))
            .zip(pair)
        {
            own.0
                .push(row.iter().map(|value| value.to_bits()).collect::<Vec<_>>());
            own.1.push(engine.stream_record_bytes(seat));
        }
    }
    for seat in pair {
        give_back(&mut engine, &mut side, seat);
    }
    if crate::kernels::hand_layout_of(device).expect("the layout probe") {
        assert!(
            served[0].0 != references[0].0,
            "the expert products over the codes ran"
        );
    }
    references = served.into();
    for kept in [3, ROWS] {
        let seat = seat_of(&mut engine, &mut side, long);
        let rows = verify(&mut engine, &mut side, &[(seat, long.len(), long_draft)]);
        assert!(
            rows == references[0].0,
            "alone with role 23 on: the verify rows are not the steps' of two rows"
        );
        commit(&mut engine, &mut side, seat, kept);
        check(
            &references,
            &mut engine,
            seat,
            long.len(),
            0,
            kept,
            "alone with role 23 on",
        );
        give_back(&mut engine, &mut side, seat);
        let (first, second) = (
            seat_of(&mut engine, &mut side, long),
            seat_of(&mut engine, &mut side, short),
        );
        let rows = verify(
            &mut engine,
            &mut side,
            &[
                (first, long.len(), long_draft),
                (second, short.len(), short_draft),
            ],
        );
        assert!(
            rows[..ROWS] == references[0].0[..] && rows[ROWS..] == references[1].0[..],
            "batch with role 23 on: the verify rows are not the steps' of two rows"
        );
        commit(&mut engine, &mut side, first, kept);
        commit(&mut engine, &mut side, second, ROWS - kept);
        check(
            &references,
            &mut engine,
            first,
            long.len(),
            0,
            kept,
            "batch with role 23 on",
        );
        check(
            &references,
            &mut engine,
            second,
            short.len(),
            1,
            ROWS - kept,
            "batch beside with role 23 on",
        );
        give_back(&mut engine, &mut side, first);
        give_back(&mut engine, &mut side, second);
    }
}

/// ABI 48 on the Stream program. A joined run can pass over 8,192 positions before the 4,096
/// the drafter still needs. Follow one seat in full and tell the other where its prompt ends.
fn check_wide_dflash_skip(
    device: &MetalDevice,
    landed: &Landed,
    arena: &ArenaView<'_>,
    image: &tenta_serving::dflash::DFlashImage,
    code: &[u32],
) {
    use crate::hybrid::DflashDrive as _;
    const WIDE: usize = 8_192;
    const END: usize = WIDE + 4_096;
    let mut engine = verify_engine_of(device, landed, arena, (2, 16_384, None), Some(WIDE as u64));
    engine
        .attach_dflash_image(
            device,
            crate::hybrid::DflashImage::Bytes(&image.bytes),
            &image.shape,
            tenta_execution_artifact::DFlashEncoding::Q8_0,
        )
        .expect("the drafter attached");
    let mut side =
        tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
            .expect("the side rows");
    let mut run = |told: bool| {
        let seat = engine
            .acquire(device)
            .expect("acquired")
            .expect("a free seat");
        engine.reserve(device, seat, END + 64).expect("the promise");
        let mut logits = Vec::new();
        for (index, pass) in code[..END].chunks(WIDE).enumerate() {
            let first = index * WIDE;
            let keys: Vec<_> = pass
                .iter()
                .enumerate()
                .map(|(i, token)| key(seat, *token, first + i))
                .collect();
            let histories = staged(&mut side, &mut engine, &keys);
            engine.set_prompt_rows(true);
            engine.note_prompt_end(seat, told.then_some(END));
            let answer = engine
                .step_wide(
                    device,
                    arena,
                    seat,
                    first,
                    pass,
                    crate::placement::METAL_PROMPT_PASS as usize,
                    if first == 0 {
                        Pick::Nothing
                    } else {
                        Pick::Logits
                    },
                )
                .expect("a wide prompt pass");
            engine.note_prompt_end(seat, None);
            engine.set_prompt_rows(false);
            side.commit(histories);
            assert_eq!(engine.drafter_passed_over(), u64::from(told));
            assert_eq!(engine.dflash_ring_of(seat).2, Some(first + pass.len()));
            logits = answer.rows;
        }
        assert!(!logits.is_empty() && logits.iter().all(|v| v.is_finite()));
        let context = engine
            .dflash_context_bytes(device, seat)
            .expect("the complete suffix");
        let draft = engine
            .dflash_draft_one(device, arena, seat, argmax(&logits) as u32, 7)
            .expect("a draft");
        assert_eq!(draft.len(), 7);
        let bits: Vec<_> = logits.into_iter().map(f32::to_bits).collect();
        (engine.dflash_ring_window(seat), context, bits, draft)
    };
    let (window, context, bits, draft) = run(false);
    let (slid, kept, row, proposed) = run(true);
    assert_eq!(slid, window, "ring positions");
    assert!(kept == context, "the ring's keys and values");
    assert!(row == bits, "the target's last logits");
    assert_eq!(proposed, draft, "the first draft");
}

/// **A DFlash 2 draft on the Metal Stream program is its seat's own bits, whatever road its prompt took and whatever
/// seats draft beside it** (TF-P02-140, AMD's `stream_dflash` card rule): Qwen4-35B-A3B under `--decode-precision exact`
/// with RadixArk's drafter attached, one 2,600-token prompt written four ways (in passes of 512, in wide passes of
/// 2,048, packed beside another seat's prompt, and cut at its layers' ends with another seat's decode rows between the
/// segments); each seat's drafter context (every layer's ring keys and values) is byte for byte the first's, its draft
/// alone the first's, and the four drafting in one call the same drafts. Then three plain steps on one seat and a
/// verify of eight rows kept at three on another leave the same context and the same next draft.
///
/// A seat held plain 20 steps (asking no draft, its follows waiting) then drafting holds the context and drafts the draft
/// of a seat that asked at every step; a seat held plain `DRAFTER_IDLE_PASSES` decode steps is let go (no ring, no
/// context, its draft refused), the shared idle rule.
///
/// The drafter holds exactly two captures from its attach, the live one and the cut one: every completed cut pass swaps
/// them (two or more in a row on one seat), an uncut pass keeps both, and after every road they are the attach's two.
///
/// Mutations, each seen to fail once: a follow window read from the capture's first row (`dflash_follow_device`'s `from`
/// not added: the wide road's context); a cut segment's taps landed as the engine's capture before its last segment
/// (`cut_taps` not kept: the cut road's context); a packed pass not followed (`step_prompts`' `follow_drafter` dropped:
/// the packed road's context); the live capture not handed to the cut slot at a completed cut pass (`take_kept` dropped:
/// the swap's check); a seat let go at 16 idle passes (the held seat's context); a seat let go at its first idle pass
/// (the follow skipped once held plain: a verify's context); a seat never let go (the let-go check). Which layer a tap reads is held by the draft's agreement with the text, printed (a
/// diagnostic), not by this rule: every road reads the same layer.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib qwen4_35b_a3b_dflash_drafts_are_their_seats_own_on_every_road -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release and its 790 MB DFlash 2 drafter"]
#[allow(clippy::too_many_lines)]
fn qwen4_35b_a3b_dflash_drafts_are_their_seats_own_on_every_road() {
    use crate::hybrid::{DflashDrive as _, DflashRequest};
    const DRAFTED: usize = 7;
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    let entry = tenta_serving::dflash::drafter_by_id(
        tenta_serving::dflash::CATALOGUE,
        tenta_serving::dflash::SERVING_QWEN4_DFLASH,
    )
    .expect("the entry");
    let drafter = std::path::PathBuf::from(tenta_test_models::path(&format!(
        "drafter-cache/{}",
        entry.id
    )));
    if !directory.is_dir() || !drafter.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: {RELEASE} or drafter-cache/{} is not under the test-models directory\n",
            entry.id
        );
        return;
    }
    let image = tenta_serving::dflash::load_pinned(entry, &drafter, 8).expect("the drafter");
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let code = tokenizer.encode(&code_text(CODE_CHARACTERS));
    let prompt: &[u32] = &code[..2_600];
    let other: &[u32] = &code[4_000..5_100];
    let anchor = code[2_600];
    let continued: &[u32] = &code[2_601..2_609];
    let landed = land(device, &directory);
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    check_wide_dflash_skip(device, &landed, &arena, &image, &code);
    let mut engine = verify_engine(device, &landed, &arena, 6, Some(2_048));
    engine
        .attach_dflash_image(
            device,
            crate::hybrid::DflashImage::Bytes(&image.bytes),
            &image.shape,
            tenta_execution_artifact::DFlashEncoding::Q8_0,
        )
        .expect("the drafter attached");
    engine
        .keep_verify_partials(device)
        .expect("the verify partials kept");
    // the drafter's two captures, the attach's: the live one and the cut one
    let attached = engine.drafter_capture_buffers();
    let (Some(live), Some(spare)) = attached else {
        panic!("the attach holds two captures: {attached:?}");
    };
    assert_ne!(live, spare, "two captures");
    let mut side =
        tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
            .expect("the side rows");
    let mut seats = Vec::new();
    for _ in 0..5 {
        let seat = engine
            .acquire(device)
            .expect("acquired")
            .expect("a free seat");
        engine
            .reserve(device, seat, prompt.len() + 64)
            .expect("the promise");
        seats.push(seat);
    }
    let (passes, wide, packed, beside, cut) = (seats[0], seats[1], seats[2], seats[3], seats[4]);
    let keys = |seat: usize, from: usize, tokens: &[u32]| -> Vec<_> {
        tokens
            .iter()
            .enumerate()
            .map(|(offset, token)| key(seat, *token, from + offset))
            .collect()
    };
    let chunk = crate::placement::METAL_PROMPT_PASS as usize;
    // in passes of 512
    write_prompt(device, &arena, &mut engine, &mut side, passes, prompt);
    // in wide passes of 2,048
    let histories = staged(&mut side, &mut engine, &keys(wide, 0, prompt));
    engine.set_prompt_rows(true);
    engine
        .step_wide(device, &arena, wide, 0, prompt, chunk, Pick::Logits)
        .expect("a wide prompt");
    engine.set_prompt_rows(false);
    side.commit(histories);
    // packed beside another seat's prompt, chunk by chunk
    let (mine, theirs): (Vec<&[u32]>, Vec<&[u32]>) = (
        prompt.chunks(chunk).collect(),
        other.chunks(chunk).collect(),
    );
    for (index, tokens) in mine.iter().enumerate() {
        let mut runs = vec![(packed, index * chunk, *tokens, Pick::Logits)];
        if let Some(tokens) = theirs.get(index) {
            runs.push((beside, index * chunk, *tokens, Pick::Logits));
        }
        let all: Vec<_> = runs
            .iter()
            .flat_map(|&(seat, from, tokens, _)| keys(seat, from, tokens))
            .collect();
        let histories = staged(&mut side, &mut engine, &all);
        engine.set_prompt_rows(true);
        engine
            .step_prompts(device, &arena, &runs)
            .expect("a packed prompt pass");
        engine.set_prompt_rows(false);
        side.commit(histories);
    }
    // cut at its layers' ends, the packed road's other seat decoding between the segments
    let mut beside_at = other.len();
    let mut segments_between = 0_usize;
    let mut cut_passes_in_a_row = 0_usize;
    for (index, tokens) in mine.iter().enumerate() {
        let from = index * chunk;
        let mut was_cut = false;
        let before = engine.drafter_capture_buffers();
        loop {
            let histories = staged(&mut side, &mut engine, &keys(cut, from, tokens));
            engine.set_prompt_rows(true);
            engine.set_prompt_cut(Some(std::time::Duration::from_millis(1)));
            let answer = engine.step_from(
                device,
                &arena,
                cut,
                from,
                tokens,
                tokens.len(),
                Pick::Logits,
            );
            engine.set_prompt_cut(None);
            engine.set_prompt_rows(false);
            match answer {
                Ok(_) => {
                    side.commit(histories);
                    // a cut pass that completed swapped the two captures, allocating none
                    if was_cut {
                        cut_passes_in_a_row += 1;
                        assert_eq!(
                            engine.drafter_capture_buffers(),
                            (before.1, before.0),
                            "a completed cut pass swaps the live and the cut capture"
                        );
                    } else {
                        assert_eq!(
                            engine.drafter_capture_buffers(),
                            before,
                            "an uncut pass keeps both"
                        );
                    }
                    break;
                }
                Err(crate::refusal::AppleRefusal::PromptPassCut) => {
                    was_cut = true;
                    segments_between += 1;
                    plain_step(
                        device,
                        &arena,
                        &mut engine,
                        &mut side,
                        (beside, beside_at, anchor),
                    );
                    beside_at += 1;
                }
                Err(refusal) => panic!("a cut pass refused: {refusal}"),
            }
        }
    }
    eprintln!(
        "the cut road ran {segments_between} decode rows of another seat between its segments"
    );
    assert!(
        cut_passes_in_a_row >= 2,
        "two cut passes in a row on one seat ({cut_passes_in_a_row})"
    );
    eprintln!(
        "{cut_passes_in_a_row} cut passes in a row on one seat, each swapping the two captures"
    );
    let mut held = [
        engine.drafter_capture_buffers().0,
        engine.drafter_capture_buffers().1,
    ];
    held.sort_unstable();
    let mut first = [Some(live), Some(spare)];
    first.sort_unstable();
    assert_eq!(
        held, first,
        "the attach's two captures are the only two, after every road"
    );
    let roads = [
        ("passes", passes),
        ("wide", wide),
        ("packed", packed),
        ("cut", cut),
    ];
    let reference = engine
        .dflash_context_bytes(device, passes)
        .expect("the first road's context");
    let draft = |engine: &mut HybridEngine, seats: &[usize]| {
        let requests: Vec<_> = seats
            .iter()
            .map(|&seat| DflashRequest { seat, anchor })
            .collect();
        engine
            .dflash_draft(device, &arena, &requests, DRAFTED)
            .expect("a draft")
    };
    let first_draft = draft(&mut engine, &[passes]);
    assert_eq!(first_draft[0].len(), DRAFTED, "a whole draft");
    for (road, seat) in roads {
        assert!(
            engine.dflash_context_bytes(device, seat).as_ref() == Some(&reference),
            "{road}: the drafter context is the first road's"
        );
        assert_eq!(
            draft(&mut engine, &[seat]),
            first_draft,
            "{road}: its draft alone"
        );
    }
    let together = draft(&mut engine, &roads.map(|(_, seat)| seat));
    assert!(
        together
            .iter()
            .all(|proposals| *proposals == first_draft[0]),
        "four seats drafting in one call draft alone's: {together:?}"
    );
    let matched = first_draft[0]
        .iter()
        .zip(&code[2_601..])
        .take_while(|(drafted, written)| drafted == written)
        .count();
    eprintln!(
        "every road's context and draft is the first's: {:?} ({:?} written; {matched} of the text's next tokens \
         proposed, a diagnostic)",
        tokenizer.decode(&first_draft[0]),
        tokenizer.decode(&code[2_601..2_601 + DRAFTED]),
    );
    // three plain steps against a verify of eight kept at three
    for (offset, token) in continued.iter().take(3).enumerate() {
        plain_step(
            device,
            &arena,
            &mut engine,
            &mut side,
            (passes, prompt.len() + offset, *token),
        );
    }
    let verify_keys = keys(wide, prompt.len(), continued);
    let rows = side
        .stage_verify(&verify_keys)
        .expect("the verify's side rows");
    engine.stage_side_rows(rows).expect("staged");
    engine
        .verify_batch(
            device,
            &arena,
            &[(wide, prompt.len(), continued)],
            &vec![Pick::Logits; continued.len()],
        )
        .expect("a verify pass");
    engine.commit_verified(device, wide, 3).expect("the commit");
    side.commit_kept(wide as u32, 3);
    assert!(
        engine.dflash_context_bytes(device, wide) == engine.dflash_context_bytes(device, passes),
        "a verify kept at three leaves three plain steps' context"
    );
    let next = |engine: &mut HybridEngine, seat: usize| {
        engine
            .dflash_draft(
                device,
                &arena,
                &[DflashRequest {
                    seat,
                    anchor: continued[3],
                }],
                DRAFTED,
            )
            .expect("a draft")
    };
    assert_eq!(
        next(&mut engine, wide),
        next(&mut engine, passes),
        "the draft after a verify kept at three is three plain steps'"
    );
    // **held plain, then drafting** (the shared idle rule): `wide` takes HELD plain steps asking nothing, its follows
    // waiting in the stash; `passes` takes the same steps asking a draft at every one (the host's ask,
    // `dflash_draft_one`), so it is followed every step. Both stand at the same position with the same context.
    const HELD: usize = 20;
    let from = prompt.len() + 3;
    let held: &[u32] = &code[2_604..2_604 + HELD + 1];
    for (offset, token) in held.iter().take(HELD).enumerate() {
        plain_step(
            device,
            &arena,
            &mut engine,
            &mut side,
            (wide, from + offset, *token),
        );
    }
    for (offset, token) in held.iter().take(HELD).enumerate() {
        plain_step(
            device,
            &arena,
            &mut engine,
            &mut side,
            (passes, from + offset, *token),
        );
        engine
            .dflash_draft_one(device, &arena, passes, held[offset + 1], DRAFTED)
            .expect("a draft asked at every step");
    }
    assert!(
        engine.dflash_context_bytes(device, wide) == engine.dflash_context_bytes(device, passes),
        "a seat held plain {HELD} steps holds the context of one followed every step"
    );
    let ask = |engine: &mut HybridEngine, seat: usize| {
        engine
            .dflash_draft(
                device,
                &arena,
                &[DflashRequest {
                    seat,
                    anchor: held[HELD],
                }],
                DRAFTED,
            )
            .expect("a draft")
    };
    assert_eq!(
        ask(&mut engine, wide),
        ask(&mut engine, passes),
        "a seat held plain {HELD} steps drafts what one followed every step drafts"
    );
    eprintln!(
        "a seat held plain {HELD} steps, then drafting: the context and draft of one followed every step"
    );
    // **let go past its idle passes**: `packed` held plain DRAFTER_IDLE_PASSES decode steps holds no context and no ring,
    // so a pass of it alone captures nothing, and a draft asked of it is refused
    let idle = tenta_pool_runtime::draft_contexts::DRAFTER_IDLE_PASSES as usize;
    for offset in 0..idle {
        plain_step(
            device,
            &arena,
            &mut engine,
            &mut side,
            (packed, prompt.len() + offset, code[2_600 + offset]),
        );
    }
    let (ring, _, context) = engine.dflash_ring_of(packed);
    assert_eq!(
        (ring, context),
        (None, None),
        "a seat held plain {idle} decode steps is let go"
    );
    assert!(
        engine
            .dflash_draft(
                device,
                &arena,
                &[DflashRequest {
                    seat: packed,
                    anchor: code[2_600 + idle],
                }],
                DRAFTED,
            )
            .is_err(),
        "a seat let go drafts nothing"
    );
}

/// **Diagnostic, no bar: what the attached DFlash 2 drafter costs an eight-row plain decode pass of Qwen4-35B-A3B**, split
/// into the taps the pass captures and the follow that projects them into the rings (TF-P02-140, the 0.6 % eight served
/// clients pay with every seat held plain). Eight seats of 600-token prompts step together in blocks of 32 passes, each
/// block one of: the drafter's whole work, the taps captured with no follow run, nothing captured; the three rotated
/// six times so the load history is shared, every seat asking at every pass (so none is let go). Then the seats ask
/// nothing: past `DRAFTER_IDLE_PASSES` passes every one is let go, and 64 passes more are timed. Times are each
/// `step_batch` call's wall time (rested; a diagnostic).
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib diagnostic_qwen4_35b_a3b_dflash_plain_pass_cost -- --ignored --nocapture`
#[test]
#[ignore = "diagnostic: opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release and its DFlash 2 drafter"]
fn diagnostic_qwen4_35b_a3b_dflash_plain_pass_cost() {
    use crate::hybrid::{DflashCost, DflashDrive as _};
    const SEATS: usize = 8;
    const BLOCK: usize = 32;
    const ROUNDS: usize = 6;
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    let entry = tenta_serving::dflash::drafter_by_id(
        tenta_serving::dflash::CATALOGUE,
        tenta_serving::dflash::SERVING_QWEN4_DFLASH,
    )
    .expect("the entry");
    let drafter = std::path::PathBuf::from(tenta_test_models::path(&format!(
        "drafter-cache/{}",
        entry.id
    )));
    if !directory.is_dir() || !drafter.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: the release or its drafter is not under the test-models directory\n"
        );
        return;
    }
    let image = tenta_serving::dflash::load_pinned(entry, &drafter, 8).expect("the drafter");
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let code = tokenizer.encode(&code_text(CODE_CHARACTERS));
    let landed = land(device, &directory);
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    let mut engine = verify_engine(device, &landed, &arena, SEATS, Some(2_048));
    engine
        .attach_dflash_image(
            device,
            crate::hybrid::DflashImage::Bytes(&image.bytes),
            &image.shape,
            tenta_execution_artifact::DFlashEncoding::Q8_0,
        )
        .expect("the drafter attached");
    engine
        .keep_verify_partials(device)
        .expect("the verify partials kept");
    let mut side =
        tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
            .expect("the side rows");
    let mut seats = Vec::new();
    for index in 0..SEATS {
        let seat = engine
            .acquire(device)
            .expect("acquired")
            .expect("a free seat");
        engine.reserve(device, seat, 2_048).expect("the promise");
        write_prompt(
            device,
            &arena,
            &mut engine,
            &mut side,
            seat,
            &code[index * 600..index * 600 + 600],
        );
        seats.push(seat);
    }
    let mut at = 600_usize;
    let modes = [
        DflashCost::Whole,
        DflashCost::CaptureOnly,
        DflashCost::Nothing,
    ];
    let mut times: [Vec<f64>; 3] = Default::default();
    for round in 0..ROUNDS {
        for turn in 0..modes.len() {
            let which = (round + turn) % modes.len();
            engine.drafter_cost(modes[which]);
            for pass in 0..BLOCK {
                let steps: Vec<(usize, usize, u32)> = seats
                    .iter()
                    .enumerate()
                    .map(|(index, &seat)| (seat, at, code[5_000 + index * 997 + at]))
                    .collect();
                let keys: Vec<_> = steps
                    .iter()
                    .map(|&(seat, at, token)| key(seat, token, at))
                    .collect();
                let histories = staged(&mut side, &mut engine, &keys);
                // every seat asks, as a seat that drafts would: none is let go by the idle rule
                for &seat in &seats {
                    engine.drafter_note_asked(seat);
                }
                let started = std::time::Instant::now();
                engine
                    .step_batch(device, &arena, &steps, &[Pick::Greedy; SEATS])
                    .expect("a decode pass");
                let seconds = started.elapsed().as_secs_f64();
                side.commit(histories);
                // the first passes of a block carry the mode before it (a flush planned there)
                if pass >= 2 {
                    times[which].push(seconds);
                }
                at += 1;
            }
            // the drafter's book after passes that captured nothing: each seat's context starts again where it stands
            engine.drafter_cost(DflashCost::Whole);
            engine.drafter_flush(device);
            if modes[which] == DflashCost::Nothing {
                for &seat in &seats {
                    engine.drafter_restart_at(seat, at);
                }
            }
        }
    }
    // **held plain**: no seat asks; past the idle passes every seat is let go and a pass captures and follows nothing
    engine.drafter_cost(DflashCost::Whole);
    let idle = tenta_pool_runtime::draft_contexts::DRAFTER_IDLE_PASSES as usize;
    let mut let_go = Vec::new();
    for pass in 0..idle + 2 + BLOCK * 2 {
        let steps: Vec<(usize, usize, u32)> = seats
            .iter()
            .enumerate()
            .map(|(index, &seat)| (seat, at, code[5_000 + index * 997 + at]))
            .collect();
        let keys: Vec<_> = steps
            .iter()
            .map(|&(seat, at, token)| key(seat, token, at))
            .collect();
        let histories = staged(&mut side, &mut engine, &keys);
        let started = std::time::Instant::now();
        engine
            .step_batch(device, &arena, &steps, &[Pick::Greedy; SEATS])
            .expect("a decode pass");
        let seconds = started.elapsed().as_secs_f64();
        side.commit(histories);
        if pass >= idle + 2 {
            let_go.push(seconds);
        }
        at += 1;
    }
    assert!(
        seats
            .iter()
            .all(|&seat| engine.dflash_ring_of(seat).2.is_none()),
        "every seat held plain is let go"
    );
    let summary = |values: &[f64]| {
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        (
            sorted[sorted.len() / 2] * 1e3,
            values.iter().sum::<f64>() / values.len() as f64 * 1e3,
        )
    };
    let (whole, capture, nothing) = (summary(&times[0]), summary(&times[1]), summary(&times[2]));
    let released = summary(&let_go);
    eprintln!(
        "eight seats let go after {idle} plain passes, ms (median, mean): {:.3} {:.3} (a later position than the blocks)",
        released.0, released.1
    );
    eprintln!(
        "eight-row plain pass, ms (median, mean): whole {:.3} {:.3}; taps only {:.3} {:.3}; nothing {:.3} {:.3}",
        whole.0, whole.1, capture.0, capture.1, nothing.0, nothing.1
    );
    eprintln!(
        "diagnostic split of the drafter's cost a pass (means): capture {:.3} ms ({:.2} %), follow {:.3} ms ({:.2} %)",
        capture.1 - nothing.1,
        (capture.1 - nothing.1) / nothing.1 * 100.0,
        whole.1 - capture.1,
        (whole.1 - capture.1) / nothing.1 * 100.0
    );
}

/// **The Stream program's DFlash taps of the target's own greedy text, as the reference reads them** (diagnostic,
/// TF-P02-140): each served prompt of `qwen4-chat-prompts.txt` (under the test-models directory) answered greedily for
/// `GENERATED` tokens, then the prompt and the answer written again in passes of 512 with RadixArk's drafter attached,
/// each pass's capture read back: the five taps of every fed position, written as the reference's `DTAP` dump
/// (`qwen4-35b-a3b/dflash2-taps-apple-<name>.bin`; read `(id + 1, 0)`, `tenta-reference`'s
/// `the_qwen4_drafter_accepts_apples_taps` reads them).
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib diagnostic_qwen4_35b_a3b_dflash_tap_dump -- --ignored --nocapture`
#[test]
#[ignore = "diagnostic: opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release and its DFlash 2 drafter"]
fn diagnostic_qwen4_35b_a3b_dflash_tap_dump() {
    use crate::hybrid::DflashDrive as _;
    const GENERATED: usize = 320;
    const HIDDEN: usize = 2_048;
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    let entry = tenta_serving::dflash::drafter_by_id(
        tenta_serving::dflash::CATALOGUE,
        tenta_serving::dflash::SERVING_QWEN4_DFLASH,
    )
    .expect("the entry");
    let drafter = std::path::PathBuf::from(tenta_test_models::path(&format!(
        "drafter-cache/{}",
        entry.id
    )));
    let Ok(prompts) = std::fs::read_to_string(tenta_test_models::path("qwen4-chat-prompts.txt"))
    else {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: qwen4-chat-prompts.txt is not under the test-models directory\n"
        );
        return;
    };
    if !directory.is_dir() || !drafter.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: the release or its drafter is not under the test-models directory\n"
        );
        return;
    }
    let image = tenta_serving::dflash::load_pinned(entry, &drafter, 8).expect("the drafter");
    let taps: Vec<u32> = image.shape.target_layers.to_vec();
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let landed = land(device, &directory);
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    let chunk = crate::placement::METAL_PROMPT_PASS as usize;
    for line in prompts.lines().filter(|line| !line.is_empty()) {
        let mut words = line.split(' ');
        let name = words.next().expect("a name");
        let prompt: Vec<u32> = words.map(|word| word.parse().expect("an id")).collect();
        if prompt.len() + GENERATED + 64 > DRAFT_WINDOW {
            continue;
        }
        let mut engine = verify_engine(device, &landed, &arena, 2, Some(4_096));
        engine
            .attach_dflash_image(
                device,
                crate::hybrid::DflashImage::Bytes(&image.bytes),
                &image.shape,
                tenta_execution_artifact::DFlashEncoding::Q8_0,
            )
            .expect("the drafter attached");
        let mut side =
            tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
                .expect("the side rows");
        // the target's greedy answer
        let seat = engine
            .acquire(device)
            .expect("acquired")
            .expect("a free seat");
        engine
            .reserve(device, seat, prompt.len() + GENERATED + 64)
            .expect("the promise");
        write_prompt(
            device,
            &arena,
            &mut engine,
            &mut side,
            seat,
            &prompt[..prompt.len() - 1],
        );
        let mut tokens = prompt.clone();
        for _ in 0..GENERATED {
            let at = tokens.len() - 1;
            let bits = plain_step(
                device,
                &arena,
                &mut engine,
                &mut side,
                (seat, at, tokens[at]),
            );
            let row: Vec<f32> = bits.iter().map(|bits| f32::from_bits(*bits)).collect();
            tokens.push(argmax(&row) as u32);
        }
        // the whole text again in passes of 512, every pass's capture read: `count` rows a tap
        let again = engine
            .acquire(device)
            .expect("acquired")
            .expect("a free seat");
        engine
            .reserve(device, again, tokens.len() + 64)
            .expect("the promise");
        let fed = &tokens[..tokens.len() - 1];
        let mut reads = vec![Vec::<f32>::with_capacity(fed.len() * HIDDEN); taps.len()];
        let mut at = 0_usize;
        for pass in fed.chunks(chunk) {
            let keys: Vec<_> = pass
                .iter()
                .enumerate()
                .map(|(offset, token)| key(again, *token, at + offset))
                .collect();
            let histories = staged(&mut side, &mut engine, &keys);
            engine.set_prompt_rows(true);
            engine
                .step_from(device, &arena, again, at, pass, pass.len(), Pick::Logits)
                .expect("a prompt pass");
            engine.set_prompt_rows(false);
            side.commit(histories);
            let capture = engine.drafter_capture_values().expect("a capture");
            let count = pass.len();
            assert!(
                capture.len() >= taps.len() * count * HIDDEN,
                "the capture holds the pass"
            );
            for (tap, read) in reads.iter_mut().enumerate() {
                read.extend_from_slice(&capture[tap * count * HIDDEN..(tap + 1) * count * HIDDEN]);
            }
            at += count;
        }
        let mut dump: Vec<u32> = vec![
            0x5041_5444,
            tokens.len() as u32,
            prompt.len() as u32,
            taps.len() as u32,
        ];
        dump.extend(&tokens);
        for (tap, read) in taps.iter().zip(&reads) {
            dump.extend([tap + 1, 0]);
            dump.extend(read.iter().map(|value| value.to_bits()));
        }
        let path = tenta_test_models::path(&format!("qwen4-35b-a3b/dflash2-taps-apple-{name}.bin"));
        if let Some(parent) = std::path::Path::new(path).parent() {
            std::fs::create_dir_all(parent).expect("the dump's directory");
        }
        let bytes: Vec<u8> = dump.iter().flat_map(|word| word.to_le_bytes()).collect();
        std::fs::write(path, bytes).expect("the dump");
        eprintln!(
            "{name}: {} tokens ({} the prompt's) dumped to {path}; the answer {:?}",
            tokens.len(),
            prompt.len(),
            tokenizer.decode(&tokens[prompt.len()..prompt.len() + 40])
        );
    }
}

/// **What Qwen4-35B-A3B's DFlash 2 drafter would have accepted on the target's own tokens** (diagnostic, TF-P02-140): the
/// served prompts (chat-templated token ids, `qwen4-chat-prompts.txt` under the test-models directory, one line a prompt:
/// its name, then its ids) written in passes of 512 (`wide`: `step_wide` at 4,096 rows), then `GENERATED` greedy plain
/// steps of the target, a draft of `DRAFTED` asked before each, so the drafter follows every step. Each draft is scored
/// against the target's own next tokens (teacher forcing: the drafter's quality alone, no verify, no gate), printed as the
/// mean accepted prefix and the tokens a round would commit.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib diagnostic_qwen4_35b_a3b_dflash_teacher_forced -- --ignored --nocapture`
#[test]
#[ignore = "diagnostic: opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release and its DFlash 2 drafter"]
fn diagnostic_qwen4_35b_a3b_dflash_teacher_forced() {
    use crate::hybrid::DflashDrive as _;
    const DRAFTED: usize = 15;
    const GENERATED: usize = 64;
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    let entry = tenta_serving::dflash::drafter_by_id(
        tenta_serving::dflash::CATALOGUE,
        tenta_serving::dflash::SERVING_QWEN4_DFLASH,
    )
    .expect("the entry");
    let drafter = std::path::PathBuf::from(tenta_test_models::path(&format!(
        "drafter-cache/{}",
        entry.id
    )));
    let Ok(prompts) = std::fs::read_to_string(tenta_test_models::path("qwen4-chat-prompts.txt"))
    else {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: qwen4-chat-prompts.txt is not under the test-models directory\n"
        );
        return;
    };
    if !directory.is_dir() || !drafter.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: the release or its drafter is not under the test-models directory\n"
        );
        return;
    }
    let image = tenta_serving::dflash::load_pinned(entry, &drafter, 8).expect("the drafter");
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let landed = land(device, &directory);
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    let chunk = crate::placement::METAL_PROMPT_PASS as usize;
    for line in prompts.lines().filter(|line| !line.is_empty()) {
        let mut words = line.split(' ');
        let name = words.next().expect("a name");
        let prompt: Vec<u32> = words.map(|word| word.parse().expect("an id")).collect();
        if prompt.len() + GENERATED + 64 > DRAFT_WINDOW {
            continue;
        }
        for wide in [false, true] {
            let mut engine = verify_engine(device, &landed, &arena, 1, Some(4_096));
            engine
                .attach_dflash_image(
                    device,
                    crate::hybrid::DflashImage::Bytes(&image.bytes),
                    &image.shape,
                    tenta_execution_artifact::DFlashEncoding::Q8_0,
                )
                .expect("the drafter attached");
            let mut side = tenta_serving::side_rows::side_rows_of_document(
                &landed.document,
                landed.files.clone(),
            )
            .expect("the side rows");
            let seat = engine
                .acquire(device)
                .expect("acquired")
                .expect("a free seat");
            engine
                .reserve(device, seat, prompt.len() + GENERATED + 64)
                .expect("the promise");
            let head = &prompt[..prompt.len() - 1];
            if wide {
                let keys: Vec<_> = head
                    .iter()
                    .enumerate()
                    .map(|(offset, token)| key(seat, *token, offset))
                    .collect();
                let histories = staged(&mut side, &mut engine, &keys);
                engine.set_prompt_rows(true);
                engine
                    .step_wide(device, &arena, seat, 0, head, chunk, Pick::Logits)
                    .expect("a wide prompt");
                engine.set_prompt_rows(false);
                side.commit(histories);
            } else {
                write_prompt(device, &arena, &mut engine, &mut side, seat, head);
            }
            if !wide {
                // **the taps of the prompt's last fed position** (`head`'s last row): the last pass's capture, `count`
                // rows a tap, row `count - 1`
                let count = (head.len() - 1) % chunk + 1;
                let capture = engine.drafter_capture_values().expect("a capture");
                let hidden = 2_048;
                for tap in 0..5 {
                    let at = (tap * count + count - 1) * hidden;
                    let row = &capture[at..at + hidden];
                    let rms = (row
                        .iter()
                        .map(|v| f64::from(*v) * f64::from(*v))
                        .sum::<f64>()
                        / hidden as f64)
                        .sqrt();
                    eprintln!(
                        "{name}: tap {tap} at position {} rms {rms:.5} first {:?}",
                        head.len() - 1,
                        &row[..8]
                    );
                }
            }
            let mut token = prompt[prompt.len() - 1];
            let mut drafts = Vec::new();
            let mut generated = Vec::new();
            for at in (head.len()..).take(GENERATED) {
                let draft = engine
                    .dflash_draft_one(device, &arena, seat, token, DRAFTED)
                    .expect("a draft");
                let bits = plain_step(device, &arena, &mut engine, &mut side, (seat, at, token));
                let row: Vec<f32> = bits.iter().map(|bits| f32::from_bits(*bits)).collect();
                token = argmax(&row) as u32;
                drafts.push(draft);
                generated.push(token);
            }
            // a draft asked before step `i` proposes the tokens after the anchor: `generated[i..]`
            let accepted: Vec<usize> = drafts
                .iter()
                .enumerate()
                .map(|(index, draft)| {
                    draft
                        .iter()
                        .zip(&generated[index..])
                        .take_while(|(drafted, written)| drafted == written)
                        .count()
                })
                .collect();
            let mean = accepted.iter().sum::<usize>() as f64 / accepted.len() as f64;
            eprintln!(
                "{name} ({} tokens, {}): accepted a draft {mean:.2} on the target's own tokens, {:?}; text {:?}; first draft {:?}",
                prompt.len(),
                if wide { "wide pass" } else { "passes of 512" },
                accepted,
                tokenizer.decode(&generated[..24]),
                tokenizer.decode(&drafts[0]),
            );
        }
    }
}

/// **Chained rounds feed the DFlash drafter as plain steps do, and plan with no wait and no allocation** (2026-12-15,
/// `HybridEngine::follow_drafter_chained`, its review's High and Medium). Three seats, the drafter attached before their
/// prompts:
/// - seat a (its prompt ending 40 positions short of the drafter's ring, so its context slides) asks a draft before
///   every step;
/// - seat b (600 positions) never asks, so the shared idle rule lets it go and gives its ring back at its 32nd idle pass;
/// - seat c's prompt (300 positions) is written at round [`JOIN`], once b is let go: it takes the ring b gave back, so no
///   spare ring is left (the pool is under one budget: it cuts one ring at the attach and the others as seats need
///   them), and asks before every step. Every round from there is mixed: a and c fed, b let go and ringless.
///
/// [`FEED_ROUNDS`] rounds run as plain steps on one engine and as chained rounds on another (the rounds behind reading
/// their picks on the device and waiting for their side rows, staged behind them once the round before is collected).
/// A round the chain refuses (the stash short of a round's rows and a short pass's, or a fed seat not standing where
/// planning takes nothing) ends the chain and runs as a plain step, and the chain starts again after it.
///
/// Held: every pick of every seat is the plain road's; at least one chained round is refused for the stash and seat a's
/// ring slides; across every chained enqueue the rings cut, their bytes, the stash's bytes and the target's cache bytes
/// are unchanged (planning makes nothing, though b holds no ring and none is spare); at the end seats a's and c's
/// drafter contexts are byte for byte the plain road's, a's next draft the same, and b holds no ring on either road.
///
/// Mutations: no follow after a chained enqueue (a's context), or rings made for the round's seats during chained
/// planning (`dflash_make_rings_for` with no wait: a ring cut for b, the footprint) fail it.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib qwen4_35b_a3b_chained_rounds_feed_the_drafter -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release and its DFlash drafter"]
#[allow(clippy::too_many_lines)]
fn qwen4_35b_a3b_chained_rounds_feed_the_drafter() {
    use crate::hybrid::DflashDrive as _;
    const DRAFTED: usize = 15;
    const FEED_ROUNDS: usize = 240;
    const JOIN: usize = 40;
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    let entry = tenta_serving::dflash::drafter_by_id(
        tenta_serving::dflash::CATALOGUE,
        tenta_serving::dflash::SERVING_QWEN4_DFLASH,
    )
    .expect("the entry");
    let drafter = std::path::PathBuf::from(tenta_test_models::path(&format!(
        "drafter-cache/{}",
        entry.id
    )));
    if !directory.is_dir() || !drafter.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: the release or its drafter is not under the test-models directory\n"
        );
        return;
    }
    let image = tenta_serving::dflash::load_pinned(entry, &drafter, 8).expect("the drafter");
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let code = tokenizer.encode(&code_text(CODE_CHARACTERS));
    let landed = land(device, &directory);
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    let attach = |device: &MetalDevice| {
        // seats wider than the drafter's ring, so a context slides; under one budget, so the drafter cuts one ring at
        // its attach and the others as seats need them
        let mut engine = verify_engine_of(
            device,
            &landed,
            &arena,
            (3, 2 * DRAFT_WINDOW, Some(12 << 30)),
            Some(4_096),
        );
        engine
            .attach_dflash_image(
                device,
                crate::hybrid::DflashImage::Bytes(&image.bytes),
                &image.shape,
                tenta_execution_artifact::DFlashEncoding::Q8_0,
            )
            .expect("the drafter attached");
        engine
    };
    let ring = attach(device).dflash_ring_window(0).0;
    assert_eq!(
        attach(device).dflash_footprint().0,
        1,
        "one ring cut at the attach"
    );
    assert!(
        ring > 64 && ring + FEED_ROUNDS < 2 * DRAFT_WINDOW,
        "a ring of {ring} positions"
    );
    let prompts: [&[u32]; 3] = [
        &code[..ring - 40],
        &code[10_000..10_600],
        &code[20_000..20_300],
    ];
    // seat s's position at `round` (c's from its join), and the seats a round steps
    let joined = |s: usize| if s == 2 { JOIN } else { 0 };
    let position = |s: usize, round: usize| prompts[s].len() - 1 + round - joined(s);
    let active = |round: usize| -> Vec<usize> { (0..3).filter(|&s| round >= joined(s)).collect() };
    let asking = [true, false, true];
    let admit = |engine: &mut HybridEngine,
                 side: &mut tenta_pool_runtime::side_rows::NgramSideRows,
                 seats: &mut Vec<usize>,
                 s: usize| {
        let seat = engine
            .acquire(device)
            .expect("acquired")
            .expect("a free seat");
        engine
            .reserve(device, seat, prompts[s].len() + FEED_ROUNDS + 64)
            .expect("the promise");
        write_prompt(
            device,
            &arena,
            engine,
            side,
            seat,
            &prompts[s][..prompts[s].len() - 1],
        );
        seats.push(seat);
    };
    let start = |device: &MetalDevice| {
        let mut engine = attach(device);
        let mut side =
            tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
                .expect("the side rows");
        let mut seats = Vec::new();
        for s in 0..2 {
            admit(&mut engine, &mut side, &mut seats, s);
        }
        (engine, side, seats)
    };
    let ask = |engine: &mut HybridEngine, seats: &[usize], round: usize| {
        for s in active(round) {
            if asking[s] {
                engine.drafter_note_asked(seats[s]);
            }
        }
    };
    let plain_round = |engine: &mut HybridEngine,
                       side: &mut tenta_pool_runtime::side_rows::NgramSideRows,
                       seats: &[usize],
                       round: usize,
                       tokens: &[u32]|
     -> Vec<[u32; 4]> {
        ask(engine, seats, round);
        let here = active(round);
        let keys: Vec<_> = here
            .iter()
            .map(|&s| key(seats[s], tokens[s], position(s, round)))
            .collect();
        let step: Vec<_> = here
            .iter()
            .map(|&s| (seats[s], position(s, round), tokens[s]))
            .collect();
        let histories = staged(side, engine, &keys);
        let answer = engine
            .step_batch(device, &arena, &step, &vec![Pick::Greedy; here.len()])
            .expect("a plain step");
        side.commit(histories);
        answer.picks.iter().map(record_words).collect()
    };
    let take = |tokens: &mut Vec<u32>, round: usize, records: &[[u32; 4]]| {
        for (&s, record) in active(round).iter().zip(records) {
            tokens[s] = record[0];
        }
    };
    let tokens0: Vec<u32> = prompts
        .iter()
        .map(|prompt| prompt[prompt.len() - 1])
        .collect();
    // the plain road
    let (mut engine, mut side, mut seats) = start(device);
    let mut plain: Vec<Vec<[u32; 4]>> = Vec::new();
    let mut tokens = tokens0.clone();
    for round in 0..FEED_ROUNDS {
        if round == JOIN {
            assert_eq!(
                engine.dflash_ring_of(seats[1]).0,
                None,
                "b gave its ring back"
            );
            admit(&mut engine, &mut side, &mut seats, 2);
        }
        let records = plain_round(&mut engine, &mut side, &seats, round, &tokens);
        take(&mut tokens, round, &records);
        plain.push(records);
    }
    let plain_contexts: Vec<Vec<u8>> = [0, 2]
        .iter()
        .map(|&s| {
            engine
                .dflash_context_bytes(device, seats[s])
                .expect("a fed seat's context on the plain road")
        })
        .collect();
    let plain_draft = engine
        .dflash_draft_one(device, &arena, seats[0], tokens[0], DRAFTED)
        .expect("a draft after plain steps");
    assert_eq!(engine.dflash_ring_of(seats[1]).0, None, "b holds no ring");
    drop(engine);
    // the chained road
    let (mut engine, mut side, mut seats) = start(device);
    let footprint = |engine: &HybridEngine| (engine.dflash_footprint(), engine.cache_bytes());
    let mut chained: Vec<Vec<[u32; 4]>> = Vec::new();
    let (mut enqueued, mut refused, mut slid, mut mixed) = (0_usize, 0_usize, false, 0_usize);
    let mut tokens = tokens0.clone();
    let mut live: Option<crate::engine::ChainPass> = None;
    let mut round = 0_usize;
    while round < FEED_ROUNDS {
        if round == JOIN {
            // a prompt is written outside a chain
            if let Some(previous) = live.take() {
                let (records, _) = engine.complete_chained(previous).expect("a round");
                take(&mut tokens, round - 1, &records);
                chained.push(records);
            }
            engine.chains_completed();
            admit(&mut engine, &mut side, &mut seats, 2);
        }
        let here = active(round);
        ask(&mut engine, &seats, round);
        let before = footprint(&engine);
        let attempt = if live.is_none() {
            let keys: Vec<_> = here
                .iter()
                .map(|&s| key(seats[s], tokens[s], position(s, round)))
                .collect();
            let given: Vec<_> = here
                .iter()
                .map(|&s| (seats[s], position(s, round), tokens[s], None))
                .collect();
            // its rows staged before it; a round the chain refuses leaves them uncommitted, its plain step stages them
            // again
            let histories = staged(&mut side, &mut engine, &keys);
            engine
                .enqueue_chained(device, &arena, &given, round % 2)
                .map(|pass| (pass, Some(histories)))
        } else {
            let behind: Vec<_> = here
                .iter()
                .enumerate()
                .map(|(row, &s)| (seats[s], position(s, round), 0_u32, Some(row)))
                .collect();
            engine
                .enqueue_chained(device, &arena, &behind, round % 2)
                .map(|pass| (pass, None))
        };
        match attempt {
            Ok((next, given)) => {
                assert_eq!(
                    footprint(&engine),
                    before,
                    "round {round}: a chained enqueue makes no ring, stash or cache"
                );
                enqueued += 1;
                if round >= JOIN {
                    mixed += 1;
                }
                if let Some(histories) = given {
                    side.commit(histories);
                }
                if let Some(previous) = live.take() {
                    let (records, _) = engine.complete_chained(previous).expect("a round");
                    take(&mut tokens, round - 1, &records);
                    chained.push(records);
                    let keys: Vec<_> = here
                        .iter()
                        .map(|&s| Some(key(seats[s], tokens[s], position(s, round))))
                        .collect();
                    let plain_keys: Vec<_> = keys.iter().flatten().copied().collect();
                    let staged_rows = side.stage(&plain_keys).expect("the side rows");
                    engine
                        .stage_side_rows_behind(next.lane(), &keys, &staged_rows.rows)
                        .expect("the rows behind");
                    next.release_behind();
                    side.commit(staged_rows.histories);
                }
                live = Some(next);
            }
            Err(crate::refusal::AppleRefusal::ChainWaits(why)) => {
                assert_eq!(
                    footprint(&engine),
                    before,
                    "round {round}: a refusal makes nothing"
                );
                if why.contains("drafter follows") {
                    refused += 1;
                }
                // the chain ends here: its last round collected, then this round a plain step
                if let Some(previous) = live.take() {
                    let (records, _) = engine.complete_chained(previous).expect("a round");
                    take(&mut tokens, round - 1, &records);
                    chained.push(records);
                }
                engine.chains_completed();
                let records = plain_round(&mut engine, &mut side, &seats, round, &tokens);
                take(&mut tokens, round, &records);
                chained.push(records);
            }
            Err(refusal) => panic!("round {round}: {refusal:?}"),
        }
        slid |= engine.dflash_ring_window(seats[0]).1 > 0;
        round += 1;
    }
    if let Some(previous) = live.take() {
        let (records, _) = engine.complete_chained(previous).expect("the last round");
        take(&mut tokens, FEED_ROUNDS - 1, &records);
        chained.push(records);
    }
    engine.chains_completed();
    assert_eq!(chained.len(), FEED_ROUNDS);
    for (round, (chained, plain)) in chained.iter().zip(&plain).enumerate() {
        assert_eq!(
            chained, plain,
            "round {round}: the chained road's picks are the plain road's"
        );
    }
    assert!(enqueued > FEED_ROUNDS / 2, "{enqueued} chained rounds");
    assert!(mixed > 0, "chained rounds beside a ringless seat");
    assert!(refused > 0, "the stash ran short of a round at least once");
    assert!(slid, "seat a's ring slid");
    assert_eq!(engine.dflash_ring_of(seats[1]).0, None, "b holds no ring");
    for (&s, plain) in [0_usize, 2].iter().zip(&plain_contexts) {
        let context = engine
            .dflash_context_bytes(device, seats[s])
            .expect("a fed seat's context on the chained road");
        assert!(
            context == *plain,
            "seat {s}'s drafter context is the plain road's byte for byte"
        );
    }
    let chained_draft = engine
        .dflash_draft_one(device, &arena, seats[0], tokens[0], DRAFTED)
        .expect("a draft after chained rounds");
    assert!(!plain_draft.is_empty(), "the plain road drafts");
    assert_eq!(chained_draft, plain_draft, "the same draft");
    eprintln!(
        "{FEED_ROUNDS} rounds equal, {enqueued} chained ({mixed} beside ringless b), {refused} refused for the stash, \
         ring of {ring}; draft {:?}",
        tokenizer.decode(&plain_draft)
    );
}

/// The decode rounds of [`qwen4_35b_a3b_chained_rounds_are_the_plain_steps`].
const CHAINED_ROUNDS: usize = 12;

/// **An engine of the program for the chained-round test, its seats' prompts prefilled**: `seats` seats over the
/// prompts, the lone decode row's order where `lone`; answers the engine, its side rows, the seats, their positions and
/// the greedy pick of each prompt's last row.
fn prefilled_engine(
    device: &MetalDevice,
    landed: &Landed,
    arena: &ArenaView<'_>,
    prompts: &[&[u32]],
    window: usize,
    lone: bool,
) -> (
    HybridEngine,
    tenta_pool_runtime::side_rows::NgramSideRows,
    Vec<usize>,
    Vec<usize>,
    Vec<u32>,
) {
    let seats = prompts.len();
    let side =
        tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
            .expect("the side rows");
    let mut side = side;
    let mut engine = HybridEngine::new(
        device,
        &landed.metadata,
        &landed.constants,
        0,
        SeatPlan {
            seats,
            window,
            pool_blocks: seats * window / crate::placement::METAL_BLOCK_POSITIONS as usize,
            cache: CacheKind::Half,
            budget: None,
            account_cap: 0,
            owner: 0,
            recurrent_state_f32: SERVED_ROAD_BF16,
        },
        None,
    )
    .expect("the engine");
    engine.set_lone_decode_row(lone);
    engine.set_expert_operands(RATE_OPERANDS);
    engine
        .cut_pass_scratch(device, crate::placement::METAL_PROMPT_PASS)
        .expect("the cut");
    engine.touch_arena(device, arena).expect("the arena bound");
    let chunk = crate::placement::METAL_PROMPT_PASS as usize;
    let (mut held, mut tokens, mut seat_ids) = (Vec::new(), Vec::new(), Vec::new());
    for prompt in prompts {
        let seat = engine
            .acquire(device)
            .expect("acquired")
            .expect("a free seat");
        engine
            .reserve(device, seat, prompt.len() + 256)
            .expect("the promise");
        let mut at = 0_usize;
        let mut last = Vec::new();
        for pass in prompt.chunks(chunk) {
            let keys: Vec<_> = pass
                .iter()
                .enumerate()
                .map(|(offset, token)| key(seat, *token, at + offset))
                .collect();
            let histories = staged(&mut side, &mut engine, &keys);
            engine.set_prompt_rows(true);
            last = engine
                .step_from(device, arena, seat, at, pass, pass.len(), Pick::Logits)
                .expect("a prompt pass")
                .rows;
            engine.set_prompt_rows(false);
            side.commit(histories);
            at += pass.len();
        }
        seat_ids.push(seat);
        held.push(at);
        tokens.push(argmax(&last) as u32);
    }
    (engine, side, seat_ids, held, tokens)
}

/// A pick record as its four words.
fn record_words(pick: &tenta_device::plugin::repr::GreedyPickRepr) -> [u32; 4] {
    [pick.token, pick.candidates, pick.value, pick.reserved]
}

/// **Qwen4-35B-A3B's chained greedy rounds are its plain greedy steps** (ABI 44 group 41 and ABI 79 on the Stream
/// program, `hybrid::chained`). Eight seats of 600 to 1,230 code tokens each; for each of three ways (the served lone
/// decode row's order with one seat a round; the exact order with one seat a round, and with all eight in one round),
/// [`CHAINED_ROUNDS`] greedy steps run plain (`step_batch` picking on the device, the side rows staged before each step)
/// on one engine, and as chained rounds on another: the first round given its tokens (its rows staged before it), every
/// later one enqueued behind the round before it, reading its tokens from that round's picks on the device, and waiting
/// before the n-gram layer until its side rows, keyed by the picks just collected, are staged behind it
/// (`stage_side_rows_behind`, then the wait let go). Every pick record (token, candidates, value) of every seat and
/// round is the plain road's, and in the exact order a seat's records alone are its records in a round of eight. Last,
/// a round behind whose rows were never staged fails at its collect. Mutations: no `chain_tokens_u32` (a round steps
/// the token its lane held), or no wait before the n-gram layer (the pass reads the zeros its lane was given) fail it.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib qwen4_35b_a3b_chained_rounds_are_the_plain_steps -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
#[allow(clippy::too_many_lines)]
fn qwen4_35b_a3b_chained_rounds_are_the_plain_steps() {
    const SEATS: usize = 8;
    const WINDOW: usize = 2_048;
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    if !directory.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: {RELEASE} is not under the test-models directory\n"
        );
        return;
    }
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let code = tokenizer.encode(&code_text(CODE_CHARACTERS));
    let prompts: Vec<&[u32]> = (0..SEATS)
        .map(|seat| &code[2_000 * seat..2_000 * seat + 600 + 90 * seat])
        .collect();
    let landed = land(device, &directory);
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    // each way's records: `records[seat][round]`
    let mut exact: Vec<(&str, Vec<Vec<[u32; 4]>>)> = Vec::new();
    for (label, batch, lone) in [
        ("lone order, alone", 1_usize, true),
        ("exact order, alone", 1, false),
        ("exact order, eight", SEATS, false),
    ] {
        // the plain road
        let (mut engine, mut side, seats, held0, tokens0) =
            prefilled_engine(device, &landed, &arena, &prompts, WINDOW, lone);
        let mut plain = vec![Vec::new(); SEATS];
        for group in (0..SEATS).collect::<Vec<_>>().chunks(batch) {
            let (mut held, mut tokens) = (held0.clone(), tokens0.clone());
            for _ in 0..CHAINED_ROUNDS {
                let keys: Vec<_> = group
                    .iter()
                    .map(|&s| key(seats[s], tokens[s], held[s]))
                    .collect();
                let step: Vec<_> = group
                    .iter()
                    .map(|&s| (seats[s], held[s], tokens[s]))
                    .collect();
                let histories = staged(&mut side, &mut engine, &keys);
                let answer = engine
                    .step_batch(device, &arena, &step, &vec![Pick::Greedy; group.len()])
                    .expect("a plain step");
                side.commit(histories);
                assert_eq!(answer.picks.len(), group.len());
                for (pick, &s) in answer.picks.iter().zip(group) {
                    plain[s].push(record_words(pick));
                    tokens[s] = pick.token;
                    held[s] += 1;
                }
            }
        }
        drop(engine);
        // the chained road
        let (mut engine, mut side, seats, held0, tokens0) =
            prefilled_engine(device, &landed, &arena, &prompts, WINDOW, lone);
        let mut chained = vec![Vec::new(); SEATS];
        let mut behind_rounds = 0_usize;
        for group in (0..SEATS).collect::<Vec<_>>().chunks(batch) {
            let held = held0.clone();
            // the first round given its tokens, its rows staged before it
            let keys: Vec<_> = group
                .iter()
                .map(|&s| key(seats[s], tokens0[s], held[s]))
                .collect();
            let histories = staged(&mut side, &mut engine, &keys);
            let given: Vec<_> = group
                .iter()
                .map(|&s| (seats[s], held[s], tokens0[s], None))
                .collect();
            let mut live = engine
                .enqueue_chained(device, &arena, &given, 0)
                .expect("the first round");
            side.commit(histories);
            for round in 1..=CHAINED_ROUNDS {
                // the round after, behind the live one, reading its picks on the device
                let next = (round < CHAINED_ROUNDS).then(|| {
                    let after: Vec<_> = group
                        .iter()
                        .enumerate()
                        .map(|(row, &s)| (seats[s], held[s] + round, 0_u32, Some(row)))
                        .collect();
                    engine
                        .enqueue_chained(device, &arena, &after, round % 2)
                        .expect("a round behind")
                });
                let (records, _) = engine.complete_chained(live).expect("a round");
                assert_eq!(records.len(), group.len());
                for (record, &s) in records.iter().zip(group) {
                    chained[s].push(*record);
                }
                let Some(next) = next else {
                    break;
                };
                assert!(next.waits_behind(), "round {round} waits for its rows");
                // its rows, keyed by the picks just collected, staged behind it
                let keys: Vec<_> = group
                    .iter()
                    .zip(&records)
                    .map(|(&s, record)| Some(key(seats[s], record[0], held[s] + round)))
                    .collect();
                let plain_keys: Vec<_> = keys.iter().flatten().copied().collect();
                let staged_rows = side.stage(&plain_keys).expect("the side rows");
                engine
                    .stage_side_rows_behind(next.lane(), &keys, &staged_rows.rows)
                    .expect("the rows behind");
                next.release_behind();
                side.commit(staged_rows.histories);
                behind_rounds += 1;
                live = next;
            }
            engine.chains_completed();
        }
        for seat in 0..SEATS {
            for round in 0..CHAINED_ROUNDS {
                assert_eq!(
                    chained[seat][round], plain[seat][round],
                    "{label}: seat {seat}'s chained round {round} answers its plain step's pick"
                );
            }
        }
        eprintln!(
            "{label}: {} picks a road equal, {behind_rounds} rounds behind; seat 0's tokens {:?}",
            SEATS * CHAINED_ROUNDS,
            plain[0].iter().map(|record| record[0]).collect::<Vec<_>>()
        );
        // a round behind whose rows are never staged fails at its collect
        if batch == SEATS {
            let at: Vec<usize> = (0..SEATS).map(|s| held0[s] + CHAINED_ROUNDS).collect();
            let keys: Vec<_> = (0..SEATS)
                .map(|s| key(seats[s], chained[s][CHAINED_ROUNDS - 1][0], at[s]))
                .collect();
            let histories = staged(&mut side, &mut engine, &keys);
            let given: Vec<_> = (0..SEATS)
                .map(|s| (seats[s], at[s], chained[s][CHAINED_ROUNDS - 1][0], None))
                .collect();
            let live = engine
                .enqueue_chained(device, &arena, &given, 0)
                .expect("a given round");
            side.commit(histories);
            let after: Vec<_> = (0..SEATS)
                .map(|s| (seats[s], at[s] + 1, 0_u32, Some(s)))
                .collect();
            let unstaged = engine
                .enqueue_chained(device, &arena, &after, 1)
                .expect("a round behind");
            engine.complete_chained(live).expect("the given round");
            assert!(
                engine.complete_chained(unstaged).is_err(),
                "a round whose rows were never staged fails at its collect"
            );
            engine.chains_completed();
        }
        drop(engine);
        if !lone {
            exact.push((label, chained));
        }
    }
    let (_, alone) = &exact[0];
    let (_, eight) = &exact[1];
    for seat in 0..SEATS {
        assert_eq!(
            alone[seat], eight[seat],
            "seat {seat}'s chained records alone are its records in a round of eight"
        );
    }
}

/// **The groups of launches between two barriers of a Qwen4-35B-A3B pass, by its rows** (`--diagnostics apple-segments`,
/// diagnostic, never a gate): a lone decode step and a verify of two, four, six and eight rows, each kept whole, forty of each
/// behind a warm-up; a group is its own command buffer, so the sum is not a served time. Run it alone.
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
fn diagnostic_qwen4_35b_a3b_groups_by_rows() {
    passes_by_rows(true);
}

/// The same passes whole, each a served pass's command buffers: what the groups' sum is read against. Run it alone.
#[test]
#[ignore = "opens the Metal device and lands the 33 GB Qwen4-35B-A3B MLX release"]
fn diagnostic_qwen4_35b_a3b_passes_by_rows() {
    passes_by_rows(false);
}

fn passes_by_rows(segments: bool) {
    if crate::diagnostics::set(crate::diagnostics::AppleDiagnostics {
        segments,
        ..crate::diagnostics::AppleDiagnostics::default()
    })
    .is_err()
    {
        return;
    }
    let opened = open!();
    let device = &opened.device;
    let directory = std::path::PathBuf::from(tenta_test_models::path(RELEASE));
    let tokenizer = Tiktoken::read(&directory).expect("the release's tiktoken.model");
    let code = tokenizer.encode(&code_text(CODE_CHARACTERS));
    let landed = land(device, &directory);
    let arena = ArenaView {
        resident: &landed.arena,
        tail: None,
        stream: None,
    };
    let mut engine = verify_engine(device, &landed, &arena, 3, None);
    engine.set_lone_decode_row(true);
    let mut side =
        tenta_serving::side_rows::side_rows_of_document(&landed.document, landed.files.clone())
            .expect("the side rows");
    let seat = engine
        .acquire(device)
        .expect("acquired")
        .expect("a free seat");
    engine.reserve(device, seat, 3_000).expect("the promise");
    write_prompt(device, &arena, &mut engine, &mut side, seat, &code[..500]);
    let mut at = 500;
    for rows in [1_usize, 2, 4, 6, 8] {
        let mut spans = Vec::new();
        for turn in 0..48 {
            if turn == 8 {
                crate::device::segments_report();
                spans.clear();
            }
            let tokens = &code[at..at + rows];
            let begun = std::time::Instant::now();
            if rows == 1 {
                plain_step(
                    device,
                    &arena,
                    &mut engine,
                    &mut side,
                    (seat, at, tokens[0]),
                );
            } else {
                let keys: Vec<_> = (0..rows).map(|n| key(seat, tokens[n], at + n)).collect();
                let staged = side.stage_verify(&keys).expect("the side rows");
                engine.stage_side_rows(staged).expect("staged");
                engine
                    .verify_batch(
                        device,
                        &arena,
                        &[(seat, at, tokens)],
                        &vec![Pick::Greedy; rows],
                    )
                    .expect("a verify pass");
                engine
                    .commit_verified(device, seat, rows)
                    .expect("the commit");
                side.commit_kept(seat as u32, rows);
            }
            spans.push(begun.elapsed().as_secs_f64() * 1e3);
            at += rows;
        }
        eprintln!(
            "GROUPS rows {rows}: wall median {:.3} ms, groups {segments}",
            median(&spans)
        );
        crate::device::segments_report();
    }
}
