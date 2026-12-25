// =============================================================================
// File: gemma4_step.rs
// Description: Gemma 4 stepped by the dense engine on an NVIDIA card (sm_86, sm_89, sm_121a). E2B and, where its
//              file is present, E4B: logits against the CPU Gemma 4 oracle within twice the oracle's own drift on the
//              same rows and greedy tokens the oracle's outside that drift,
//              under the architecture's default and the single-precision attention accumulators; a row's bits alone and
//              in a batch of three, a prompt whole and in chunks of 16, the prefill skip on and off; each model's golden
//              digests on the architecture, a file a model. E2B alone: every row of prompts of 2,560 and 8,450 tokens the
//              same however its passes of up to 1,536 rows are cut; every model's rows of a 2,560-token prompt and its
//              pool's bytes the same under each prompt word of 1,024, 512 and 256; the word gather's share of a decode step; and a
//              sampled pick on the card (the soft-cap of ABI 71 included) the definition's draw of the step's row. A
//              tensor group over two cards (E2B and the 12B in sequence slices, the 31B), under the BF16 and the f32 wire: rows alone
//              and in batches of 2 to 32, a prompt whole and in chunks, its own golden digests, greedy tokens beside
//              one card's, and its logits under the f32 wire within one card's bound against the CPU oracle.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test gemma4_step -- --ignored --test-threads=1
// =============================================================================

#![cfg(any(target_os = "linux", windows))]

use std::io::{Read, Seek, SeekFrom};
use std::sync::{Arc, Mutex};
use tenta_backend_cpu::gemma4_oracle;
use tenta_backend_nvidia::dense::DenseEngine;
use tenta_backend_nvidia::driver::{Arg, Card, Driver};
use tenta_backend_nvidia::emitter::kernels::gemma4_head::{
    gemma4_q6_k_gather_f32, q6_k_interleave,
};
use tenta_backend_nvidia::emitter::kernels::kquant_gemm::gather_launch_config;
use tenta_backend_nvidia::emitter::kernels::paged_flash::AttentionAccumulate;
use tenta_backend_nvidia::engine::{EngineLimits, StepRow};
use tenta_backend_nvidia::kernel::Target;
use tenta_backend_nvidia::tp::{ExchangeWire, TensorGroup};
use tenta_execution_artifact::{BindingSchemaExpectation, ResidentMetadata};
use tenta_schedule::shared_kv::RowsRead;

#[path = "support/seat_history.rs"]
mod seat_history;

/// The model file under the test-models directory: E2B, every test's.
const MODEL: &str = "bench/gemma-4-E2B_q4_0-it.gguf";

/// E4B's file: two key/value heads a layer of either attention. The oracle and the seat-bit tests run it where present.
const MODEL_E4B: &str = "bench/gemma-4-E4B_q4_0-it.gguf";

/// The 12B's file: eight sliding key/value heads of 256 and one full of 512 (four full layers a pool row of 2,048), the
/// full layers' values read from their keys, no per-layer input.
const MODEL_12B: &str = "bench/gemma-4-12b-it-qat-q4_0.gguf";

/// The 31B's file: sixteen sliding key/value heads of 256 and four full of 512, a hidden width of 5,376, the full layers'
/// values read from their keys, no per-layer input.
const MODEL_31B: &str = "bench/gemma-4-31B_q4_0-it.gguf";

/// **NVIDIA's ModelOpt NVFP4 release of the 31B** (a safetensors directory read through the release door, ADR-0012
/// amendment of 2026-12-11): its feed-forward NVFP4 W4A4, its attention `BF16`; sm_121a's alone.
const MODEL_31B_NVFP4: &str = "hf/gemma-4-31B-it-NVFP4";

/// **The models the seat-bit tests and the goldens run**, each where its file is present (E2B always: its tests fail on its
/// absence).
const MODELS: [&str; 5] = [MODEL, MODEL_E4B, MODEL_12B, MODEL_31B, MODEL_31B_NVFP4];

/// **The models held to the CPU oracle's bound**: every Gemma 4 GGUF present, the 12B and the 31B since the oracle's exact
/// definition and NVIDIA's declared attention in half (ADR-0016 amendment of 2026-12-05, its note of 2026-12-06). The
/// NVFP4 release is not: the oracle runs no NVFP4 or `BF16` model (its products are held to `tenta_numerics::nvfp4` by
/// `tests/nvfp4_gemm_identity.rs`).
const ORACLE_MODELS: [&str; 4] = [MODEL, MODEL_E4B, MODEL_12B, MODEL_31B];

/// The seats and their blocks: each seat's lane its own run of `MAX_BLOCKS` blocks.
const SEATS: usize = 3;
const MAX_BLOCKS: usize = 40;

/// The longest prompt the tests feed in one pass: past the sliding window of 512, so the window cuts its rows.
const LONG_PROMPT: usize = 544;

/// **The cut test's prompts**: 2,560 tokens, and 8,450, past 8,192 positions, so the full layers' split attention walks
/// its records at 8K and beyond (several heads' and tiles' launches under the in-flight record bound).
const CUT_PROMPTS: [usize; 2] = [2_560, 8_450];

/// The widest pass the cut test runs: 1,536 rows, so a later pass of 1,024 starts off the 1,024 grid.
const CUT_PASS: usize = 1_536;

/// **The end-to-end bound of a row against the oracle's, as a factor of the oracle's own drift on that row** (the
/// coordinator's ruling of 2026-12-03, `evidence/TF-P02-104/nvidia-gemma4-oracle-drift-bound-20261203.md`; until then a
/// fixed 1.08e-1, twice the widest drift on random tokens, `evidence/TF-P02-104/gemma4-amd-oracle-drift-20261202.md`): a
/// row's largest absolute difference over that row's largest oracle magnitude, within twice the same measure of the
/// oracle (the exact `f32` product since 2026-12-05) against its twelve drift draws (`gemma4_oracle::model_logits_drawn`:
/// the norms' last-bit fault at three phases in the exact arithmetic, then at nine patterns in NVIDIA's declared one,
/// its integer products and its attention's query and weights once in half, `gemma4_oracle::DECLARED_ARITHMETIC`; ADR-0016
/// amendment of 2026-12-05 and its note of 2026-12-06). Every product, norm, gather and the head are the oracle's
/// bits on their own inputs; the split attention sums in a tree of tiles where the oracle sums in lanes, and a
/// difference in its output moves the next product's `Q8` activation codes across a rounding edge, as a norm's last bit
/// does in the oracle, so a row the oracle itself moves far may move the card as far.
const DRIFT_FACTOR: f32 = 2.0;

/// **The bound's open limits**, each keyed by the card's target and the model's shape as its metadata states it (layers,
/// hidden width, query heads; never a file's name or checksum): `(target, layers, hidden, query heads, ceiling, measured)`,
/// a row of that cell held to `ceiling` times the oracle's drift in place of [`DRIFT_FACTOR`] (ADR-0016 amendment of
/// 2026-12-05, its note of 2026-12-06).
///
/// - sm_89, the 12B's shape (48 layers, 3,840 wide, 16 query heads): prompt 0 row 1, the first decode after the 7-token
///   random prompt, measured 2.23 on the 4090 at 62bab2d32 (8.891e-2 of the row's largest magnitude against the oracle's
///   drift of 3.987e-2). The 4090's per-layer taps put every layer's output within 0.26 to 1.49 times the drift's envelope,
///   the final hidden row through an exact head at 1.56, and the card's head exactly NVIDIA's declared `Q8` blocks of 256
///   against the `Q6_K` codes, adding 2.672e-2 on that row in the layers' direction: twelve draws under-sample a declared
///   head's rounding on top of a layer drift of 1.5 times. Not the prompt pass. Ceiling 2.5, so a regression still fails.
/// - sm_86, the same shape: the same row on the single-accumulator road (`f32` attention, sm_89's default) reads the same
///   bits, 2.230 on the 3090 at 3941ea33c; every other row of that road at most 1.333, the half road's at most 1.253, no
///   greedy token differing outside the drift. Ceiling 2.5.
///
/// The follow-up that closes both: the oracle's draws take the declared head on the device's own final hidden row.
const OPEN_LIMITS: [(&str, usize, u32, u32, f32, f32); 2] = [
    ("sm89", 48, 3840, 16, 2.5, 2.23),
    ("sm86", 48, 3840, 16, 2.5, 2.23),
];

/// **The factor a row of `metadata`'s model on `target` is held to**: its open limit's ceiling ([`OPEN_LIMITS`]) where
/// the target and the model's shape name one, [`DRIFT_FACTOR`] elsewhere; and the measured ratio the limit carries.
fn bound_of(target: Target, metadata: &ResidentMetadata) -> (f32, Option<f32>) {
    let block = metadata.gemma4.as_ref().expect("the Gemma 4 block");
    OPEN_LIMITS
        .iter()
        .find(|(key, layers, hidden, heads, ..)| {
            *key == target.key()
                && *layers == block.layers.len()
                && *hidden == block.hidden
                && *heads == block.query_heads
        })
        .map_or((DRIFT_FACTOR, None), |&(.., ceiling, measured)| {
            (ceiling, Some(measured))
        })
}

/// **The real-text prompt of the ruling** (E2B's tokens of a short English sentence, the beginning of text first): the
/// oracle drifts 1.415e-1 on its prompt row by itself, where every other row checked drifts 1.1e-2 to 7.5e-2.
const TEXT_PROMPT: [u32; 8] = [2, 818, 5279, 529, 7001, 563, 236_764, 236_743];

/// **The image a load of a Gemma 4 file carries**: its resident metadata (the serving crate's, the `decode-v1` binding)
/// and its weights and constants spans, every source's bytes read from the file as stored.
struct Image {
    metadata: ResidentMetadata,
    weights: Vec<u8>,
    constants: Vec<u8>,
}

impl Image {
    /// The image of `model`: a GGUF file's records as stored, or a release directory's (read through the release door)
    /// written into their resident layouts as the producer writes them.
    fn read(model: &str) -> Self {
        use tenta_model_formats::{
            GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, GgufReadOutcome,
        };
        let path = tenta_test_models::path(model);
        let (document, release) = if std::path::Path::new(path).is_dir() {
            let (document, files) =
                tenta_model_formats::read_release(std::path::Path::new(path)).expect("the release");
            (document, Some(files))
        } else {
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
            (ready.document().clone(), None)
        };
        let schema = tenta_serving::ManifestProducer::decoder_binding_schema().expect("the schema");
        let binding = BindingSchemaExpectation {
            id: schema.id().as_str().to_owned(),
            version: schema.version().get(),
            hash: schema.canonical_hash().clone(),
        };
        let metadata = tenta_serving::gemma4_artifact::gemma4_resident(&document, &binding)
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
        let mut file = release
            .is_none()
            .then(|| std::fs::File::open(path).expect("the file"));
        for source in &metadata.sources {
            let mut bytes = vec![0_u8; source.source_byte_length as usize];
            match (&release, &mut file) {
                (Some(files), _) => files
                    .read_exact_at(&mut bytes, source.source_byte_offset)
                    .expect("the release's bytes"),
                (None, Some(file)) => {
                    file.seek(SeekFrom::Start(source.source_byte_offset))
                        .expect("seek");
                    file.read_exact(&mut bytes).expect("the source's bytes");
                }
                (None, None) => unreachable!("a file or a release"),
            }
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

    /// The image of `model`, read once for the tests that run it in a row: one image is held at a time (the 31B's file
    /// is 17.6 GB), the one held before dropped before the next is read.
    fn of(model: &'static str) -> Arc<Self> {
        static HELD: Mutex<Option<(&'static str, Arc<Image>)>> = Mutex::new(None);
        let mut held = HELD
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((name, image)) = held.as_ref()
            && *name == model
        {
            return Arc::clone(image);
        }
        *held = None;
        let image = Arc::new(Self::read(model));
        *held = Some((model, Arc::clone(&image)));
        image
    }

    fn engine(&self, card: &Arc<Card>, accumulate: Option<AttentionAccumulate>) -> DenseEngine {
        self.engine_with(
            card,
            EngineLimits {
                seats: SEATS,
                pool_blocks: SEATS * self.lanes() * MAX_BLOCKS,
                max_blocks: MAX_BLOCKS,
                max_rows: LONG_PROMPT,
                verify_lanes: 0,
                state_pages: 0,
                attention_accumulate: accumulate,
            },
            None,
        )
    }

    /// **The lanes the engine lays this model's pool out by** (`KvRows::lanes` over its shape): a seat holds a table region
    /// a lane, `seat * lanes + lane`, so a pool that gives every region its own blocks takes `lanes` runs a seat.
    fn lanes(&self) -> usize {
        tenta_pool_runtime::KvRows::of(&self.metadata.shape)
            .expect("the rows")
            .lanes()
            .lanes()
            .len()
    }

    /// The engine under `limits`, each region (a seat's lane, [`Self::lanes`]) its own run of `limits.max_blocks` blocks
    /// from entry 0 at origin 0: a sliding lane keeps every block it wrote, so it reads what a pool of one lane read. With
    /// `scratch_floor` its step buffers grow past that floor (the pass scratch's tails, mapped at the floor).
    fn engine_with(
        &self,
        card: &Arc<Card>,
        limits: EngineLimits,
        scratch_floor: Option<usize>,
    ) -> DenseEngine {
        self.engine_copied(card, limits, scratch_floor, 0)
    }

    /// [`Self::engine_with`] reading the load-time `Q8_0` copy of `copy`'s scope (plan role 26's bits, zero none).
    fn engine_copied(
        &self,
        card: &Arc<Card>,
        limits: EngineLimits,
        scratch_floor: Option<usize>,
        copy: u64,
    ) -> DenseEngine {
        self.engine_full(card, limits, scratch_floor, copy, (false, false))
    }

    fn engine_bf16(
        &self,
        card: &Arc<Card>,
        limits: EngineLimits,
        scratch_floor: Option<usize>,
        copy: u64,
    ) -> DenseEngine {
        self.engine_full(card, limits, scratch_floor, copy, (true, false))
    }

    /// **The served road of the NVFP4 31B on sm_121a over a pool of E4M3 codes** (ADR-0050 amendment of 2026-12-15): the
    /// BF16 activations and the head's load-time `Q8_0` copy, as [`Self::engine_bf16`] with `copy`, the pool's keys and
    /// values E4M3 codes.
    fn engine_codes(
        &self,
        card: &Arc<Card>,
        limits: EngineLimits,
        scratch_floor: Option<usize>,
        copy: u64,
    ) -> DenseEngine {
        self.engine_full(card, limits, scratch_floor, copy, (true, true))
    }

    /// [`Self::engine_codes`] at [`Self::engine`]'s limits, the head copied.
    fn engine_codes_default(&self, card: &Arc<Card>) -> DenseEngine {
        self.engine_codes(
            card,
            EngineLimits {
                seats: SEATS,
                pool_blocks: SEATS * self.lanes() * MAX_BLOCKS,
                max_blocks: MAX_BLOCKS,
                max_rows: LONG_PROMPT,
                verify_lanes: 0,
                state_pages: 0,
                attention_accumulate: None,
            },
            None,
            tenta_device::plugin::repr::precision_role::WEIGHT_COPY_HEAD,
        )
    }

    fn engine_full(
        &self,
        card: &Arc<Card>,
        limits: EngineLimits,
        scratch_floor: Option<usize>,
        copy: u64,
        activations_and_codes: (bool, bool),
    ) -> DenseEngine {
        let (seats, max_blocks) = (limits.seats, limits.max_blocks);
        let mut engine = DenseEngine::from_gemma4_with_activations(
            card,
            &self.metadata,
            &(&self.weights[..], &self.constants[..]),
            limits,
            (false, scratch_floor),
            copy,
            activations_and_codes,
        )
        .expect("the engine");
        // every prompt row of a pass is read and compared
        engine
            .keep_logits_for(limits.max_rows)
            .expect("the logits of every row");
        let lanes = engine.kv_lanes().expect("Gemma 4's lanes").lanes().len();
        assert_eq!(lanes, self.lanes(), "the engine's lanes are its shape's");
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

    fn vocabulary(&self) -> u32 {
        self.metadata.gemma4.as_ref().expect("the block").vocabulary
    }
}

fn card() -> Arc<Card> {
    let card = Driver::load().expect("driver").open(0).expect("card");
    target(&card);
    card
}

/// The architecture of `card`, one of the targets the backend builds for.
fn target(card: &Card) -> Target {
    Target::of_capability(card.info().compute_capability).expect("a known card")
}

/// The models of `models` whose files are present; E2B always (its absence fails the test that reads it), another
/// skipped with a line where its file is not.
fn present(models: &[&'static str]) -> Vec<&'static str> {
    models
        .iter()
        .copied()
        .filter(|&model| {
            let here =
                model == MODEL || std::path::Path::new(tenta_test_models::path(model)).exists();
            if !here {
                println!("skipped: {model} is not under the test models");
            }
            here
        })
        .collect()
}

/// `count` token ids drawn from `seed` among the vocabulary's ordinary rows, after the beginning of text (2).
fn prompt(seed: u32, count: usize) -> Vec<u32> {
    let mut state = seed;
    std::iter::once(2)
        .chain((1..count).map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            1_000 + state % 30_000
        }))
        .collect()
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
    row.iter().map(|v| v.to_bits()).collect()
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

/// The indices of the two largest values.
fn top_two(row: &[f32]) -> (usize, usize) {
    let best = argmax(row);
    let mut second = if best == 0 { 1 } else { 0 };
    for (index, &value) in row.iter().enumerate() {
        if index != best && !value.is_nan() && (row[second].is_nan() || value > row[second]) {
            second = index;
        }
    }
    (best, second)
}

/// The gap between the two largest values.
fn top_gap(row: &[f32]) -> f32 {
    let (best, second) = top_two(row);
    row[best] - row[second]
}

/// **How far the oracle's own top-two gap moves**: the gap between the oracle's two largest logits of `held`, against
/// the gap between the same two tokens in `moved`.
fn gap_change(moved: &[f32], held: &[f32]) -> f32 {
    let (best, second) = top_two(held);
    ((moved[best] - moved[second]) - (held[best] - held[second])).abs()
}

/// **A row's difference from another**: its largest absolute difference over the largest magnitude of `want`, and that
/// largest absolute difference.
fn difference(got: &[f32], want: &[f32]) -> (f32, f32) {
    let absolute = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let peak = want.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    (absolute / peak, absolute)
}

/// FNV-1a over a row's bits.
fn digest(row: &[f32]) -> u64 {
    row.iter()
        .flat_map(|value| value.to_bits().to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
}

/// FNV-1a over a row's bit patterns a word at a time: the cut test's record of a row, compared bit for bit by hash.
fn row_hash(row: &[f32]) -> u64 {
    row.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, value| {
        (hash ^ u64::from(value.to_bits())).wrapping_mul(0x0100_0000_01b3)
    })
}

/// **`seat`'s ring lanes held as the seat pool holds them for a pass of `width` rows from `first`**: each windowed lane's
/// row from the block of the lowest position the pass's window reaches to the block of its last row, its origin that
/// block, so a row is never wider than the ring's bound the engine sizes a ring lane's step table by
/// (`dense_gemma4::lane_table_blocks`); a position keeps its block of [`Image::engine_with`]'s run of `max_blocks`, and a
/// full lane keeps its whole row.
fn hold_rings(
    engine: &mut DenseEngine,
    seat: usize,
    first: usize,
    width: usize,
    max_blocks: usize,
) {
    let block = tenta_backend_nvidia::engine::CUDA_POOL_BLOCK_POSITIONS as usize;
    let windows: Vec<Option<usize>> = engine
        .kv_lanes()
        .expect("Gemma 4's lanes")
        .lanes()
        .iter()
        .map(|lane| lane.window)
        .collect();
    let lanes = windows.len();
    for (lane, window) in windows.into_iter().enumerate() {
        let Some(window) = window else {
            continue;
        };
        let region = seat * lanes + lane;
        let origin = (first + 1).saturating_sub(window) / block;
        let row: Vec<u32> = (origin..(first + width).div_ceil(block))
            .map(|at| (region * max_blocks + at) as u32)
            .collect();
        engine
            .set_table_row(region, &row)
            .expect("a ring lane's row");
        engine
            .write_lane_origin(region, origin as u32)
            .expect("a ring lane's origin");
    }
}

/// **Seat 0 stepped through `prompt` in passes of `widths`** (the last width repeated to the end) and then through
/// `decodes`, its ring lanes held to each pass's window ([`hold_rings`] over `max_blocks`): with `every`, every prompt
/// row read and each row's [`row_hash`]; else the server's reading (none before the last pass, the last row of the last
/// pass) and the last row's alone; then each decode step's row's bits.
fn cut_run(
    engine: &mut DenseEngine,
    (prompt, max_blocks): (&[u32], usize),
    widths: &[usize],
    every: bool,
    decodes: &[u32],
) -> (Vec<u64>, Vec<Vec<u32>>) {
    let mut hashes = Vec::with_capacity(prompt.len());
    let mut first = 0;
    let mut pass = 0;
    while first < prompt.len() {
        let width = widths[pass.min(widths.len() - 1)].min(prompt.len() - first);
        let last = first + width == prompt.len();
        let read = match (every, last) {
            (true, _) => RowsRead::Every,
            (false, true) => RowsRead::Last,
            (false, false) => RowsRead::None,
        };
        hold_rings(engine, 0, first, width, max_blocks);
        engine
            .step_reading(
                &rows_of(0, &prompt[first..first + width], first),
                width,
                read,
            )
            .expect("a pass");
        if every {
            for row in 0..width {
                hashes.push(row_hash(&engine.logits(row).expect("a prompt row")));
            }
        } else if last {
            hashes.push(row_hash(&engine.logits(width - 1).expect("the last row")));
        }
        first += width;
        pass += 1;
    }
    let mut rows = Vec::with_capacity(decodes.len());
    for (step, &token) in decodes.iter().enumerate() {
        hold_rings(engine, 0, prompt.len() + step, 1, max_blocks);
        engine
            .step(&rows_of(0, &[token], prompt.len() + step), 1)
            .expect("a decode step");
        rows.push(bits(&engine.logits(0).expect("the decode's row")));
    }
    (hashes, rows)
}

/// **Seat 0 stepped through `prompt` and `decodes` decode steps**: the prompt's last row and one row a decode step, each
/// decode token the greedy pick of the row before it, or `forced`'s token where given.
fn run(
    engine: &mut DenseEngine,
    prompt: &[u32],
    decodes: usize,
    forced: Option<&[u32]>,
) -> (Vec<Vec<f32>>, Vec<u32>) {
    engine
        .step_prompt(&rows_of(0, prompt, 0), prompt.len())
        .expect("the prompt");
    let mut rows = vec![
        engine
            .logits(prompt.len() - 1)
            .expect("the prompt's logits"),
    ];
    let mut fed = Vec::new();
    for step in 0..decodes {
        let token = match forced {
            Some(tokens) => tokens[step],
            None => argmax(rows.last().expect("a row")) as u32,
        };
        fed.push(token);
        engine
            .step(&rows_of(0, &[token], prompt.len() + step), 1)
            .expect("the decode step");
        rows.push(engine.logits(0).expect("the decode's logits"));
    }
    (rows, fed)
}

/// **Each model's logits against the CPU oracle** (ignored: a card and the E2B file; E4B's too where present, [`MODELS`]):
/// three random prompts (7, 40 and 544
/// tokens, the last past the window) and [`TEXT_PROMPT`], twelve decode steps each, under the architecture's default
/// accumulators (half on sm_86, single on sm_121a) and the single ones. The oracle's own drift is measured on
/// every row of every prompt (`gemma4_oracle::model_logits_drawn`, the largest of its twelve draws: relative, its largest
/// absolute difference over the row's largest magnitude; and the change of its top-two gap, the same two tokens' gap in
/// the draw) and printed
/// beside the prompt. By the coordinator's
/// ruling of 2026-12-03: every row's largest absolute difference over its largest oracle magnitude is within its bound
/// ([`bound_of`]: [`DRIFT_FACTOR`], or an [`OPEN_LIMITS`] ceiling) times the oracle's relative drift on that row; a row is a near-tie, reported and not failed, only
/// where the oracle's top-two gap is less than [`DRIFT_FACTOR`] times the oracle's own change of that gap (the same two
/// tokens' gap in the flipped run), and every other row's greedy token is the oracle's (the coordinator's rulings of
/// 2026-12-03, the tighter reading). Under single accumulators that greedy rule binds; under sm_86's half
/// accumulators (the engine's `split_accumulate`), the owner's documented lossy exception (`--attention-accumulate f32` opts out), a differing pick past
/// a near-tie is reported with the oracle's gap, its own change and the card's gap, never failed, and the relative
/// bound binds under both. The engine and the oracle step the same tokens, so a row past a near-tie is compared as well.
/// Each case's worst row (the largest ratio to its bound), the oracle's drift there, the ratio, the least gap of a row
/// held to the oracle's pick, every pick reported under the half exception (with the card's gap between the oracle's two
/// tokens) and every near-tie with its gap, the gap's own change and agreement are printed. A row whose oracle top two
/// are equal and do not move under the flipped bit is held strictly.
#[test]
#[ignore = "a card and the E2B file"]
fn logits_answer_the_cpu_oracle_within_the_bound() {
    let card = card();
    for model in present(&ORACLE_MODELS) {
        println!("== {model}");
        logits_answer_the_oracle(&card, model);
    }
}

/// [`logits_answer_the_cpu_oracle_within_the_bound`] on `model`.
fn logits_answer_the_oracle(card: &Arc<Card>, model: &'static str) {
    let image = Image::of(model);
    let decodes = 12;
    let prompts = [
        prompt(11, 7),
        prompt(12, 40),
        prompt(13, LONG_PROMPT),
        TEXT_PROMPT.to_vec(),
    ];
    let mut fed_tokens = Vec::new();
    // each prompt's oracle rows, and its own drift a row: (relative, the change of its top-two gap)
    let mut oracle_rows = Vec::new();
    let mut drifts: Vec<Vec<(f32, f32)>> = Vec::new();
    let (bound, open_limit) = bound_of(target(card), &image.metadata);
    if let Some(measured) = open_limit {
        println!(
            "an open limit of the bound (OPEN_LIMITS): this target and shape are held to {bound} times the oracle's drift, \
             measured {measured}"
        );
    }
    for (accumulate, name) in [
        (None, "default accumulators"),
        (Some(AttentionAccumulate::F32), "single accumulators"),
    ] {
        let mut engine = image.engine(card, accumulate);
        let half = engine.split_accumulate() == Some(AttentionAccumulate::F16);
        let mut worst = 0.0_f32;
        println!(
            "{name}: | prompt | decode tokens | worst row | card against oracle | oracle's drift there | ratio | greedy tokens differing outside the drift | near-ties inside the drift (row: gap, the gap's own change, agree) |"
        );
        for (index, prompt) in prompts.iter().enumerate() {
            // the single run steps the tokens the half run picked, so both answer the oracle's same rows
            let forced = fed_tokens.get(index).map(Vec::as_slice);
            let (rows, fed) = run(&mut engine, prompt, decodes, forced);
            if forced.is_none() {
                let oracle = gemma4_oracle::model_logits(
                    &image.metadata,
                    &image.constants,
                    &image.weights,
                    MAX_BLOCKS * 16,
                    prompt,
                    &fed,
                )
                .expect("the oracle");
                // a row's drift is the largest of the oracle's twelve draws (ADR-0016 amendment of 2026-12-05)
                let flipped: Vec<Vec<Vec<f32>>> = (0..gemma4_oracle::DRIFT_DRAWS)
                    .map(|draw| {
                        gemma4_oracle::model_logits_drawn(
                            &image.metadata,
                            &image.constants,
                            &image.weights,
                            MAX_BLOCKS * 16,
                            prompt,
                            &fed,
                            draw,
                            gemma4_oracle::declared_arithmetic_of("nvidia")
                                .expect("nvidia's declared arithmetic"),
                        )
                        .expect("a draw of the oracle's drift")
                    })
                    .collect();
                let drift: Vec<(f32, f32)> = oracle
                    .iter()
                    .enumerate()
                    .map(|(row, held)| {
                        flipped.iter().map(|run| &run[row]).fold(
                            (0.0_f32, 0.0_f32),
                            |(drift, change), moved| {
                                (
                                    drift.max(difference(moved, held).0),
                                    change.max(gap_change(moved, held)),
                                )
                            },
                        )
                    })
                    .collect();
                assert!(
                    drift.iter().any(|(relative, _)| *relative > 0.0),
                    "prompt {index}: the oracle with a norm's last bit flipped answered its own rows, so the fault did not take"
                );
                println!(
                    "oracle's drift: prompt {} ({}), decodes {:?}, relative a row: {}",
                    prompt.len(),
                    if index == prompts.len() - 1 {
                        "text"
                    } else {
                        "random"
                    },
                    fed,
                    drift
                        .iter()
                        .map(|(relative, _)| format!("{relative:.3e}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
                fed_tokens.push(fed);
                oracle_rows.push(oracle);
                drifts.push(drift);
            }
            let (oracle, drift) = (&oracle_rows[index], &drifts[index]);
            // (row, card's relative difference, the oracle's relative drift there, their ratio)
            let (mut case_worst, mut least_gap, mut ties, mut differing) = (
                (0, 0.0_f32, 0.0_f32, 0.0_f32),
                f32::INFINITY,
                Vec::new(),
                Vec::<String>::new(),
            );
            for (step, ((got, want), &(drift, gap_drift))) in
                rows.iter().zip(oracle).zip(drift).enumerate()
            {
                assert!(
                    got.iter().all(|v| v.is_finite()),
                    "{name}: prompt {index} row {step} is not finite"
                );
                let (relative, absolute) = difference(got, want);
                let ratio = relative / drift;
                if ratio > case_worst.3 {
                    case_worst = (step, relative, drift, ratio);
                }
                worst = worst.max(ratio);
                assert!(
                    relative <= bound * drift,
                    "{name}: prompt {index} row {step} differs by {absolute} logits: {relative:.3e} of its largest \
                     magnitude, past {bound} times the oracle's own drift there, {drift:.3e}"
                );
                let gap = top_gap(want);
                if gap < DRIFT_FACTOR * gap_drift {
                    ties.push(format!(
                        "{step}: {gap:.3}, {gap_drift:.3}, {}",
                        if argmax(got) == argmax(want) {
                            "yes"
                        } else {
                            "no"
                        }
                    ));
                } else {
                    let (oracle_best, oracle_second) = top_two(want);
                    if half && argmax(got) != oracle_best {
                        // sm_86's half accumulators are the owner's documented lossy exception: reported, not failed
                        differing.push(format!(
                            "{step}: oracle {oracle_best} by {gap:.3}, the gap's own change {gap_drift:.3}, the card {} \
                             (its gap {:.3})",
                            argmax(got),
                            got[oracle_best] - got[oracle_second]
                        ));
                    } else {
                        least_gap = least_gap.min(gap);
                        assert_eq!(
                            argmax(got),
                            oracle_best,
                            "{name}: prompt {index} row {step}: the greedy token differs from the oracle's (gap {gap}, \
                             the oracle's own change of that gap {gap_drift})"
                        );
                    }
                }
            }
            println!(
                "{name}: | {}{} | {decodes} | {} | {:.3e} | {:.3e} | {:.3} | {} (least gap {least_gap:.3}) | {} |",
                prompt.len(),
                if index == prompts.len() - 1 {
                    " (text)"
                } else {
                    ""
                },
                case_worst.0,
                case_worst.1,
                case_worst.2,
                case_worst.3,
                if differing.is_empty() {
                    "0".to_owned()
                } else {
                    format!(
                        "{} reported under the half exception ({})",
                        differing.len(),
                        differing.join("; ")
                    )
                },
                if ties.is_empty() {
                    "none".to_owned()
                } else {
                    ties.join("; ")
                },
            );
        }
        println!(
            "{name}: the largest ratio of a row to the oracle's own drift there {worst:.3} (bound {bound})"
        );
    }
}

/// **A row's bits do not depend on the pass** (ignored: a card and the E2B file; E4B's too where present, [`MODELS`]): seat
/// 0's prompt and decode rows alone
/// and in a batch of three seats of other lengths (seat 0 at 24 tokens; seat 1 at 40, past two block boundaries; seat 2
/// at 544, past the sliding window: the batch's longest row is not seat 0's); a prompt of 544 tokens whole, in chunks of 16 reading none but the last, and in chunks
/// of 16 each reading its last row, its last row and the decode step after it; and the prefill skip off (every row read)
/// against on (the last row read).
#[test]
#[ignore = "a card and the E2B file"]
fn a_rows_bits_do_not_depend_on_the_pass() {
    let card = card();
    for model in present(&MODELS) {
        println!("== {model}");
        rows_bits_alone_and_in_a_batch(&card, model, false);
    }
}

/// **A row's bits do not depend on the pass over a pool of E4M3 codes** (ignored: a card of sm_121a and the NVFP4 31B
/// release; ADR-0050 amendment of 2026-12-15): [`a_rows_bits_do_not_depend_on_the_pass`]'s seats, chunks and skip on the
/// served road over the codes ([`Image::engine_codes_default`]: BF16 activations, the head's `Q8_0` copy).
#[test]
#[ignore = "a card of sm_121a and the NVFP4 31B release"]
fn a_rows_bits_do_not_depend_on_the_pass_over_e4m3_codes() {
    let card = card();
    if target(&card) != Target::Sm121a || present(&[MODEL_31B_NVFP4]).is_empty() {
        eprintln!("skipped: the NVFP4 31B release on sm_121a");
        return;
    }
    rows_bits_alone_and_in_a_batch(&card, MODEL_31B_NVFP4, true);
}

/// **The golden digests of the NVFP4 31B over a pool of E4M3 codes on sm_121a** (ignored: that card and release): as
/// [`the_decode_digests_match_the_architectures_golden`] on the served road over the codes, held to
/// `evidence/TF-P02-104/gemma4-31b-nvfp4-fp8-digests-sm121a.txt`.
#[test]
#[ignore = "a card of sm_121a and the NVFP4 31B release"]
fn the_e4m3_pools_decode_digests_match_the_golden() {
    let card = card();
    if target(&card) != Target::Sm121a || present(&[MODEL_31B_NVFP4]).is_empty() {
        eprintln!("skipped: the NVFP4 31B release on sm_121a");
        return;
    }
    digests_match_the_golden(&card, MODEL_31B_NVFP4, true);
}

/// **The fused GeGLU's boundary moves no row's bits** (ignored: a card and the 31B NVFP4 release): the dense engine takes
/// the fused gate, up and GeGLU kernel on a pass the pipelined tile takes (`nvfp4_pipelined_for`: 321 to 383, 449 to 511
/// rows, then every pass from 512, its last tile partial), and the two products, the GeGLU and the quantiser on every
/// other pass. A prompt stepped as one pass on one side of the
/// boundary and as passes on the other answers its last row and the decode after it with the same bits: 321 against
/// 320 + 1, 384 (excluded) against 321 + 63, 449 against 448 + 1, 512 against 256 + 256, 513 and 519 (a partial last
/// tile) against 512 + 1 and 512 + 7, 544 against 512 + 32, 1,025, 1,031 and 1,087 (a 1,024-row chunk and its riders
/// in one weight sweep) against 1,024 + 1, + 7 and + 63. The last row attends every key and value the rows before it
/// wrote, so every row's feed-forward under either road reaches it.
#[test]
#[ignore = "a card and the 31B NVFP4 release"]
fn the_fused_geglus_boundary_moves_no_rows_bits() {
    let card = card();
    for model in present(&[MODEL_31B_NVFP4]) {
        let image = Image::of(model);
        let max_blocks = 80;
        let mut engine = image.engine_with(
            &card,
            EngineLimits {
                seats: SEATS,
                pool_blocks: SEATS * image.lanes() * max_blocks,
                max_blocks,
                max_rows: 1_088,
                verify_lanes: 0,
                state_pages: 0,
                attention_accumulate: None,
            },
            None,
        );
        let vocabulary = image.vocabulary();
        let long = prompt(51, 1_088);
        let next = 4_321_u32 % vocabulary;
        // the first `whole` tokens as passes of `widths`, each reading nothing but the last; the last row and the decode
        // after it
        let mut answer = |widths: &[usize]| -> (Vec<u32>, Vec<u32>) {
            let total: usize = widths.iter().sum();
            let mut first = 0;
            for (at, &width) in widths.iter().enumerate() {
                let last = at + 1 == widths.len();
                hold_rings(&mut engine, 1, first, width, max_blocks);
                engine
                    .step_reading(
                        &rows_of(1, &long[first..first + width], first),
                        width,
                        if last { RowsRead::Last } else { RowsRead::None },
                    )
                    .expect("a pass of the prompt");
                first += width;
            }
            // a pass's logits are indexed by its rows: the last pass's last row
            let last_width = widths[widths.len() - 1];
            let row = bits(&engine.logits(last_width - 1).expect("the last row"));
            hold_rings(&mut engine, 1, total, 1, max_blocks);
            engine
                .step(&rows_of(1, &[next], total), 1)
                .expect("the decode after the prompt");
            (row, bits(&engine.logits(0).expect("the decode's row")))
        };
        for (whole, split) in [
            (321, [320, 1]),
            (384, [321, 63]),
            (449, [448, 1]),
            (512, [256, 256]),
            (513, [512, 1]),
            (519, [512, 7]),
            (544, [512, 32]),
            (1_025, [1_024, 1]),
            (1_031, [1_024, 7]),
            (1_087, [1_024, 63]),
        ] {
            let one = answer(&[whole]);
            let two = answer(&split);
            assert_eq!(
                one.0, two.0,
                "{model}: the last row of {whole} rows against {split:?}"
            );
            assert_eq!(
                one.1, two.1,
                "{model}: the decode after {whole} rows against {split:?}"
            );
            println!("{model}: {whole} rows as one pass and as {split:?}: the same bits");
        }
    }
}

/// **A verify call of 64 and of 128 rows answers the plain steps' bits** (ABI 84; ignored: a card and the E2B file, the
/// 31B NVFP4 release where present): Gemma 4's dense program answers verify calls of up to 128 rows
/// (`verify_call_rows`), and its verify pass is the ordinary step over the runs' rows (`verify_step`: one pass, a decode
/// row a token). Four and eight seats' runs of sixteen tokens (the DFlash block) in one pass of 64 and of 128 rows
/// answer, row for row, the bits of each token stepped alone on a reference seat that holds the same prompt; the
/// prompts stand at and across block edges and, for the last seat, past the sliding window.
#[test]
#[ignore = "a card and the E2B file; the 31B NVFP4 release where present"]
fn a_verify_call_of_64_and_128_rows_answers_the_plain_steps() {
    let card = card();
    for model in present(&[MODEL, MODEL_31B_NVFP4]) {
        println!("== {model}");
        verify_calls_answer_the_plain_steps(&card, model);
    }
}

/// [`a_verify_call_of_64_and_128_rows_answers_the_plain_steps`] on `model`.
fn verify_calls_answer_the_plain_steps(card: &Arc<Card>, model: &'static str) {
    const RUN: usize = 16;
    const MOST_SEATS: usize = 8;
    let image = Image::of(model);
    let seats = 2 * MOST_SEATS;
    let mut engine = image.engine_with(
        card,
        EngineLimits {
            seats,
            pool_blocks: seats * image.lanes() * MAX_BLOCKS,
            max_blocks: MAX_BLOCKS,
            max_rows: LONG_PROMPT,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        },
        None,
    );
    let lengths = [7, 16, 31, 40, 100, 200, 300, LONG_PROMPT - RUN];
    for verify_seats in [4_usize, MOST_SEATS] {
        let mut runs = Vec::new();
        let mut want = Vec::new();
        for (seat, &length) in lengths.iter().enumerate().take(verify_seats) {
            let seed = (60 + seat + 10 * verify_seats) as u32;
            let tokens = prompt(seed, length);
            let reference = seat + MOST_SEATS;
            for slot in [seat, reference] {
                engine
                    .step_prompt(&rows_of(slot as u32, &tokens, 0), length)
                    .expect("the prompt");
            }
            let proposed = prompt(seed + 500, RUN + 1)[1..].to_vec();
            for (at, &token) in proposed.iter().enumerate() {
                engine
                    .step(&rows_of(reference as u32, &[token], length + at), 1)
                    .expect("a plain step");
                want.push(bits(&engine.logits(0).expect("the plain step's row")));
            }
            runs.extend(rows_of(seat as u32, &proposed, length));
        }
        assert_eq!(runs.len(), verify_seats * RUN);
        engine.step(&runs, 1).expect("the verify pass");
        for (row, want) in want.iter().enumerate() {
            assert_eq!(
                &bits(&engine.logits(row).expect("a verify row")),
                want,
                "{model}: row {row} of a verify call of {} rows",
                runs.len()
            );
        }
        println!(
            "{model}: a verify call of {} rows ({verify_seats} runs of {RUN}) answers the plain steps bit for bit",
            runs.len()
        );
    }
}

/// [`a_rows_bits_do_not_depend_on_the_pass`] on `model`.
fn rows_bits_alone_and_in_a_batch(card: &Arc<Card>, model: &'static str, codes: bool) {
    let image = Image::of(model);
    let mut engine = if codes {
        image.engine_codes_default(card)
    } else {
        image.engine(card, None)
    };
    let vocabulary = image.vocabulary();
    // each seat's prompt: its last `BATCHED` tokens are stepped in the batch, the rest before it alone
    const BATCHED: usize = 24;
    let prompts = [prompt(21, BATCHED), prompt(22, 40), prompt(23, LONG_PROMPT)];
    let decodes: Vec<Vec<u32>> = (0..SEATS as u32)
        .map(|seat| prompt(31 + seat, 9)[1..].to_vec())
        .collect();
    let (solo, _) = run(
        &mut engine,
        &prompts[0],
        decodes[0].len(),
        Some(&decodes[0]),
    );
    // seats 1 and 2's last prompt rows alone (their batched rows are stepped again over the same positions below)
    let mut alone = Vec::new();
    for (seat, tokens) in prompts.iter().enumerate().skip(1) {
        let before = tokens.len() - BATCHED;
        engine
            .step_reading(
                &rows_of(seat as u32, &tokens[..before], 0),
                before,
                RowsRead::None,
            )
            .expect("a seat's prompt before the batch");
        engine
            .step_prompt(&rows_of(seat as u32, &tokens[before..], before), BATCHED)
            .expect("a seat's last rows alone");
        alone.push(engine.logits(BATCHED - 1).expect("a seat's last row alone"));
    }
    let rows: Vec<StepRow> = (0..SEATS)
        .flat_map(|seat| {
            let before = prompts[seat].len() - BATCHED;
            rows_of(seat as u32, &prompts[seat][before..], before)
        })
        .collect();
    engine
        .step_prompt(&rows, BATCHED)
        .expect("the batched prompt");
    assert_eq!(
        bits(&engine.logits(BATCHED - 1).expect("seat 0's row")),
        bits(&solo[0]),
        "seat 0's prompt row in a batch of three"
    );
    for (seat, row) in alone.iter().enumerate().map(|(at, row)| (at + 1, row)) {
        assert_eq!(
            bits(
                &engine
                    .logits((seat + 1) * BATCHED - 1)
                    .expect("a seat's row")
            ),
            bits(row),
            "seat {seat}'s last prompt row in a batch of three"
        );
    }
    for step in 0..decodes[0].len() {
        let rows: Vec<StepRow> = (0..SEATS)
            .map(|seat| StepRow {
                slot: seat as u32,
                token: decodes[seat][step],
                position: (prompts[seat].len() + step) as u32,
            })
            .collect();
        engine.step(&rows, 1).expect("the batched decode");
        assert_eq!(
            bits(&engine.logits(0).expect("seat 0's row")),
            bits(&solo[step + 1]),
            "seat 0's decode step {step} in a batch of three"
        );
    }
    println!(
        "seat 0's rows alone and in a batch of three seats of {}, {} and {} tokens: the same bits",
        prompts[0].len(),
        prompts[1].len(),
        prompts[2].len()
    );
    let long = prompt(41, LONG_PROMPT);
    let next = 1_234_u32 % vocabulary;
    let decode_after = |engine: &mut DenseEngine| {
        engine
            .step(&rows_of(1, &[next], LONG_PROMPT), 1)
            .expect("the decode after the prompt");
        bits(&engine.logits(0).expect("the decode's row"))
    };
    engine
        .step_prompt(&rows_of(1, &long, 0), LONG_PROMPT)
        .expect("the whole prompt");
    let whole = bits(&engine.logits(LONG_PROMPT - 1).expect("the last row"));
    let whole_next = decode_after(&mut engine);
    for read_before_last in [RowsRead::None, RowsRead::Last] {
        for (chunk, tokens) in long.chunks(16).enumerate() {
            let last = (chunk + 1) * 16 >= LONG_PROMPT;
            engine
                .step_reading(
                    &rows_of(1, tokens, chunk * 16),
                    tokens.len(),
                    if last {
                        RowsRead::Last
                    } else {
                        read_before_last
                    },
                )
                .expect("a chunk");
        }
        assert_eq!(
            bits(&engine.logits(15).expect("the last chunk's row")),
            whole,
            "the last row in chunks of 16 reading {read_before_last:?} before the last"
        );
        assert_eq!(
            decode_after(&mut engine),
            whole_next,
            "the decode after chunks of 16 reading {read_before_last:?} before the last"
        );
    }
    println!(
        "a prompt of {LONG_PROMPT} whole and in chunks of 16: the same last row and the same decode after it"
    );
    engine
        .step_reading(&rows_of(1, &long, 0), LONG_PROMPT, RowsRead::Every)
        .expect("every row read");
    assert_eq!(
        bits(&engine.logits(LONG_PROMPT - 1).expect("the last row")),
        whole,
        "the last row with the prefill skip off"
    );
    assert!(
        engine
            .logits(LONG_PROMPT - 2)
            .expect("a row before it")
            .iter()
            .all(|v| v.is_finite()),
        "a row before the last with every row read"
    );
    engine
        .step_reading(&rows_of(1, &long[..16], 0), 16, RowsRead::None)
        .expect("a chunk reading none");
    assert!(
        engine.logits(15).is_err(),
        "a chunk reading none answers logits"
    );
    println!("the prefill skip on and off: the same last row");
}

/// **A row's bits do not depend on where its prompt's passes are cut** (ignored: a card and the E2B file; the grid a
/// served Gemma 4 prompt is cut, published and reused on: passes of 1,024 rows from position 0; after a reused prefix
/// of a multiple of 256 rows, one pass to the next multiple of 1,024 and passes of 1,024 from there, a shape these cuts
/// hold by the same rule rather than run): each of [`CUT_PROMPTS`] on one seat in passes of 1,024 from 0,
/// in one pass of [`CUT_PASS`] rows and then passes of 1,024 (each starting off the 1,024 grid), and, on the shorter
/// prompt, in six passes of 256 and then passes of 1,024. Every prompt row is read and compared by its bits' hash, and
/// four decode steps after the prompt bit for bit; the server's reading (no row before the last pass, the last row of
/// the last pass) answers the same last row and decode steps on each cut. A windowed lane's row is its ring's
/// ([`hold_rings`]), every cut's own origins.
#[test]
#[ignore = "a card and the E2B file"]
fn a_rows_bits_do_not_depend_on_where_the_passes_are_cut() {
    let image = Image::of(MODEL);
    let card = card();
    let longest = CUT_PROMPTS[CUT_PROMPTS.len() - 1];
    let max_blocks = (longest + 8).div_ceil(16);
    let mut engine = image.engine_with(
        &card,
        EngineLimits {
            seats: 1,
            pool_blocks: image.lanes() * max_blocks,
            max_blocks,
            max_rows: CUT_PASS,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        },
        None,
    );
    let decodes = prompt(61, 5)[1..].to_vec();
    for (index, &length) in CUT_PROMPTS.iter().enumerate() {
        let tokens = prompt(51 + index as u32, length);
        let mut cuts: Vec<(&str, Vec<usize>)> = vec![
            ("passes of 1,024 from 0", vec![1_024]),
            ("1,536 rows, then passes of 1,024", vec![CUT_PASS, 1_024]),
        ];
        if index == 0 {
            cuts.push((
                "six passes of 256, then passes of 1,024",
                vec![256, 256, 256, 256, 256, 256, 1_024],
            ));
        }
        let (want_rows, want_decodes) = cut_run(
            &mut engine,
            (&tokens, max_blocks),
            &cuts[0].1,
            true,
            &decodes,
        );
        assert_eq!(want_rows.len(), length);
        for (name, widths) in &cuts {
            let (rows, decoded) =
                cut_run(&mut engine, (&tokens, max_blocks), widths, true, &decodes);
            if let Some(row) = (0..length).find(|&row| rows[row] != want_rows[row]) {
                panic!(
                    "{length} tokens in {name}: row {row} differs from passes of 1,024 from 0 ({} rows differ)",
                    (0..length)
                        .filter(|&row| rows[row] != want_rows[row])
                        .count()
                );
            }
            assert!(
                decoded == want_decodes,
                "{length} tokens in {name}: the decode steps after the prompt differ"
            );
            let (last, decoded) =
                cut_run(&mut engine, (&tokens, max_blocks), widths, false, &decodes);
            assert_eq!(
                last,
                vec![want_rows[length - 1]],
                "{length} tokens in {name}, the server's reading: the last row"
            );
            assert!(
                decoded == want_decodes,
                "{length} tokens in {name}, the server's reading: the decode steps"
            );
        }
        println!(
            "{length} tokens: every row and {} decode steps the same in {}",
            decodes.len(),
            cuts.iter()
                .map(|(name, _)| *name)
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
}

/// **The prompt words a one-card Gemma 4 server may cut** (`tenta_serving::slots::RING_PROMPT_WORDS`, widest first): the
/// word test runs a prompt in passes of each.
const PROMPT_WORDS: [usize; 3] = [1_024, 512, 256];

/// **The word test's prompt**: 2,560 tokens, past every model's sliding window and a whole widest word beyond it, so each
/// ring lane drops its head under every word and the full lanes reach past two widest passes.
const WORD_PROMPT: usize = 2_560;

/// **The hash of every key and value byte of the pool's blocks `0..blocks`** (`DenseEngine::export_blocks`, every row's
/// keys of the blocks and then its values), read in windows of 64 MiB, a word at a time.
fn pool_hash(engine: &DenseEngine, blocks: usize) -> u64 {
    let ids: Vec<u32> = (0..blocks as u32).collect();
    let total =
        usize::try_from(engine.kv_image_bytes(blocks)).expect("an image under the host width");
    let mut window = vec![0_u8; (64 << 20).min(total)];
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut start = 0;
    while start < total {
        let length = window.len().min(total - start);
        engine
            .export_blocks(&ids, start, &mut window[..length])
            .expect("the pool's bytes");
        for word in window[..length].chunks(8) {
            let mut bytes = [0_u8; 8];
            bytes[..word.len()].copy_from_slice(word);
            hash = (hash ^ u64::from_le_bytes(bytes)).wrapping_mul(0x0100_0000_01b3);
        }
        start += length;
    }
    hash
}

/// **A row's bits and the pool's bytes do not depend on the prompt word** (ignored: a card and the E2B file; E4B, the
/// 12B and the 31B where present): a one-card Gemma 4 server cuts its prompt word, the pass its rings are bound to, from
/// [`PROMPT_WORDS`] by the room its pool leaves (`tenta_serving::slots::ring_prompt_word`), so a prompt served under 256
/// must answer what it answers under 1,024. [`WORD_PROMPT`] tokens on one seat in passes of each word from position 0
/// (the grid a served prompt is cut on), each windowed lane held to its ring for the pass ([`hold_rings`]): every prompt
/// row read and compared by its bits' hash, four decode steps after it bit for bit, the server's reading (no row before
/// the last pass, the last row of the last pass) the same last row and decode steps, and every byte of the pool after
/// the prompt and its decode steps the same.
#[test]
#[ignore = "a card and the E2B file; every other model where present"]
fn a_rows_bits_and_the_pool_do_not_depend_on_the_prompt_word() {
    let card = card();
    for model in present(&MODELS) {
        println!("== {model}");
        rows_and_pool_under_every_word(&card, model);
    }
}

/// [`a_rows_bits_and_the_pool_do_not_depend_on_the_prompt_word`] on `model`.
fn rows_and_pool_under_every_word(card: &Arc<Card>, model: &'static str) {
    let image = Image::of(model);
    let max_blocks = (WORD_PROMPT + 8).div_ceil(16);
    let pool_blocks = image.lanes() * max_blocks;
    let mut engine = image.engine_with(
        card,
        EngineLimits {
            seats: 1,
            pool_blocks,
            max_blocks,
            max_rows: PROMPT_WORDS[0],
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        },
        None,
    );
    let tokens = prompt(71, WORD_PROMPT);
    let decodes = prompt(72, 5)[1..].to_vec();
    let mut want: Option<(Vec<u64>, Vec<Vec<u32>>, u64)> = None;
    for word in PROMPT_WORDS {
        let (rows, decoded) = cut_run(&mut engine, (&tokens, max_blocks), &[word], true, &decodes);
        assert_eq!(rows.len(), WORD_PROMPT);
        let pool = pool_hash(&engine, pool_blocks);
        let (last, served) = cut_run(&mut engine, (&tokens, max_blocks), &[word], false, &decodes);
        assert_eq!(
            last,
            vec![rows[WORD_PROMPT - 1]],
            "passes of {word}, the server's reading: the last row"
        );
        assert!(
            served == decoded,
            "passes of {word}, the server's reading: the decode steps"
        );
        assert_eq!(
            pool_hash(&engine, pool_blocks),
            pool,
            "passes of {word}, the server's reading: the pool"
        );
        match &want {
            None => want = Some((rows, decoded, pool)),
            Some((want_rows, want_decodes, want_pool)) => {
                if let Some(row) = (0..WORD_PROMPT).find(|&row| rows[row] != want_rows[row]) {
                    panic!(
                        "{model}: row {row} in passes of {word} differs from passes of {} ({} rows differ)",
                        PROMPT_WORDS[0],
                        (0..WORD_PROMPT)
                            .filter(|&row| rows[row] != want_rows[row])
                            .count()
                    );
                }
                assert!(
                    decoded == *want_decodes,
                    "{model}: the decode steps after passes of {word} differ"
                );
                assert_eq!(
                    pool, *want_pool,
                    "{model}: the pool after passes of {word} differs"
                );
            }
        }
        println!(
            "{WORD_PROMPT} tokens in passes of {word}: every row, {} decode steps and the pool ({} blocks of {} lanes, \
             hash {pool:016x}) the same",
            decodes.len(),
            pool_blocks,
            image.lanes()
        );
    }
}

/// **The pass scratch's tails keep every row's bits** (ignored: a card and the E2B file; every other model where present;
/// the coordinator's design of 2026-12-08): an engine whose step buffers grow past a floor of 256 rows (the tails a
/// one-card server maps from `P` while a seat seated wider writes its prompt) refuses a pass wider than the rows it has
/// mapped before any effect, and once mapped to 1,024 runs [`WORD_PROMPT`] tokens in passes of 1,024 three times: on tails
/// freshly mapped (zeroed), on the same tails after that run left its rows in them (what a tile's padding past a pass's
/// rows reads), and on tails given back and mapped again. Every prompt row, the decode steps and every byte of the pool
/// are the same each time, and the same as an engine whose step buffers are whole.
#[test]
#[ignore = "a card and the E2B file; every other model where present"]
fn the_pass_scratchs_tails_keep_every_rows_bits() {
    let card = card();
    for model in present(&MODELS) {
        println!("== {model}");
        tails_keep_the_bits(&card, model);
    }
}

/// [`the_pass_scratchs_tails_keep_every_rows_bits`] on `model`.
fn tails_keep_the_bits(card: &Arc<Card>, model: &'static str) {
    const FLOOR: usize = 256;
    let image = Image::of(model);
    let max_blocks = (WORD_PROMPT + 8).div_ceil(16);
    let pool_blocks = image.lanes() * max_blocks;
    let limits = EngineLimits {
        seats: 1,
        pool_blocks,
        max_blocks,
        max_rows: PROMPT_WORDS[0],
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let tokens = prompt(91, WORD_PROMPT);
    let decodes = prompt(92, 5)[1..].to_vec();
    let widths = [PROMPT_WORDS[0]];
    let (want_rows, want_decodes, want_pool) = {
        let mut whole = image.engine_with(card, limits, None);
        let (rows, decoded) = cut_run(&mut whole, (&tokens, max_blocks), &widths, true, &decodes);
        (rows, decoded, pool_hash(&whole, pool_blocks))
    };
    let mut engine = image.engine_with(card, limits, Some(FLOOR));
    assert_eq!(
        engine.pass_rows(),
        FLOOR,
        "{model}: the floor mapped at the build"
    );
    assert!(
        engine
            .step_reading(
                &rows_of(0, &tokens[..PROMPT_WORDS[0]], 0),
                PROMPT_WORDS[0],
                RowsRead::Every
            )
            .is_err(),
        "{model}: a pass past the rows mapped is refused"
    );
    assert!(engine.map_pass_scratch(PROMPT_WORDS[0]).expect("the tails"));
    let tail_bytes = engine.pass_scratch_mapped();
    assert!(tail_bytes > 0, "{model}: the tails mapped");
    for round in ["zeroed", "stale", "mapped again"] {
        if round == "mapped again" {
            assert_eq!(engine.unmap_pass_scratch().expect("given back"), tail_bytes);
            assert_eq!(engine.pass_rows(), FLOOR);
            assert!(
                engine
                    .map_pass_scratch(PROMPT_WORDS[0])
                    .expect("the tails again")
            );
        }
        let (rows, decoded) = cut_run(&mut engine, (&tokens, max_blocks), &widths, true, &decodes);
        if let Some(row) = (0..WORD_PROMPT).find(|&row| rows[row] != want_rows[row]) {
            panic!("{model}: row {row} on {round} tails differs from the whole buffers'");
        }
        assert!(
            decoded == want_decodes,
            "{model}: the decode steps on {round} tails differ"
        );
        assert_eq!(
            pool_hash(&engine, pool_blocks),
            want_pool,
            "{model}: the pool on {round} tails differs"
        );
        println!(
            "{WORD_PROMPT} tokens in passes of {} on {round} tails ({tail_bytes} bytes past the floor of {FLOOR}): every \
             row, {} decode steps and the pool the whole buffers' bits",
            PROMPT_WORDS[0],
            decodes.len()
        );
    }
}

/// **Two seats at different prompt words in one pass answer each its own rows alone** (ignored: a card and the E2B file;
/// E4B, the 12B and the 31B where present): a one-card Gemma 4 server seats each request at the widest offered word its
/// own promise fits (the coordinator's ruling of 2026-12-08), so one pass may hold a seat of 1,024 beside a seat of 256.
/// Seat 0 writes [`WORD_PROMPT`] tokens in passes of 1,024 and seat 1 another prompt in passes of 256, alone, each its
/// windowed lanes held to its own pass ([`hold_rings`]); then both again from zero, seat 0's passes of 1,024 and seat 1's
/// of 256 up to their last 256 rows, which the two step in one pass, and four decode steps of both seats together. Each
/// seat's last prompt row and decode rows are its rows alone, bit for bit.
#[test]
#[ignore = "a card and the E2B file; every other model where present"]
fn two_seats_at_different_prompt_words_in_one_pass_answer_their_rows_alone() {
    let card = card();
    for model in present(&MODELS) {
        println!("== {model}");
        two_words_in_one_pass(&card, model);
    }
}

/// [`two_seats_at_different_prompt_words_in_one_pass_answer_their_rows_alone`] on `model`.
fn two_words_in_one_pass(card: &Arc<Card>, model: &'static str) {
    const TOGETHER: usize = 256;
    let image = Image::of(model);
    let max_blocks = (WORD_PROMPT + 8).div_ceil(16);
    let mut engine = image.engine_with(
        card,
        EngineLimits {
            seats: 2,
            pool_blocks: 2 * image.lanes() * max_blocks,
            max_blocks,
            max_rows: PROMPT_WORDS[0],
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        },
        None,
    );
    let prompts = [prompt(81, WORD_PROMPT), prompt(82, WORD_PROMPT)];
    let words = [PROMPT_WORDS[0], PROMPT_WORDS[2]];
    let decodes: Vec<Vec<u32>> = (0..2)
        .map(|seat| prompt(83 + seat, 5)[1..].to_vec())
        .collect();
    // `seat`'s prompt in passes of its word up to `end`, the server's reading (the last row of a pass ending at the
    // prompt's end)
    let write = |engine: &mut DenseEngine, seat: usize, end: usize| -> Option<Vec<u32>> {
        let mut first = 0;
        let mut last = None;
        while first < end {
            let width = words[seat].min(end - first);
            let read = if first + width == WORD_PROMPT {
                RowsRead::Last
            } else {
                RowsRead::None
            };
            hold_rings(engine, seat, first, width, max_blocks);
            engine
                .step_reading(
                    &rows_of(seat as u32, &prompts[seat][first..first + width], first),
                    width,
                    read,
                )
                .expect("a pass");
            if read == RowsRead::Last {
                last = Some(bits(&engine.logits(width - 1).expect("the last row")));
            }
            first += width;
        }
        last
    };
    let mut alone = Vec::new();
    for (seat, tokens) in decodes.iter().enumerate() {
        let last = write(&mut engine, seat, WORD_PROMPT).expect("the prompt's last row");
        let mut rows = vec![last];
        for (step, &token) in tokens.iter().enumerate() {
            hold_rings(&mut engine, seat, WORD_PROMPT + step, 1, max_blocks);
            engine
                .step(&rows_of(seat as u32, &[token], WORD_PROMPT + step), 1)
                .expect("a decode step alone");
            rows.push(bits(&engine.logits(0).expect("the decode's row")));
        }
        alone.push(rows);
    }
    let before = WORD_PROMPT - TOGETHER;
    for seat in 0..2 {
        assert!(write(&mut engine, seat, before).is_none());
        hold_rings(&mut engine, seat, before, TOGETHER, max_blocks);
    }
    let rows: Vec<StepRow> = (0..2)
        .flat_map(|seat| rows_of(seat as u32, &prompts[seat][before..], before))
        .collect();
    engine
        .step_prompt(&rows, TOGETHER)
        .expect("the two seats' pass");
    for seat in 0..2 {
        assert_eq!(
            bits(
                &engine
                    .logits((seat + 1) * TOGETHER - 1)
                    .expect("a seat's last row")
            ),
            alone[seat][0],
            "{model}: seat {seat} (word {}) its last prompt row beside a seat of word {}",
            words[seat],
            words[1 - seat]
        );
    }
    for step in 0..decodes[0].len() {
        for seat in 0..2 {
            hold_rings(&mut engine, seat, WORD_PROMPT + step, 1, max_blocks);
        }
        let rows: Vec<StepRow> = (0..2)
            .map(|seat| StepRow {
                slot: seat as u32,
                token: decodes[seat][step],
                position: (WORD_PROMPT + step) as u32,
            })
            .collect();
        engine.step(&rows, 1).expect("the decode of both seats");
        for (seat, rows) in alone.iter().enumerate() {
            assert_eq!(
                bits(&engine.logits(seat).expect("a seat's decode row")),
                rows[step + 1],
                "{model}: seat {seat}'s decode step {step} beside the other word"
            );
        }
    }
    println!(
        "two seats at words {} and {} ({WORD_PROMPT} tokens each, their last {TOGETHER} rows and {} decode steps in \
         one pass): every row the seat's own alone",
        words[0],
        words[1],
        decodes[0].len()
    );
}

/// **The golden digests of each model on the card's architecture** (ignored: a card and the E2B file; every other model
/// of [`MODELS`] where present): a prompt of 32 tokens and 24 greedy decode steps alone, every row finite, each row's
/// FNV-1a digest of its bits against `evidence/TF-P02-104/gemma4-<model>-digests-<architecture>.txt` (E2B's and E4B's on `sm86`,
/// `sm89` and `sm121a`, the 12B's on `sm89` and `sm121a`, the 31B's on `sm121a`; another model than E2B is held where its architecture's file is
/// written, and named where it is not; `TENTA_WRITE_DIGESTS=1` writes them). The decode steps run past the recorded graph's
/// first replays, so a replayed row is held to the eager one's digest.
#[test]
#[ignore = "a card and the E2B file; every other model where present, with its own golden file"]
fn the_decode_digests_match_the_architectures_golden() {
    let card = card();
    for model in present(&MODELS) {
        println!("== {model}");
        digests_match_the_golden(&card, model, false);
    }
}

/// The name a model's golden file and lines carry.
fn tag(model: &str) -> &'static str {
    match model {
        MODEL => "e2b",
        MODEL_E4B => "e4b",
        MODEL_12B => "12b",
        MODEL_31B => "31b",
        MODEL_31B_NVFP4 => "31b-nvfp4",
        _ => panic!("{model} has no golden name"),
    }
}

/// [`the_decode_digests_match_the_architectures_golden`] on `model`.
fn digests_match_the_golden(card: &Arc<Card>, model: &'static str, codes: bool) {
    let tag = if codes {
        format!("{}-fp8", tag(model))
    } else {
        tag(model).to_owned()
    };
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../../evidence/TF-P02-104/gemma4-{tag}-digests-{}.txt",
        target(card).key()
    ));
    let writing = std::env::var_os("TENTA_WRITE_DIGESTS").is_some();
    // E2B's golden is every architecture's; another model's is held where its architecture has one written
    if model != MODEL && !writing && !file.exists() {
        println!(
            "{model}: no golden on {} ({}), not held",
            target(card).key(),
            file.display()
        );
        return;
    }
    let image = Image::of(model);
    let mut engine = if codes {
        image.engine_codes_default(card)
    } else {
        image.engine(card, None)
    };
    let (rows, fed) = run(&mut engine, &prompt(51, 32), 24, None);
    drop(engine);
    let mut lines = Vec::new();
    for (step, row) in rows.iter().enumerate() {
        assert!(
            row.iter().all(|v| v.is_finite()),
            "{tag}: row {step} is not finite"
        );
        let token = fed.get(step).map_or_else(|| "-".to_owned(), u32::to_string);
        lines.push(if step == 0 {
            format!("gemma4-{tag} prompt 32 pick {token} {:016x}", digest(row))
        } else {
            format!(
                "gemma4-{tag} decode {} pick {token} {:016x}",
                step - 1,
                digest(row)
            )
        });
    }
    let distinct: std::collections::HashSet<u64> = rows.iter().map(|row| digest(row)).collect();
    assert_eq!(
        distinct.len(),
        rows.len(),
        "{tag}: two rows give the same digest"
    );
    let text = lines.join("\n") + "\n";
    if writing {
        std::fs::write(&file, text).expect("the golden file");
        println!("{tag}: wrote {}", file.display());
    } else {
        let golden = std::fs::read_to_string(&file)
            .unwrap_or_else(|error| panic!("{}: {error}", file.display()));
        assert_eq!(text, golden, "the digests differ from {}", file.display());
        println!("{tag}: {} rows match {}", rows.len(), file.display());
    }
}

/// **The word gather's share of a decode step** (ignored: a card and the E2B file): the interleaved gather of one row
/// timed on the card over 2,000 launches against a decode step of one row timed from the host over 200 steps after 20
/// to warm, both printed with the share (a diagnostic figure, not a gate).
#[test]
#[ignore = "a card and the E2B file"]
fn the_word_gathers_share_of_a_decode_step() {
    let image = Image::of(MODEL);
    let card = card();
    let mut engine = image.engine(&card, None);
    let start = prompt(61, 32);
    engine
        .step_prompt(&rows_of(0, &start, 0), start.len())
        .expect("the prompt");
    let (warm, timed) = (20_u32, 200_u32);
    let mut step_seconds = 0.0;
    for step in 0..warm + timed {
        let row = rows_of(0, &[3_000 + step], start.len() + step as usize);
        let begun = std::time::Instant::now();
        engine.step(&row, 1).expect("a decode step");
        if step >= warm {
            step_seconds += begun.elapsed().as_secs_f64();
        }
    }
    let step_ms = step_seconds * 1e3 / f64::from(timed);
    drop(engine);
    let block = image.metadata.gemma4.as_ref().expect("the block");
    let (vocabulary, hidden) = (block.vocabulary as usize, block.hidden as usize);
    let source = image
        .metadata
        .sources
        .iter()
        .find(|source| source.name == "token_embd.weight")
        .expect("the word table");
    let at = source.destination_offset as usize;
    let plane = &image.weights[at..at + source.destination_length as usize];
    let interleaved = q6_k_interleave(plane, vocabulary, hidden).expect("whole blocks");
    let table = card.alloc(interleaved.len()).expect("alloc");
    table.write(&interleaved).expect("write");
    drop(interleaved);
    let (ids, out) = (
        card.alloc(16).expect("alloc"),
        card.alloc(hidden * 4).expect("alloc"),
    );
    ids.write(&4_242_u32.to_le_bytes()).expect("write");
    let ptx = gemma4_q6_k_gather_f32(target(&card)).expect("gather");
    let module = card.load_ptx(ptx.image.text()).expect("module");
    let function = module.function(&ptx.descriptor.name).expect("function");
    let config = gather_launch_config(1, hidden as u32).expect("launch");
    let launches = 2_000_u32;
    let (begun, ended) = (
        card.create_event().expect("event"),
        card.create_event().expect("event"),
    );
    let gather = || {
        function
            .launch(
                config.grid,
                config.block,
                0,
                &[
                    Arg::Ptr(&table),
                    Arg::Ptr(&ids),
                    Arg::Ptr(&out),
                    Arg::U32(hidden as u32),
                    Arg::U32(vocabulary as u32),
                ],
                None,
            )
            .expect("launch");
    };
    gather();
    begun.record(None).expect("record");
    for _ in 0..launches {
        gather();
    }
    ended.record(None).expect("record");
    ended.synchronize().expect("sync");
    let gather_ms =
        f64::from(ended.elapsed_ms_since(&begun).expect("elapsed")) / f64::from(launches);
    println!(
        "diagnostic: the word gather of one row {:.2} us, a decode step of one row {step_ms:.3} ms: {:.3} % of the step",
        gather_ms * 1e3,
        100.0 * gather_ms / step_ms
    );
}

/// **A sampled pick drawn on the card by Gemma 4's engine is `SampledPickRepr::of_row` of the step's row** (ABI 45 group
/// 42, the soft-cap of ABI 71): three seats decode together for eight steps, each step's rows read, then drawn on the card
/// under one record a row (Gemma's own cap of 30 on two rows, none on the third, temperatures, nucleus masses, top-k
/// bounds and counters moving each step); each record is the definition's draw of the raw row under its parameters, a
/// capped row holds `tenta_soft_cap` of its values afterwards and the uncapped row its own bits.
#[test]
#[ignore = "a card and the E2B file"]
fn a_sampled_pick_on_the_card_is_the_draw_of_the_steps_row() {
    use tenta_device::plugin::repr::{SampledPickRepr, SamplingParamsRepr};
    let image = Image::of(MODEL);
    let card = card();
    let mut engine = image.engine(&card, None);
    let prompts: Vec<Vec<u32>> = (0..SEATS as u32)
        .map(|seat| prompt(51 + seat, 40))
        .collect();
    for (seat, tokens) in prompts.iter().enumerate() {
        engine
            .step_prompt(&rows_of(seat as u32, tokens, 0), tokens.len())
            .expect("a seat's prompt");
    }
    let shapes = [
        (0.8f32, 0.95f32, 0u32),
        (1.0, 0.95, 64),
        (0.3, 1.0, 0),
        (1.5, 0.5, 5),
    ];
    let (mut drawn, mut moved) = (0usize, 0usize);
    for step in 0..8usize {
        let rows: Vec<StepRow> = (0..SEATS)
            .map(|seat| StepRow {
                slot: seat as u32,
                token: prompt(61 + seat as u32, 9)[1 + step],
                position: (prompts[seat].len() + step) as u32,
            })
            .collect();
        engine.step(&rows, 1).expect("the decode step");
        let raw: Vec<Vec<f32>> = (0..SEATS)
            .map(|row| engine.logits(row).expect("a row"))
            .collect();
        let picks: Vec<(u32, SamplingParamsRepr)> = (0..SEATS)
            .map(|row| {
                let (temperature, top_p, top_k) = shapes[(step + row) % shapes.len()];
                (
                    row as u32,
                    SamplingParamsRepr {
                        temperature,
                        top_p,
                        top_k,
                        soft_cap: if row == 2 { 0.0 } else { 30.0 },
                        seed: 1234 + row as u64,
                        position: step as u64,
                    },
                )
            })
            .collect();
        let records = engine.sampled_picks(&picks).expect("the card's draws");
        for ((row, params), record) in picks.iter().zip(&records) {
            let raw = &raw[*row as usize];
            let want = SampledPickRepr::of_row(raw, params);
            let [token, candidates, draws, reserved] = *record;
            assert_eq!(
                SampledPickRepr {
                    token,
                    candidates,
                    draws,
                    reserved
                },
                want,
                "step {step} row {row} under {params:?}"
            );
            let held = engine
                .logits(*row as usize)
                .expect("the row after the draw");
            let expected: Vec<u32> = raw
                .iter()
                .map(|value| tenta_numerics::tenta_soft_cap(*value, params.soft_cap).to_bits())
                .collect();
            assert_eq!(bits(&held), expected, "step {step} row {row}: the row held");
            if params.soft_cap != 0.0 {
                let uncapped = SampledPickRepr::of_row(
                    raw,
                    &SamplingParamsRepr {
                        soft_cap: 0.0,
                        ..*params
                    },
                );
                moved += usize::from(uncapped.candidates != want.candidates);
            }
            drawn += 1;
        }
    }
    println!(
        "{drawn} draws equal the definition's; the cap moved the candidates of {moved} capped draws"
    );
    assert!(moved > 0, "the cap moved no capped draw's candidates");
}

/// **The models a pair's card tests run**: E2B, cut in sequence slices on every layer by the shared rule (one key head a
/// kind; ADR-0049 amendment of 2026-12-12: each rank attends every query head over its slice of a 32-position table block,
/// its records folded over the slices), the 12B (its full layers sliced, its sliding layers key-head shares read in tiles
/// of the sliced table, `tenta_pool_runtime::tiled_entries`), and the 31B (key-head shares of both kinds).
const PAIR_MODELS: [&str; 3] = [MODEL, MODEL_12B, MODEL_31B];

/// **The seats of a pair's test**: the widest decode batch it holds to its solo rows.
const PAIR_SEATS: usize = 32;

/// The blocks a seat's lane holds in a pair's test: 160 positions, every prompt and decode it steps.
const PAIR_BLOCKS: usize = 10;

/// The longest pass a pair's test runs: its chunked prompt whole.
const PAIR_PROMPT: usize = 144;

/// The decode batches a pair's test holds to their rows alone, 2 to 32 rows.
const PAIR_BATCHES: [usize; 6] = [2, 3, 5, 8, 16, 32];

/// **The seats, the blocks a seat's lane holds and the longest pass of a pair's test**: [`PAIR_SEATS`],
/// [`PAIR_BLOCKS`] and [`PAIR_PROMPT`].
const PAIR_SHAPE: (usize, usize, usize) = (PAIR_SEATS, PAIR_BLOCKS, PAIR_PROMPT);

/// **The prompt of a pair's long pass**: past the 512 rows from which a pair runs a pass's exchanges beside its products
/// (`tp::OVERLAP_FROM_ROWS`), cut into `tp::OVERLAP_SPANS` (two) spans after each layer's attention, of 515 rows each.
const PAIR_LONG_PROMPT: usize = 1_030;

/// **The cuts of the long prompt**: passes of 100 rows (no pass runs its exchanges beside its products), and of 700 (the
/// first does, in two spans of 350; the last 330 do not).
const PAIR_LONG_CUTS: [usize; 2] = [100, 700];

/// **One seat holding the long prompt and two decode steps after it**, in blocks of 16 positions, and its longest pass.
const PAIR_LONG_SHAPE: (usize, usize, usize) =
    (1, (PAIR_LONG_PROMPT + 2).div_ceil(16), PAIR_LONG_PROMPT);

/// The cards of a pair: the first two the driver lists.
fn pair_cards() -> Vec<Arc<Card>> {
    let driver = Driver::load().expect("driver");
    (0..2)
        .map(|ordinal| {
            let card = driver.open(ordinal).expect("a card of the pair");
            target(&card);
            card
        })
        .collect()
}

/// **`image`'s model as a tensor group over `cards`** exchanging `wire`: `seats` seats, each region (a seat's lane of the
/// ranks' own lanes) its own run of `blocks` blocks from entry 0 at origin 0, as
/// [`Image::engine_with`] lays one card's, passes of up to `rows` rows; the pool sized by the model's lanes, never fewer
/// than a rank's.
fn pair_of(
    image: &Image,
    cards: &[Arc<Card>],
    wire: ExchangeWire,
    shape: (usize, usize, usize),
) -> TensorGroup<DenseEngine> {
    pair_of_cache(image, cards, wire, shape, false)
}

/// [`pair_of`], every rank's pools holding E4M3 codes where `codes` (the plan's `--kv-cache fp8`).
fn pair_of_cache(
    image: &Image,
    cards: &[Arc<Card>],
    wire: ExchangeWire,
    (seats, blocks, rows): (usize, usize, usize),
    codes: bool,
) -> TensorGroup<DenseEngine> {
    let model_lanes = image.lanes();
    let mut group = TensorGroup::<DenseEngine>::from_gemma4_image(
        cards,
        &image.metadata,
        &(&image.weights[..], &image.constants[..]),
        EngineLimits {
            seats,
            pool_blocks: seats * model_lanes * blocks,
            max_blocks: blocks,
            max_rows: rows,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        },
        Some(wire),
        codes,
    )
    .expect("the pair");
    let lanes = group.kv_lanes().map_or(1, |of| of.lanes().len());
    assert!(lanes <= model_lanes, "a rank's lanes past the model's");
    for region in 0..seats * lanes {
        let row: Vec<u32> = (0..blocks)
            .map(|block| (region * blocks + block) as u32)
            .collect();
        group.set_table_row(region, &row).expect("the table row");
    }
    group
}

/// Row `row`'s logits of the group's last step, as bits.
fn pair_bits(group: &TensorGroup<DenseEngine>, row: usize) -> Vec<u32> {
    let row = group.logits(row).expect("a row of the pair");
    assert!(
        row.iter().all(|v| v.is_finite()),
        "a row of the pair is not finite"
    );
    bits(&row)
}

/// **Seat 0 of the group stepped through `prompt` whole and `decodes` greedy steps** ([`run`]'s road on a pair): the
/// prompt's last row and each decode step's row, and the tokens fed.
fn pair_run(
    group: &mut TensorGroup<DenseEngine>,
    prompt: &[u32],
    decodes: usize,
) -> (Vec<Vec<f32>>, Vec<u32>) {
    group
        .step_prompt(&rows_of(0, prompt, 0), prompt.len(), false)
        .expect("the prompt");
    let mut rows = vec![group.logits(prompt.len() - 1).expect("the prompt's row")];
    let mut fed = Vec::new();
    for step in 0..decodes {
        let token = argmax(rows.last().expect("a row")) as u32;
        fed.push(token);
        group
            .step(&rows_of(0, &[token], prompt.len() + step), 1)
            .expect("a decode step");
        rows.push(group.logits(0).expect("the decode's row"));
    }
    (rows, fed)
}

/// A malformed fresh cut cannot consume a capture slot or fence the
/// group. Without a drafter, negotiation is a no-op. A malformed
/// continuation must also leave the valid kept pass intact.
#[test]
#[ignore = "opens two CUDA cards and reads Gemma 4 E2B"]
fn invalid_pair_cut_leaves_the_pass_retryable() {
    let cards = pair_cards();
    let image = Image::of(MODEL);
    let mut group = pair_of(&image, &cards, ExchangeWire::Bf16, PAIR_SHAPE);
    assert!(group.cuts_prompt_passes());
    let valid = rows_of(0, &prompt(41, 32), 0);
    let mut invalid = valid.clone();
    invalid[1].token = u32::MAX;
    let budget = Some(std::time::Duration::ZERO);
    assert!(
        group
            .step_prompt_cut(&invalid, valid.len(), false, budget)
            .is_err()
    );
    assert!(group.fenced().is_none());
    assert!(
        !group
            .step_prompt_cut(&valid, valid.len(), false, budget)
            .unwrap()
    );
    assert!(group.walks_a_cut(0));
    assert!(
        group
            .step_prompt_cut(&invalid, valid.len(), false, budget)
            .is_err()
    );
    assert!(group.walks_a_cut(0));
    assert!(
        group
            .step_prompt_cut(&valid, valid.len(), false, None)
            .unwrap()
    );
    let expected = pair_bits(&group, valid.len() - 1);
    group.step_prompt(&valid, valid.len(), false).unwrap();
    assert_eq!(pair_bits(&group, valid.len() - 1), expected);
}

/// **A pair's rows do not depend on their batch or on where a prompt's passes are cut** (ignored: two cards and the
/// 31B file): under the BF16 and the `f32` wire, each of [`PAIR_SEATS`] seats' decode sequence (a
/// prompt of 3 to 10 tokens, then six forced tokens) stepped alone on seat 0, then every batch of [`PAIR_BATCHES`] (2 to
/// 32 rows, a seat a row) stepped together, and under the BF16 wire over a pool of E4M3 codes too (the plan's
/// `--kv-cache fp8`, every rank's pools codes): every seat's every row the bits it answered alone. A prompt of
/// [`PAIR_PROMPT`] tokens whole, in chunks of 16 and in chunks of 48 (each chunk before the last reading no row): the
/// same last row and the same two decode steps after it; two seats' prompts of 40 in one pass: each seat's last row
/// its bits alone.
#[test]
#[ignore = "two cards and the E2B file; the 12B and the 31B where present"]
fn a_pairs_rows_do_not_depend_on_their_batch_or_their_cuts() {
    let cards = pair_cards();
    for model in present(&PAIR_MODELS) {
        let image = Image::of(model);
        for (wire, codes) in [
            (ExchangeWire::Bf16, false),
            (ExchangeWire::F32, false),
            (ExchangeWire::Bf16, true),
        ] {
            let label = format!(
                "{} pair {}{}",
                tag(model),
                wire.name(),
                if codes { " e4m3" } else { "" }
            );
            let mut group = pair_of_cache(&image, &cards, wire, PAIR_SHAPE, codes);
            let sequences: Vec<Vec<u32>> = (0..PAIR_SEATS as u32)
                .map(|seat| prompt(100 + seat, 3 + seat as usize % 8 + 6))
                .collect();
            let decode_rows = |sequence: &[u32], seat: u32, step: usize| StepRow {
                slot: seat,
                token: sequence[sequence.len() - 6 + step],
                position: (sequence.len() - 6 + step) as u32,
            };
            let mut solo = Vec::with_capacity(PAIR_SEATS);
            for sequence in &sequences {
                let prompt = &sequence[..sequence.len() - 6];
                group
                    .step_prompt(&rows_of(0, prompt, 0), prompt.len(), true)
                    .expect("a seat's prompt alone");
                let mut rows = Vec::with_capacity(6);
                for step in 0..6 {
                    group
                        .step(&[decode_rows(sequence, 0, step)], 1)
                        .expect("a decode alone");
                    rows.push(pair_bits(&group, 0));
                }
                solo.push(rows);
            }
            for &batch in &PAIR_BATCHES {
                let seats = 0..batch as u32;
                let prompts: Vec<StepRow> = seats
                    .clone()
                    .flat_map(|seat| {
                        let sequence = &sequences[seat as usize];
                        rows_of(seat, &sequence[..sequence.len() - 6], 0)
                    })
                    .collect();
                // the seats' prompts, each its own pass (prompts of unequal length are no one pass)
                for seat in seats.clone() {
                    let mine: Vec<StepRow> = prompts
                        .iter()
                        .filter(|row| row.slot == seat)
                        .copied()
                        .collect();
                    group
                        .step_prompt(&mine, mine.len(), true)
                        .expect("a seat's prompt");
                }
                for step in 0..6 {
                    let rows: Vec<StepRow> = seats
                        .clone()
                        .map(|seat| decode_rows(&sequences[seat as usize], seat, step))
                        .collect();
                    group.step(&rows, 1).expect("a batched decode");
                    for (seat, alone) in solo.iter().take(batch).enumerate() {
                        assert_eq!(
                            pair_bits(&group, seat),
                            alone[step],
                            "{label}: seat {seat}'s decode step {step} in a batch of {batch}"
                        );
                    }
                }
            }
            println!(
                "{label}: every seat's decode rows alone and in batches of {PAIR_BATCHES:?}: the same bits"
            );
            let long = prompt(61, PAIR_PROMPT);
            let next = [1_234_u32, 5_678];
            let after = |group: &mut TensorGroup<DenseEngine>| -> Vec<Vec<u32>> {
                next.iter()
                    .enumerate()
                    .map(|(step, &token)| {
                        group
                            .step(&rows_of(0, &[token], PAIR_PROMPT + step), 1)
                            .expect("a decode after the prompt");
                        pair_bits(group, 0)
                    })
                    .collect()
            };
            group
                .step_prompt(&rows_of(0, &long, 0), PAIR_PROMPT, false)
                .expect("the whole prompt");
            let whole = pair_bits(&group, PAIR_PROMPT - 1);
            let whole_after = after(&mut group);
            for chunk in [16, 48] {
                for (at, tokens) in long.chunks(chunk).enumerate() {
                    let last = (at + 1) * chunk >= PAIR_PROMPT;
                    group
                        .step_prompt(&rows_of(0, tokens, at * chunk), tokens.len(), !last)
                        .expect("a chunk");
                }
                let last = (PAIR_PROMPT - 1) % chunk;
                assert_eq!(
                    pair_bits(&group, last),
                    whole,
                    "{label}: the last row in chunks of {chunk}"
                );
                assert_eq!(
                    after(&mut group),
                    whole_after,
                    "{label}: the decodes after chunks of {chunk}"
                );
            }
            let pair_prompts = [prompt(71, 40), prompt(72, 40)];
            let mut alone = Vec::new();
            for (seat, tokens) in pair_prompts.iter().enumerate() {
                group
                    .step_prompt(&rows_of(seat as u32, tokens, 0), 40, false)
                    .expect("a seat's prompt alone");
                alone.push(pair_bits(&group, 39));
            }
            let both: Vec<StepRow> = pair_prompts
                .iter()
                .enumerate()
                .flat_map(|(seat, tokens)| rows_of(seat as u32, tokens, 0))
                .collect();
            group
                .step_prompt(&both, 40, false)
                .expect("two seats' prompts in one pass");
            for (seat, row) in alone.iter().enumerate() {
                assert_eq!(
                    &pair_bits(&group, seat * 40 + 39),
                    row,
                    "{label}: seat {seat}'s last prompt row beside another seat's"
                );
            }
            println!(
                "{label}: a prompt of {PAIR_PROMPT} whole and in chunks of 16 and 48, and two seats' prompts in one pass: the same rows"
            );
        }
    }
}

/// **The models a prompt pass cut at its layers is held on** (ABI 80): E2B (per-layer inputs kept across the cut) and
/// the 31B where present, on one card and on a pair.
const CUT_MODELS: [&str; 2] = [MODEL, MODEL_31B];

/// **The prompt a cut pass runs**: a first chunk of [`CUT_CHUNKS`]`.0` rows reading none, then one of `.1` rows reading
/// its last; the decoder beside it holds [`CUT_DECODER`] tokens of prompt.
const CUT_CHUNKS: (usize, usize) = (100, 200);
const CUT_DECODER: usize = 8;

/// The segments after which a cut pass is given up and run again ([`a_prompt_pass_cut_at_its_layers_answers_the_uncut_bits`]).
const CUT_GIVEN_UP_AFTER: usize = 3;

/// The decode steps of seat 0 after its cut prompt.
const CUT_AFTER: usize = 2;

/// **The decoder's token at its `step`'th decode** (seat 1, between a cut pass's segments): a fixed token, so the
/// uncut run steps the same rows.
const fn cut_decoder_token(step: usize) -> u32 {
    1_000 + step as u32 * 7
}

/// **What a cut run answered**: the last row of seat 0's prompt, its decode rows after it, the decoder's rows between the
/// segments, and the segments each chunk ran in.
struct CutAnswers {
    last: Vec<u32>,
    after: Vec<Vec<u32>>,
    decoder: Vec<Vec<u32>>,
    segments: Vec<usize>,
}

/// The bits of `got` that differ from `want`'s, summed over the rows.
fn differing_bits(got: &[Vec<u32>], want: &[Vec<u32>]) -> u32 {
    got.iter()
        .zip(want)
        .map(|(got, want)| {
            got.iter()
                .zip(want)
                .map(|(a, b)| (a ^ b).count_ones())
                .sum::<u32>()
        })
        .sum()
}

/// **The engine a cut test steps** (one card or a pair): a prompt chunk under a cut budget, a decode step, a row's bits
/// and the word that gives a seat's cut up.
trait CutRoad {
    fn prompt_cut(
        &mut self,
        rows: &[StepRow],
        headless: bool,
        budget: Option<std::time::Duration>,
    ) -> bool;
    fn decode(&mut self, rows: &[StepRow]);
    fn row_bits(&self, row: usize) -> Vec<u32>;
    fn give_up(&mut self, slot: usize);
    fn holds_cut(&self) -> bool;
}

impl CutRoad for DenseEngine {
    fn prompt_cut(
        &mut self,
        rows: &[StepRow],
        headless: bool,
        budget: Option<std::time::Duration>,
    ) -> bool {
        let read = if headless {
            RowsRead::None
        } else {
            RowsRead::Last
        };
        self.step_prompt_cut(rows, rows.len(), read, budget)
            .expect("a prompt segment")
    }
    fn decode(&mut self, rows: &[StepRow]) {
        self.step(rows, 1).expect("a decode step");
    }
    fn row_bits(&self, row: usize) -> Vec<u32> {
        bits(&self.logits(row).expect("a row"))
    }
    fn give_up(&mut self, slot: usize) {
        self.drop_prompt_cut(slot);
    }
    fn holds_cut(&self) -> bool {
        self.holds_prompt_cut()
    }
}

impl CutRoad for TensorGroup<DenseEngine> {
    fn prompt_cut(
        &mut self,
        rows: &[StepRow],
        headless: bool,
        budget: Option<std::time::Duration>,
    ) -> bool {
        self.step_prompt_cut(rows, rows.len(), headless, budget)
            .expect("a prompt segment of the pair")
    }
    fn decode(&mut self, rows: &[StepRow]) {
        self.step(rows, 1).expect("a decode step of the pair");
    }
    fn row_bits(&self, row: usize) -> Vec<u32> {
        pair_bits(self, row)
    }
    fn give_up(&mut self, slot: usize) {
        self.drop_prompt_cut(slot);
    }
    fn holds_cut(&self) -> bool {
        false
    }
}

/// **One run of a cut test**: seat 1's prompt, then seat 0's two chunks ([`CUT_CHUNKS`]), each under a budget of a
/// nanosecond (an eighth of the layers, then a layer a segment) with a decode step of seat 1 between every two segments
/// where `cut`, else whole; with `given_up`, the first chunk's pass given up after [`CUT_GIVEN_UP_AFTER`] segments (the
/// plugin's word on a seat that moves) and run again from its first layer. Then [`CUT_AFTER`] decode steps of seat 0 and,
/// in the uncut run, as many of seat 1 as the cut run stepped (`decoder_steps`).
fn cut_test_run(
    road: &mut dyn CutRoad,
    (prompt, decoder): (&[u32], &[u32]),
    cut: bool,
    given_up: bool,
    decoder_steps: usize,
) -> CutAnswers {
    let budget = cut.then_some(std::time::Duration::from_nanos(1));
    assert!(road.prompt_cut(&rows_of(1, decoder, 0), false, None));
    let mut decoded = 0;
    let mut decoder_rows = Vec::new();
    let mut segments = Vec::new();
    let (first, second) = CUT_CHUNKS;
    for (at, (from, width)) in [(0, first), (first, second)].into_iter().enumerate() {
        let rows = rows_of(0, &prompt[from..from + width], from);
        let headless = at == 0;
        let mut count = 0;
        let mut give_up = given_up && at == 0;
        loop {
            count += 1;
            if road.prompt_cut(&rows, headless, budget) {
                break;
            }
            road.decode(&rows_of(
                1,
                &[cut_decoder_token(decoded)],
                CUT_DECODER + decoded,
            ));
            decoder_rows.push(road.row_bits(0));
            decoded += 1;
            if give_up && count == CUT_GIVEN_UP_AFTER {
                road.give_up(0);
                assert!(!road.holds_cut(), "a cut given up is held no more");
                give_up = false;
                count = 0;
            }
        }
        segments.push(count);
    }
    let last = road.row_bits(second - 1);
    let mut after = Vec::with_capacity(CUT_AFTER);
    for step in 0..CUT_AFTER {
        road.decode(&rows_of(0, &[2_000 + step as u32], first + second + step));
        after.push(road.row_bits(0));
    }
    while decoded < decoder_steps {
        road.decode(&rows_of(
            1,
            &[cut_decoder_token(decoded)],
            CUT_DECODER + decoded,
        ));
        decoder_rows.push(road.row_bits(0));
        decoded += 1;
    }
    CutAnswers {
        last,
        after,
        decoder: decoder_rows,
        segments,
    }
}

/// **A cut test over `road`**: the cut run, the uncut run stepping the same decoder rows, and the cut run given up part
/// way; the prompt's last row, its decode rows after it and the decoder's rows between the segments the uncut run's bit
/// for bit. Prints the segments and the differing bits.
fn cut_test(road: &mut dyn CutRoad, label: &str) {
    let prompt = prompt(91, CUT_CHUNKS.0 + CUT_CHUNKS.1);
    let decoder = prompt_tokens_of_the_decoder();
    let cut = cut_test_run(road, (&prompt, &decoder), true, false, 0);
    let steps = cut.decoder.len();
    let whole = cut_test_run(road, (&prompt, &decoder), false, false, steps);
    let again = cut_test_run(road, (&prompt, &decoder), true, true, 0);
    let prompt_bits = differing_bits(
        std::slice::from_ref(&cut.last),
        std::slice::from_ref(&whole.last),
    );
    let after_bits = differing_bits(&cut.after, &whole.after);
    let decoder_bits = differing_bits(&cut.decoder, &whole.decoder[..steps]);
    let again_prompt_bits = differing_bits(
        std::slice::from_ref(&again.last),
        std::slice::from_ref(&whole.last),
    );
    let again_decoder_bits = differing_bits(
        &again.decoder,
        &whole.decoder[..again.decoder.len().min(steps)],
    );
    println!(
        "gemma4_prompt_cut {label} segments={:?} given_up_segments={:?} prompt_bits={prompt_bits} after_bits={after_bits} \
         decoder_rows={steps} decoder_bits={decoder_bits} given_up_prompt_bits={again_prompt_bits} \
         given_up_decoder_bits={again_decoder_bits}",
        cut.segments, again.segments
    );
    assert!(
        cut.segments.iter().all(|&count| count > 1),
        "{label}: every chunk was cut"
    );
    assert_eq!(cut.last, whole.last, "{label}: the cut prompt's last row");
    assert_eq!(
        cut.after, whole.after,
        "{label}: the decode rows after the cut prompt"
    );
    assert_eq!(
        cut.decoder,
        whole.decoder[..steps],
        "{label}: the decoder's rows between the segments"
    );
    assert_eq!(
        again.last, whole.last,
        "{label}: the prompt's last row after a cut given up"
    );
    assert_eq!(
        again.after, whole.after,
        "{label}: the decode rows after a cut given up"
    );
    assert!(
        again.decoder.len() > steps,
        "{label}: the pass given up ran its first segments again"
    );
}

/// The decoder's prompt ([`CUT_DECODER`] tokens).
fn prompt_tokens_of_the_decoder() -> Vec<u32> {
    prompt(92, CUT_DECODER)
}

/// **A prompt pass cut at its layers answers the uncut bits, one card** (ABI 80, ADR-0013 amendment of 2026-12-10;
/// ignored: a card and the E2B file, the 31B where present): a chunk of [`CUT_CHUNKS`]`.0` rows reading none and one of
/// `.1` reading its last, each cut after an eighth of the layers and then after every layer, a decode step of another
/// seat between every two segments: the prompt's last row, the decode rows after it and the other seat's rows the bits of
/// the run with no cut; a pass given up after [`CUT_GIVEN_UP_AFTER`] segments runs again from its first layer to the
/// same bits, a decode row of the kept seat gives the cut up where another seat's keeps it, and a segment from a later
/// layer that goes on with no kept pass is refused.
#[test]
#[ignore = "a card and the E2B file; the 31B where present"]
fn a_prompt_pass_cut_at_its_layers_answers_the_uncut_bits() {
    let card = card();
    for model in present(&CUT_MODELS) {
        let image = Image::of(model);
        let mut engine = image.engine(&card, None);
        cut_test(&mut engine, &format!("{} card", tag(model)));
        // another seat's decode step keeps a kept pass, and a decode row of the kept seat gives it up (its keys would lie
        // where the kept pass goes on)
        let chunk = prompt(94, 64);
        let budget = Some(std::time::Duration::from_nanos(1));
        let whole = engine
            .step_prompt_cut(&rows_of(0, &chunk, 0), 64, RowsRead::Last, budget)
            .expect("a first segment");
        assert!(!whole && engine.holds_prompt_cut(), "the pass was cut");
        engine
            .step(&rows_of(1, &[cut_decoder_token(0)], CUT_DECODER), 1)
            .expect("another seat's decode");
        assert!(
            engine.holds_prompt_cut(),
            "another seat's decode keeps the cut"
        );
        engine
            .step(&rows_of(0, &[3_000], 64), 1)
            .expect("the kept seat's decode");
        assert!(
            !engine.holds_prompt_cut(),
            "the kept seat's decode gives the cut up"
        );
        // a segment from a later layer of a pass nobody kept is refused, and leaves no cut behind
        let prompt = prompt(93, 64);
        let refused =
            engine.step_prompt_layers(&rows_of(0, &prompt, 0), 64, RowsRead::Last, Some((3, 4)));
        assert!(refused.is_err(), "a segment that goes on with no kept pass");
        assert!(!engine.holds_prompt_cut());
    }
}

/// **A prompt pass cut at its layers answers the uncut bits, a pair** (ABI 80; ignored: two cards and the 31B file):
/// [`a_prompt_pass_cut_at_its_layers_answers_the_uncut_bits`]' runs on a tensor group under the BF16 wire, every rank
/// stopping at the same layer.
#[test]
#[ignore = "two cards and the E2B file; the 12B and the 31B where present"]
fn a_pairs_prompt_pass_cut_at_its_layers_answers_the_uncut_bits() {
    let cards = pair_cards();
    for model in present(&PAIR_MODELS) {
        let image = Image::of(model);
        let blocks = (CUT_CHUNKS.0 + CUT_CHUNKS.1 + 4 * CUT_AFTER + 200).div_ceil(16);
        let mut group = pair_of(
            &image,
            &cards,
            ExchangeWire::Bf16,
            (2, blocks, CUT_CHUNKS.1),
        );
        cut_test(&mut group, &format!("{} pair", tag(model)));
    }
}

/// **A pair's long pass answers its rows' bits with its exchanges beside its products** (ignored: two cards and the
/// 31B file): under the BF16 and the `f32` wire, a prompt of [`PAIR_LONG_PROMPT`] tokens in
/// one pass (its rows after each layer's attention in spans, each span's all-reduce on the exchange's stream beside the
/// next span's products), then in passes of each of [`PAIR_LONG_CUTS`]: the same last row and the same two decode steps
/// after it, which read every row's keys and values of every layer the long pass wrote.
#[test]
#[ignore = "two cards and the E2B file; the 12B and the 31B where present"]
fn a_pairs_long_pass_answers_its_rows_bits_with_its_exchanges_beside_its_products() {
    let cards = pair_cards();
    for model in present(&PAIR_MODELS) {
        let image = Image::of(model);
        for wire in [ExchangeWire::Bf16, ExchangeWire::F32] {
            let label = format!("{} pair {}", tag(model), wire.name());
            let mut group = pair_of(&image, &cards, wire, PAIR_LONG_SHAPE);
            let long = prompt(81, PAIR_LONG_PROMPT);
            let next = [2_345_u32, 6_789];
            let after = |group: &mut TensorGroup<DenseEngine>| -> Vec<Vec<u32>> {
                next.iter()
                    .enumerate()
                    .map(|(step, &token)| {
                        group
                            .step(&rows_of(0, &[token], PAIR_LONG_PROMPT + step), 1)
                            .expect("a decode after the prompt");
                        pair_bits(group, 0)
                    })
                    .collect()
            };
            group
                .step_prompt(&rows_of(0, &long, 0), PAIR_LONG_PROMPT, false)
                .expect("the long pass");
            let whole = pair_bits(&group, PAIR_LONG_PROMPT - 1);
            let whole_after = after(&mut group);
            for chunk in PAIR_LONG_CUTS {
                for (at, tokens) in long.chunks(chunk).enumerate() {
                    let last = (at + 1) * chunk >= PAIR_LONG_PROMPT;
                    group
                        .step_prompt(&rows_of(0, tokens, at * chunk), tokens.len(), !last)
                        .expect("a pass of the cut");
                }
                assert_eq!(
                    pair_bits(&group, (PAIR_LONG_PROMPT - 1) % chunk),
                    whole,
                    "{label}: the last row in passes of {chunk}"
                );
                assert_eq!(
                    after(&mut group),
                    whole_after,
                    "{label}: the decodes after passes of {chunk}"
                );
            }
            println!(
                "{label}: a prompt of {PAIR_LONG_PROMPT} in one pass and in passes of {PAIR_LONG_CUTS:?}: the same rows"
            );
        }
    }
}

/// **A pair's chained picks are its unchained picks** (ABI 44 group 41 on a pair, AMD's design; ignored: two cards and the
/// 31B file): eight seats' prompts, then 40 greedy rounds of every seat, once with the host reading
/// each round's picks before it steps the next and once with round `r + 1` queued behind round `r` before round `r` is
/// collected, its tokens read from round `r`'s picks on each rank's own card (the pick slots alternating, the seats in
/// reverse order every other round, so a row's source is never its place), under the BF16 and the `f32` wire: every
/// round's picks the same, the group answering a round only where both ranks picked alike.
#[test]
#[ignore = "two cards and the E2B file; the 12B and the 31B where present"]
fn a_pairs_chained_picks_are_its_unchained_picks() {
    const SEATS: u32 = 8;
    const ROUNDS: usize = 40;
    const PROMPT: usize = 8;
    let cards = pair_cards();
    for model in present(&PAIR_MODELS) {
        let image = Image::of(model);
        for wire in [ExchangeWire::Bf16, ExchangeWire::F32] {
            let label = format!("{} pair {}", tag(model), wire.name());
            let mut group = pair_of(&image, &cards, wire, PAIR_SHAPE);
            let order = |round: usize| -> Vec<u32> {
                let seats: Vec<u32> = (0..SEATS).collect();
                if round % 2 == 1 {
                    seats.into_iter().rev().collect()
                } else {
                    seats
                }
            };
            let prompts = |group: &mut TensorGroup<DenseEngine>| -> Vec<u32> {
                (0..SEATS)
                    .map(|seat| {
                        let tokens = prompt(400 + seat, PROMPT + 1);
                        group
                            .step_prompt(&rows_of(seat, &tokens[..PROMPT], 0), PROMPT, true)
                            .expect("a seat's prompt");
                        tokens[PROMPT]
                    })
                    .collect()
            };
            let first = prompts(&mut group);
            let mut token = first.clone();
            let mut want: Vec<Vec<[u32; 4]>> = Vec::with_capacity(ROUNDS);
            for round in 0..ROUNDS {
                let seats = order(round);
                let rows: Vec<StepRow> = seats
                    .iter()
                    .map(|&seat| StepRow {
                        slot: seat,
                        token: token[seat as usize],
                        position: (PROMPT + round) as u32,
                    })
                    .collect();
                let picks = group.step_picks(&rows).expect("an unchained round");
                let mut by_seat = vec![[0; 4]; SEATS as usize];
                for (&seat, pick) in seats.iter().zip(&picks) {
                    by_seat[seat as usize] = *pick;
                    token[seat as usize] = pick[0];
                }
                want.push(by_seat);
            }
            assert_eq!(prompts(&mut group), first);
            let mut flights = std::collections::VecDeque::new();
            let mut got: Vec<Vec<[u32; 4]>> = Vec::with_capacity(ROUNDS);
            let collect = |group: &TensorGroup<DenseEngine>,
                           flights: &mut std::collections::VecDeque<(_, usize, Vec<u32>)>,
                           got: &mut Vec<Vec<[u32; 4]>>| {
                let (flight, slot, seats) = flights.pop_front().expect("a round in flight");
                let picks = group
                    .collect_greedy(&flight, slot)
                    .expect("a chained round");
                let mut by_seat = vec![[0; 4]; SEATS as usize];
                for (&seat, pick) in seats.iter().zip(&picks) {
                    by_seat[seat as usize] = *pick;
                }
                got.push(by_seat);
            };
            let mut previous: Option<Vec<u32>> = None;
            for round in 0..ROUNDS {
                let seats = order(round);
                let rows: Vec<StepRow> = seats
                    .iter()
                    .map(|&seat| StepRow {
                        slot: seat,
                        token: if previous.is_some() {
                            0
                        } else {
                            first[seat as usize]
                        },
                        position: (PROMPT + round) as u32,
                    })
                    .collect();
                let plan = previous.as_ref().map(|before: &Vec<u32>| {
                    let sources = seats
                        .iter()
                        .map(|seat| {
                            before
                                .iter()
                                .position(|x| x == seat)
                                .expect("a seat of the round before")
                                as u32
                        })
                        .collect();
                    ((round + 1) & 1, sources)
                });
                let flight = group
                    .submit_greedy(&rows, plan, round & 1)
                    .expect("a chained round");
                flights.push_back((flight, round & 1, seats.clone()));
                previous = Some(seats);
                if flights.len() == 2 {
                    collect(&group, &mut flights, &mut got);
                }
            }
            while !flights.is_empty() {
                collect(&group, &mut flights, &mut got);
            }
            for round in 0..ROUNDS {
                assert_eq!(got[round], want[round], "{label}: round {round}");
            }
            println!(
                "{label}: {ROUNDS} chained rounds of {SEATS} seats answer the unchained picks"
            );
        }
    }
}

/// **A pair's solo digests match the golden of its model, wire and architecture** (ignored: two cards and the 31B file):
/// the request of [`digests_match_the_golden`] (a prompt of 32, 24 greedy decode steps) on the pair, each row's digest and pick against `evidence/TF-P02-104/solo-digests-gemma4-<model>-pair-<wire>-<arch>.txt`
/// (`TENTA_WRITE_DIGESTS=1` writes it; an architecture with no file is a named skip). A pair's bits are its own, not one
/// card's (its partial sums cross the wire), so its goldens are its own. Beside it, **the greedy tokens agree with one
/// card's**: the same request on the first card alone, the tokens agreeing before the first that differs reported, never
/// gated.
#[test]
#[ignore = "two cards and the E2B file; the 12B and the 31B where present"]
fn a_pairs_solo_digests_match_the_golden() {
    let writing = std::env::var_os("TENTA_WRITE_DIGESTS").is_some();
    for model in present(&PAIR_MODELS) {
        let image = Image::of(model);
        let cards = pair_cards();
        let arch = target(&cards[0]).key();
        let mut picks = Vec::new();
        for wire in [ExchangeWire::Bf16, ExchangeWire::F32] {
            let label = format!("gemma4-{}-pair-{}", tag(model), wire.name());
            let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
                "../../../evidence/TF-P02-104/solo-digests-{label}-{arch}.txt"
            ));
            if !writing && !file.exists() {
                println!(
                    "SKIPPED: no golden digests for {label} on {arch} ({}); write them with TENTA_WRITE_DIGESTS=1",
                    file.display()
                );
                continue;
            }
            let mut group = pair_of(&image, &cards, wire, PAIR_SHAPE);
            let (rows, fed) = pair_run(&mut group, &prompt(51, 32), 24);
            drop(group);
            let lines: Vec<String> = rows
                .iter()
                .enumerate()
                .map(|(step, row)| {
                    let token = fed.get(step).map_or_else(|| "-".to_owned(), u32::to_string);
                    if step == 0 {
                        format!("{label} prompt 32 pick {token} {:016x}", digest(row))
                    } else {
                        format!(
                            "{label} decode {} pick {token} {:016x}",
                            step - 1,
                            digest(row)
                        )
                    }
                })
                .collect();
            let distinct: std::collections::HashSet<u64> =
                rows.iter().map(|row| digest(row)).collect();
            assert_eq!(
                distinct.len(),
                rows.len(),
                "{label}: two rows give the same digest"
            );
            let text = lines.join("\n") + "\n";
            if writing {
                std::fs::write(&file, &text).expect("the golden file");
                println!("{label}: wrote {}", file.display());
            } else {
                let golden = std::fs::read_to_string(&file)
                    .unwrap_or_else(|error| panic!("{}: {error}", file.display()));
                assert_eq!(text, golden, "the digests differ from {}", file.display());
                println!("{label}: {} rows match {}", rows.len(), file.display());
            }
            picks.push((wire, fed));
        }
        if picks.is_empty() {
            continue;
        }
        let mut engine = image.engine(&cards[0], None);
        drop(cards);
        let (_, one_card) = run(&mut engine, &prompt(51, 32), 24, None);
        drop(engine);
        for (wire, fed) in &picks {
            let agreeing = fed
                .iter()
                .zip(&one_card)
                .take_while(|(pair, card)| pair == card)
                .count();
            let equal = fed
                .iter()
                .zip(&one_card)
                .filter(|(pair, card)| pair == card)
                .count();
            println!(
                "{} pair {}: {agreeing} of {} greedy tokens agree with one card's before the first that differs, \
                 {equal} equal in all",
                tag(model),
                wire.name(),
                one_card.len()
            );
        }
    }
}

/// **A pair's logits answer the CPU oracle within one card's bound** (ignored: two cards and the 31B
/// file): the request of [`a_pairs_solo_digests_match_the_golden`] (a prompt of 32, 24 greedy decode
/// steps) on the pair under the `f32` wire, every row's largest absolute difference over its largest oracle magnitude
/// within [`bound_of`] times the oracle's own drift on that row (the largest of its twelve draws), the bound
/// [`logits_answer_the_cpu_oracle_within_the_bound`] holds one card to. A pair parts from one card where the oracle's own
/// top two lie within the drift (the oracle, the pair and one card may each pick another of its near tokens), so a row whose greedy token differs from the oracle's is printed with the oracle's gap and the gap's own
/// change, never failed; a rank that read a layer's keys from another's place is far past the bound.
#[test]
#[ignore = "two cards and the E2B file; the 12B and the 31B where present"]
fn a_pairs_logits_answer_the_cpu_oracle_within_the_bound() {
    let tokens = prompt(51, 32);
    for model in present(&PAIR_MODELS) {
        let image = Image::of(model);
        let cards = pair_cards();
        let (bound, _) = bound_of(target(&cards[0]), &image.metadata);
        let mut group = pair_of(&image, &cards, ExchangeWire::F32, PAIR_SHAPE);
        let (rows, fed) = pair_run(&mut group, &tokens, 24);
        drop(group);
        drop(cards);
        let oracle = gemma4_oracle::model_logits(
            &image.metadata,
            &image.constants,
            &image.weights,
            MAX_BLOCKS * 16,
            &tokens,
            &fed,
        )
        .expect("the oracle");
        let flipped: Vec<Vec<Vec<f32>>> = (0..gemma4_oracle::DRIFT_DRAWS)
            .map(|draw| {
                gemma4_oracle::model_logits_drawn(
                    &image.metadata,
                    &image.constants,
                    &image.weights,
                    MAX_BLOCKS * 16,
                    &tokens,
                    &fed,
                    draw,
                    gemma4_oracle::declared_arithmetic_of("nvidia")
                        .expect("nvidia's declared arithmetic"),
                )
                .expect("a draw of the oracle's drift")
            })
            .collect();
        // (row, the pair's relative difference, the oracle's relative drift there, their ratio)
        let mut worst = (0, 0.0_f32, 0.0_f32, 0.0_f32);
        let mut differing = Vec::new();
        for (step, (got, want)) in rows.iter().zip(&oracle).enumerate() {
            assert!(
                got.iter().all(|v| v.is_finite()),
                "{} pair: row {step} is not finite",
                tag(model)
            );
            let (drift, gap_drift) = flipped.iter().map(|run| &run[step]).fold(
                (0.0_f32, 0.0_f32),
                |(drift, change), moved| {
                    (
                        drift.max(difference(moved, want).0),
                        change.max(gap_change(moved, want)),
                    )
                },
            );
            let (relative, absolute) = difference(got, want);
            if relative / drift > worst.3 {
                worst = (step, relative, drift, relative / drift);
            }
            assert!(
                relative <= bound * drift,
                "{} pair: row {step} differs by {absolute} logits: {relative:.3e} of its largest magnitude, past \
                 {bound} times the oracle's own drift there, {drift:.3e}",
                tag(model)
            );
            let (best, second) = top_two(want);
            if argmax(got) != best {
                differing.push(format!(
                    "{step}: oracle {best} by {:.3}, the gap's own change {gap_drift:.3}, the pair {} (its gap {:.3})",
                    want[best] - want[second],
                    argmax(got),
                    got[best] - got[second]
                ));
            }
        }
        println!(
            "{} pair f32: worst row {} at {:.3e} against the oracle's drift {:.3e}, ratio {:.3} (bound {bound}); greedy \
             tokens differing from the oracle's: {}",
            tag(model),
            worst.0,
            worst.1,
            worst.2,
            worst.3,
            if differing.is_empty() {
                "none".to_owned()
            } else {
                differing.join("; ")
            }
        );
    }
}

/// **The fixed bar a lossy road's row is held to against the exact road** where no oracle runs the model: a row's
/// largest absolute difference over its largest magnitude, twice the widest drift the CPU oracle showed on random tokens
/// (`evidence/TF-P02-104/gemma4-amd-oracle-drift-20261202.md`, the bound before the per-row drift of 2026-12-03).
const FIXED_BAR: f32 = 1.08e-1;

/// **The NVFP4 31B's load-time `Q8_0` copy of its head holds the fixed bar against its exact `BF16` program** (ignored:
/// a card and the release; sm_121a's alone; plan role 26, ADR-0050 amendment of 2026-12-12). The CPU oracle runs no
/// `BF16` or NVFP4 model, so the copy answers the card's exact program on the same rows: three random prompts (7, 40 and
/// 544 tokens) and [`TEXT_PROMPT`], twelve decode steps each, the copy stepping the tokens the exact program picked, under
/// the head's scope, the layers' and both. Every row of the head's scope (the default row's,
/// `tools/tenta/src/backend.rs`'s `WEIGHT_COPY_ROWS`) is within [`FIXED_BAR`] of its largest exact magnitude; each scope's
/// worst and mean row a prompt and the greedy tokens that differ, each with the exact top-two gap, are printed (the
/// layers' scope measured 0.33 to 0.84 on 2026-12-12, as the exact program over its attention round-tripped through
/// `Q8_0` on the host: no default lists it). A copied decode row is its own bits alone and beside two other seats.
///
/// **Mutation.** Copy the head in FP8 E4M3 under one scale a row (the form rejected on 2026-12-12): its rows reach 0.10
/// to 0.15 and this fails.
#[test]
#[ignore = "a card and the NVFP4 31B release"]
fn the_q8_copy_of_the_head_holds_the_fixed_bar_against_the_exact_program() {
    use tenta_device::plugin::repr::precision_role::{
        WEIGHT_COPY_HEAD, WEIGHT_COPY_LAYER_MATRICES, WEIGHT_COPY_SCOPES,
    };
    let card = card();
    if target(&card) != Target::Sm121a || present(&[MODEL_31B_NVFP4]).is_empty() {
        eprintln!("skipped: the NVFP4 31B release on sm_121a");
        return;
    }
    let image = Image::of(MODEL_31B_NVFP4);
    let decodes = 12;
    let prompts = [
        prompt(11, 7),
        prompt(12, 40),
        prompt(13, LONG_PROMPT),
        TEXT_PROMPT.to_vec(),
    ];
    let limits = EngineLimits {
        seats: SEATS,
        pool_blocks: SEATS * image.lanes() * MAX_BLOCKS,
        max_blocks: MAX_BLOCKS,
        max_rows: LONG_PROMPT,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let exact: Vec<(Vec<Vec<f32>>, Vec<u32>)> = {
        let mut engine = image.engine_with(&card, limits, None);
        prompts
            .iter()
            .map(|prompt| run(&mut engine, prompt, decodes, None))
            .collect()
    };
    let mut past = Vec::new();
    println!(
        "| scope | prompt | worst row | mean row | greedy tokens differing (the exact top-two gap) |"
    );
    for (scope, name) in [
        (WEIGHT_COPY_HEAD, "head"),
        (WEIGHT_COPY_LAYER_MATRICES, "layers"),
        (WEIGHT_COPY_SCOPES, "both"),
    ] {
        let mut engine = image.engine_copied(&card, limits, None, scope);
        for (index, (prompt, (want, fed))) in prompts.iter().zip(&exact).enumerate() {
            let (got, _) = run(&mut engine, prompt, decodes, Some(fed));
            let (mut most, mut sum, mut gaps) = (0.0_f32, 0.0_f32, Vec::new());
            for (got, want) in got.iter().zip(want) {
                let (relative, _) = difference(got, want);
                most = most.max(relative);
                sum += relative;
                if argmax(got) != argmax(want) {
                    gaps.push(top_gap(want));
                }
            }
            println!(
                "| {name} | {index} | {most:.3e} | {:.3e} | {} {gaps:?} |",
                sum / got.len() as f32,
                gaps.len()
            );
            if scope == WEIGHT_COPY_HEAD && most > FIXED_BAR {
                past.push((name, index, most));
            }
        }
    }
    assert!(
        past.is_empty(),
        "rows past {FIXED_BAR} (scope, prompt, worst): {past:?}"
    );
    // a copied decode row alone and beside two other seats: the same bits
    let mut engine = image.engine_copied(&card, limits, None, WEIGHT_COPY_SCOPES);
    let tokens = prompt(21, 40);
    let decode_rows = |seats: u32| -> Vec<StepRow> {
        (0..seats)
            .flat_map(|slot| rows_of(slot, &[tokens[1]], tokens.len()))
            .collect()
    };
    let mut answers = Vec::new();
    for seats in [1_u32, 3] {
        for slot in 0..3 {
            engine
                .step_prompt(&rows_of(slot, &tokens, 0), tokens.len())
                .expect("a seat's prompt");
        }
        engine
            .step(&decode_rows(seats), 1)
            .expect("the decode rows");
        answers.push(bits(&engine.logits(0).expect("seat 0's row")));
    }
    assert_eq!(
        answers[0], answers[1],
        "a copied decode row's bits alone and beside two seats"
    );
}

/// **A verify run's rows answer the bits of the same rows stepped one a seat, alone and beside other seats**
/// ([`DenseEngine::step_verify_runs`], the tile road of a verify pass; ignored: a card and the 31B NVFP4 release, the
/// 12B and the 31B Q4_0 where present). Three seats' runs of sixteen rows: one across the split's doubling at 2,048
/// positions (its rows' splits 256 and 512, the tile road's runs cut there) and across a key tile, one across the
/// sliding window's edge at 1,024 (its first visible position moving row by row), one short. Each row's logits are
/// compared with the pass of every row one a seat, with its run's pass alone, and with the row stepped alone.
#[test]
#[ignore = "a card and the 31B NVFP4 release; the 12B and the 31B Q4_0 where present"]
fn a_verify_runs_rows_answer_the_one_row_steps_bits() {
    const RUN: usize = 16;
    let card = card();
    for model in present(&[MODEL_31B_NVFP4, MODEL_12B, MODEL_31B]) {
        let image = Image::of(model);
        let max_blocks = 140;
        let mut engine = image.engine_with(
            &card,
            EngineLimits {
                seats: SEATS,
                pool_blocks: SEATS * image.lanes() * max_blocks,
                max_blocks,
                max_rows: LONG_PROMPT,
                verify_lanes: 0,
                state_pages: 0,
                attention_accumulate: None,
            },
            None,
        );
        // (seat, prompt length): the run starts where the prompt ends
        let seats: [(u32, usize); 3] = [(0, 2_040), (1, 1_020), (2, 100)];
        let mut runs: Vec<Vec<StepRow>> = Vec::new();
        for (slot, length) in seats {
            let tokens = prompt(60 + slot, length + RUN);
            let mut first = 0;
            while first < length {
                let width = (length - first).min(LONG_PROMPT);
                hold_rings(&mut engine, slot as usize, first, width, max_blocks);
                engine
                    .step_reading(
                        &rows_of(slot, &tokens[first..first + width], first),
                        width,
                        RowsRead::None,
                    )
                    .expect("a pass of the prompt");
                first += width;
            }
            runs.push(rows_of(slot, &tokens[length..], length));
        }
        let every: Vec<StepRow> = runs.iter().flatten().copied().collect();
        let read = |engine: &DenseEngine, count: usize| -> Vec<Vec<u32>> {
            (0..count)
                .map(|row| bits(&engine.logits(row).expect("a row's logits")))
                .collect()
        };
        let hold_runs = |engine: &mut DenseEngine| {
            for (slot, length) in seats {
                hold_rings(engine, slot as usize, length, RUN, max_blocks);
            }
        };
        hold_runs(&mut engine);
        engine.step(&every, 1).expect("the rows one a seat");
        let want = read(&engine, every.len());
        engine
            .step_verify_runs(&every, RUN)
            .expect("the runs in one pass");
        let together = read(&engine, every.len());
        for (row, (got, want)) in together.iter().zip(&want).enumerate() {
            assert_eq!(
                got, want,
                "{model}: row {row} of the three runs in one pass"
            );
        }
        for (seat, run) in runs.iter().enumerate() {
            hold_runs(&mut engine);
            engine.step_verify_runs(run, RUN).expect("a run alone");
            let alone = read(&engine, RUN);
            for (at, row) in run.iter().enumerate() {
                assert_eq!(
                    alone[at],
                    want[seat * RUN + at],
                    "{model}: seat {seat}'s row at {} in its run alone",
                    row.position
                );
            }
            for (at, row) in run.iter().enumerate() {
                hold_rings(&mut engine, seat, row.position as usize, 1, max_blocks);
                engine.step(&[*row], 1).expect("a row alone");
                assert_eq!(
                    bits(&engine.logits(0).expect("the row's logits")),
                    want[seat * RUN + at],
                    "{model}: seat {seat}'s row at {} alone",
                    row.position
                );
            }
        }
        println!(
            "{model}: {} verify rows (runs across 2,048 and the window's edge) answer the one-row steps' bits",
            every.len()
        );
    }
}

/// **A packed prompt pass answers each run's rows alone** (ignored: a card and a Gemma 4 release whose program packs,
/// the 12B, the 31B and the 31B NVFP4 where present): three seats' prompt chunks of different lengths in one pass
/// (`DenseEngine::step_prompt_runs`: 200 rows from position 0, 37 from 300, 300 from 0; 537 rows, three groups of one
/// length and the attention launched per group) answer each run's last row and the decode step after it
/// with the bits of the same chunk stepped alone over the same history. A program with per-layer inputs refuses runs of
/// different lengths by name.
#[test]
#[ignore = "a card and a Gemma 4 release whose program packs"]
fn a_packed_prompt_pass_answers_each_runs_rows_alone() {
    let card = card();
    for model in present(&MODELS) {
        let image = Image::of(model);
        let mut engine = image.engine(&card, None);
        let vocabulary = image.vocabulary();
        // (seat, history stepped before, run)
        let plan: [(u32, usize, usize); 3] = [(0, 0, 200), (1, 300, 37), (2, 0, 300)];
        let prompts: Vec<Vec<u32>> = plan
            .iter()
            .map(|&(seat, before, run)| prompt(61 + seat, before + run))
            .collect();
        if !engine.packs_prompt_runs() {
            let rows: Vec<StepRow> = plan
                .iter()
                .zip(&prompts)
                .flat_map(|(&(seat, before, _), tokens)| rows_of(seat, &tokens[before..], before))
                .collect();
            let runs: Vec<usize> = plan.iter().map(|&(_, _, run)| run).collect();
            assert!(
                engine.step_prompt_runs(&rows, &runs).is_err(),
                "{model}: a program that does not pack took runs of different lengths"
            );
            println!("{model}: refuses a packed pass (per-layer inputs)");
            continue;
        }
        let history = |engine: &mut DenseEngine| {
            for (&(seat, before, _), tokens) in plan.iter().zip(&prompts) {
                if before > 0 {
                    engine
                        .step_reading(&rows_of(seat, &tokens[..before], 0), before, RowsRead::None)
                        .expect("a seat's history");
                }
            }
        };
        let decode_rows: Vec<StepRow> = plan
            .iter()
            .map(|&(seat, before, run)| StepRow {
                slot: seat,
                token: (7_919 * (seat + 1)) % vocabulary,
                position: (before + run) as u32,
            })
            .collect();
        // each run alone, then its decode alone
        let mut alone = Vec::new();
        history(&mut engine);
        for (&(seat, before, run), tokens) in plan.iter().zip(&prompts) {
            engine
                .step_reading(
                    &rows_of(seat, &tokens[before..], before),
                    run,
                    RowsRead::Last,
                )
                .expect("a run alone");
            let row = bits(&engine.logits(run - 1).expect("a run's last row alone"));
            engine
                .step(&decode_rows[seat as usize..=seat as usize], 1)
                .expect("a decode alone");
            alone.push((
                row,
                bits(&engine.logits(0).expect("the decode's row alone")),
            ));
        }
        // the four runs in one pass, then their decodes in one step
        history(&mut engine);
        let rows: Vec<StepRow> = plan
            .iter()
            .zip(&prompts)
            .flat_map(|(&(seat, before, _), tokens)| rows_of(seat, &tokens[before..], before))
            .collect();
        let runs: Vec<usize> = plan.iter().map(|&(_, _, run)| run).collect();
        engine
            .step_prompt_runs(&rows, &runs)
            .expect("the packed pass");
        let mut last = 0;
        for (at, &run) in runs.iter().enumerate() {
            last += run;
            assert_eq!(
                bits(&engine.logits(last - 1).expect("a run's last row packed")),
                alone[at].0,
                "{model}: run {at} ({run} rows) packed against alone"
            );
        }
        engine.step(&decode_rows, 1).expect("the decodes together");
        for (at, (_, decode)) in alone.iter().enumerate().take(plan.len()) {
            assert_eq!(
                bits(&engine.logits(at).expect("a decode's row")),
                *decode,
                "{model}: the decode after run {at} packed against alone"
            );
        }
        println!("{model}: runs of {runs:?} in one pass answer their rows alone");
    }
}

/// **A mixed pass's runs answer their own passes' bits** (ADR-0062's riders on the dense engine,
/// [`DenseEngine::step_runs`]; ignored: a card and the 31B NVFP4 release, the 12B and the 31B Q4_0 where present; E2B
/// refuses it by name). A prompt chunk between two decode rows of other seats, in one pass: each decode row's logits are
/// its lone decode step's, the chunk's last row its plain pass's, and every seat's next decode after the pass reads what
/// it reads after the separate words (each run wrote its own keys and values). Two passes: a 512-row chunk from position
/// zero beside a short seat and one past the sliding window; a 37-row chunk past the window beside the first two seats.
/// On sm_121a the 31B NVFP4 release runs it a second time on its served road over a pool of E4M3 codes
/// ([`Image::engine_codes`], ADR-0050 amendment of 2026-12-15).
#[test]
#[ignore = "a card and the 31B NVFP4 release; the 12B and the 31B Q4_0 where present; E2B refuses"]
fn a_mixed_passs_runs_answer_their_own_passes_bits() {
    use tenta_backend_nvidia::engine::MixedRun;
    let card = card();
    let mut roads: Vec<(&'static str, bool)> =
        present(&[MODEL_31B_NVFP4, MODEL_12B, MODEL_31B, MODEL])
            .into_iter()
            .map(|model| (model, false))
            .collect();
    if target(&card) == Target::Sm121a && !present(&[MODEL_31B_NVFP4]).is_empty() {
        roads.push((MODEL_31B_NVFP4, true));
    }
    for (model, codes) in roads {
        let image = Image::of(model);
        let max_blocks = 140;
        let limits = EngineLimits {
            seats: SEATS,
            pool_blocks: SEATS * image.lanes() * max_blocks,
            max_blocks,
            max_rows: LONG_PROMPT,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = if codes {
            println!("== {model} over a pool of E4M3 codes");
            image.engine_codes(
                &card,
                limits,
                None,
                tenta_device::plugin::repr::precision_role::WEIGHT_COPY_HEAD,
            )
        } else {
            image.engine_with(&card, limits, None)
        };
        if !engine.packs_prompt_runs() {
            let refused = engine.step_runs(
                &[
                    MixedRun {
                        slot: 0,
                        first: 0,
                        tokens: &[2],
                        decode: false,
                    },
                    MixedRun {
                        slot: 1,
                        first: 0,
                        tokens: &[2, 1_000],
                        decode: false,
                    },
                ],
                &[0, 2],
            );
            assert!(
                refused.is_err(),
                "{model}: a program with per-layer inputs refuses a mixed pass"
            );
            println!("{model}: refuses a mixed pass by name");
            continue;
        }
        // seats 0 and 2 hold prompts of 40 and 1,300 tokens (seat 2 past the 1,024-position window)
        for (slot, length) in [(0_u32, 40_usize), (2, 1_300)] {
            let tokens = prompt(90 + slot, length);
            let mut first = 0;
            while first < length {
                let width = (length - first).min(LONG_PROMPT);
                hold_rings(&mut engine, slot as usize, first, width, max_blocks);
                engine
                    .step_reading(
                        &rows_of(slot, &tokens[first..first + width], first),
                        width,
                        RowsRead::None,
                    )
                    .expect("a pass of a prompt");
                first += width;
            }
        }
        // (the two decoding seats at their positions, the chunk's seat, its first position and width): each case leaves
        // every seat's positions contiguous for the next (a decode row, then the decode after the pass)
        type Case = ([(u32, u32); 2], (u32, usize, usize));
        let cases: [Case; 2] = [
            ([(0, 40), (2, 1_300)], (1, 0, 512)),
            ([(0, 42), (1, 513)], (2, 1_302, 37)),
        ];
        for (case, (decoders, (chunk_seat, from, width))) in cases.into_iter().enumerate() {
            let decode_rows: Vec<StepRow> = decoders
                .iter()
                .map(|&(slot, position)| StepRow {
                    slot,
                    token: 1_000 + 37 * slot + case as u32,
                    position,
                })
                .collect();
            let chunk_ids = prompt(80 + case as u32, width);
            let chunk = rows_of(chunk_seat, &chunk_ids, from);
            let hold = |engine: &mut DenseEngine| {
                for row in &decode_rows {
                    hold_rings(
                        engine,
                        row.slot as usize,
                        row.position as usize,
                        1,
                        max_blocks,
                    );
                }
                hold_rings(engine, chunk_seat as usize, from, width, max_blocks);
            };
            let separate = |engine: &mut DenseEngine| -> (Vec<Vec<u32>>, Vec<u32>) {
                let mut alone = Vec::new();
                for row in &decode_rows {
                    hold(engine);
                    engine.step(&[*row], 1).expect("a decode row alone");
                    alone.push(bits(&engine.logits(0).expect("its row")));
                }
                hold(engine);
                engine
                    .step_reading(&chunk, width, RowsRead::Last)
                    .expect("the chunk's plain pass");
                (
                    alone,
                    bits(&engine.logits(width - 1).expect("the chunk's last row")),
                )
            };
            // every seat's next decode: what each run wrote, read
            let after = |engine: &mut DenseEngine| -> Vec<Vec<u32>> {
                let mut rows: Vec<StepRow> = decode_rows
                    .iter()
                    .map(|row| StepRow {
                        slot: row.slot,
                        token: 7_777,
                        position: row.position + 1,
                    })
                    .collect();
                rows.push(StepRow {
                    slot: chunk_seat,
                    token: 7_777,
                    position: (from + width) as u32,
                });
                rows.iter()
                    .map(|row| {
                        hold_rings(
                            engine,
                            row.slot as usize,
                            row.position as usize,
                            1,
                            max_blocks,
                        );
                        engine.step(&[*row], 1).expect("the next decode");
                        bits(&engine.logits(0).expect("its row"))
                    })
                    .collect()
            };
            let (alone, plain) = separate(&mut engine);
            let separate_next = after(&mut engine);
            // the mixed pass: a decode row, the chunk, a decode row
            let (one, two) = ([decode_rows[0].token], [decode_rows[1].token]);
            let runs = [
                MixedRun {
                    slot: decode_rows[0].slot,
                    first: decode_rows[0].position,
                    tokens: &one,
                    decode: true,
                },
                MixedRun {
                    slot: chunk_seat,
                    first: from as u32,
                    tokens: &chunk_ids,
                    decode: false,
                },
                MixedRun {
                    slot: decode_rows[1].slot,
                    first: decode_rows[1].position,
                    tokens: &two,
                    decode: true,
                },
            ];
            let heads = [0, width as u32, width as u32 + 1];
            // **the positions the mixed pass writes hold other keys and values first** (the review's M3): the separate
            // passes wrote the same positions, so a run that wrote none would read theirs; other tokens there make a
            // missing write show in the pass's own rows and in every next decode
            for row in &decode_rows {
                hold(&mut engine);
                engine
                    .step(
                        &[StepRow {
                            token: 5_555,
                            ..*row
                        }],
                        1,
                    )
                    .expect("a poisoning decode row");
            }
            hold(&mut engine);
            engine
                .step_reading(
                    &rows_of(chunk_seat, &prompt(170 + case as u32, width), from),
                    width,
                    RowsRead::None,
                )
                .expect("a poisoning chunk");
            hold(&mut engine);
            engine.step_runs(&runs, &heads).expect("the mixed pass");
            let mixed: Vec<Vec<u32>> = (0..heads.len())
                .map(|j| bits(&engine.head_logits(j).expect("a head's row")))
                .collect();
            assert_eq!(
                mixed[0], alone[0],
                "{model} case {case}: the first decode row against its lone step"
            );
            assert_eq!(
                mixed[1], plain,
                "{model} case {case}: the chunk's last row against its plain pass"
            );
            assert_eq!(
                mixed[2], alone[1],
                "{model} case {case}: the second decode row against its lone step"
            );
            assert_eq!(
                after(&mut engine),
                separate_next,
                "{model} case {case}: every seat's decode after the pass"
            );
            println!(
                "{model} case {case}: a mixed pass of {} rows answers its runs' own bits",
                width + 2
            );
        }
    }
}

/// The prompt cut into pieces: two chunks of 1,024 rows and a tail that ends one row past a piece.
const PIECED_PROMPT: usize = 2_561;
/// The rows of the passes' pieces, in turn (`MixedRounds::piece` and wider), last a width that changes from pass to pass, as
/// it does where decode rows join.
const PIECES: [&[usize]; 5] = [&[64], &[128], &[256], &[512], &[240, 480, 64, 512]];

/// **A prompt written in pieces beside decode rows answers its whole passes' bits** (`MixedRounds::piece` on the dense
/// engine; ignored: a card and the 12B, the 31B Q4_0 or the 31B NVFP4 release, each where present). A prompt of
/// [`PIECED_PROMPT`] tokens, past the sliding window, in pieces of each width of [`PIECES`], the last of a chunk as short as
/// one row, with a decode row of a short seat and of one past the window in every pass: its last row and its next decodes
/// are those of passes of 1,024 rows alone, and every decode row is its lone step's. The NVFP4 release runs its served roads
/// too on sm_121a: the BF16 activations and the pool of E4M3 codes.
#[test]
#[ignore = "a card and the 12B, the 31B Q4_0 or the 31B NVFP4 release"]
fn a_prompt_in_pieces_beside_decode_rows_answers_its_whole_passes_bits() {
    use tenta_backend_nvidia::engine::MixedRun;
    const DECODERS: [(u32, usize); 2] = [(0, 40), (2, 1_300)];
    const PIECED: u32 = 1;
    let card = card();
    let mut roads: Vec<(&'static str, &'static str)> =
        present(&[MODEL_12B, MODEL_31B, MODEL_31B_NVFP4])
            .into_iter()
            .map(|model| (model, "exact"))
            .collect();
    if target(&card) == Target::Sm121a && !present(&[MODEL_31B_NVFP4]).is_empty() {
        roads.extend([(MODEL_31B_NVFP4, "bf16"), (MODEL_31B_NVFP4, "codes")]);
    }
    assert!(!roads.is_empty(), "no Gemma 4 with a mixed pass is here");
    for (model, road) in roads {
        let image = Image::of(model);
        let max_blocks = (PIECED_PROMPT + 32).div_ceil(16);
        let limits = EngineLimits {
            seats: SEATS,
            pool_blocks: SEATS * image.lanes() * max_blocks,
            max_blocks,
            max_rows: 1_088,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = match road {
            "bf16" => image.engine_bf16(&card, limits, None, 0),
            "codes" => image.engine_codes(
                &card,
                limits,
                None,
                tenta_device::plugin::repr::precision_role::WEIGHT_COPY_HEAD,
            ),
            _ => image.engine_with(&card, limits, None),
        };
        let tokens = prompt(97, PIECED_PROMPT);
        // a prompt in passes of 1,024 rows alone: its last row
        let whole = |engine: &mut DenseEngine, slot: u32, tokens: &[u32]| -> Vec<u32> {
            let mut first = 0;
            while first < tokens.len() {
                let width = (tokens.len() - first).min(1_024);
                let ends = first + width == tokens.len();
                hold_rings(engine, slot as usize, first, width, max_blocks);
                engine
                    .step_reading(
                        &rows_of(slot, &tokens[first..first + width], first),
                        width,
                        if ends { RowsRead::Last } else { RowsRead::None },
                    )
                    .expect("a whole pass");
                if ends {
                    return bits(&engine.logits(width - 1).expect("the prompt's last row"));
                }
                first += width;
            }
            unreachable!("a prompt has rows")
        };
        let decoded = |slot: u32, pass: usize| 1_000 + 37 * slot + pass as u32;
        let lone = |engine: &mut DenseEngine, slot: u32, at: usize, token: u32| -> Vec<u32> {
            hold_rings(engine, slot as usize, at, 1, max_blocks);
            let row = StepRow {
                slot,
                token,
                position: at as u32,
            };
            engine.step(&[row], 1).expect("a decode row alone");
            bits(&engine.logits(0).expect("its row"))
        };
        let next = |engine: &mut DenseEngine| -> Vec<Vec<u32>> {
            (0..4)
                .map(|step| lone(engine, PIECED, PIECED_PROMPT + step, 7_000 + step as u32))
                .collect()
        };
        let last = whole(&mut engine, PIECED, &tokens);
        let after = next(&mut engine);
        let passes = PIECED_PROMPT.div_ceil(PIECES[0][0]);
        let mut alone = Vec::new();
        for (slot, length) in DECODERS {
            whole(&mut engine, slot, &prompt(90 + slot, length));
            alone.push(
                (0..passes)
                    .map(|pass| lone(&mut engine, slot, length + pass, decoded(slot, pass)))
                    .collect::<Vec<_>>(),
            );
        }
        for widths in PIECES {
            for (slot, length) in DECODERS {
                whole(&mut engine, slot, &prompt(90 + slot, length));
            }
            let (mut first, mut pass) = (0, 0);
            while first < PIECED_PROMPT {
                // as the planner cuts: up to the chunk's end or the prompt's
                let chunk = (first - first % 1_024 + 1_024).min(PIECED_PROMPT);
                let width = widths[pass % widths.len()].min(chunk - first);
                hold_rings(&mut engine, PIECED as usize, first, width, max_blocks);
                let ids = DECODERS.map(|(slot, _)| [decoded(slot, pass)]);
                let mut runs = vec![MixedRun {
                    slot: PIECED,
                    first: first as u32,
                    tokens: &tokens[first..first + width],
                    decode: false,
                }];
                for (&(slot, length), token) in DECODERS.iter().zip(&ids) {
                    hold_rings(&mut engine, slot as usize, length + pass, 1, max_blocks);
                    runs.push(MixedRun {
                        slot,
                        first: (length + pass) as u32,
                        tokens: token,
                        decode: true,
                    });
                }
                let width_rows = width as u32;
                engine
                    .step_runs(&runs, &[width_rows - 1, width_rows, width_rows + 1])
                    .expect("a pass with a piece");
                let name = format!("{model} {road}, pieces of {widths:?}, pass {pass}");
                for (at, alone) in alone.iter().enumerate() {
                    assert_eq!(
                        bits(&engine.head_logits(1 + at).expect("a decode row")),
                        alone[pass],
                        "{name}: decode row {at} against its lone step"
                    );
                }
                first += width;
                if first == PIECED_PROMPT {
                    assert_eq!(
                        bits(&engine.head_logits(0).expect("the prompt's last row")),
                        last,
                        "{name}: the prompt's last row against whole passes"
                    );
                }
                pass += 1;
            }
            assert_eq!(
                next(&mut engine),
                after,
                "{model} {road}, pieces of {widths:?}: the next decodes"
            );
            println!(
                "{model} {road}: {pass} passes with pieces of {widths:?} rows, the whole passes' bits"
            );
        }
    }
}

/// **The BF16 activation road on Gemma 4 31B NVFP4 is bit-invariant across solo/batch/chunked/mixed/packed/verify/cut**
/// (ignored: card 0 and the NVFP4 31B release).
#[test]
#[ignore = "a card and the NVFP4 31B release"]
fn the_bf16_activations_road_is_bit_invariant() {
    let card = card();
    if target(&card) != Target::Sm121a || present(&[MODEL_31B_NVFP4]).is_empty() {
        eprintln!("skipped: the NVFP4 31B release on sm_121a");
        return;
    }
    let image = Image::of(MODEL_31B_NVFP4);
    let limits = EngineLimits {
        seats: SEATS,
        pool_blocks: SEATS * image.lanes() * 96,
        max_blocks: 96,
        max_rows: 1088,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let mut engine = image.engine_bf16(&card, limits, None, 0);
    // 1. Solo vs batch (3 seats of 24, 40, 544)
    let p0 = prompt(1, 24);
    let p1 = prompt(2, 40);
    let p2 = prompt(3, 544);
    let (solo, _) = run(&mut engine, &p0, 4, None);
    let solo_bits: Vec<Vec<u32>> = solo.iter().map(|r| bits(r)).collect();
    engine.step_prompt(&rows_of(0, &p0, 0), p0.len()).unwrap();
    let p0_last_alone = bits(&engine.logits(p0.len() - 1).unwrap());
    assert_eq!(p0_last_alone, solo_bits[0]);
    use tenta_backend_nvidia::engine::MixedRun;
    // Batch seat 0 beside seats 1 & 2
    let runs = [
        MixedRun {
            slot: 0,
            first: 0,
            tokens: &p0,
            decode: false,
        },
        MixedRun {
            slot: 1,
            first: 0,
            tokens: &p1,
            decode: false,
        },
        MixedRun {
            slot: 2,
            first: 0,
            tokens: &p2,
            decode: false,
        },
    ];
    engine
        .step_runs(
            &runs,
            &[
                (p0.len() - 1) as u32,
                (p0.len() + p1.len() - 1) as u32,
                (p0.len() + p1.len() + p2.len() - 1) as u32,
            ],
        )
        .unwrap();
    assert_eq!(
        bits(&engine.head_logits(0).unwrap()),
        solo_bits[0],
        "packed prompt seat 0"
    );
    // 2. Whole 544 vs chunks of 16 + prefill skip on vs off
    engine.step_prompt(&rows_of(0, &p2, 0), p2.len()).unwrap();
    let whole_544 = bits(&engine.logits(p2.len() - 1).unwrap());
    for (ci, chunk) in p2.chunks(16).enumerate() {
        let mode = if (ci + 1) * 16 < p2.len() {
            RowsRead::None
        } else {
            RowsRead::Last
        };
        engine
            .step_reading(&rows_of(1, chunk, ci * 16), chunk.len(), mode)
            .unwrap();
    }
    let chunked_544 = bits(&engine.logits(15).unwrap());
    assert_eq!(
        chunked_544, whole_544,
        "whole 544 vs chunked 16 with prefill skip"
    );
    // 3. Fused GeGLU boundary: 1024+7 as one pass vs [1024, 7]
    let p_wide = prompt(77, 1031);
    engine
        .step_reading(&rows_of(0, &p_wide, 0), p_wide.len(), RowsRead::Last)
        .unwrap();
    let wide_one = bits(&engine.logits(p_wide.len() - 1).unwrap());
    engine
        .step_reading(&rows_of(1, &p_wide[..1024], 0), 1024, RowsRead::None)
        .unwrap();
    engine
        .step_reading(&rows_of(1, &p_wide[1024..], 1024), 7, RowsRead::Last)
        .unwrap();
    let wide_two = bits(&engine.logits(6).unwrap());
    assert_eq!(wide_one, wide_two, "1031 whole vs [1024, 7]");
    // 4. Decode step alone vs mixed rider beside 512 prompt
    let next_tok = argmax(&engine.logits(6).unwrap()) as u32;
    engine
        .step_prompt(&rows_of(1, &[next_tok], 1031), 1)
        .unwrap();
    let dec_alone = bits(&engine.logits(0).unwrap());
    let p512 = prompt(88, 512);
    let mruns = [
        MixedRun {
            slot: 1,
            first: 1031,
            tokens: &[next_tok],
            decode: true,
        },
        MixedRun {
            slot: 2,
            first: 0,
            tokens: &p512,
            decode: false,
        },
    ];
    engine.step_runs(&mruns, &[0, 512]).unwrap();
    assert_eq!(
        bits(&engine.head_logits(0).unwrap()),
        dec_alone,
        "rider decode vs lone decode"
    );
    println!(
        "BF16 ACTIVATIONS ROAD: packed, chunked, skip, 1024+7 boundary, mixed rider all bit-identical"
    );
}

/// **The BF16 intermediate activation road's verify pass answers sequential decode bits** (ADR-0050 amendment of
/// 2026-12-13; ignored: a card and the NVFP4 31B release). Runs `step_verify_runs` across three seats (`2,040`,
/// `1,020`, `100` prompt tokens + 16 verify rows each = 48 rows) with `bf16_activations` enabled on both the exact
/// BF16 head and the default `Q8_0` head copy (`WEIGHT_COPY_HEAD`), checking every verified row (three runs together
/// and each run alone) bit-for-bit against batched 1-row steps and sequential 1-row decode.
#[test]
#[ignore = "a card and the NVFP4 31B release"]
fn the_bf16_activations_road_verify_answers_sequential_decode_bits() {
    use tenta_device::plugin::repr::precision_role::WEIGHT_COPY_HEAD;
    const RUN: usize = 16;
    let card = card();
    if target(&card) != Target::Sm121a || present(&[MODEL_31B_NVFP4]).is_empty() {
        eprintln!("skipped: the NVFP4 31B release on sm_121a");
        return;
    }
    let image = Image::of(MODEL_31B_NVFP4);
    let max_blocks = 140;
    let limits = EngineLimits {
        seats: SEATS,
        pool_blocks: SEATS * image.lanes() * max_blocks,
        max_blocks,
        max_rows: LONG_PROMPT,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let seats: [(u32, usize); 3] = [(0, 2_040), (1, 1_020), (2, 100)];
    for (label, copy) in [("exact head", 0_u64), ("Q8 head", WEIGHT_COPY_HEAD)] {
        let mut engine = image.engine_bf16(&card, limits, None, copy);
        let mut runs: Vec<Vec<StepRow>> = Vec::new();
        for (slot, length) in seats {
            let tokens = prompt(60 + slot, length + RUN);
            let mut first = 0;
            while first < length {
                let width = (length - first).min(LONG_PROMPT);
                hold_rings(&mut engine, slot as usize, first, width, max_blocks);
                engine
                    .step_reading(
                        &rows_of(slot, &tokens[first..first + width], first),
                        width,
                        RowsRead::None,
                    )
                    .expect("a pass of the prompt");
                first += width;
            }
            runs.push(rows_of(slot, &tokens[length..], length));
        }
        let every: Vec<StepRow> = runs.iter().flatten().copied().collect();
        let read = |engine: &DenseEngine, count: usize| -> Vec<Vec<u32>> {
            (0..count)
                .map(|row| bits(&engine.logits(row).expect("a row's logits")))
                .collect()
        };
        let hold_runs = |engine: &mut DenseEngine| {
            for (slot, length) in seats {
                hold_rings(engine, slot as usize, length, RUN, max_blocks);
            }
        };
        hold_runs(&mut engine);
        engine.step(&every, 1).expect("the rows one a seat");
        let want = read(&engine, every.len());
        engine
            .step_verify_runs(&every, RUN)
            .expect("the runs in one pass");
        let together = read(&engine, every.len());
        for (row, (got, want)) in together.iter().zip(&want).enumerate() {
            assert_eq!(
                got, want,
                "31b-nvfp4-bf16 ({label}): row {row} of the three runs in one pass"
            );
        }
        for (seat, run) in runs.iter().enumerate() {
            hold_runs(&mut engine);
            engine.step_verify_runs(run, RUN).expect("a run alone");
            let alone = read(&engine, RUN);
            for (at, row) in run.iter().enumerate() {
                assert_eq!(
                    alone[at],
                    want[seat * RUN + at],
                    "31b-nvfp4-bf16 ({label}): seat {seat}'s row at {} in its run alone",
                    row.position
                );
            }
            for (at, row) in run.iter().enumerate() {
                hold_rings(&mut engine, seat, row.position as usize, 1, max_blocks);
                engine.step(&[*row], 1).expect("a row alone");
                assert_eq!(
                    bits(&engine.logits(0).expect("the row's logits")),
                    want[seat * RUN + at],
                    "31b-nvfp4-bf16 ({label}): seat {seat}'s row at {} alone",
                    row.position
                );
            }
        }
        println!(
            "31b-nvfp4-bf16 ({label}): {} verify rows match sequential 1-row decode bit-for-bit",
            every.len()
        );
    }
}

/// **The BF16 intermediate activation road's golden digests on `sm_121a`** (ADR-0050 amendment of 2026-12-13;
/// ignored: a card and the NVFP4 31B release). Holds the 25 rows (`prompt(51, 32)` + 24 greedy decode steps) of
/// Variant B (`f32` residual `x`, BF16 `u`/Q/K/V/normed rows/combine output) to
/// `evidence/TF-P02-104/gemma4-31b-nvfp4-bf16-digests-sm121a.txt` (`TENTA_WRITE_DIGESTS=1` writes it).
#[test]
#[ignore = "a card and the NVFP4 31B release"]
fn the_bf16_activations_road_matches_its_golden() {
    let card = card();
    if target(&card) != Target::Sm121a || present(&[MODEL_31B_NVFP4]).is_empty() {
        eprintln!("skipped: the NVFP4 31B release on sm_121a");
        return;
    }
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../../evidence/TF-P02-104/gemma4-31b-nvfp4-bf16-digests-{}.txt",
        target(&card).key()
    ));
    let writing = std::env::var_os("TENTA_WRITE_DIGESTS").is_some();
    let image = Image::of(MODEL_31B_NVFP4);
    let limits = EngineLimits {
        seats: SEATS,
        pool_blocks: SEATS * image.lanes() * MAX_BLOCKS,
        max_blocks: MAX_BLOCKS,
        max_rows: LONG_PROMPT,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let mut engine = image.engine_bf16(&card, limits, None, 0);
    let (rows, fed) = run(&mut engine, &prompt(51, 32), 24, None);
    drop(engine);
    let mut lines = Vec::new();
    for (step, row) in rows.iter().enumerate() {
        assert!(
            row.iter().all(|v| v.is_finite()),
            "31b-nvfp4-bf16: row {step} is not finite"
        );
        let token = fed.get(step).map_or_else(|| "-".to_owned(), u32::to_string);
        lines.push(if step == 0 {
            format!(
                "gemma4-31b-nvfp4-bf16 prompt 32 pick {token} {:016x}",
                digest(row)
            )
        } else {
            format!(
                "gemma4-31b-nvfp4-bf16 decode {} pick {token} {:016x}",
                step - 1,
                digest(row)
            )
        });
    }
    let distinct: std::collections::HashSet<u64> = rows.iter().map(|row| digest(row)).collect();
    assert_eq!(
        distinct.len(),
        rows.len(),
        "31b-nvfp4-bf16: duplicate digests"
    );
    let text = lines.join("\n") + "\n";
    if writing {
        std::fs::write(&file, text).expect("the bf16 golden file");
        println!("31b-nvfp4-bf16: wrote {}", file.display());
    } else {
        let golden = std::fs::read_to_string(&file)
            .unwrap_or_else(|error| panic!("{}: {error}", file.display()));
        assert_eq!(text, golden, "the digests differ from {}", file.display());
        println!(
            "31b-nvfp4-bf16: {} rows match {}",
            rows.len(),
            file.display()
        );
    }
}

/// **The BF16 intermediate activation road holds vLLM's envelope bar on the served cut** (ADR-0050 amendment of
/// 2026-12-13; ignored: a card, the NVFP4 31B release, and the stored vLLM fixture under `tenta_test_models`).
///
/// Over the 13 steps of the served-cut 2,201-token prompt (chunks of 1,024 + 12 teacher-forced decode steps, logits
/// soft-capped at Gemma 4's `30.0`):
/// - max KL, max worst `|d|` and mean worst `|d|` are each no larger than vLLM v0.32.0's own bf16 on the same weights
///   and prompt;
/// - any greedy pick differing from the exact `f32` reference occurs only where the reference's top-2 margin (and flip
///   delta) is under `0.25` logit.
#[test]
#[ignore = "a card and the NVFP4 31B release"]
fn the_bf16_activations_road_holds_vllms_envelope_bar() {
    use tenta_device::plugin::repr::precision_role::WEIGHT_COPY_HEAD;
    const SOFT_CAP: f64 = 30.0;
    const FLIP_MARGIN: f64 = 0.25;
    // Frozen vLLM v0.32.0 (bf16 + FP8 KV) envelope figures against exact f32 on the 2,201-token served cut (13 steps):
    const VLLM_MAX_KL: f64 = 0.317_56;
    const VLLM_MAX_WORST: f64 = 8.480_8;
    const VLLM_MEAN_WORST: f64 = 4.821_6;

    let card = card();
    if target(&card) != Target::Sm121a || present(&[MODEL_31B_NVFP4]).is_empty() {
        eprintln!("skipped: the NVFP4 31B release on sm_121a");
        return;
    }
    let ids_path = std::path::Path::new(tenta_test_models::path(
        "bar-fixtures/gemma4-31b-nvfp4-prompt-2201.json",
    ));
    assert!(
        ids_path.exists(),
        "bar prompt fixture missing at {}",
        ids_path.display()
    );
    let ids_text = std::fs::read_to_string(ids_path).expect("read prompt fixture");
    let prompt_ids: Vec<u32> = ids_text
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| x.trim().parse::<u32>().expect("token id"))
        .collect();
    let decodes = 12usize;
    let n_steps = decodes + 1;
    let chunk_size = 1024usize;
    let image = Image::of(MODEL_31B_NVFP4);
    let max_blocks = (prompt_ids.len() + decodes + 32).div_ceil(16);
    let limits = EngineLimits {
        seats: 1,
        pool_blocks: image.lanes() * max_blocks,
        max_blocks,
        max_rows: chunk_size,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let run_served =
        |engine: &mut DenseEngine, forced: Option<&[u32]>| -> (Vec<Vec<f32>>, Vec<u32>) {
            let mut out = Vec::with_capacity(n_steps);
            let mut picks = Vec::with_capacity(n_steps);
            let mut pos = 0usize;
            let mut last_len = 0usize;
            while pos < prompt_ids.len() {
                let end = (pos + chunk_size).min(prompt_ids.len());
                let read = if end < prompt_ids.len() {
                    RowsRead::None
                } else {
                    RowsRead::Last
                };
                hold_rings(engine, 0, pos, end - pos, max_blocks);
                engine
                    .step_reading(&rows_of(0, &prompt_ids[pos..end], pos), end - pos, read)
                    .expect("prompt chunk");
                last_len = end - pos;
                pos = end;
            }
            let first = engine.logits(last_len - 1).expect("prompt logits");
            let p0 = argmax(&first) as u32;
            out.push(first);
            picks.push(p0);
            for step in 0..decodes {
                let tok = forced.map_or(picks[step], |f| f[step]);
                hold_rings(engine, 0, prompt_ids.len() + step, 1, max_blocks);
                engine
                    .step_reading(
                        &rows_of(0, &[tok], prompt_ids.len() + step),
                        1,
                        RowsRead::Last,
                    )
                    .expect("decode step");
                let row = engine.logits(0).expect("decode logits");
                let pk = argmax(&row) as u32;
                out.push(row);
                picks.push(pk);
            }
            (out, picks)
        };
    let assert_raw_finite = |label: &str, rows: &[Vec<f32>]| {
        for (step, row) in rows.iter().enumerate() {
            for (i, &v) in row.iter().enumerate() {
                assert!(
                    v.is_finite(),
                    "{label} step {step} vocab {i}: non-finite raw logit {v}"
                );
            }
        }
    };
    let cap = |row: &[f32]| -> Vec<f64> {
        row.iter()
            .map(|&v| {
                assert!(v.is_finite(), "non-finite raw logit before softcap: {v}");
                let capped = SOFT_CAP * (f64::from(v) / SOFT_CAP).tanh();
                assert!(capped.is_finite(), "non-finite soft-capped logit: {capped}");
                capped
            })
            .collect()
    };
    // Greedy argmax tie-break: lowest token index on equal values, refusing any non-finite element.
    let greedy_pick_f64 = |label: &str, step: usize, row: &[f64]| -> usize {
        assert!(!row.is_empty(), "{label} step {step}: empty logit row");
        let mut best = 0_usize;
        let mut best_v = row[0];
        assert!(
            best_v.is_finite(),
            "{label} step {step} vocab 0: non-finite logit {best_v}"
        );
        for (i, &v) in row.iter().enumerate().skip(1) {
            assert!(
                v.is_finite(),
                "{label} step {step} vocab {i}: non-finite logit {v}"
            );
            if v > best_v {
                best = i;
                best_v = v;
            }
        }
        best
    };
    let log_softmax = |label: &str, step: usize, row: &[f64]| -> Vec<f64> {
        let peak_idx = greedy_pick_f64(label, step, row);
        let peak = row[peak_idx];
        let sum: f64 = row.iter().map(|&v| (v - peak).exp()).sum();
        assert!(
            sum.is_finite() && sum > 0.0,
            "{label} step {step}: invalid softmax sum {sum}"
        );
        let lse = peak + sum.ln();
        row.iter().map(|&v| v - lse).collect()
    };
    let envelope = |label: &str,
                    ref_rows: &[Vec<f64>],
                    got_rows: &[Vec<f64>]|
     -> (f64, f64, f64, usize) {
        assert_eq!(
            ref_rows.len(),
            got_rows.len(),
            "{label}: step count mismatch"
        );
        let mut max_kl = 0.0_f64;
        let mut max_worst = 0.0_f64;
        let mut sum_worst = 0.0_f64;
        let mut bad_flips = 0usize;
        println!(
            "=== {label} (prompt_len={}, chunk={chunk_size}) ===",
            prompt_ids.len()
        );
        for (s, (want, got)) in ref_rows.iter().zip(got_rows).enumerate() {
            assert_eq!(want.len(), got.len(), "{label} step {s}: vocab mismatch");
            let wp = greedy_pick_f64("exact ref", s, want);
            let gp = greedy_pick_f64(label, s, got);
            let mut worst = 0.0_f64;
            for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
                let d = (g - w).abs();
                assert!(
                    d.is_finite(),
                    "{label} step {s} vocab {i}: non-finite |d| {d}"
                );
                if d > worst {
                    worst = d;
                }
            }
            let (own, theirs) = (
                log_softmax(label, s, got),
                log_softmax("exact ref", s, want),
            );
            let kl: f64 = theirs
                .iter()
                .zip(&own)
                .map(|(o, c)| o.exp() * (o - c))
                .sum();
            let flip = want[wp] - want[gp];
            let mut second = f64::NEG_INFINITY;
            for (i, &v) in want.iter().enumerate() {
                if i != wp && v > second {
                    second = v;
                }
            }
            let gap = want[wp] - second;
            assert!(
                worst.is_finite()
                    && kl.is_finite()
                    && second.is_finite()
                    && gap.is_finite()
                    && flip.is_finite(),
                "{label} step {s}: non-finite metric (worst={worst}, kl={kl}, gap={gap}, flip={flip})"
            );
            if gp != wp && (gap >= FLIP_MARGIN || flip >= FLIP_MARGIN) {
                bad_flips += 1;
            }
            if kl > max_kl {
                max_kl = kl;
            }
            if worst > max_worst {
                max_worst = worst;
            }
            sum_worst += worst;
            println!(
                "step {s:2}: pick {gp:6} ref {wp:6} kl={kl:.4e} worst={worst:.4} flip={flip:.4} top2_gap={gap:.4}"
            );
        }
        let mean_worst = sum_worst / ref_rows.len() as f64;
        assert!(
            max_kl.is_finite() && max_worst.is_finite() && mean_worst.is_finite(),
            "{label}: non-finite envelope summary"
        );
        println!(
            "  envelope {label}: max_kl={max_kl:.5} max_worst={max_worst:.4} mean_worst={mean_worst:.4} bad_flips={bad_flips}"
        );
        (max_kl, max_worst, mean_worst, bad_flips)
    };

    let (exact_raw, exact_picks) = {
        let mut eng = image.engine_copied(&card, limits, None, 0);
        run_served(&mut eng, None)
    };
    let (bf16_exact_raw, _) = {
        let mut eng = image.engine_bf16(&card, limits, None, 0);
        run_served(&mut eng, Some(&exact_picks))
    };
    let (bf16_q8_raw, _) = {
        let mut eng = image.engine_bf16(&card, limits, None, WEIGHT_COPY_HEAD);
        run_served(&mut eng, Some(&exact_picks))
    };
    // the E4M3 pool's road (ADR-0050 amendment of 2026-12-15): the BF16 activations over a pool of codes, vLLM's own
    // configuration (bf16 + FP8 KV)
    let (codes_exact_raw, _) = {
        let mut eng = image.engine_codes(&card, limits, None, 0);
        run_served(&mut eng, Some(&exact_picks))
    };
    let (codes_q8_raw, _) = {
        let mut eng = image.engine_codes(&card, limits, None, WEIGHT_COPY_HEAD);
        run_served(&mut eng, Some(&exact_picks))
    };
    assert_raw_finite("exact ref", &exact_raw);
    assert_raw_finite("bf16_activations (exact head)", &bf16_exact_raw);
    assert_raw_finite("bf16_activations (Q8 head)", &bf16_q8_raw);
    assert_raw_finite("bf16 + E4M3 pool (exact head)", &codes_exact_raw);
    assert_raw_finite("bf16 + E4M3 pool (Q8 head)", &codes_q8_raw);
    let codes_exact_capped: Vec<Vec<f64>> = codes_exact_raw.iter().map(|r| cap(r)).collect();
    let codes_q8_capped: Vec<Vec<f64>> = codes_q8_raw.iter().map(|r| cap(r)).collect();
    let exact_capped: Vec<Vec<f64>> = exact_raw.iter().map(|r| cap(r)).collect();
    let bf16_exact_capped: Vec<Vec<f64>> = bf16_exact_raw.iter().map(|r| cap(r)).collect();
    let bf16_q8_capped: Vec<Vec<f64>> = bf16_q8_raw.iter().map(|r| cap(r)).collect();

    // If the stored vLLM logits fixture is present under test-models, verify its envelope directly; otherwise hold
    // against the frozen vLLM constants from the same measurement.
    let vllm_path = std::path::Path::new(tenta_test_models::path(
        "bar-fixtures/gemma4-31b-nvfp4-vllm-bf16-logits-2201.bin",
    ));
    let (vllm_max_kl, vllm_max_worst, vllm_mean_worst) = if vllm_path.exists() {
        let bytes = std::fs::read(vllm_path).expect("read vllm logits");
        let vocab = exact_capped[0].len();
        assert_eq!(bytes.len(), n_steps * vocab * 4, "vllm logits length");
        let vllm_rows: Vec<Vec<f64>> = bytes
            .chunks_exact(vocab * 4)
            .map(|row| {
                row.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&w| f64::from(f32::from_le_bytes(w)))
                    .collect()
            })
            .collect();
        let (kl, mw, meanw, _) = envelope("vLLM v0.32.0 bf16 (stored)", &exact_capped, &vllm_rows);
        assert!((kl - VLLM_MAX_KL).abs() < 1e-4, "stored vllm max_kl drift");
        assert!(
            (mw - VLLM_MAX_WORST).abs() < 1e-3,
            "stored vllm max_worst drift"
        );
        assert!(
            (meanw - VLLM_MEAN_WORST).abs() < 1e-3,
            "stored vllm mean_worst drift"
        );
        (kl, mw, meanw)
    } else {
        (VLLM_MAX_KL, VLLM_MAX_WORST, VLLM_MEAN_WORST)
    };

    for (label, rows) in [
        ("bf16_activations (exact head)", &bf16_exact_capped),
        ("bf16_activations (Q8 head)", &bf16_q8_capped),
        ("bf16 + E4M3 pool (exact head)", &codes_exact_capped),
        ("bf16 + E4M3 pool (Q8 head)", &codes_q8_capped),
    ] {
        let (max_kl, max_worst, mean_worst, bad_flips) = envelope(label, &exact_capped, rows);
        assert!(
            max_kl <= vllm_max_kl,
            "{label}: max_kl {max_kl:.5} > vLLM {vllm_max_kl:.5}"
        );
        assert!(
            max_worst <= vllm_max_worst,
            "{label}: max_worst {max_worst:.4} > vLLM {vllm_max_worst:.4}"
        );
        assert!(
            mean_worst <= vllm_mean_worst,
            "{label}: mean_worst {mean_worst:.4} > vLLM {vllm_mean_worst:.4}"
        );
        assert_eq!(
            bad_flips, 0,
            "{label}: {bad_flips} pick flips at top-2 margin >= {FLIP_MARGIN}"
        );
    }
}

/// **A seat's bits are its own beside any burst and after it, whatever the pools held** (ignored: a card and the E2B file;
/// the 31B NVFP4 release on its served road over E4M3 codes where present on sm_121a; TF-P02-141,
/// `evidence/TF-P02-141/gb10-muse-glimmer-history-bits-20261220.md`): Muse Glimmer's test's shared body
/// ([`seat_history::seats_own_their_bits`]) on Gemma 4's program, nine seats of 96 blocks a lane and passes of four
/// chunks, every pool poisoned before the poisoned lone runs.
#[test]
#[ignore = "a card and the E2B file; the 31B NVFP4 release where present"]
fn a_seats_bits_are_its_own_beside_and_after_a_packed_burst() {
    let card = card();
    let mut failures = Vec::new();
    for model in present(&[MODEL, MODEL_31B_NVFP4]) {
        let codes = model == MODEL_31B_NVFP4;
        if codes && target(&card) != Target::Sm121a {
            println!("skipped: {model} runs on sm_121a alone");
            continue;
        }
        let image = Image::of(model);
        let limits = EngineLimits {
            seats: 9,
            pool_blocks: 9 * image.lanes() * 96,
            max_blocks: 96,
            max_rows: seat_history::PASS_ROWS,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let engine_of = || {
            if codes {
                image.engine_codes(
                    &card,
                    limits,
                    None,
                    tenta_device::plugin::repr::precision_role::WEIGHT_COPY_HEAD,
                )
            } else {
                image.engine_with(&card, limits, None)
            }
        };
        failures.extend(seat_history::seats_own_their_bits(
            model,
            &engine_of,
            &prompt,
            &|row| argmax(row) as u32,
        ));
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
