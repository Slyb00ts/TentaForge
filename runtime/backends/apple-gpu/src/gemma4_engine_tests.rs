// =============================================================================
// File: gemma4_engine_tests.rs
// Description: Gemma 4 E2B's text decoder as a program of the Apple GPU's dense engine (ADR-0016 amendment of
//              2026-12-02, slice 7): its logits held to the CPU oracle within twice the oracle's own drift, a row's bits
//              alone and in a batch (past the prefill skip too), whole and cut, a verify's rows a step's and its partial
//              commit a rewind, the golden digests of the opened device class, and the refusals a Gemma 4 engine answers
//              by name before any effect. The oracle, the batch and the cut tests run on E4B too.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu gemma4_engine -- --include-ignored
// =============================================================================

//! **What is held, as NVIDIA's `gemma4_step` holds its engine.** The E2B file is produced as a load carries it (the
//! server's producer: the serving crate's resident metadata and its upload's writes, the weights held once in memory
//! the device wraps in place) and cut into the dense engine directly
//! (`DenseEngine::new` over the image's metadata, an arena of its weights); prompts run through the engine's own roads
//! (`step_from` in passes of the given width, `step` and `step_batch`), several multi-row runs through one pass by the
//! test road `gemma4_runs`. Every test opens the Metal device and reads the E2B file; three run on the E4B file as well,
//! as separate tests, so each is ignored; a missing file skips by name.

use super::*;
use crate::engine::gemma4::{
    GEMMA4_FP8_CACHE_REFUSED, GEMMA4_LLAMA_ONLY_REFUSED, gemma4_i8_candidates,
};
use crate::engine::{ArenaView, DenseEngine, Pick};
use crate::hybrid::DrafterHost as _;
use crate::placement::{CacheKind, SeatPlan};
use crate::refusal::AppleRefusal;
use std::sync::OnceLock;
use tenta_backend_cpu::gemma4_oracle;
use tenta_execution_artifact::{BindingSchemaExpectation, ResidentMetadata};
use tenta_pool_runtime::RunKind;
use tenta_reference::muse_glimmer::{
    ORACLE_STEPS, ORACLE_SYSTEM, ORACLE_TURNS, QUALITY_EXACT_SPREAD, QUALITY_INT8_RATIO,
    QUALITY_ORACLE_EXACT_NLL, QUALITY_TEXTS,
};

/// The model files under the test-models directory: E2B, E4B (the same program at its own widths, two key heads) and the
/// 12B (each layer its own key heads, a full layer's values its keys' projection, no per-layer input, a window of 1,024).
const MODEL: &str = "bench/gemma-4-E2B_q4_0-it.gguf";
const MODEL_E4B: &str = "bench/gemma-4-E4B_q4_0-it.gguf";
const MODEL_12B: &str = "bench/gemma-4-12b-it-qat-q4_0.gguf";
const MODEL_31B: &str = "bench/gemma-4-31B_q4_0-it.gguf";
/// **Muse Glimmer 1.5 30B, Meta's INT4 Q4_K GGUF** (`meta-models/Muse-Glimmer-1.5-30B-GGUF`, revision `916bf4e6`), the
/// reference file of its goldens (ADR-0016 amendment of 2026-12-19): the same program reads it.
const MODEL_GLIMMER: &str = "muse-glimmer/meta-gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";

/// **The 31B's MLX releases** (safetensors directories served through the release door, affine group 64, `BF16` norms):
/// their matrices are affine resident steps, their vectors widened at upload.
const RELEASE_31B_4BIT: &str = "mlx/gemma-4-31b-it-4bit";
const RELEASE_31B_8BIT: &str = "mlx/gemma-4-31b-it-8bit";

/// The seats of the engines that batch, and the positions each seat's window holds.
const SEATS: usize = 3;
const SEAT_WINDOW: usize = 1_024;

/// The engine's prompt pass ([`crate::placement::METAL_PROMPT_PASS`]): the sliding window's edge.
const PASS: usize = crate::placement::METAL_PROMPT_PASS as usize;

/// The longest prompt of the oracle and batch tests: past the sliding window of 512, so the window cuts its rows and
/// the prompt crosses a pass.
const LONG_PROMPT: usize = 544;

/// **The cut test's prompts**: 2,560 tokens, and 8,450, past 8,192 positions.
const CUT_PROMPTS: [usize; 2] = [2_560, 8_450];

/// **The ring test's prompt**: past three of E2B's 512-position windows, so the rings drop through most of the prompt.
const RING_PROMPT: usize = 2_000;

/// **The ring test's decode steps** after its prompt, each its own pass and its own drop.
const RING_DECODES: usize = 8;

/// **The bound of a row against the oracle's, as a factor of the oracle's own drift on that row** (the coordinator's
/// ruling of 2026-12-03, NVIDIA's `DRIFT_FACTOR`): a row's largest absolute difference over that row's largest oracle
/// magnitude, within twice the same measure of the oracle (the exact `f32` product) against its twelve drift draws
/// (`gemma4_oracle::model_logits_drawn`: the norms' last-bit fault at three phases in the exact arithmetic, then at nine
/// patterns in the Apple GPU's declared one, `gemma4_oracle::DECLARED_ARITHMETIC`), the largest of them (ADR-0016
/// amendment of 2026-12-05).
const DRIFT_FACTOR: f32 = 2.0;

/// The real-text prompt of the ruling (E2B's tokens of a short English sentence, the beginning of text first).
const TEXT_PROMPT: [u32; 8] = [2, 818, 5279, 529, 7001, 563, 236_764, 236_743];

/// **The image a load of a Gemma 4 file carries**, made by the server's own producer
/// (`ManifestProducer::admit_and_produce`, then `ProducedManifest::upload`, the writes a load's `write_model_chunk`
/// receives): its resident metadata (the serving crate's, the decoder binding), its constants span on the host, and its
/// weights span written once into [`HostWeights`], which every test's device wraps in place. A release is held once,
/// never as a host image beside a device copy (a 34.5 GB release twice did not fit beside the owner's services).
struct Image {
    metadata: ResidentMetadata,
    weights: HostWeights,
    constants: Vec<u8>,
    /// Muse Glimmer's per-token INT8 planes once the first engine over this image laid them ([`load`]).
    laid: OnceLock<crate::engine::TokenInt8Planes>,
}

/// **Page-aligned host memory a device reads in place** (`newBufferWithBytesNoCopy`, [`MetalDevice::wrap_mapped`]): the
/// one copy of an image's weights, fresh anonymous pages kept for the process where the image is, wrapped by each test's
/// own device.
struct HostWeights {
    pages: crate::ffi::AnonymousPages,
    length: usize,
}

impl HostWeights {
    /// `length` zero bytes, mapped in whole pages.
    fn zeroed(length: usize) -> Self {
        let bytes = length.max(1).next_multiple_of(crate::ffi::page_bytes());
        let pages = crate::ffi::AnonymousPages::map(bytes / 8).expect("the image's pages");
        Self { pages, length }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.pages.bytes_mut()[..self.length]
    }

    /// **The weights as a buffer of `device`**, no copy: the buffer reads these pages, so it must drop before them. The
    /// pages are not a file's, so they stay out of `MAPPED_FILE_BYTES`: the device counts them as the memory they hold.
    fn on(&self, device: &MetalDevice) -> MetalBuffer {
        device
            .wrap_mapped(self.pages.address(), self.pages.bytes().len())
            .expect("the device wraps the image's weights")
    }
}

impl std::ops::Deref for HostWeights {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.pages.bytes()[..self.length]
    }
}

impl Image {
    /// **The image of a file or a release directory** under the test-models directory, through the server's producer
    /// for this backend; `None` where it is absent.
    fn read(model: &str) -> Option<Self> {
        let path = std::path::Path::new(tenta_test_models::path(model));
        if !path.exists() {
            return None;
        }
        let schema = tenta_serving::ManifestProducer::decoder_binding_schema().expect("the schema");
        let mut original = tenta_serving::producer::OriginalModelProduction::prepare(
            tenta_serving::moe_artifact::RoutedEngine::Absent {
                backend: "apple-gpu",
            },
            tenta_serving::products::ProductTable::of_backend(
                tenta_serving::graph::APPLE_GPU_REALIZATION_ID,
                tenta_serving::producer::WeightBridges {
                    fp8_channel_to_q8_0: true,
                    bf16_to_q8_0: true,
                },
            ),
        );
        assert!(
            tenta_serving::ManifestProducer::admit_and_produce(&mut original, path, &schema),
            "admitted and produced: {:?}",
            original.refusal().map(|cause| cause.to_string())
        );
        let model = std::rc::Rc::clone(original.model().expect("the admitted model"));
        let produced = original.produced().expect("a manifest");
        let binding = BindingSchemaExpectation {
            id: schema.id().as_str().to_owned(),
            version: schema.version().get(),
            hash: schema.canonical_hash().clone(),
        };
        // Muse Glimmer's text decoder runs Gemma 4's program (ADR-0016 amendment of 2026-12-19)
        let metadata =
            if model.recognised().family == tenta_core_types::ModelFamily::MuseGlimmerText {
                tenta_serving::muse_glimmer_artifact::muse_glimmer_resident_of(&model, &binding)
                    .expect("the resident metadata")
                    .metadata
            } else {
                tenta_serving::gemma4_artifact::gemma4_resident_of(&model, &binding)
                    .expect("the resident metadata")
                    .metadata
            };
        let length = usize::try_from(produced.weight_arena_bytes()).expect("a usize");
        let mut weights = HostWeights::zeroed(length);
        let mut constants = Vec::new();
        {
            let into = weights.as_mut_slice();
            produced
                .upload(
                    &model,
                    |chunk| -> Result<(), tenta_serving::ServingRefusal> {
                        let at = chunk.offset as usize;
                        match chunk.component {
                            tenta_serving::producer::COMPONENT_WEIGHTS => {
                                into[at..at + chunk.bytes.len()].copy_from_slice(chunk.bytes);
                            }
                            tenta_serving::producer::COMPONENT_CONSTANTS => {
                                if constants.len() < at + chunk.bytes.len() {
                                    constants.resize(at + chunk.bytes.len(), 0);
                                }
                                constants[at..at + chunk.bytes.len()].copy_from_slice(chunk.bytes);
                            }
                            _ => {}
                        }
                        Ok(())
                    },
                )
                .expect("uploaded");
        }
        Some(Self {
            metadata,
            weights,
            constants,
            laid: OnceLock::new(),
        })
    }

    /// The 31B's 4-bit MLX release, read for one test and dropped at its end (a process that kept both releases' images
    /// beside a device copy could not place the 8-bit's 34.5 GB); `None` (and the test skipped by name) where it is
    /// absent.
    fn g31b_4bit() -> Option<Self> {
        Self::release_named(RELEASE_31B_4BIT)
    }

    /// The 31B's 8-bit MLX release, as [`Self::g31b_4bit`].
    fn g31b_8bit() -> Option<Self> {
        Self::release_named(RELEASE_31B_8BIT)
    }

    fn release_named(model: &str) -> Option<Self> {
        let image = Self::read(model);
        if image.is_none() {
            eprintln!(
                "\n!!!!!! SKIPPED, NOT PASSED: {model} is not under the test-models directory\n"
            );
        }
        image
    }

    /// The E2B image, read once a process; `None` (and the test skipped by name) where the file is absent.
    fn get() -> Option<&'static Self> {
        static IMAGE: OnceLock<Option<Image>> = OnceLock::new();
        Self::kept(&IMAGE, MODEL)
    }

    /// The E4B image, as [`Self::get`].
    fn e4b() -> Option<&'static Self> {
        static IMAGE: OnceLock<Option<Image>> = OnceLock::new();
        Self::kept(&IMAGE, MODEL_E4B)
    }

    /// The 12B image, as [`Self::get`].
    fn g12b() -> Option<&'static Self> {
        static IMAGE: OnceLock<Option<Image>> = OnceLock::new();
        Self::kept(&IMAGE, MODEL_12B)
    }

    /// The 31B image, as [`Self::get`].
    fn g31b() -> Option<&'static Self> {
        static IMAGE: OnceLock<Option<Image>> = OnceLock::new();
        Self::kept(&IMAGE, MODEL_31B)
    }

    /// Muse Glimmer's image, as [`Self::get`].
    fn glimmer() -> Option<&'static Self> {
        static IMAGE: OnceLock<Option<Image>> = OnceLock::new();
        Self::kept(&IMAGE, MODEL_GLIMMER)
    }

    /// Muse Glimmer's image in the file's order, which the exact road reads ([`load_exact`]): an image of its own, for
    /// [`load`] lays [`Self::glimmer`]'s planes.
    fn glimmer_as_filed() -> Option<&'static Self> {
        static IMAGE: OnceLock<Option<Image>> = OnceLock::new();
        Self::kept(&IMAGE, MODEL_GLIMMER)
    }

    /// The block the program reads: Gemma 4's, or Muse Glimmer's sizing of it.
    fn block(&self) -> tenta_execution_artifact::Gemma4Metadata {
        match &self.metadata.muse_glimmer {
            Some(glimmer) => crate::placement::muse_glimmer_sizing(glimmer),
            None => self.metadata.gemma4.clone().expect("the block"),
        }
    }

    /// The sliding layers' window (E2B's and E4B's 512, the 12B's and the 31B's 1,024, Muse Glimmer's 2,048).
    fn sliding_window(&self) -> usize {
        self.block().sliding_window as usize
    }

    fn hidden(&self) -> usize {
        self.block().hidden as usize
    }

    fn kept(cell: &'static OnceLock<Option<Image>>, model: &str) -> Option<&'static Self> {
        let image = cell.get_or_init(|| Self::read(model)).as_ref();
        if image.is_none() {
            eprintln!(
                "\n!!!!!! SKIPPED, NOT PASSED: {model} is not under the test-models directory\n"
            );
        }
        image
    }

    fn vocabulary(&self) -> usize {
        self.block().vocabulary as usize
    }
}

/// The seat plan of `seats` seats of `window` positions over a pool of all their blocks, half precision unless `cache`.
fn plan(seats: usize, window: usize, cache: CacheKind) -> SeatPlan {
    SeatPlan {
        seats,
        window,
        pool_blocks: seats * window.div_ceil(crate::placement::METAL_BLOCK_POSITIONS as usize),
        cache,
        budget: None,
        account_cap: 0,
        owner: 0,
        recurrent_state_f32: false,
    }
}

/// **The engine of the image on the opened device** and the arena of its weights.
fn load(
    device: &MetalDevice,
    image: &Image,
    seats: usize,
    window: usize,
) -> (DenseEngine, MetalBuffer) {
    let (mut engine, mut weights) = load_exact(device, image, seats, window);
    // Muse Glimmer's serving default: the per-token INT8 road, its planes laid as a seal lays them, once an image
    if image.metadata.muse_glimmer.is_some() {
        if let Some(planes) = image.laid.get() {
            engine.take_token_int8(planes.clone());
        } else {
            engine
                .set_token_int8(true, &arena(&weights))
                .expect("the per-token INT8 road");
            engine
                .lay_token_int8(weights.as_bytes_mut())
                .expect("the planes laid");
            let planes = engine.token_int8_as_laid().expect("the road runs");
            assert!(image.laid.set(planes).is_ok(), "laid once");
        }
    }
    (engine, weights)
}

/// [`load`] without Muse Glimmer's INT8 road: its exact products, which read the planes as the file lays them
/// ([`Image::glimmer_as_filed`]).
fn load_exact(
    device: &MetalDevice,
    image: &Image,
    seats: usize,
    window: usize,
) -> (DenseEngine, MetalBuffer) {
    let engine = DenseEngine::new(
        device,
        &image.metadata,
        &image.constants,
        0,
        plan(seats, window, CacheKind::Half),
        None,
    )
    .expect("the engine");
    let weights = image.weights.on(device);
    (engine, weights)
}

fn arena(weights: &MetalBuffer) -> ArenaView<'_> {
    ArenaView {
        resident: weights,
        tail: None,
        stream: None,
    }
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

/// The indices of the two largest values.
fn top_two(row: &[f32]) -> (usize, usize) {
    let best = argmax(row);
    let mut second = usize::from(best == 0);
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

/// **How far the oracle's own top-two gap moves**: the gap between `held`'s two largest logits, against the gap between
/// the same two tokens in `moved`.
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

/// **`engine.step_from` as a prompt chunk**: marked a prompt's rows for its passes alone, as the served word marks a chunk
/// not marked a decode row (the order by row kind of Gemma 4's affine planes, ADR-0050 amendment of 2026-12-15).
#[allow(clippy::too_many_arguments)]
fn prompt_from(
    engine: &mut DenseEngine,
    device: &MetalDevice,
    arena: &ArenaView<'_>,
    seat: usize,
    first: usize,
    tokens: &[u32],
    chunk: usize,
    pick: Pick,
) -> crate::refusal::AppleResult<crate::engine::PassAnswers> {
    engine.set_prompt_rows(true);
    let answers = engine.step_from(device, arena, seat, first, tokens, chunk, pick);
    engine.set_prompt_rows(false);
    answers
}

/// **`seat` stepped through `prompt` from position 0 in passes of `chunk` and `decodes` decode steps**: the prompt's last
/// row and one row a decode step, each decode token the greedy pick of the row before it, or `forced`'s where given.
#[allow(clippy::too_many_arguments)]
fn run(
    engine: &mut DenseEngine,
    device: &MetalDevice,
    arena: &ArenaView<'_>,
    seat: usize,
    prompt: &[u32],
    chunk: usize,
    decodes: usize,
    forced: Option<&[u32]>,
) -> (Vec<Vec<f32>>, Vec<u32>) {
    let mut rows = vec![
        prompt_from(engine, device, arena, seat, 0, prompt, chunk, Pick::Logits)
            .expect("the prompt")
            .rows,
    ];
    let mut fed = Vec::new();
    for step in 0..decodes {
        let token = match forced {
            Some(tokens) => tokens[step],
            None => argmax(rows.last().expect("a row")) as u32,
        };
        fed.push(token);
        rows.push(
            engine
                .step(device, arena, seat, &[token], Pick::Logits)
                .expect("the decode step")
                .rows,
        );
    }
    (rows, fed)
}

/// **E2B's logits against the CPU oracle within twice its own drift**: three random prompts (7, 40 and 544 tokens, the
/// last past the window and cut at the engine's pass of 512) and [`TEXT_PROMPT`], twelve greedy decode steps each. The
/// oracle's drift is measured on every row (`gemma4_oracle::model_logits_drawn`, the largest of twelve draws: relative, its largest
/// absolute difference over the row's largest magnitude; and the change of its top-two gap) and printed beside the
/// prompt. Every row's relative difference is within [`DRIFT_FACTOR`] times the oracle's drift on that row; a row is a
/// near-tie, reported and not failed, only where the oracle's top-two gap is less than [`DRIFT_FACTOR`] times the
/// oracle's own change of that gap, and every other row's greedy token is the oracle's. The engine and the oracle step
/// the same tokens. This is the Metal run `model_load::RUN_PROFILES` records for profile `gemma4-text`.
///
/// **Mutation.** Drop the value norm, read a shared layer at its own place instead of its producer's, rotate the keys
/// with the sliding table on a full layer, leave out `layer_output_scale` or apply the embedding scale twice: a row moves
/// past the bound or a greedy token changes, and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_e2b_answers_the_oracle_within_twice_its_drift() {
    let Some(image) = Image::get() else { return };
    answers_the_oracle_within_twice_its_drift(image);
}

/// [`gemma4_e2b_answers_the_oracle_within_twice_its_drift`] on E4B (42 layers, two key heads, its own widths).
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_e4b_answers_the_oracle_within_twice_its_drift() {
    let Some(image) = Image::e4b() else { return };
    answers_the_oracle_within_twice_its_drift(image);
}

/// [`gemma4_e2b_answers_the_oracle_within_twice_its_drift`] on the 12B (48 layers, eight sliding key heads and one full,
/// a full layer's values its keys' projection, no per-layer input), with a prompt past its window of 1,024 too.
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_12b_answers_the_oracle_within_twice_its_drift() {
    let Some(image) = Image::g12b() else { return };
    answers_the_oracle_within_twice_its_drift(image);
}

/// [`gemma4_e2b_answers_the_oracle_within_twice_its_drift`] on the 31B (60 layers of 5,376, 32 query heads over
/// sixteen sliding key heads and four full, a full layer's values its keys' projection, no per-layer input).
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_31b_answers_the_oracle_within_twice_its_drift() {
    let Some(image) = Image::g31b() else { return };
    answers_the_oracle_within_twice_its_drift(image);
}

/// [`gemma4_e2b_answers_the_oracle_within_twice_its_drift`] on the 31B's 4-bit MLX release (S5 of the release door): the
/// oracle reads the release's affine planes in their own layout (`gemma4_engine::affine_product`, the exact product of
/// `fma(s, q, b)`; under the declared half operands each weight once in half, as the device stages it), and the lone
/// decode row's own affine order is held to the same bound.
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_31b_4bit_release_answers_the_oracle_within_twice_its_drift() {
    let Some(image) = Image::g31b_4bit() else {
        return;
    };
    answers_the_oracle_within_twice_its_drift(&image);
}

/// [`gemma4_31b_4bit_release_answers_the_oracle_within_twice_its_drift`] on the 8-bit MLX release.
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_31b_8bit_release_answers_the_oracle_within_twice_its_drift() {
    let Some(image) = Image::g31b_8bit() else {
        return;
    };
    answers_the_oracle_within_twice_its_drift(&image);
}

fn answers_the_oracle_within_twice_its_drift(image: &Image) {
    // the batch's tile for every row (`--decode-precision exact`), and a lone decode row's own order (the default since
    // the owner's exception of 2026-12-05): both within the bound
    // the oracle's rows and drift are a function of the prompt and the tokens fed: a pass that fed the same tokens reads
    // them back instead of walking the CPU oracle again
    let mut kept = std::collections::HashMap::new();
    for lone in [false, true] {
        println!("lone decode row in its own order: {lone}");
        answers_the_oracle_within_twice_its_drift_as(image, lone, &mut kept);
    }
}

/// The oracle's rows and each row's (drift, the gap's own change), by the prompt and the tokens fed.
type OracleKept = std::collections::HashMap<(Vec<u32>, Vec<u32>), (Vec<Vec<f32>>, Vec<(f32, f32)>)>;

fn answers_the_oracle_within_twice_its_drift_as(image: &Image, lone: bool, kept: &mut OracleKept) {
    let Opened { device, .. } = &open!();
    let decodes = 12;
    // a prompt past the sliding window where it is wider than the long prompt reaches (the 12B's 1,100 of AMD's check)
    let past_window =
        (image.sliding_window() >= LONG_PROMPT).then(|| prompt(14, image.sliding_window() + 76));
    let mut prompts = vec![prompt(11, 7), prompt(12, 40), prompt(13, LONG_PROMPT)];
    prompts.extend(past_window);
    prompts.push(TEXT_PROMPT.to_vec());
    let window = prompts
        .iter()
        .map(|prompt| prompt.len() + decodes + 1)
        .max()
        .unwrap_or(0)
        .max(SEAT_WINDOW)
        .next_multiple_of(crate::placement::METAL_BLOCK_POSITIONS as usize);
    let (mut engine, weights) = load(device, image, 1, window);
    engine.set_lone_decode_row(lone);
    let arena = arena(&weights);
    let mut worst = 0.0_f32;
    println!(
        "| prompt | decode tokens | worst row | device against oracle | oracle's drift there | ratio | near-ties (row: gap, the gap's own change, agree) |"
    );
    for (index, prompt) in prompts.iter().enumerate() {
        let (rows, fed) = run(&mut engine, device, &arena, 0, prompt, PASS, decodes, None);
        let key = (prompt.clone(), fed.clone());
        if !kept.contains_key(&key) {
            let oracle = gemma4_oracle::model_logits(
                &image.metadata,
                &image.constants,
                &image.weights,
                window,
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
                        window,
                        prompt,
                        &fed,
                        draw,
                        gemma4_oracle::declared_arithmetic_of("apple-gpu")
                            .expect("apple-gpu's declared arithmetic"),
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
            kept.insert(key.clone(), (oracle, drift));
        }
        let (oracle, drift) = &kept[&key];
        assert_eq!(rows.len(), oracle.len(), "prompt {index}: the rows");
        assert!(
            drift.iter().any(|(relative, _)| *relative > 0.0),
            "prompt {index}: the oracle with a norm's last bit flipped answered its own rows, so the fault did not take"
        );
        let (mut case_worst, mut ties) = ((0, 0.0_f32, 0.0_f32, 0.0_f32), Vec::new());
        for (step, ((got, want), &(drift, gap_drift))) in
            rows.iter().zip(oracle).zip(drift).enumerate()
        {
            assert_eq!(got.len(), image.vocabulary(), "prompt {index} row {step}");
            assert!(
                got.iter().all(|v| v.is_finite()),
                "prompt {index} row {step} is not finite"
            );
            let (relative, absolute) = difference(got, want);
            let ratio = relative / drift;
            if ratio > case_worst.3 {
                case_worst = (step, relative, drift, ratio);
            }
            worst = worst.max(ratio);
            assert!(
                relative <= DRIFT_FACTOR * drift,
                "prompt {index} row {step} differs by {absolute} logits: {relative:.3e} of its largest magnitude, \
                 past {DRIFT_FACTOR} times the oracle's own drift there, {drift:.3e}"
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
                assert_eq!(
                    argmax(got),
                    argmax(want),
                    "prompt {index} row {step}: the greedy token differs from the oracle's (gap {gap}, the oracle's \
                     own change of that gap {gap_drift})"
                );
            }
        }
        println!(
            "| {}{} | {decodes} | {} | {:.3e} | {:.3e} | {:.3} | {} |",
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
            if ties.is_empty() {
                "none".to_owned()
            } else {
                ties.join("; ")
            },
        );
    }
    println!(
        "the largest ratio of a row to the oracle's own drift there {worst:.3} (bound {DRIFT_FACTOR})"
    );
}

/// **A lone decode row runs its own order, and every other pass the batch's tile** (`lone-decode-row`, the owner's
/// exception of 2026-12-05, ADR-0050 amendment of 2026-12-05): with the engine's lone row on, a seat's prompt row is the
/// tile's bits and each of its eight decode steps alone answers other bits than the tile's (its `Q4_0` products are
/// [`crate::test_support::lone_row_product_oracle`]'s, `a_lone_rows_q40_product_is_its_definition_bit_for_bit`), the same
/// greedy token where the tile's top two are not a near-tie; a step of three seats (a pass of three decode rows), a
/// verify of four rows on one seat and a one-token prompt chunk answer the tile's bits with it on as off. The oracle's
/// bound holds for both (`gemma4_e4b_answers_the_oracle_within_twice_its_drift`).
///
/// **Mutation caught (2026-12-05):** the engine choosing the lone product by a product's row count alone, not the pass's
/// (Gemma 4's prompt row past the prefill skip moves), or ignoring the flag (the decode rows of the flag-off run are the
/// lone order's, so a decode row "differs" from nothing): this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_gemma4_lone_decode_row_runs_its_own_order() {
    let Some(image) = Image::get() else { return };
    lone_decode_row_runs_its_own_order(image);
}

/// [`a_gemma4_lone_decode_row_runs_its_own_order`] on E4B.
#[test]
#[ignore = "opens the Metal device"]
fn an_e4b_lone_decode_row_runs_its_own_order() {
    let Some(image) = Image::e4b() else { return };
    lone_decode_row_runs_its_own_order(image);
}

/// [`a_gemma4_lone_decode_row_runs_its_own_order`] on the 12B.
#[test]
#[ignore = "opens the Metal device"]
fn a_12b_lone_decode_row_runs_its_own_order() {
    let Some(image) = Image::g12b() else { return };
    lone_decode_row_runs_its_own_order(image);
}

/// [`a_gemma4_lone_decode_row_runs_its_own_order`] on the 31B.
#[test]
#[ignore = "opens the Metal device"]
fn a_31b_lone_decode_row_runs_its_own_order() {
    let Some(image) = Image::g31b() else { return };
    lone_decode_row_runs_its_own_order(image);
}

/// [`a_gemma4_lone_decode_row_runs_its_own_order`] on the 31B's 4-bit MLX release (its affine products' lone row,
/// `a_lone_rows_affine_product_is_its_definition_bit_for_bit`).
#[test]
#[ignore = "opens the Metal device"]
fn a_31b_4bit_release_lone_decode_row_runs_its_own_order() {
    let Some(image) = Image::g31b_4bit() else {
        return;
    };
    lone_decode_row_runs_its_own_order(&image);
}

/// [`a_gemma4_lone_decode_row_runs_its_own_order`] on the 31B's 8-bit MLX release.
#[test]
#[ignore = "opens the Metal device"]
fn a_31b_8bit_release_lone_decode_row_runs_its_own_order() {
    let Some(image) = Image::g31b_8bit() else {
        return;
    };
    lone_decode_row_runs_its_own_order(&image);
}

fn lone_decode_row_runs_its_own_order(image: &Image) {
    let Opened { device, .. } = &open!();
    let (mut engine, weights) = load(device, image, SEATS, SEAT_WINDOW);
    let arena = arena(&weights);
    let vocabulary = image.vocabulary();
    let prompts = [prompt(51, 40), prompt(52, 24), prompt(53, LONG_PROMPT)];
    let decodes = prompt(54, 9)[1..].to_vec();
    let alone = |engine: &mut DenseEngine, lone: bool| {
        engine.set_lone_decode_row(lone);
        run(
            engine,
            device,
            &arena,
            0,
            &prompts[0],
            PASS,
            decodes.len(),
            Some(&decodes),
        )
        .0
    };
    let tile = alone(&mut engine, false);
    let own = alone(&mut engine, true);
    assert_eq!(bits(&own[0]), bits(&tile[0]), "the prompt row");
    let mut worst = 0.0_f32;
    for step in 1..own.len() {
        assert_ne!(
            bits(&own[step]),
            bits(&tile[step]),
            "decode step {step} alone answered the tile's bits with the lone row on"
        );
        worst = worst.max(difference(&own[step], &tile[step]).0);
        if top_gap(&tile[step]) > 0.05 {
            assert_eq!(
                argmax(&own[step]),
                argmax(&tile[step]),
                "decode step {step}'s greedy token"
            );
        }
    }
    println!(
        "a lone decode row against the tile: largest relative difference {worst:.3e} over {} steps",
        own.len() - 1
    );
    // a pass of three decode rows, a verify of four rows and a one-token prompt chunk: the tile's bits, on as off
    for (seat, tokens) in prompts.iter().enumerate().skip(1) {
        engine
            .step_from(device, &arena, seat, 0, tokens, PASS, Pick::Nothing)
            .expect("a seat's prompt");
    }
    let batch = |engine: &mut DenseEngine, lone: bool| {
        engine.set_lone_decode_row(lone);
        let steps: Vec<(usize, usize, u32)> = (0..SEATS)
            .map(|seat| (seat, prompts[seat].len(), decodes[seat]))
            .collect();
        engine
            .step_batch(device, &arena, &steps, PASS, &[Pick::Logits; SEATS])
            .expect("a step of three seats")
            .rows
    };
    let batch_tile = batch(&mut engine, false);
    assert_eq!(batch_tile.len(), SEATS * vocabulary);
    assert_eq!(
        bits(&batch(&mut engine, true)),
        bits(&batch_tile),
        "a step of three seats"
    );
    let verify = |engine: &mut DenseEngine, lone: bool| {
        engine.set_lone_decode_row(lone);
        // seat 0 stands after the step of three seats; the verify commits none of its rows
        let first = prompts[0].len() + 1;
        let rows = engine
            .verify_from(device, &arena, 0, first, &decodes[1..5], &[Pick::Logits; 4])
            .expect("a verify of four rows")
            .rows;
        engine.commit_verified(0, 0).expect("the commit of none");
        rows
    };
    let verify_tile = verify(&mut engine, false);
    assert_eq!(
        bits(&verify(&mut engine, true)),
        bits(&verify_tile),
        "a verify of four rows"
    );
    let chunk = |engine: &mut DenseEngine, lone: bool| {
        engine.set_lone_decode_row(lone);
        engine.set_prompt_rows(true);
        let answer = engine
            .step_from(
                device,
                &arena,
                1,
                prompts[1].len(),
                &decodes[..1],
                PASS,
                Pick::Logits,
            )
            .expect("a one-token prompt chunk")
            .rows;
        engine.set_prompt_rows(false);
        answer
    };
    let chunk_tile = chunk(&mut engine, false);
    assert_eq!(
        bits(&chunk(&mut engine, true)),
        bits(&chunk_tile),
        "a one-token prompt chunk"
    );
    engine.set_lone_decode_row(false);
    println!(
        "a step of three seats, a verify of four rows and a one-token prompt chunk: the tile's bits with the lone row on"
    );
}

/// **A row's bits do not depend on the pass**: seat 0's prompt row and nine decode rows alone, and in one pass of three
/// multi-row runs (seat 0 from 0, seats 1 and 2 continuing prompts of 40 and 544 tokens: past the prefill skip, where the
/// pass keeps each run's last row alone) and three decode steps a pass (`step_batch`); a prompt of 544 whole (one pass)
/// and in passes of 16, its last row and the decode after it; and the prefill skip off (every row carried through the
/// shared layers) against on.
///
/// **Mutation.** Compact the skip's rows in another order, copy a run's first row instead of its last, read the
/// per-layer inputs or the angle table at the uncompacted row, or let a run's attention read another run's table: a row
/// of the batch or of the skip moves and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_gemma4_rows_bits_do_not_depend_on_the_pass() {
    let Some(image) = Image::get() else { return };
    rows_bits_do_not_depend_on_the_pass(image);
}

/// [`a_gemma4_rows_bits_do_not_depend_on_the_pass`] on E4B (42 layers, two key heads, its own widths).
#[test]
#[ignore = "opens the Metal device"]
fn an_e4b_rows_bits_do_not_depend_on_the_pass() {
    let Some(image) = Image::e4b() else { return };
    rows_bits_do_not_depend_on_the_pass(image);
}

/// [`a_gemma4_rows_bits_do_not_depend_on_the_pass`] on the 12B (every layer owning: no prefill skip).
#[test]
#[ignore = "opens the Metal device"]
fn a_12b_rows_bits_do_not_depend_on_the_pass() {
    let Some(image) = Image::g12b() else { return };
    rows_bits_do_not_depend_on_the_pass(image);
}

/// [`a_gemma4_rows_bits_do_not_depend_on_the_pass`] on the 31B.
#[test]
#[ignore = "opens the Metal device"]
fn a_31b_rows_bits_do_not_depend_on_the_pass() {
    let Some(image) = Image::g31b() else { return };
    rows_bits_do_not_depend_on_the_pass(image);
}

/// [`a_gemma4_rows_bits_do_not_depend_on_the_pass`] on the 31B's 4-bit MLX release (its layout's row of the 512-row
/// pass, `APPLE_512_PASS_TESTED`).
#[test]
#[ignore = "opens the Metal device"]
fn a_31b_4bit_release_rows_bits_do_not_depend_on_the_pass() {
    let Some(image) = Image::g31b_4bit() else {
        return;
    };
    rows_bits_do_not_depend_on_the_pass(&image);
}

/// [`a_gemma4_rows_bits_do_not_depend_on_the_pass`] on the 31B's 8-bit MLX release.
#[test]
#[ignore = "opens the Metal device"]
fn a_31b_8bit_release_rows_bits_do_not_depend_on_the_pass() {
    let Some(image) = Image::g31b_8bit() else {
        return;
    };
    rows_bits_do_not_depend_on_the_pass(&image);
}

fn rows_bits_do_not_depend_on_the_pass(image: &Image) {
    let Opened { device, .. } = &open!();
    let (mut engine, weights) = load(device, image, SEATS, SEAT_WINDOW);
    let arena = arena(&weights);
    // each seat's prompt: its last `BATCHED` tokens are stepped in the batch, the rest before it alone
    const BATCHED: usize = 24;
    let prompts = [prompt(21, BATCHED), prompt(22, 40), prompt(23, LONG_PROMPT)];
    let decodes: Vec<Vec<u32>> = (0..SEATS as u32)
        .map(|seat| prompt(31 + seat, 10)[1..].to_vec())
        .collect();
    let (solo, _) = run(
        &mut engine,
        device,
        &arena,
        0,
        &prompts[0],
        PASS,
        decodes[0].len(),
        Some(&decodes[0]),
    );
    for (seat, tokens) in prompts.iter().enumerate().skip(1) {
        let before = tokens.len() - BATCHED;
        prompt_from(
            &mut engine,
            device,
            &arena,
            seat,
            0,
            &tokens[..before],
            PASS,
            Pick::Nothing,
        )
        .expect("a seat's prompt before the batch");
    }
    let runs: Vec<(usize, usize, &[u32])> = (0..SEATS)
        .map(|seat| {
            let before = prompts[seat].len() - BATCHED;
            (seat, before, &prompts[seat][before..])
        })
        .collect();
    let vocabulary = image.vocabulary();
    engine.set_prompt_rows(true);
    let batched = engine.gemma4_runs(device, &arena, &runs, &[Pick::Logits; SEATS]);
    engine.set_prompt_rows(false);
    let batched = batched.expect("the batched prompt");
    assert_eq!(batched.rows.len(), SEATS * vocabulary);
    assert_eq!(
        bits(&batched.rows[..vocabulary]),
        bits(&solo[0]),
        "seat 0's prompt row in a pass of three runs"
    );
    for step in 0..decodes[0].len() {
        let steps: Vec<(usize, usize, u32)> = (0..SEATS)
            .map(|seat| (seat, prompts[seat].len() + step, decodes[seat][step]))
            .collect();
        let answers = engine
            .step_batch(device, &arena, &steps, PASS, &[Pick::Logits; SEATS])
            .expect("the batched decode");
        assert_eq!(
            bits(&answers.rows[..vocabulary]),
            bits(&solo[step + 1]),
            "seat 0's decode step {step} in a batch of three"
        );
    }
    println!(
        "seat 0's rows alone and in a pass of three seats of {}, {} and {} tokens: the same bits",
        prompts[0].len(),
        prompts[1].len(),
        prompts[2].len()
    );
    let long = prompt(41, LONG_PROMPT);
    let next = 1_234_u32;
    let whole_and_after = |engine: &mut DenseEngine, chunk: usize| {
        let last = prompt_from(engine, device, &arena, 1, 0, &long, chunk, Pick::Logits)
            .expect("the prompt")
            .rows;
        let after = engine
            .step(device, &arena, 1, &[next], Pick::Logits)
            .expect("the decode after the prompt")
            .rows;
        (bits(&last), bits(&after))
    };
    let whole = whole_and_after(&mut engine, LONG_PROMPT);
    assert_eq!(
        whole_and_after(&mut engine, 16),
        whole,
        "a prompt of {LONG_PROMPT} in passes of 16"
    );
    engine.set_gemma4_skip(false);
    let carried = whole_and_after(&mut engine, LONG_PROMPT);
    engine.set_gemma4_skip(true);
    assert_eq!(carried, whole, "the prefill skip off against on");
    println!(
        "a prompt of {LONG_PROMPT} whole, in passes of 16 and with the skip off: the same last row and decode after it"
    );
}

/// **A packed pass answers each seat's own rows** (`DenseEngine::step_prompts`): prompt chunks of unequal lengths of
/// seats at unequal depths, one of them deciding nothing and one under the prompt attention's floor, and, where the
/// engine's decode rows ride ([`DenseEngine::decode_rows_ride`]), decode rows of [`RIDERS`] other seats, the last at the
/// window's edge. Every row and every seat's next decode row is bit for bit its twin's, a seat given the same tokens in
/// passes of its own. Then the served shape: 32 prompt rows and every rider in one pass of the prompt's 64-row tile.
///
/// **Mutation.** Let every plane's decode rows ride (`decode_rows_ride` answering true: the MLX releases and Muse Glimmer
/// fail), give a short run the prompt's attention over its neighbour's rows, or answer a run's first row.
#[test]
#[ignore = "opens the Metal device"]
fn a_gemma4_packed_pass_answers_each_seats_own_rows() {
    let Some(image) = Image::get() else { return };
    packed_passes_answer_each_seats_own_rows(image, true);
}

/// [`a_gemma4_packed_pass_answers_each_seats_own_rows`] on E4B (42 layers, two key heads, its own widths).
#[test]
#[ignore = "opens the Metal device"]
fn an_e4b_packed_pass_answers_each_seats_own_rows() {
    let Some(image) = Image::e4b() else { return };
    packed_passes_answer_each_seats_own_rows(image, true);
}

/// [`a_gemma4_packed_pass_answers_each_seats_own_rows`] on the 12B.
#[test]
#[ignore = "opens the Metal device"]
fn a_12b_packed_pass_answers_each_seats_own_rows() {
    let Some(image) = Image::g12b() else { return };
    packed_passes_answer_each_seats_own_rows(image, true);
}

/// [`a_gemma4_packed_pass_answers_each_seats_own_rows`] on the 31B.
#[test]
#[ignore = "opens the Metal device"]
fn a_31b_packed_pass_answers_each_seats_own_rows() {
    let Some(image) = Image::g31b() else { return };
    packed_passes_answer_each_seats_own_rows(image, true);
}

/// [`a_gemma4_packed_pass_answers_each_seats_own_rows`] on the 31B's 4-bit MLX release, whose planes order a prompt row
/// and a decode row each their own way: its prompts pack and no decode row rides.
#[test]
#[ignore = "opens the Metal device"]
fn a_31b_4bit_release_packed_pass_answers_each_seats_own_rows() {
    let Some(image) = Image::g31b_4bit() else {
        return;
    };
    packed_passes_answer_each_seats_own_rows(&image, false);
}

/// [`a_gemma4_packed_pass_answers_each_seats_own_rows`] on Muse Glimmer 30B under its per-token INT8 prompts: they pack,
/// and no decode row rides.
#[test]
#[ignore = "opens the Metal device"]
fn a_glimmer_packed_pass_answers_each_seats_own_rows() {
    let Some(image) = Image::glimmer() else {
        return;
    };
    packed_passes_answer_each_seats_own_rows(image, false);
}

/// The seats whose decode rows ride a packed pass of the test above.
const RIDERS: usize = 31;

fn packed_passes_answer_each_seats_own_rows(image: &Image, rides: bool) {
    /// Each prompt run's depth, its rows and whether it answers.
    const CHUNKS: [(usize, usize, bool); 4] = [
        (0, 33, true),
        (700, 100, false),
        (40, 5, true),
        (256, 32, true),
    ];
    /// The served shape's prompt rows, of the first seat after its run above.
    const PIECE: usize = 32;
    let Opened { device, .. } = &open!();
    let riders = if rides { RIDERS } else { 0 };
    let seats = CHUNKS.len() + riders;
    let sliding = image.sliding_window();
    let window = sliding.max(CHUNKS[1].0 + CHUNKS[1].1) + 3 * PIECE;
    let (mut engine, weights) = load(device, image, 2 * seats, window);
    let arena = arena(&weights);
    assert_eq!(engine.decode_rows_ride(), rides, "whether decode rows ride");
    // seat `s` runs in the packed passes, its twin `seats + s` alone
    let depth = |seat: usize| match CHUNKS.get(seat) {
        Some(&(first, ..)) => first,
        // (the last at the window's edge, the others an odd number of positions apart)
        None => sliding - (seats - 1 - seat) * (sliding / (RIDERS + 1) - 1),
    };
    let rows_of = |seat: usize| CHUNKS.get(seat).map_or(1, |&(_, rows, _)| rows);
    let prompts: Vec<Vec<u32>> = (0..seats)
        .map(|seat| prompt(700 + seat as u32, depth(seat) + rows_of(seat) + PIECE + 2))
        .collect();
    for seat in (0..seats).filter(|&seat| depth(seat) > 0) {
        for own in [seat, seats + seat] {
            let before = &prompts[seat][..depth(seat)];
            prompt_from(
                &mut engine,
                device,
                &arena,
                own,
                0,
                before,
                PASS,
                Pick::Nothing,
            )
            .expect("a seat's prompt");
        }
    }
    let vocabulary = image.vocabulary();
    // one packed pass of `runs` (seat, first, rows, answers) against the twins' own passes
    let packed = |engine: &mut DenseEngine, runs: &[(usize, usize, usize, bool)], what: &str| {
        let passes: Vec<crate::platform::PackedPrompt<'_>> = runs
            .iter()
            .map(
                |&(seat, first, rows, answers)| crate::platform::PackedPrompt {
                    seat,
                    first,
                    tokens: &prompts[seat][first..first + rows],
                    images: None,
                    pick: if answers { Pick::Logits } else { Pick::Nothing },
                    kind: if seat < CHUNKS.len() {
                        RunKind::Prompt
                    } else {
                        RunKind::Decode
                    },
                },
            )
            .collect();
        engine.set_prompt_rows(true);
        let together = engine.step_prompts(device, &arena, &passes);
        engine.set_prompt_rows(false);
        let mut together = together.expect(what).rows.into_iter();
        for run in &passes {
            let twin = seats + run.seat;
            engine.set_prompt_rows(run.seat < CHUNKS.len());
            let own = engine.step_from(device, &arena, twin, run.first, run.tokens, PASS, run.pick);
            engine.set_prompt_rows(false);
            let own = own.expect("a twin's pass").rows;
            let row: Vec<f32> = together.by_ref().take(own.len()).collect();
            assert!(
                own.is_empty() || own.len() == vocabulary,
                "{what}: a run answers one row or none"
            );
            assert_eq!(bits(&row), bits(&own), "{what}: seat {}", run.seat);
        }
        assert_eq!(
            together.next(),
            None,
            "{what}: a row more than the runs asked"
        );
    };
    // every seat's next row, all of them in one round and their twins in another
    let decoded = |engine: &mut DenseEngine, at: &dyn Fn(usize) -> usize, what: &str| {
        let round = |engine: &mut DenseEngine, from: usize| {
            let steps: Vec<(usize, usize, u32)> = (0..seats)
                .map(|seat| (from + seat, at(seat), prompts[seat][at(seat)]))
                .collect();
            let answers =
                engine.step_batch(device, &arena, &steps, PASS, &vec![Pick::Logits; seats]);
            bits(&answers.expect("a round").rows)
        };
        assert!(
            round(engine, 0) == round(engine, seats),
            "{what}: the round behind it"
        );
    };
    let unequal: Vec<(usize, usize, usize, bool)> = (0..seats)
        .map(|seat| {
            let answers = CHUNKS.get(seat).is_none_or(|&(_, _, answers)| answers);
            (seat, depth(seat), rows_of(seat), answers)
        })
        .collect();
    packed(&mut engine, &unequal, "unequal prompts");
    let after = |seat: usize| depth(seat) + rows_of(seat);
    decoded(&mut engine, &after, "unequal prompts");
    // the served shape: the first seat's next rows beside a row of every rider
    let served: Vec<(usize, usize, usize, bool)> = std::iter::once((0, after(0) + 1, PIECE, false))
        .chain((CHUNKS.len()..seats).map(|seat| (seat, after(seat) + 1, 1, true)))
        .collect();
    packed(&mut engine, &served, "the served shape");
    let behind = |seat: usize| {
        let own = served.iter().find(|run| run.0 == seat);
        after(seat) + 1 + own.map_or(0, |run| run.2)
    };
    decoded(&mut engine, &behind, "the served shape");
    println!(
        "{} prompt runs of unequal depths and {riders} decode rows in one pass: each its own pass's bits",
        CHUNKS.len()
    );
}

/// **A packed pass feeds each seat's drafter what the seat's own pass feeds it**: two prompt runs of unequal depths and
/// two riding decode rows with a synthetic DFlash drafter attached (`real_model_tests::synthetic_dflash_of`), then a
/// round of every seat; each seat's drafter context after either and its proposals at the end are those of a twin that ran
/// alone.
///
/// **Mutation.** Follow a run from the pass's first captured row instead of its own (`follow_drafter`'s `row`): the
/// contexts differ, and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_drafted_packed_pass_feeds_each_seats_drafter() {
    use crate::hybrid::DflashDrive as _;
    /// Each seat's depth and the rows it brings: two prompt runs, then the riders; no more seats than hold a drafter's ring
    /// beside their twins.
    const RUNS: [(usize, usize); crate::dspine::DFLASH_POOL_RINGS / 2] =
        [(0, 48), (300, 96), (64, 1), (430, 1)];
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    let (drafter_shape, drafter_image) = crate::real_model_tests::synthetic_dflash_of(
        image.vocabulary(),
        crate::real_model_tests::SyntheticHead::Finite,
        image.hidden(),
    );
    let seats = RUNS.len();
    let (mut engine, weights) = load(device, image, 2 * seats, 512);
    let arena = arena(&weights);
    engine
        .attach_dflash_image(
            device,
            crate::hybrid::DflashImage::Bytes(&drafter_image),
            &drafter_shape,
            tenta_execution_artifact::DFlashEncoding::Q8_0,
        )
        .expect("the drafter attached");
    let prompts: Vec<Vec<u32>> = RUNS
        .iter()
        .enumerate()
        .map(|(seat, &(first, rows))| prompt(800 + seat as u32, first + rows + 1))
        .collect();
    for (seat, &(first, _)) in RUNS.iter().enumerate().filter(|(_, run)| run.0 > 0) {
        for own in [seat, seats + seat] {
            let before = &prompts[seat][..first];
            prompt_from(
                &mut engine,
                device,
                &arena,
                own,
                0,
                before,
                PASS,
                Pick::Nothing,
            )
            .expect("a seat's prompt");
        }
    }
    let passes: Vec<crate::platform::PackedPrompt<'_>> = RUNS
        .iter()
        .enumerate()
        .map(|(seat, &(first, rows))| crate::platform::PackedPrompt {
            seat,
            first,
            tokens: &prompts[seat][first..first + rows],
            images: None,
            pick: Pick::Logits,
            kind: RunKind::Prompt,
        })
        .collect();
    engine.set_prompt_rows(true);
    let together = engine.step_prompts(device, &arena, &passes);
    engine.set_prompt_rows(false);
    let together = bits(&together.expect("the packed pass").rows);
    let mut alone = Vec::new();
    for run in &passes {
        engine.set_prompt_rows(run.tokens.len() > 1);
        let twin = seats + run.seat;
        let own = engine.step_from(device, &arena, twin, run.first, run.tokens, PASS, run.pick);
        engine.set_prompt_rows(false);
        alone.extend(bits(&own.expect("a twin's pass").rows));
    }
    assert!(together == alone, "the target's rows differ");
    let same_contexts = |engine: &mut DenseEngine, what: &str| {
        for (seat, &(first, rows)) in RUNS.iter().enumerate() {
            let packed = engine.dflash_context_of(device, seat);
            assert!(
                packed.is_some(),
                "{what}: seat {seat} of {first} and {rows} rows holds no context"
            );
            assert!(
                packed == engine.dflash_context_of(device, seats + seat),
                "{what}: seat {seat}'s context differs from its twin's"
            );
        }
    };
    same_contexts(&mut engine, "after the packed pass");
    // a round of every seat behind it, whose follows the stash plans
    let steps: Vec<(usize, usize, u32)> = (0..2 * seats)
        .map(|own| {
            let (first, rows) = RUNS[own % seats];
            (own, first + rows, prompts[own % seats][first + rows])
        })
        .collect();
    engine
        .step_batch(device, &arena, &steps, PASS, &vec![Pick::Logits; 2 * seats])
        .expect("a round");
    same_contexts(&mut engine, "after the round behind it");
    let mut proposals = |from: usize| {
        let asked: Vec<crate::hybrid::DflashRequest> = (0..seats)
            .map(|seat| crate::hybrid::DflashRequest {
                seat: from + seat,
                anchor: prompt(900 + seat as u32, 2)[1],
            })
            .collect();
        engine
            .dflash_draft(device, &arena, &asked, 7)
            .expect("the drafter's proposals")
    };
    let packed = proposals(0);
    assert!(
        packed.iter().all(|proposal| !proposal.is_empty()),
        "a seat's drafter proposes nothing"
    );
    assert_eq!(packed, proposals(seats), "the proposals differ");
}

/// **A row's bits do not depend on where its prompt's passes are cut**: each of [`CUT_PROMPTS`] on one seat in the
/// engine's passes of 512 (cut at the sliding window's edge), in passes of 64, and in a pass of 320 then passes of 512
/// (each off the 512 grid); the last row and four decode steps after it bit for bit.
///
/// **Mutation.** Let the attention's prompt walk and its decode partials disagree for a row, take a run's history from
/// the pass's first row instead of its own, or write a pass's keys at the pass's row offset instead of the position's:
/// a cut answers other bits and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_gemma4_rows_bits_do_not_depend_on_where_the_passes_are_cut() {
    let Some(image) = Image::get() else { return };
    rows_bits_do_not_depend_on_where_the_passes_are_cut(image);
}

/// [`a_gemma4_rows_bits_do_not_depend_on_where_the_passes_are_cut`] on E4B (42 layers, two key heads, its own widths).
#[test]
#[ignore = "opens the Metal device"]
fn an_e4b_rows_bits_do_not_depend_on_where_the_passes_are_cut() {
    let Some(image) = Image::e4b() else { return };
    rows_bits_do_not_depend_on_where_the_passes_are_cut(image);
}

/// [`a_gemma4_rows_bits_do_not_depend_on_where_the_passes_are_cut`] on the 12B.
#[test]
#[ignore = "opens the Metal device"]
fn a_12b_rows_bits_do_not_depend_on_where_the_passes_are_cut() {
    let Some(image) = Image::g12b() else { return };
    rows_bits_do_not_depend_on_where_the_passes_are_cut(image);
}

/// [`a_gemma4_rows_bits_do_not_depend_on_where_the_passes_are_cut`] on the 31B.
#[test]
#[ignore = "opens the Metal device"]
fn a_31b_rows_bits_do_not_depend_on_where_the_passes_are_cut() {
    let Some(image) = Image::g31b() else { return };
    rows_bits_do_not_depend_on_where_the_passes_are_cut(image);
}

/// [`a_31b_rows_bits_do_not_depend_on_where_the_passes_are_cut`] on the 31B's 4-bit MLX release.
#[test]
#[ignore = "opens the Metal device"]
fn a_31b_4bit_release_rows_bits_do_not_depend_on_where_the_passes_are_cut() {
    let Some(image) = Image::g31b_4bit() else {
        return;
    };
    rows_bits_do_not_depend_on_where_the_passes_are_cut(&image);
}

/// [`a_31b_rows_bits_do_not_depend_on_where_the_passes_are_cut`] on the 31B's 8-bit MLX release.
#[test]
#[ignore = "opens the Metal device"]
fn a_31b_8bit_release_rows_bits_do_not_depend_on_where_the_passes_are_cut() {
    let Some(image) = Image::g31b_8bit() else {
        return;
    };
    rows_bits_do_not_depend_on_where_the_passes_are_cut(&image);
}

fn rows_bits_do_not_depend_on_where_the_passes_are_cut(image: &Image) {
    let Opened { device, .. } = &open!();
    let longest = CUT_PROMPTS[CUT_PROMPTS.len() - 1];
    let decodes = prompt(61, 5)[1..].to_vec();
    let window = (longest + decodes.len())
        .next_multiple_of(crate::placement::METAL_BLOCK_POSITIONS as usize);
    let (mut engine, weights) = load(device, image, 1, window);
    let arena = arena(&weights);
    for (index, &length) in CUT_PROMPTS.iter().enumerate() {
        let tokens = prompt(51 + index as u32, length);
        let mut cut_run = |widths: &[usize]| -> Vec<Vec<u32>> {
            let mut first = 0;
            let mut pass = 0;
            let mut rows = Vec::new();
            while first < tokens.len() {
                let width = widths[pass.min(widths.len() - 1)].min(tokens.len() - first);
                let last = first + width == tokens.len();
                let answers = prompt_from(
                    &mut engine,
                    device,
                    &arena,
                    0,
                    first,
                    &tokens[first..first + width],
                    width,
                    if last { Pick::Logits } else { Pick::Nothing },
                )
                .expect("a pass");
                if last {
                    rows.push(bits(&answers.rows));
                }
                first += width;
                pass += 1;
            }
            for &token in &decodes {
                rows.push(bits(
                    &engine
                        .step(device, &arena, 0, &[token], Pick::Logits)
                        .expect("a decode step")
                        .rows,
                ));
            }
            rows
        };
        let want = cut_run(&[PASS]);
        for (name, widths) in [
            ("passes of 64", vec![64]),
            ("320 rows, then passes of 512", vec![320, PASS]),
        ] {
            assert!(
                cut_run(&widths) == want,
                "{length} tokens in {name}: the last row or a decode step differs from passes of 512"
            );
        }
        // one call of the whole prompt: its passes run behind one another on the device (`prefill_pipelined`), where
        // each call above ran one pass and waited for it
        for chunk in [PASS, 64] {
            assert!(
                engine.prompt_pipelines(0, tokens.len()),
                "{length} tokens: the prompt would not take the pipelined road"
            );
            let mut rows = vec![bits(
                &prompt_from(
                    &mut engine,
                    device,
                    &arena,
                    0,
                    0,
                    &tokens,
                    chunk,
                    Pick::Logits,
                )
                .expect("the prompt in one call")
                .rows,
            )];
            for &token in &decodes {
                rows.push(bits(
                    &engine
                        .step(device, &arena, 0, &[token], Pick::Logits)
                        .expect("a decode step")
                        .rows,
                ));
            }
            assert!(
                rows == want,
                "{length} tokens in one call of passes of {chunk}: the last row or a decode step differs from a \
                 call a pass"
            );
        }
        println!(
            "{length} tokens: the last row and {} decode steps the same in passes of 512, of 64, and 320 then 512, \
             a call a pass or one call of passes of 512 or 64",
            decodes.len()
        );
    }
}

/// **A ring seat walked past several windows answers a seat that kept its heads, bit for bit** (ADR-0069 amendment of
/// 2026-12-05, decision 10, the Apple GPU's twin of NVIDIA's `tests/gemma4_ring.rs`): E2B, three seats of one pool. The
/// kept seat's rings never drop (the reference: every lane from origin zero); the ring seat's sliding lanes drop their
/// heads after every pass to where the pass after it reads, their rows written by absolute position with the head under
/// the origin; a reuser starts again after each of the ring seat's passes, so the blocks the ring gave back are written
/// over before its next pass. A prompt of [`RING_PROMPT`] tokens (past three of E2B's 512-position windows) and
/// [`RING_DECODES`] decode steps, alone in passes of 256, in one batch with the kept seat, and over chunks off the block
/// grid (96, 200, ...): every answered row of the ring seat is the kept seat's, bit for bit.
///
/// **Mutation.** Shift no row by its origin, drop the fill below the origin, mark a prompt piece at its own first row, or
/// commit a mark before its pass ran: a row differs or a step reads a block the reuser wrote, and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_gemma4_ring_seat_past_several_windows_answers_a_kept_seats_bits() {
    const KEPT: usize = 0;
    const RING: usize = 1;
    const REUSER: usize = 2;
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    let window = (RING_PROMPT + RING_DECODES)
        .next_multiple_of(crate::placement::METAL_BLOCK_POSITIONS as usize);
    let (mut engine, weights) = load(device, image, 3, window);
    let arena = arena(&weights);
    engine
        .set_ring_word(256)
        .expect("rings cut for a word of 256");
    engine.seats_mut().keep_heads(KEPT);
    let tokens = prompt(71, RING_PROMPT);
    let decodes = prompt(72, RING_DECODES + 1)[1..].to_vec();
    let reuser = prompt(73, 64);
    let modes: [(&str, &[usize], bool); 3] = [
        ("alone", &[256], false),
        ("in a batch", &[256], true),
        ("over chunks off the grid", &[96, 200], false),
    ];
    for (name, widths, together) in modes {
        let mut first = 0;
        let mut pass = 0;
        let mut compared = 0;
        while first < tokens.len() {
            let width = widths[pass % widths.len()].min(tokens.len() - first);
            let piece = &tokens[first..first + width];
            let (kept, ring) = if together {
                let answers = engine
                    .gemma4_runs(
                        device,
                        &arena,
                        &[(KEPT, first, piece), (RING, first, piece)],
                        &[Pick::Logits, Pick::Logits],
                    )
                    .expect("a batched pass");
                let vocabulary = answers.rows.len() / 2;
                (
                    bits(&answers.rows[..vocabulary]),
                    bits(&answers.rows[vocabulary..]),
                )
            } else {
                let mut one = |seat: usize| {
                    bits(
                        &engine
                            .step_from(device, &arena, seat, first, piece, width, Pick::Logits)
                            .expect("a pass")
                            .rows,
                    )
                };
                (one(KEPT), one(RING))
            };
            assert!(kept == ring, "{name}: the pass from {first} differs");
            compared += 1;
            // the blocks the ring gave back are written over before its next pass
            engine
                .step_from(device, &arena, REUSER, 0, &reuser, 64, Pick::Nothing)
                .expect("the reuser's pass");
            first += width;
            pass += 1;
        }
        for (step, &token) in decodes.iter().enumerate() {
            let at = tokens.len() + step;
            let mut one = |seat: usize| {
                bits(
                    &engine
                        .step_from(device, &arena, seat, at, &[token], 1, Pick::Logits)
                        .expect("a decode step")
                        .rows,
                )
            };
            let (kept, ring) = (one(KEPT), one(RING));
            assert!(kept == ring, "{name}: the decode step at {at} differs");
            compared += 1;
        }
        let dropped: Vec<usize> = (0..3)
            .map(|lane| engine.seats().lane_origin(RING, lane))
            .collect();
        assert!(
            dropped.iter().any(|origin| *origin > 0),
            "{name}: the ring seat's rings dropped nothing"
        );
        assert!(
            (0..3).all(|lane| engine.seats().lane_origin(KEPT, lane) == 0),
            "{name}: the kept seat dropped a head"
        );
        println!(
            "{name}: {compared} rows of the ring seat (origins {dropped:?}) the kept seat's, bit for bit"
        );
    }
}

/// **The cut test's prompt before its cut chunk**: three passes, past E2B's 512-position window, so the cut chunk's
/// sliding rings wrap over positions the seat held.
const CUT_PREFIX: usize = 3 * PASS;

/// **The decode rows of the other seat a cut test schedules**: one between every two segments, and after them.
const CUT_OTHER_DECODES: usize = 40;

/// **The cut seat's decode rows after its cut chunk.**
const CUT_SEAT_DECODES: usize = 3;

/// **A Gemma 4 prompt pass cut at its layers answers the uncut pass's bits** (ABI 80, ADR-0013 amendment of 2026-12-10 on
/// a prompt pass cut by its layers; the Apple GPU's twin of AMD's and NVIDIA's `a_prompt_pass_cut_at_its_layers_answers_
/// the_uncut_bits`): E2B, two seats of one ring pool (word 512). The cut seat's prompt of [`CUT_PREFIX`] tokens runs whole;
/// its next chunk, one pass of 512 rows past the sliding window (its rings wrap over positions the seat held), runs cut
/// every 1, 4 and 13 layers, the other seat stepping a decode row between every two segments (the same scratch, the same
/// kernels it runs alone). Then a cut given up by a word naming its seat after two segments is run again from its first
/// layer, and a call given up twice runs whole. Each road answers the uncut road's bits: the deciding row, the cut seat's
/// next [`CUT_SEAT_DECODES`] decode rows, and every decode row of the other seat beside the cut; a segment committed
/// nothing (the seat holds where it stood until the last), the layers from the prefill skip's run with the last segment,
/// and no cut is held after.
///
/// **Mutation.** Keep the residual rows in the scratch's own role (a decode row writes over them), skip the per-layer
/// inputs' or the norm's kept rows, commit the rings' marks at a cut segment, run the embedding again in a later segment,
/// or go on after a give-up from the layer it left: a row differs, and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_gemma4_prompt_pass_cut_at_its_layers_answers_the_uncut_bits() {
    prompt_pass_cut_answers_the_uncut_bits(false);
}

/// **[`a_gemma4_prompt_pass_cut_at_its_layers_answers_the_uncut_bits`] with a DFlash drafter following the passes**: a
/// synthetic drafter of E2B's width (`real_model_tests::synthetic_dflash_of`, taps at layers 3 to 19, past the skip's
/// layer too). A cut pass's segments capture their taps into the drafter's second capture (the attach's), which the last
/// segment hands to the drafter's follow while the other seat's decode rows capture into the stash between them; the
/// drafter's proposals after the chunk are the uncut road's.
///
/// **Mutation.** Capture a cut segment's taps into the scratch's own capture, or hand the follow the scratch's own at
/// the last segment: a proposal differs, and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_drafted_gemma4_prompt_pass_cut_at_its_layers_answers_the_uncut_bits() {
    prompt_pass_cut_answers_the_uncut_bits(true);
}

/// **A drafted prompt taken on the pipelined road gives its drafter the context one pass at a time gives it**
/// (2026-12-17): the follows go behind the passes, committed after each one and waited for only before the drafter's
/// buffers are touched again (`DflashDrive::dflash_follow_behind`), and the drafter's proposals after the prompt, the
/// context it holds (its length and its live keys and values, the prompt past the ring's 4,096 rows so the ring slides,
/// then a short tail of decode steps whose follows the stash plans) and the prompt's last row are the bits of the same
/// prompt stepped a pass a call.
///
/// **Mutation.** Forget a pipelined round's capture (`forget_contexts` for a prompt round), or let the next pass's
/// capture overwrite a follow's rows before it reads them: the context or a proposal differs, and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_drafted_gemma4_prompt_on_the_pipelined_road_follows_as_pass_by_pass() {
    use crate::hybrid::DflashDrive as _;
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    let hidden = image.hidden();
    let (drafter_shape, drafter_image) = crate::real_model_tests::synthetic_dflash_of(
        image.vocabulary(),
        crate::real_model_tests::SyntheticHead::Finite,
        hidden,
    );
    let length = 9 * PASS + 77;
    let tokens = prompt(95, length);
    let tail = prompt(101, 4)[1..].to_vec();
    let anchor = prompt(96, 2)[1];
    let window = (length + 64).next_multiple_of(crate::placement::METAL_BLOCK_POSITIONS as usize);
    assert!(
        length > crate::dspine::DFLASH_RING,
        "the prompt slides the ring"
    );
    let road = |pipelined: bool| {
        let (mut engine, weights) = load(device, image, 1, window);
        let arena = arena(&weights);
        engine
            .attach_dflash_image(
                device,
                crate::hybrid::DflashImage::Bytes(&drafter_image),
                &drafter_shape,
                tenta_execution_artifact::DFlashEncoding::Q8_0,
            )
            .expect("the drafter attached");
        let last = if pipelined {
            assert!(
                engine.prompt_pipelines(0, tokens.len()),
                "a drafted prompt would not take the pipelined road"
            );
            prompt_from(
                &mut engine,
                device,
                &arena,
                0,
                0,
                &tokens,
                PASS,
                Pick::Logits,
            )
            .expect("the prompt in one call")
        } else {
            let pieces: Vec<&[u32]> = tokens.chunks(PASS).collect();
            let mut answers = None;
            for (index, piece) in pieces.iter().enumerate() {
                let pick = if index + 1 == pieces.len() {
                    Pick::Logits
                } else {
                    Pick::Nothing
                };
                answers = Some(
                    prompt_from(
                        &mut engine,
                        device,
                        &arena,
                        0,
                        index * PASS,
                        piece,
                        PASS,
                        pick,
                    )
                    .expect("a pass of the prompt"),
                );
            }
            answers.expect("a pass")
        };
        let held = engine
            .dflash_slot()
            .as_ref()
            .and_then(|state| state.held_at(0));
        let prompt_context = engine.dflash_context_of(device, 0);
        // a short tail of decode steps, their follows planned in the stash and run before the context is read
        for &token in &tail {
            engine
                .step(device, &arena, 0, &[token], Pick::Logits)
                .expect("a decode step");
        }
        let tail_context = engine.dflash_context_of(device, 0);
        let proposals = engine
            .dflash_draft(
                device,
                &arena,
                &[crate::hybrid::DflashRequest { seat: 0, anchor }],
                7,
            )
            .expect("the drafter's proposals");
        (
            bits(&last.rows),
            held,
            proposals,
            prompt_context,
            tail_context,
        )
    };
    let (step_rows, step_held, step_proposals, step_prompt, step_tail) = road(false);
    let (piped_rows, piped_held, piped_proposals, piped_prompt, piped_tail) = road(true);
    assert!(
        step_prompt.is_some() && step_tail.is_some(),
        "the context is not held"
    );
    assert!(
        piped_prompt == step_prompt,
        "the keys and values after the prompt differ"
    );
    assert!(
        piped_tail == step_tail,
        "the keys and values after the decode tail differ"
    );
    assert_eq!(
        step_held,
        Some(length),
        "pass by pass, the context stops short"
    );
    assert_eq!(piped_held, step_held, "the pipelined road's context");
    assert!(piped_rows == step_rows, "the prompt's last row differs");
    assert!(
        !step_proposals[0].is_empty(),
        "the drafter proposes nothing"
    );
    assert_eq!(
        piped_proposals, step_proposals,
        "the drafter's proposals differ"
    );
}

/// **A drafted prompt's follows skip the rows no draft reads and leave the drafter as it was** (ABI 48, the shared
/// `tenta_pool_runtime::draft_contexts::unread_rows`): with the prompt's end noted, the rows below the ring's window at
/// that end are neither projected nor appended, on the pipelined road and pass by pass, and the context the drafter
/// holds after the prompt (its length and its live keys and values) and after a short decode tail, the prompt's last
/// row and the drafter's proposals are the bits of the same prompt with no end noted, whose follows write every row.
///
/// **Mutation.** Mark a row unread one ring too late (`unread_rows` over `prompt_end + ring`), or let a skip break a
/// tile's rows (`follow_skip` without its whole tiles): the live keys and values or a proposal differ, and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_drafted_gemma4_prompts_unread_rows_are_skipped_bit_for_bit() {
    use crate::hybrid::DflashDrive as _;
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    let hidden = image.hidden();
    let (drafter_shape, drafter_image) = crate::real_model_tests::synthetic_dflash_of(
        image.vocabulary(),
        crate::real_model_tests::SyntheticHead::Finite,
        hidden,
    );
    let length = 13 * PASS + 77;
    let tokens = prompt(97, length);
    let tail = prompt(103, 4)[1..].to_vec();
    let anchor = prompt(98, 2)[1];
    let window = (length + 64).next_multiple_of(crate::placement::METAL_BLOCK_POSITIONS as usize);
    assert!(
        length > crate::dspine::DFLASH_RING + 2 * PASS,
        "the prompt leaves rows below the ring's window"
    );
    let road = |pipelined: bool, noted: bool| {
        let (mut engine, weights) = load(device, image, 1, window);
        let arena = arena(&weights);
        engine
            .attach_dflash_image(
                device,
                crate::hybrid::DflashImage::Bytes(&drafter_image),
                &drafter_shape,
                tenta_execution_artifact::DFlashEncoding::Q8_0,
            )
            .expect("the drafter attached");
        let end = noted.then_some(length);
        let last = if pipelined {
            engine.note_prompt_end(0, end);
            prompt_from(
                &mut engine,
                device,
                &arena,
                0,
                0,
                &tokens,
                PASS,
                Pick::Logits,
            )
            .expect("the prompt in one call")
        } else {
            let pieces: Vec<&[u32]> = tokens.chunks(PASS).collect();
            let mut answers = None;
            for (index, piece) in pieces.iter().enumerate() {
                let pick = if index + 1 == pieces.len() {
                    Pick::Logits
                } else {
                    Pick::Nothing
                };
                engine.note_prompt_end(0, end);
                answers = Some(
                    prompt_from(
                        &mut engine,
                        device,
                        &arena,
                        0,
                        index * PASS,
                        piece,
                        PASS,
                        pick,
                    )
                    .expect("a pass of the prompt"),
                );
            }
            answers.expect("a pass")
        };
        let held = engine
            .dflash_slot()
            .as_ref()
            .and_then(|state| state.held_at(0));
        let prompt_context = engine.dflash_context_of(device, 0);
        for &token in &tail {
            engine
                .step(device, &arena, 0, &[token], Pick::Logits)
                .expect("a decode step");
        }
        let tail_context = engine.dflash_context_of(device, 0);
        let proposals = engine
            .dflash_draft(
                device,
                &arena,
                &[crate::hybrid::DflashRequest { seat: 0, anchor }],
                7,
            )
            .expect("the drafter's proposals");
        let skipped = engine
            .dflash_slot()
            .as_ref()
            .map_or(0, |state| state.skipped);
        (
            (
                bits(&last.rows),
                held,
                proposals,
                prompt_context,
                tail_context,
            ),
            skipped,
        )
    };
    let (whole, whole_skipped) = road(true, false);
    assert_eq!(whole_skipped, 0, "a prompt with no end noted skipped rows");
    assert!(
        whole.3.is_some() && whole.4.is_some(),
        "the context is not held"
    );
    assert_eq!(whole.1, Some(length), "the context stops short");
    assert!(!whole.2[0].is_empty(), "the drafter proposes nothing");
    for pipelined in [true, false] {
        let (skipping, skipped) = road(pipelined, true);
        assert!(
            skipping.3 == whole.3,
            "the keys and values after the prompt differ (pipelined {pipelined})"
        );
        assert!(
            skipping.4 == whole.4,
            "the keys and values after the decode tail differ (pipelined {pipelined})"
        );
        assert_eq!(
            skipping.1, whole.1,
            "the context's length (pipelined {pipelined})"
        );
        assert!(
            skipping.0 == whole.0,
            "the prompt's last row differs (pipelined {pipelined})"
        );
        assert_eq!(
            skipping.2, whole.2,
            "the drafter's proposals differ (pipelined {pipelined})"
        );
        let bound = length - crate::dspine::DFLASH_RING;
        assert!(
            skipped > 0 && skipped <= bound,
            "{skipped} rows skipped of the {bound} below the window (pipelined {pipelined})"
        );
    }
}

/// **A seat let go by the idle rule and restarted in place from position zero is fed again** (the review of 9869e6691,
/// its second High): its feed note starts over with its run from zero, so the restarted prompt's second pass captures,
/// the context reaches the prompt's end and the drafter drafts for it.
///
/// **Mutation.** Keep the expired idle count over a run from zero (`dflash_note_pass`): the second pass captures
/// nothing, the context is dropped, and the draft is refused.
#[test]
#[ignore = "opens the Metal device"]
fn a_drafted_seat_let_go_and_restarted_in_place_is_fed_again() {
    use crate::hybrid::DflashDrive as _;
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    let hidden = image.hidden();
    let (drafter_shape, drafter_image) = crate::real_model_tests::synthetic_dflash_of(
        image.vocabulary(),
        crate::real_model_tests::SyntheticHead::Finite,
        hidden,
    );
    let idle = tenta_pool_runtime::draft_contexts::DRAFTER_IDLE_PASSES as usize;
    let length = PASS + 40;
    let window =
        (length + idle + 64).next_multiple_of(crate::placement::METAL_BLOCK_POSITIONS as usize);
    let (mut engine, weights) = load(device, image, 1, window);
    let arena = arena(&weights);
    engine
        .attach_dflash_image(
            device,
            crate::hybrid::DflashImage::Bytes(&drafter_image),
            &drafter_shape,
            tenta_execution_artifact::DFlashEncoding::Q8_0,
        )
        .expect("the drafter attached");
    let held = |engine: &DenseEngine| {
        engine
            .dflash_slot()
            .as_ref()
            .and_then(|state| state.held_at(0))
    };
    // the prompt pass by pass, then decode steps that ask no draft until the seat is let go
    let prompt_pass_by_pass = |engine: &mut DenseEngine, tokens: &[u32]| {
        let pieces: Vec<&[u32]> = tokens.chunks(PASS).collect();
        for (index, piece) in pieces.iter().enumerate() {
            let pick = if index + 1 == pieces.len() {
                Pick::Logits
            } else {
                Pick::Nothing
            };
            prompt_from(engine, device, &arena, 0, index * PASS, piece, PASS, pick)
                .expect("a pass of the prompt");
        }
    };
    prompt_pass_by_pass(&mut engine, &prompt(97, length));
    assert_eq!(held(&engine), Some(length), "the first prompt's context");
    for token in prompt(98, idle + 1) {
        engine
            .step(device, &arena, 0, &[token], Pick::Logits)
            .expect("a decode step");
    }
    assert_eq!(
        held(&engine),
        None,
        "a seat held plain its idle passes is let go"
    );
    assert!(engine.dflash_went_idle(0), "the idle rule is not named");
    // the same seat restarted in place from position zero
    let restart = prompt(99, length);
    prompt_pass_by_pass(&mut engine, &restart);
    assert_eq!(
        held(&engine),
        Some(length),
        "the restarted prompt's context"
    );
    assert!(!engine.dflash_went_idle(0), "a fed seat reads as idle");
    // a context lost any other way is no idle seat's
    if let Some(state) = engine.dflash_slot_mut() {
        state.forget(0);
    }
    assert!(!engine.dflash_went_idle(0), "a lost context reads as idle");
    prompt_pass_by_pass(&mut engine, &restart);
    let proposals = engine
        .dflash_draft(
            device,
            &arena,
            &[crate::hybrid::DflashRequest {
                seat: 0,
                anchor: prompt(100, 2)[1],
            }],
            7,
        )
        .expect("the restarted seat drafts");
    assert!(
        !proposals[0].is_empty(),
        "the restarted seat proposes nothing"
    );
}

/// **A seat the host's gate let go goes at the next pass** (ABI 86's `let_go_drafting`): after its prompt the seat holds
/// its context; the word changes nothing at once (no follow or pass in flight is waited for), and the first decode step
/// after it lets the context go, where the idle rule waited `DRAFTER_IDLE_PASSES` fed steps. Its next request, a run
/// from position zero, is fed again and drafts.
///
/// **Mutation.** Make `dflash_let_go` note nothing: the context is still held after the step and the test fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_seat_the_gate_let_go_goes_at_the_next_pass() {
    use crate::hybrid::DflashDrive as _;
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    let hidden = image.hidden();
    let (drafter_shape, drafter_image) = crate::real_model_tests::synthetic_dflash_of(
        image.vocabulary(),
        crate::real_model_tests::SyntheticHead::Finite,
        hidden,
    );
    let length = PASS + 40;
    let window = (length + 64).next_multiple_of(crate::placement::METAL_BLOCK_POSITIONS as usize);
    let (mut engine, weights) = load(device, image, 1, window);
    let arena = arena(&weights);
    engine
        .attach_dflash_image(
            device,
            crate::hybrid::DflashImage::Bytes(&drafter_image),
            &drafter_shape,
            tenta_execution_artifact::DFlashEncoding::Q8_0,
        )
        .expect("the drafter attached");
    let held = |engine: &DenseEngine| {
        engine
            .dflash_slot()
            .as_ref()
            .and_then(|state| state.held_at(0))
    };
    let prompt_pass_by_pass = |engine: &mut DenseEngine, tokens: &[u32]| {
        let pieces: Vec<&[u32]> = tokens.chunks(PASS).collect();
        for (index, piece) in pieces.iter().enumerate() {
            let pick = if index + 1 == pieces.len() {
                Pick::Logits
            } else {
                Pick::Nothing
            };
            prompt_from(engine, device, &arena, 0, index * PASS, piece, PASS, pick)
                .expect("a pass of the prompt");
        }
    };
    prompt_pass_by_pass(&mut engine, &prompt(97, length));
    assert_eq!(held(&engine), Some(length), "the prompt's context");
    engine.let_go_drafting(0);
    assert_eq!(
        held(&engine),
        Some(length),
        "the word let the context go before a pass carried the seat"
    );
    engine
        .step(device, &arena, 0, &[prompt(98, 1)[0]], Pick::Logits)
        .expect("a decode step");
    assert_eq!(
        held(&engine),
        None,
        "a seat the gate let go is still held after the next pass"
    );
    // its next request from position zero is fed again
    prompt_pass_by_pass(&mut engine, &prompt(99, length));
    assert_eq!(held(&engine), Some(length), "the next request's context");
    let proposals = engine
        .dflash_draft(
            device,
            &arena,
            &[crate::hybrid::DflashRequest {
                seat: 0,
                anchor: prompt(100, 2)[1],
            }],
            7,
        )
        .expect("the seat drafts again");
    assert!(!proposals[0].is_empty(), "the seat proposes nothing");
}

/// **A seat the gate let go is drafted no more** (ABI 86's `let_go_drafting`, the review of AMD's adoption, its High):
/// with two seats drafting on Gemma 4 12B, a draft made ahead for the seat is dropped at the word; a pass of both seats'
/// requests answers it no proposal and the other seat exactly what a pass of its own request answers; its own ask answers
/// no proposal and notes no ask, so the next pass that carries it lets its context go; the other seat's next ask drafts
/// nothing ahead for it; and its next request, a run from position zero, is drafted again.
///
/// **Mutation.** Drop the let-go check from `dflash_draft` (the pass of both requests drafts it) or from
/// `dflash_draft_one` (its ask drafts it and keeps its context fed): the test fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_seat_the_gate_let_go_is_drafted_no_more() {
    use crate::hybrid::DflashDrive as _;
    use crate::hybrid::DflashRequest;
    const SEATS: usize = 2;
    const GONE: usize = 1;
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    let hidden = image.hidden();
    let (drafter_shape, drafter_image) = crate::real_model_tests::synthetic_dflash_of(
        image.vocabulary(),
        crate::real_model_tests::SyntheticHead::Finite,
        hidden,
    );
    let length = PASS + 40;
    let window = (length + 64).next_multiple_of(crate::placement::METAL_BLOCK_POSITIONS as usize);
    let (mut engine, weights) = load(device, image, SEATS, window);
    let arena = arena(&weights);
    engine
        .attach_dflash_image(
            device,
            crate::hybrid::DflashImage::Bytes(&drafter_image),
            &drafter_shape,
            tenta_execution_artifact::DFlashEncoding::Q8_0,
        )
        .expect("the drafter attached");
    let state = |engine: &DenseEngine| -> (Option<usize>, bool) {
        engine
            .dflash_slot()
            .as_ref()
            .map_or((None, false), |state| {
                (state.held_at(GONE), state.has_prefetched(GONE))
            })
    };
    let prompt_of = |engine: &mut DenseEngine, seat: usize, tokens: &[u32]| {
        let pieces: Vec<&[u32]> = tokens.chunks(PASS).collect();
        for (index, piece) in pieces.iter().enumerate() {
            let pick = if index + 1 == pieces.len() {
                Pick::Logits
            } else {
                Pick::Nothing
            };
            prompt_from(
                engine,
                device,
                &arena,
                seat,
                index * PASS,
                piece,
                PASS,
                pick,
            )
            .expect("a pass of the prompt");
        }
    };
    for seat in 0..SEATS {
        prompt_of(&mut engine, seat, &prompt(97 + seat as u32, length));
    }
    let mut position = length;
    let step_both = |engine: &mut DenseEngine, position: &mut usize, salt: u32| {
        let steps: Vec<(usize, usize, u32)> = (0..SEATS)
            .map(|seat| (seat, *position, prompt(salt + seat as u32, 1)[0]))
            .collect();
        engine
            .step_batch(device, &arena, &steps, PASS, &[Pick::Logits; SEATS])
            .expect("a step of both seats");
        *position += 1;
    };
    // both seats draft, then the other seat's ask drafts ahead for the seat let go
    step_both(&mut engine, &mut position, 200);
    for seat in [GONE, 0] {
        let anchor = prompt(300 + seat as u32, 1)[0];
        engine
            .dflash_draft_one(device, &arena, seat, anchor, 7)
            .expect("a draft");
    }
    step_both(&mut engine, &mut position, 210);
    let anchor = prompt(310, 1)[0];
    engine
        .dflash_draft_one(device, &arena, 0, anchor, 7)
        .expect("a draft");
    assert!(
        state(&engine).1,
        "no draft was made ahead for the seat, so this says nothing"
    );
    engine.let_go_drafting(GONE);
    assert_eq!(
        state(&engine),
        (Some(position), false),
        "the draft made ahead survived the word"
    );
    // a pass of both seats' requests drafts the other alone
    let requests = [
        DflashRequest { seat: 0, anchor },
        DflashRequest { seat: GONE, anchor },
    ];
    let both = engine
        .dflash_draft(device, &arena, &requests, 7)
        .expect("a pass of both requests");
    let alone = engine
        .dflash_draft(device, &arena, &requests[..1], 7)
        .expect("a pass of one request");
    assert!(
        both[1].is_empty(),
        "the seat let go was drafted beside another"
    );
    assert!(!alone[0].is_empty(), "the other seat proposes nothing");
    assert_eq!(both[0], alone[0], "the other seat's proposals moved");
    // its own ask drafts nothing and asks nothing: the next pass lets its context go
    let own = engine
        .dflash_draft_one(device, &arena, GONE, anchor, 7)
        .expect("an ask of the seat let go");
    assert!(own.is_empty(), "the seat let go was drafted at its own ask");
    step_both(&mut engine, &mut position, 220);
    assert_eq!(
        state(&engine),
        (None, false),
        "the seat let go kept its context past the next pass"
    );
    engine
        .dflash_draft_one(device, &arena, 0, prompt(320, 1)[0], 7)
        .expect("a draft");
    assert!(
        !state(&engine).1,
        "a draft was made ahead for the seat let go"
    );
    // its next request from position zero is drafted again
    prompt_of(&mut engine, GONE, &prompt(400, length));
    let again = engine
        .dflash_draft_one(device, &arena, GONE, prompt(401, 1)[0], 7)
        .expect("the next request's draft");
    assert!(!again.is_empty(), "the next request proposes nothing");
}

/// **Seats whose tokens are drawn draft in one pass**, as greedy ones do: behind a step whose rows are drawn on the device,
/// the first seat's ask drafts for the second too, behind the token its draw named, and what the second is answered at its
/// own ask is what a pass of its request alone proposes, token for token. One seat greedy beside a drawn one is the same.
///
/// **Mutation.** Let `PassAnswers::token` name no token for a drawn row: no draft is made ahead, and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn seats_whose_tokens_are_drawn_draft_in_one_pass() {
    use crate::hybrid::DflashDrive as _;
    use tenta_device::plugin::repr::SamplingParamsRepr;
    const SEATS: usize = 2;
    const OTHER: usize = 1;
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    let hidden = image.hidden();
    let (drafter_shape, drafter_image) = crate::real_model_tests::synthetic_dflash_of(
        image.vocabulary(),
        crate::real_model_tests::SyntheticHead::Finite,
        hidden,
    );
    let length = 26;
    let window =
        (length + 64_usize).next_multiple_of(crate::placement::METAL_BLOCK_POSITIONS as usize);
    let (mut engine, weights) = load(device, image, SEATS, window);
    let arena = arena(&weights);
    engine
        .attach_dflash_image(
            device,
            crate::hybrid::DflashImage::Bytes(&drafter_image),
            &drafter_shape,
            tenta_execution_artifact::DFlashEncoding::Q8_0,
        )
        .expect("the drafter attached");
    let drawn = |seat: usize, position: usize| {
        Pick::Sampled(SamplingParamsRepr {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            soft_cap: 0.0,
            seed: 7 + seat as u64,
            position: position as u64,
        })
    };
    for seat in 0..SEATS {
        prompt_from(
            &mut engine,
            device,
            &arena,
            seat,
            0,
            &prompt(97 + seat as u32, length),
            PASS,
            Pick::Logits,
        )
        .expect("the prompt");
        engine
            .dflash_draft_one(device, &arena, seat, prompt(300 + seat as u32, 1)[0], 7)
            .expect("a draft");
    }
    for (round, first_is_drawn) in [true, false].into_iter().enumerate() {
        let position = length + round;
        let steps: Vec<(usize, usize, u32)> = (0..SEATS)
            .map(|seat| (seat, position, prompt(200 + seat as u32, 1)[0]))
            .collect();
        let first = if first_is_drawn {
            drawn(0, position)
        } else {
            Pick::Greedy
        };
        let answers = engine
            .step_batch(
                device,
                &arena,
                &steps,
                PASS,
                &[first, drawn(OTHER, position)],
            )
            .expect("a step of both seats");
        let token = |row: usize| answers.token(row).expect("a row with a number");
        let own = answers
            .samples
            .last()
            .expect("the second seat's draw")
            .token;
        assert_eq!(token(OTHER), own, "the second seat's token is not its draw");
        engine
            .dflash_draft_one(device, &arena, 0, token(0), 7)
            .expect("the first seat's draft");
        let ahead = engine
            .dflash_slot()
            .as_ref()
            .is_some_and(|state| state.has_prefetched(OTHER));
        assert!(
            ahead,
            "no draft was made ahead for a seat whose token was drawn (round {round})"
        );
        let asked = engine
            .dflash_draft_one(device, &arena, OTHER, own, 7)
            .expect("the second seat's draft");
        let request = crate::hybrid::DflashRequest {
            seat: OTHER,
            anchor: own,
        };
        let alone = engine
            .dflash_draft(device, &arena, &[request], 7)
            .expect("a pass of its request alone");
        assert!(!asked.is_empty(), "the second seat proposes nothing");
        assert_eq!(asked, alone[0], "the draft made ahead is another");
    }
}

/// **A seat whose last step the host discards drafts on from where it was cut** (2026-12-26): two seats step together, a
/// step more runs, and one seat is cut back over it, as the host cuts a chained step when the seat beside it ends. The
/// seat's drafter context stands where the seat stands, its next draft and the context after its next step are bit for
/// bit those of a seat that never took the discarded step, and the seat that kept the step drafts on.
///
/// **Mutation.** Cut the cache alone (drop `dflash_hold_at_most` from `DenseEngine::truncate`): the context stands a
/// position past the seat, its draft is refused, and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_seat_cut_back_over_a_discarded_step_drafts_on() {
    use crate::hybrid::DflashDrive as _;
    const SEATS: usize = 2;
    const CUT: usize = 1;
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    let hidden = image.hidden();
    let (drafter_shape, drafter_image) = crate::real_model_tests::synthetic_dflash_of(
        image.vocabulary(),
        crate::real_model_tests::SyntheticHead::Finite,
        hidden,
    );
    let length = 26;
    let window =
        (length + 64_usize).next_multiple_of(crate::placement::METAL_BLOCK_POSITIONS as usize);
    let run = |discarded: bool| {
        let (mut engine, weights) = load(device, image, SEATS, window);
        let arena = arena(&weights);
        engine
            .attach_dflash_image(
                device,
                crate::hybrid::DflashImage::Bytes(&drafter_image),
                &drafter_shape,
                tenta_execution_artifact::DFlashEncoding::Q8_0,
            )
            .expect("the drafter attached");
        for seat in 0..SEATS {
            prompt_from(
                &mut engine,
                device,
                &arena,
                seat,
                0,
                &prompt(97 + seat as u32, length),
                PASS,
                Pick::Logits,
            )
            .expect("the prompt");
        }
        let step = |engine: &mut DenseEngine, position: usize, salt: u32| {
            let steps: Vec<(usize, usize, u32)> = (0..SEATS)
                .map(|seat| (seat, position, prompt(salt + seat as u32, 1)[0]))
                .collect();
            engine
                .step_batch(device, &arena, &steps, PASS, &[Pick::Logits; SEATS])
                .expect("a step of both seats");
        };
        step(&mut engine, length, 200);
        if discarded {
            step(&mut engine, length + 1, 210);
            engine
                .truncate(device, CUT, length + 1)
                .expect("the step given back");
        }
        let held = engine
            .dflash_slot()
            .as_ref()
            .and_then(|state| state.held_at(CUT));
        assert_eq!(
            (held, engine.seats().held(CUT)),
            (Some(length + 1), length + 1),
            "the drafter's context and the seat stand apart (a step discarded: {discarded})"
        );
        let first = engine
            .dflash_draft_one(device, &arena, CUT, prompt(300, 1)[0], 7)
            .expect("the seat's draft");
        assert!(!first.is_empty(), "the seat proposes nothing");
        engine
            .step_batch(
                device,
                &arena,
                &[(CUT, length + 1, prompt(300, 1)[0])],
                PASS,
                &[Pick::Logits],
            )
            .expect("the seat's next step");
        let context = engine.dflash_context_of(device, CUT);
        assert!(context.is_some(), "the seat holds no context");
        if discarded {
            let other = engine
                .dflash_draft_one(device, &arena, 0, prompt(310, 1)[0], 7)
                .expect("the other seat's draft");
            assert!(
                !other.is_empty(),
                "the seat that kept the step proposes nothing"
            );
        }
        (first, context)
    };
    let (never, cut) = (run(false), run(true));
    assert_eq!(cut.0, never.0, "the draft behind a discarded step moved");
    assert!(
        cut.1 == never.1,
        "the context behind a discarded step moved"
    );
}

fn prompt_pass_cut_answers_the_uncut_bits(drafted: bool) {
    use crate::hybrid::DflashDrive as _;
    const CUT: usize = 0;
    const OTHER: usize = 1;
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    let hidden = image.hidden();
    let drafter = drafted.then(|| {
        crate::real_model_tests::synthetic_dflash_of(
            image.vocabulary(),
            crate::real_model_tests::SyntheticHead::Finite,
            hidden,
        )
    });
    let window = (CUT_PREFIX + PASS + CUT_SEAT_DECODES + 1)
        .next_multiple_of(crate::placement::METAL_BLOCK_POSITIONS as usize);
    let tokens = prompt(91, CUT_PREFIX + PASS);
    let (prefix, chunk) = tokens.split_at(CUT_PREFIX);
    let other_prompt = prompt(92, 300);
    let other_tokens = prompt(93, CUT_OTHER_DECODES + 1)[1..].to_vec();
    let seat_tokens = prompt(94, CUT_SEAT_DECODES + 1)[1..].to_vec();
    let shape = crate::placement::shape_repr(&image.metadata.shape);
    let fresh = || {
        let (mut engine, weights) = load(device, image, 2, window);
        engine
            .set_ring_word(PASS)
            .expect("rings cut for a word of 512");
        engine
            .cut_pass_scratch(device, &shape, PASS as u64)
            .expect("the pass scratch and the cut's spares");
        if let Some((drafter_shape, drafter_image)) = &drafter {
            engine
                .attach_dflash_image(
                    device,
                    crate::hybrid::DflashImage::Bytes(drafter_image),
                    drafter_shape,
                    tenta_execution_artifact::DFlashEncoding::Q8_0,
                )
                .expect("the drafter attached");
        }
        (engine, weights)
    };
    // the drafter's proposals for the cut seat after its chunk (none without a drafter)
    let proposals = |engine: &mut DenseEngine, arena: &ArenaView<'_>| -> Vec<Vec<u32>> {
        if drafter.is_none() {
            return Vec::new();
        }
        let request = crate::hybrid::DflashRequest {
            seat: CUT,
            anchor: seat_tokens[0],
        };
        engine
            .dflash_draft(device, arena, &[request], 7)
            .expect("the drafter's proposals")
    };
    // the other seat's prompt, and its decode row of `token` at its next position
    let other_begins = |engine: &mut DenseEngine, arena: &ArenaView<'_>| {
        engine
            .step_from(device, arena, OTHER, 0, &other_prompt, PASS, Pick::Nothing)
            .expect("the other seat's prompt");
    };
    let other_decode = |engine: &mut DenseEngine, arena: &ArenaView<'_>, token: u32| {
        bits(
            &engine
                .step(device, arena, OTHER, &[token], Pick::Logits)
                .expect("the other seat's decode row")
                .rows,
        )
    };
    let seat_decodes = |engine: &mut DenseEngine, arena: &ArenaView<'_>| -> Vec<Vec<u32>> {
        seat_tokens
            .iter()
            .map(|token| {
                bits(
                    &engine
                        .step(device, arena, CUT, &[*token], Pick::Logits)
                        .expect("the cut seat's decode row")
                        .rows,
                )
            })
            .collect()
    };

    // **the uncut road**: the chunk whole, the other seat's decode rows one after another
    let (deciding, drafts, decoded, others) = {
        let (mut engine, weights) = fresh();
        let arena = arena(&weights);
        engine
            .step_from(device, &arena, CUT, 0, prefix, PASS, Pick::Nothing)
            .expect("the cut seat's prompt");
        other_begins(&mut engine, &arena);
        let deciding = bits(
            &engine
                .step_from(device, &arena, CUT, CUT_PREFIX, chunk, PASS, Pick::Logits)
                .expect("the chunk whole")
                .rows,
        );
        let drafts = proposals(&mut engine, &arena);
        let others: Vec<Vec<u32>> = other_tokens
            .iter()
            .map(|token| other_decode(&mut engine, &arena, *token))
            .collect();
        (deciding, drafts, seat_decodes(&mut engine, &arena), others)
    };
    assert!(
        drafted == !drafts.is_empty() && drafts.iter().all(|draft| !draft.is_empty()),
        "the uncut road's drafter proposed: {drafts:?}"
    );

    // **the cut roads**: every `layers` layers, a decode row of the other seat between every two segments; `gives_up`
    // segments before a word naming the seat gives the cut up (`None`: never), and how many times
    let roads: [(usize, Option<usize>, usize); 5] = [
        (1, None, 0),
        (4, None, 0),
        (13, None, 0),
        (4, Some(2), 1),
        (4, Some(2), 2),
    ];
    for (layers, gives_up, times) in roads {
        let name = format!("cut every {layers} layers, given up {times} times");
        let (mut engine, weights) = fresh();
        let arena = arena(&weights);
        engine
            .step_from(device, &arena, CUT, 0, prefix, PASS, Pick::Nothing)
            .expect("the cut seat's prompt");
        other_begins(&mut engine, &arena);
        engine.set_cut_segment_layers(Some(layers));
        let mut other_rows = 0_usize;
        let mut given = 0_usize;
        let mut segments_since = 0_usize;
        let ran_before = engine.cut_segments_run();
        let row = loop {
            engine.set_prompt_cut(Some(std::time::Duration::from_millis(1)));
            let answer =
                engine.step_from(device, &arena, CUT, CUT_PREFIX, chunk, PASS, Pick::Logits);
            engine.set_prompt_cut(None);
            match answer {
                Ok(answers) => break bits(&answers.rows),
                Err(AppleRefusal::PromptPassCut) => {
                    assert_eq!(
                        engine.seats().held(CUT),
                        CUT_PREFIX,
                        "{name}: a cut segment committed nothing"
                    );
                    assert!(engine.holds_a_cut(), "{name}: a cut segment holds its cut");
                    segments_since += 1;
                    if gives_up.is_some_and(|after| segments_since == after) && given < times {
                        // a word naming the seat gives the cut up: the call runs again from its first layer
                        engine.drop_cut_of(CUT);
                        assert!(!engine.holds_a_cut(), "{name}: the word gave the cut up");
                        given += 1;
                        segments_since = 0;
                    }
                    let token = other_tokens[other_rows];
                    let got = other_decode(&mut engine, &arena, token);
                    assert!(
                        got == others[other_rows],
                        "{name}: the other seat's decode row {other_rows} beside the cut differs"
                    );
                    other_rows += 1;
                }
                Err(refusal) => panic!("{name}: the cut chunk refused: {refusal}"),
            }
        };
        let segments = engine.cut_segments_run() - ran_before;
        assert!(
            !engine.holds_a_cut(),
            "{name}: no cut is held after the last segment"
        );
        assert!(
            row == deciding,
            "{name}: the deciding row differs from the uncut pass's"
        );
        assert!(
            proposals(&mut engine, &arena) == drafts,
            "{name}: the drafter's proposals after the cut chunk differ"
        );
        if times >= 2 {
            // a call given up twice runs whole
            assert_eq!(segments, 2 * 2, "{name}: the call given up twice ran whole");
        } else {
            assert!(segments > 1, "{name}: the chunk was cut");
        }
        // the rest of the other seat's rows, then the cut seat's decode rows
        for (at, token) in other_tokens.iter().enumerate().skip(other_rows) {
            assert!(
                other_decode(&mut engine, &arena, *token) == others[at],
                "{name}: the other seat's decode row {at} after the cut differs"
            );
        }
        assert!(
            seat_decodes(&mut engine, &arena) == decoded,
            "{name}: the cut seat's decode rows differ"
        );
        println!(
            "{name}{}: {segments} segments, {other_rows} decode rows of the other seat between them, the uncut bits",
            if drafted { ", drafted" } else { "" }
        );
    }
}

/// **The golden digests of E2B on this device class**: a prompt of 32 tokens and 24 greedy decode steps, every row
/// finite and no two alike, each row's FNV-1a digest of its bits against
/// `evidence/TF-P02-104/gemma4-e2b-digests-apple-<class>.txt` with every decode row in the batch's tile
/// (`--decode-precision exact`) and `gemma4-e2b-lone-row-digests-apple-<class>.txt` with a lone decode row in its own
/// order (the default since 2026-12-05), the class the open-time probe answered
/// (`capability::opened_device_class`). Where the file is absent the digests are printed and the test fails by name:
/// the file is frozen from those lines (bits are equal within a device class, not across).
///
/// **Mutation.** Any change to the walk's bits (a norm's order, a product's kernel, the head's rows) moves a digest.
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_e2b_answers_its_device_classs_golden_digests() {
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    let class = crate::capability::opened_device_class().expect("a device with matrix units");
    // the batch's tile for every row (`--decode-precision exact`), then a lone decode row's own order (the default since
    // the owner's exception of 2026-12-05), each against its own file
    for (lone, name) in [
        (false, "gemma4-e2b-digests"),
        (true, "gemma4-e2b-lone-row-digests"),
    ] {
        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../../../evidence/TF-P02-104/{name}-apple-{class}.txt"
        ));
        golden_digests(device, image, ("gemma4-e2b", lone), class, &file);
    }
}

/// [`gemma4_e2b_answers_its_device_classs_golden_digests`] on the 12B, against `gemma4-12b-digests-apple-<class>.txt`
/// and `gemma4-12b-lone-row-digests-apple-<class>.txt`.
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_12b_answers_its_device_classs_golden_digests() {
    let Some(image) = Image::g12b() else { return };
    let Opened { device, .. } = &open!();
    let class = crate::capability::opened_device_class().expect("a device with matrix units");
    for (lone, name) in [
        (false, "gemma4-12b-digests"),
        (true, "gemma4-12b-lone-row-digests"),
    ] {
        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../../../evidence/TF-P02-104/{name}-apple-{class}.txt"
        ));
        golden_digests(device, image, ("gemma4-12b", lone), class, &file);
    }
}

/// [`gemma4_e2b_answers_its_device_classs_golden_digests`] on the 31B, against `gemma4-31b-digests-apple-<class>.txt`
/// and `gemma4-31b-lone-row-digests-apple-<class>.txt`.
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_31b_answers_its_device_classs_golden_digests() {
    let Some(image) = Image::g31b() else { return };
    let Opened { device, .. } = &open!();
    let class = crate::capability::opened_device_class().expect("a device with matrix units");
    for (lone, name) in [
        (false, "gemma4-31b-digests"),
        (true, "gemma4-31b-lone-row-digests"),
    ] {
        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../../../evidence/TF-P02-104/{name}-apple-{class}.txt"
        ));
        golden_digests(device, image, ("gemma4-31b", lone), class, &file);
    }
}

/// [`gemma4_e2b_answers_its_device_classs_golden_digests`] on the 31B's 4-bit MLX release (the door's goldens, S5),
/// against `gemma4-31b-4bit-digests-apple-<class>.txt` and `gemma4-31b-4bit-lone-row-digests-apple-<class>.txt`.
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_31b_4bit_release_answers_its_device_classs_golden_digests() {
    let Some(image) = Image::g31b_4bit() else {
        return;
    };
    release_golden_digests(&image, "4bit");
}

/// [`gemma4_31b_4bit_release_answers_its_device_classs_golden_digests`] on the 8-bit release (its own test: a process
/// that kept both releases' images could not place the 8-bit's device copy).
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_31b_8bit_release_answers_its_device_classs_golden_digests() {
    let Some(image) = Image::g31b_8bit() else {
        return;
    };
    release_golden_digests(&image, "8bit");
}

fn release_golden_digests(image: &Image, bits: &str) {
    let Opened { device, .. } = &open!();
    let class = crate::capability::opened_device_class().expect("a device with matrix units");
    for (lone, name) in [
        (false, format!("gemma4-31b-{bits}-digests")),
        (true, format!("gemma4-31b-{bits}-lone-row-digests")),
    ] {
        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../../../evidence/TF-P02-104/{name}-apple-{class}.txt"
        ));
        golden_digests(
            device,
            image,
            (&format!("gemma4-31b-{bits}"), lone),
            class,
            &file,
        );
    }
}

fn golden_digests(
    device: &MetalDevice,
    image: &Image,
    (label, lone): (&str, bool),
    class: &str,
    file: &std::path::Path,
) {
    let (mut engine, weights) = load(device, image, 1, SEAT_WINDOW);
    engine.set_lone_decode_row(lone);
    let arena = arena(&weights);
    let (rows, fed) = run(
        &mut engine,
        device,
        &arena,
        0,
        &prompt(51, 32),
        PASS,
        24,
        None,
    );
    let mut lines = Vec::new();
    for (step, row) in rows.iter().enumerate() {
        assert!(
            row.iter().all(|v| v.is_finite()),
            "row {step} is not finite"
        );
        let token = fed.get(step).map_or_else(|| "-".to_owned(), u32::to_string);
        lines.push(if step == 0 {
            format!("{label} prompt 32 pick {token} {:016x}", digest(row))
        } else {
            format!(
                "{label} decode {} pick {token} {:016x}",
                step - 1,
                digest(row)
            )
        });
    }
    let distinct: std::collections::HashSet<u64> = rows.iter().map(|row| digest(row)).collect();
    assert_eq!(distinct.len(), rows.len(), "two rows give the same digest");
    let text = lines.join("\n") + "\n";
    match std::fs::read_to_string(file) {
        Ok(golden) => assert_eq!(text, golden, "the digests differ from {}", file.display()),
        Err(_) => {
            println!("{text}");
            panic!(
                "no golden file for device class `{class}`: {} is absent; freeze it from the lines printed above",
                file.display()
            );
        }
    }
}

/// **What a Gemma 4 engine refuses by name, before any effect**: a cache in FP8 at the cut; the disk tier and its
/// stream window; a DFlash drafter; the Llama-family plan. A step after them answers the bits of the same step on an
/// engine that was never asked.
///
/// **Mutation.** Let the disk tier attach a store first: the step after answers other bits, and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_gemma4_engine_refuses_by_name_before_any_effect() {
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    assert!(matches!(
        DenseEngine::new(
            device,
            &image.metadata,
            &image.constants,
            0,
            plan(1, SEAT_WINDOW, CacheKind::Fp8),
            None,
        ),
        Err(AppleRefusal::PrecisionRefused(why)) if why == GEMMA4_FP8_CACHE_REFUSED
    ));
    let (mut engine, weights) = load(device, image, 2, SEAT_WINDOW);
    let arena = arena(&weights);
    let tokens = prompt(71, 7);
    let (want, _) = run(
        &mut engine,
        device,
        &arena,
        1,
        &tokens,
        PASS,
        1,
        Some(&[4_321]),
    );
    engine
        .step_from(device, &arena, 0, 0, &tokens, PASS, Pick::Nothing)
        .expect("the prompt");
    assert_eq!(engine.drafter_blocked(), None);
    assert!(matches!(
        engine.dense_plan(),
        Err(AppleRefusal::NotComputed(why)) if why == GEMMA4_LLAMA_ONLY_REFUSED
    ));
    let got = engine
        .step(device, &arena, 0, &[4_321], Pick::Logits)
        .expect("the step after the refusals")
        .rows;
    assert_eq!(bits(&got), bits(&want[1]), "the step after the refusals");
}

/// **A verify's rows are a step's, and its partial commit rewinds** (group 22, the n-gram speculation's word): on a seat
/// holding 500 positions, a verify of 32 rows (500 to 531, across the sliding window's 512, the most rows a verify takes)
/// answers every row bit for bit what 32 single steps of the same tokens answer, logits and greedy picks; a verify of 5
/// rows the same. A commit of 3 of the 5 rows leaves the seat at 503, and a step of another token there answers the bits
/// of a seat that stepped those 3 tokens and that token alone. A verify of two seats in one pass answers each seat's rows
/// of its verify alone.
///
/// **Mutation.** Leave the pool's held positions at a verify's end on a partial commit (`commit_verified` without its
/// truncation): the seat holds 532 where it must hold 500, and this fails (run). Answering each run's last row alone fails
/// the row count. A verify that takes the prompt walk for its 32 rows, or the single-row products, still answers these
/// bits on the M5 (both run): the step's road is kept for a verify as the Llama program keeps it, not because these rows
/// tell them apart.
#[test]
#[ignore = "opens the Metal device"]
fn a_gemma4_verify_answers_a_steps_rows_and_its_partial_commit_rewinds() {
    const HELD: usize = 500;
    const ROWS: usize = 32;
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    let (mut engine, weights) = load(device, image, SEATS, SEAT_WINDOW);
    let arena = arena(&weights);
    let vocabulary = image.vocabulary();
    let held = prompt(51, HELD);
    let drafted = prompt(52, ROWS + 1)[1..].to_vec();
    // the reference: one step a token, logits and greedy picks
    let steps = |engine: &mut DenseEngine, seat: usize, tokens: &[u32], pick: Pick| {
        engine
            .step_from(device, &arena, seat, 0, &held, PASS, Pick::Nothing)
            .expect("the prompt");
        tokens
            .iter()
            .map(|&token| {
                engine
                    .step(device, &arena, seat, &[token], pick)
                    .expect("a step")
            })
            .collect::<Vec<_>>()
    };
    let want_rows: Vec<Vec<u32>> = steps(&mut engine, 0, &drafted, Pick::Logits)
        .iter()
        .map(|answer| bits(&answer.rows))
        .collect();
    let want_picks: Vec<_> = steps(&mut engine, 0, &drafted, Pick::Greedy)
        .into_iter()
        .flat_map(|answer| answer.picks)
        .collect();
    for rows in [ROWS, 5] {
        engine
            .step_from(device, &arena, 0, 0, &held, PASS, Pick::Nothing)
            .expect("the prompt");
        let got = engine
            .verify_from(
                device,
                &arena,
                0,
                HELD,
                &drafted[..rows],
                &vec![Pick::Logits; rows],
            )
            .expect("the verify");
        assert_eq!(got.rows.len(), rows * vocabulary);
        for (row, want) in want_rows.iter().take(rows).enumerate() {
            assert_eq!(
                &bits(&got.rows[row * vocabulary..(row + 1) * vocabulary]),
                want,
                "row {row} of a verify of {rows}"
            );
        }
        engine.commit_verified(0, 0).expect("the commit of none");
        assert_eq!(engine.seats().held(0), HELD);
        let picked = engine
            .verify_from(
                device,
                &arena,
                0,
                HELD,
                &drafted[..rows],
                &vec![Pick::Greedy; rows],
            )
            .expect("the picked verify");
        assert_eq!(
            picked.picks,
            want_picks[..rows],
            "the picks of a verify of {rows}"
        );
        engine.commit_verified(0, rows).expect("the whole commit");
        assert_eq!(engine.seats().held(0), HELD + rows);
    }
    println!(
        "a verify of {ROWS} and of 5 rows from {HELD}: every row's logits and pick a step's bits"
    );

    // a partial commit: 3 of 5 kept, then another token at 503
    const OTHER: u32 = 4_321;
    engine
        .step_from(device, &arena, 0, 0, &held, PASS, Pick::Nothing)
        .expect("the prompt");
    engine
        .verify_from(device, &arena, 0, HELD, &drafted[..5], &[Pick::Logits; 5])
        .expect("the verify");
    engine.commit_verified(0, 3).expect("the partial commit");
    assert_eq!(engine.seats().held(0), HELD + 3);
    let after = engine
        .step(device, &arena, 0, &[OTHER], Pick::Logits)
        .expect("the step after the commit");
    let mut alone = drafted[..3].to_vec();
    alone.push(OTHER);
    let want = steps(&mut engine, 1, &alone, Pick::Logits);
    assert_eq!(
        bits(&after.rows),
        bits(&want[3].rows),
        "the step after a commit of 3 of 5"
    );
    println!(
        "a commit of 3 of 5 rows, then another token: the bits of a seat that stepped those tokens alone"
    );

    // two seats' verifies in one pass
    let others = prompt(53, 8)[1..].to_vec();
    let alone_of = |engine: &mut DenseEngine, seat: usize, tokens: &[u32]| {
        engine
            .step_from(device, &arena, seat, 0, &held, PASS, Pick::Nothing)
            .expect("the prompt");
        let rows = engine
            .verify_from(
                device,
                &arena,
                seat,
                HELD,
                tokens,
                &vec![Pick::Logits; tokens.len()],
            )
            .expect("the verify alone")
            .rows;
        engine.commit_verified(seat, 0).expect("the commit");
        bits(&rows)
    };
    let first = alone_of(&mut engine, 0, &drafted[..ROWS]);
    let second = alone_of(&mut engine, 1, &others);
    let both = engine
        .verify_batch(
            device,
            &arena,
            &[(0, HELD, &drafted[..ROWS]), (1, HELD, &others[..])],
            &vec![Pick::Logits; ROWS + others.len()],
        )
        .expect("the verify of two seats");
    let both = bits(&both.rows);
    assert_eq!(
        both[..ROWS * vocabulary],
        first[..],
        "seat 0's verify beside seat 1's"
    );
    assert_eq!(
        both[ROWS * vocabulary..],
        second[..],
        "seat 1's verify beside seat 0's"
    );
    println!(
        "a verify of {ROWS} rows beside one of {} rows in one pass: each seat's verify alone, bit for bit",
        others.len()
    );
}

/// **Where a long Gemma 4 prompt spends its device time** (`--diagnostics apple-profile`, diagnostic, never a gate): one
/// seat steps a random prompt of 8,192 and then 32,768 tokens from position 0 in passes of 256 and of 512 rows, and the
/// table of device time by kernel prints after each. Every dispatch is its own command buffer under the instrument, so
/// the sum is not a served time. The instruments are fixed once a process: run it alone.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib gemma4_prompt_profile_by_kernel -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_prompt_profile_by_kernel() {
    if let Err(fixed) = crate::diagnostics::set(crate::diagnostics::AppleDiagnostics {
        profile: Some(None),
        ..crate::diagnostics::AppleDiagnostics::default()
    }) {
        eprintln!(
            "SKIPPED gemma4_prompt_profile_by_kernel: run alone: the process's diagnostics are fixed ({fixed})"
        );
        return;
    }
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    for tokens in [8_192, 32_768] {
        for pass in [256, PASS] {
            let (mut engine, weights) = load(device, image, 1, tokens + 1);
            let arena = arena(&weights);
            let started = std::time::Instant::now();
            let (rows, _) = run(
                &mut engine,
                device,
                &arena,
                0,
                &prompt(7, tokens),
                pass,
                0,
                None,
            );
            let wall = started.elapsed().as_secs_f64();
            assert!(
                rows[0].iter().all(|v| v.is_finite()),
                "the prompt's row is not finite"
            );
            println!(
                "GEMMA4PROFILE prompt of {tokens} tokens in passes of {pass}: wall {wall:.3} s under the instrument"
            );
            crate::device::profile_report(&format!(
                "Gemma 4 prompt of {tokens} tokens in passes of {pass}"
            ));
        }
    }
    // one seat's decode after a prompt of 2,048 tokens: the table of 64 steps
    let (mut engine, weights) = load(device, image, 1, 2_048 + DECODE_STEPS + 1);
    let arena = arena(&weights);
    let tokens = prompt(9, 2_048);
    engine
        .step_from(device, &arena, 0, 0, &tokens, PASS, Pick::Nothing)
        .expect("the prompt");
    crate::device::profile_report("Gemma 4 prompt of 2,048 tokens (before the decode)");
    let mut token = 1_000_u32;
    for _ in 0..DECODE_STEPS {
        let row = engine
            .step(device, &arena, 0, &[token], Pick::Logits)
            .expect("a decode step")
            .rows;
        token = argmax(&row) as u32;
    }
    crate::device::profile_report(&format!(
        "Gemma 4 {DECODE_STEPS} decode steps after 2,048 tokens"
    ));
}

/// **A Gemma 4 prompt's time on one seat** (diagnostic, never a gate; no instrument, so the passes are the engine's own
/// command buffers): a random prompt of 2,048, 2,049, 8,192, 8,193 and 32,768 tokens from position 0 in passes of 512, five times
/// each, the best and the median wall time and the tokens a second. Beside the profile's table (which splits every
/// dispatch), it gives what a served prompt pays on the device.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib gemma4_prompt_time -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_prompt_time() {
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    // the scoreboard's cells: a chat's 2,049, 8,193 and 32,768 rendered tokens, and the powers of two beside them
    for tokens in [2_048, 2_049, 8_192, 8_193, 32_768] {
        let (mut engine, weights) = load(device, image, 1, tokens + 1);
        let arena = arena(&weights);
        let prompt = prompt(7, tokens);
        let mut walls = Vec::new();
        // each run steps the seat from position 0 again
        for _ in 0..5 {
            let started = std::time::Instant::now();
            engine
                .step_from(device, &arena, 0, 0, &prompt, PASS, Pick::Nothing)
                .expect("the prompt");
            walls.push(started.elapsed().as_secs_f64());
        }
        walls.sort_by(f64::total_cmp);
        println!(
            "GEMMA4PROMPTTIME {tokens} tokens in passes of {PASS}: best {:.4} s ({:.0} tokens a second), median {:.4} s",
            walls[0],
            tokens as f64 / walls[0],
            walls[walls.len() / 2]
        );
    }
}

/// The decode steps [`gemma4_prompt_profile_by_kernel`] and [`gemma4_decode_step_time`] take.
const DECODE_STEPS: usize = 64;

/// **Gemma 4 E4B's one-row step with a family of kernels left out** (diagnostic, never a gate): after a prompt of 2,048
/// tokens, steps of one fixed token with each family's dispatches not encoded ([`crate::device::ABLATED`]), every family
/// twice in alternation, the best and the median device time a step. The difference from the whole step is what the
/// family costs in place, beside its neighbours, where the profile isolates each dispatch. The rows are wrong where a
/// family is left out; only the time is read.
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_e4b_decode_step_ablation() {
    const STEPS: usize = 24;
    let families: [(&str, &[&str]); 11] = [
        ("whole step", &[]),
        (
            "Q4_0 products",
            &["nax_decode_q40_s16_f32", "nax_decode_q40_f32"],
        ),
        (
            "head",
            &["nax_decode_q6k", "q6_k_rows_f32", "pick_rows_f32"],
        ),
        ("per-layer F16 projection", &["nax_decode_f16"]),
        ("GELU gate", &["gemma4_gelu_gate_f32"]),
        ("post norm", &["gemma4_post_norm_f32"]),
        (
            "norms into the next layer",
            &[
                "gemma4_post_norm_next_f32",
                "gemma4_post_norm_scaled_next_f32",
                "gemma4_post_norm_scaled_f32",
                "rms_norm_f32",
            ],
        ),
        (
            "head norms and rotary",
            &[
                "gemma4_head_norm_rotary_f32",
                "gemma4_head_norm_rotary_pool_f32",
                "gemma4_head_norm_pool_f32",
            ],
        ),
        (
            "attention",
            &[
                "gemma4_attention_partials_spread_256",
                "gemma4_attention_partials_spread_512",
                "gemma4_attention_combine",
            ],
        ),
        (
            "small element-wise",
            &[
                "f32_to_f16",
                "scale_in_place_f32",
                "encoder_elementwise_f32",
                "residual_add_f32",
            ],
        ),
        (
            "everything but the Q4_0 products",
            &[
                "nax_decode_q6k",
                "q6_k_rows_f32",
                "pick_rows_f32",
                "nax_decode_f16",
                "gemma4_gelu_gate_f32",
                "gemma4_post_norm_f32",
                "gemma4_post_norm_next_f32",
                "gemma4_post_norm_scaled_next_f32",
                "gemma4_post_norm_scaled_f32",
                "rms_norm_f32",
                "gemma4_head_norm_rotary_f32",
                "gemma4_head_norm_rotary_pool_f32",
                "gemma4_head_norm_pool_f32",
                "gemma4_attention_partials_spread_256",
                "gemma4_attention_partials_spread_512",
                "gemma4_attention_combine",
                "f32_to_f16",
                "scale_in_place_f32",
                "encoder_elementwise_f32",
                "residual_add_f32",
            ],
        ),
    ];
    let Some(image) = Image::e4b() else { return };
    let Opened { device, .. } = &open!();
    let (mut engine, weights) = load(device, image, 1, 2_048 + 2 * families.len() * STEPS + 2);
    let arena = arena(&weights);
    engine
        .step_from(device, &arena, 0, 0, &prompt(9, 2_048), PASS, Pick::Nothing)
        .expect("the prompt");
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); families.len()];
    for _ in 0..2 {
        for (at, (_, names)) in families.iter().enumerate() {
            crate::device::ABLATED.with(|ablated| {
                *ablated.borrow_mut() = names.iter().map(|name| (*name).to_owned()).collect();
            });
            for _ in 0..STEPS {
                engine
                    .step(device, &arena, 0, &[1_000], Pick::Logits)
                    .expect("a decode step");
                times[at]
                    .push(crate::pool_view::ArenaHost::pool(&engine).occupancy(0) as f64 / 1e6);
            }
        }
    }
    crate::device::ABLATED.with(|ablated| ablated.borrow_mut().clear());
    let mut whole = 0.0;
    for (at, (family, _)) in families.iter().enumerate() {
        let times = &mut times[at];
        times.sort_by(f64::total_cmp);
        let (best, median) = (times[0], times[times.len() / 2]);
        if at == 0 {
            whole = median;
        }
        println!(
            "GEMMA4E4BABLATION {family}: device best {best:.3} ms, median {median:.3} ms, the family in place {:.3} ms",
            whole - median
        );
    }
}

/// **A Gemma 4 decode step's served time on one seat** (diagnostic, never a gate; no instrument, so the steps are the
/// engine's own command buffers): after a prompt of 2,048 tokens, 64 greedy steps, the mean wall time a step and the
/// tokens a second it makes. Run it apart from the profile, whose instrument splits every dispatch.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib gemma4_decode_step_time -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_decode_step_time() {
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    let (mut engine, weights) = load(device, image, 1, 2_048 + 2 * DECODE_STEPS + 1);
    let arena = arena(&weights);
    let tokens = prompt(9, 2_048);
    engine
        .step_from(device, &arena, 0, 0, &tokens, PASS, Pick::Nothing)
        .expect("the prompt");
    let mut token = 1_000_u32;
    // a first run of steps warms the pipelines; the second is timed
    for round in 0..2 {
        let started = std::time::Instant::now();
        let mut device_nanos = 0_u64;
        for _ in 0..DECODE_STEPS {
            let row = engine
                .step(device, &arena, 0, &[token], Pick::Logits)
                .expect("a decode step")
                .rows;
            device_nanos += crate::pool_view::ArenaHost::pool(&engine).occupancy(0);
            token = argmax(&row) as u32;
        }
        let seconds = started.elapsed().as_secs_f64() / DECODE_STEPS as f64;
        println!(
            "GEMMA4DECODE round {round}: {:.3} ms a step ({:.3} ms of it the device's command buffers), {:.1} tokens a second",
            seconds * 1e3,
            device_nanos as f64 / DECODE_STEPS as f64 / 1e6,
            1.0 / seconds
        );
    }
}

/// **E4B's one-client decode step, split** (diagnostic, never a gate; no instrument): after a prompt of 2,048 tokens, 64
/// greedy steps picked on the card as a served greedy request is, then 64 that copy the row back; each the mean wall time
/// a step and the device time of its command buffers, so the wall less the device is the host's share and the gaps
/// between command buffers. Run apart from the profile, whose instrument splits every dispatch.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib gemma4_e4b_decode_step_split -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_e4b_decode_step_split() {
    let Some(image) = Image::e4b() else { return };
    let Opened { device, .. } = &open!();
    let (mut engine, weights) = load(device, image, 1, 2_048 + 4 * DECODE_STEPS + 1);
    let arena = arena(&weights);
    engine
        .step_from(device, &arena, 0, 0, &prompt(9, 2_048), PASS, Pick::Nothing)
        .expect("the prompt");
    let mut token = 1_000_u32;
    for (round, pick) in [Pick::Greedy, Pick::Greedy, Pick::Logits, Pick::Logits]
        .into_iter()
        .enumerate()
    {
        let mut walls = Vec::with_capacity(DECODE_STEPS);
        let mut device_nanos = Vec::with_capacity(DECODE_STEPS);
        for _ in 0..DECODE_STEPS {
            let started = std::time::Instant::now();
            let answer = engine
                .step(device, &arena, 0, &[token], pick)
                .expect("a decode step");
            token = match pick {
                Pick::Greedy => answer.picks[0].token,
                _ => argmax(&answer.rows) as u32,
            };
            walls.push(started.elapsed().as_secs_f64());
            device_nanos.push(crate::pool_view::ArenaHost::pool(&engine).occupancy(0) as f64);
        }
        walls.sort_by(f64::total_cmp);
        device_nanos.sort_by(f64::total_cmp);
        let mean = walls.iter().sum::<f64>() / walls.len() as f64;
        let device_mean = device_nanos.iter().sum::<f64>() / device_nanos.len() as f64 / 1e9;
        println!(
            "GEMMA4E4BSTEP round {round} {}: wall mean {:.3} ms (median {:.3}, best {:.3}), device mean {:.3} ms (median \
             {:.3}), wall less device {:.3} ms",
            if matches!(pick, Pick::Greedy) {
                "picked on the card"
            } else {
                "row copied back"
            },
            mean * 1e3,
            walls[walls.len() / 2] * 1e3,
            walls[0] * 1e3,
            device_mean * 1e3,
            device_nanos[device_nanos.len() / 2] / 1e6,
            (mean - device_mean) * 1e3
        );
    }
}

/// **Where E4B's one-client decode step spends its device time** (`--diagnostics apple-profile`, diagnostic, never a
/// gate): after a prompt of 2,048 tokens, 64 greedy steps picked on the card, the table by kernel. Every dispatch is its
/// own command buffer under the instrument, so a kernel's time is its isolated time; the sum is not the step's. Run it
/// alone: the instruments are fixed once a process.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib gemma4_e4b_decode_profile_by_kernel -- --ignored --nocapture`
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_e4b_decode_profile_by_kernel() {
    if let Err(fixed) = crate::diagnostics::set(crate::diagnostics::AppleDiagnostics {
        profile: Some(None),
        ..crate::diagnostics::AppleDiagnostics::default()
    }) {
        eprintln!(
            "SKIPPED gemma4_e4b_decode_profile_by_kernel: run alone: the process's diagnostics are fixed ({fixed})"
        );
        return;
    }
    let Some(image) = Image::e4b() else { return };
    let Opened { device, .. } = &open!();
    let (mut engine, weights) = load(device, image, 1, 2_048 + 2 * DECODE_STEPS + 1);
    let arena = arena(&weights);
    engine
        .step_from(device, &arena, 0, 0, &prompt(9, 2_048), PASS, Pick::Nothing)
        .expect("the prompt");
    let mut token = 1_000_u32;
    for round in 0..2 {
        crate::device::profile_report("(discarded)");
        for _ in 0..DECODE_STEPS {
            token = engine
                .step(device, &arena, 0, &[token], Pick::Greedy)
                .expect("a decode step")
                .picks[0]
                .token;
        }
        crate::device::profile_report(&format!(
            "Gemma 4 E4B round {round}: {DECODE_STEPS} greedy decode steps after 2,048 tokens"
        ));
    }
}

/// **A Gemma 4 decode step's time over 8 and 32 seats at once** (diagnostic, never a gate): 8, then 32 seats after
/// prompts of 512 tokens, 16 steps of one row a seat in one pass, the mean wall time a step, its device span and the rows a second.
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_decode_batch_time() {
    const STEPS: usize = 16;
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    for seats in [8_usize, 32] {
        let (mut engine, weights) = load(device, image, seats, 512 + 2 * STEPS + 1);
        let arena = arena(&weights);
        for seat in 0..seats {
            let tokens = prompt(100 + seat as u32, 512);
            engine
                .step_from(device, &arena, seat, 0, &tokens, PASS, Pick::Nothing)
                .expect("a prompt");
        }
        let mut next: Vec<u32> = (0..seats as u32).map(|seat| 1_000 + seat).collect();
        for round in 0..2 {
            let started = std::time::Instant::now();
            let mut device_nanos = 0_u64;
            for step in 0..STEPS {
                let at = 512 + round * STEPS + step;
                let tokens: Vec<[u32; 1]> = next.iter().map(|&token| [token]).collect();
                let runs: Vec<(usize, usize, &[u32])> = tokens
                    .iter()
                    .enumerate()
                    .map(|(seat, token)| (seat, at, &token[..]))
                    .collect();
                let answers = engine
                    .gemma4_runs(device, &arena, &runs, &vec![Pick::Logits; seats])
                    .expect("a step");
                device_nanos +=
                    crate::pool_view::ArenaHost::pool(&engine).occupancy(0) * seats as u64;
                for (seat, row) in answers.rows.chunks_exact(answers.vocabulary).enumerate() {
                    next[seat] = argmax(row) as u32;
                }
            }
            let seconds = started.elapsed().as_secs_f64() / STEPS as f64;
            println!(
                "GEMMA4BATCH round {round}: {seats} seats, {:.3} ms a step ({:.3} ms the device's), {:.0} rows a second",
                seconds * 1e3,
                device_nanos as f64 / STEPS as f64 / 1e6,
                seats as f64 / seconds
            );
        }
    }
}

/// One greedy pick as its four words.
fn pick_words(pick: &tenta_device::plugin::repr::GreedyPickRepr) -> [u32; 4] {
    [pick.token, pick.candidates, pick.value, pick.reserved]
}

/// **A chained round is the unchained greedy step, bit for bit** (ABI 44 group 41, the ADR's permanent test): a greedy
/// stream of 200 tokens a seat, alone and among 8 seats, run as unchained steps on one set of seats and as chained rounds
/// on another set of the same prompts, two rounds on the device at once, each round's rows in an order turned from the
/// round before it (a row's source found by its seat): every pick record of every step is the unchained step's.
///
/// **Mutations.** Encode no `chain_tokens_u32` (a round steps the token its lane held before): seat 0's second step
/// differs. Read the round's own lane's records: the pass refuses (`NotComputed`, no records there yet). Either fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_chained_round_is_the_unchained_greedy_step_bit_for_bit() {
    const STEPS: usize = 200;
    const PROMPT: usize = 96;
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    for seats in [1_usize, 8] {
        let (mut engine, weights) = load(device, image, 2 * seats, PROMPT + STEPS + 2);
        let arena = arena(&weights);
        let mut first = Vec::with_capacity(2 * seats);
        for seat in 0..2 * seats {
            let tokens = prompt(700 + (seat % seats) as u32, PROMPT);
            let answers = engine
                .step_from(device, &arena, seat, 0, &tokens, PASS, Pick::Greedy)
                .expect("a prompt");
            first.push(answers.picks[0].token);
        }
        assert_eq!(
            first[..seats],
            first[seats..],
            "the two sets' prompts pick alike"
        );
        // the unchained stream of seats 0 .. seats
        let mut unchained: Vec<Vec<[u32; 4]>> = vec![Vec::with_capacity(STEPS); seats];
        let mut next: Vec<u32> = first[..seats].to_vec();
        for step in 0..STEPS {
            let planned: Vec<(usize, usize, u32)> = (0..seats)
                .map(|seat| (seat, PROMPT + step, next[seat]))
                .collect();
            let answers = engine
                .step_batch(device, &arena, &planned, PASS, &vec![Pick::Greedy; seats])
                .expect("a step");
            for (seat, pick) in answers.picks.iter().enumerate() {
                unchained[seat].push(pick_words(pick));
                next[seat] = pick.token;
            }
        }
        // the chained rounds of seats seats .. 2 * seats, each round's rows turned by one from the round before
        let order = |round: usize| -> Vec<usize> {
            (0..seats)
                .map(|row| seats + (row + round) % seats)
                .collect()
        };
        let mut chained: Vec<Vec<[u32; 4]>> = vec![Vec::with_capacity(STEPS); seats];
        let mut live: std::collections::VecDeque<(usize, Vec<usize>, _)> =
            std::collections::VecDeque::new();
        for round in 0..STEPS {
            let seats_of = order(round);
            let steps: Vec<(usize, usize, u32, Option<usize>)> = seats_of
                .iter()
                .map(|&seat| match live.back() {
                    Some((_, before, _)) => (
                        seat,
                        PROMPT + round,
                        0,
                        Some(
                            before
                                .iter()
                                .position(|&other: &usize| other == seat)
                                .expect("the seat stood in the round before"),
                        ),
                    ),
                    None => (seat, PROMPT + round, first[seat], None),
                })
                .collect();
            // **a ring breaks its chain every `RING_CHAIN` rounds** (ADR-0069 amendment of 2026-12-05, decision 4): a
            // round refused for it waits for the rounds on the device to drain, as the executor's settle does, and is
            // enqueued again
            let pass = match engine.enqueue_chained(device, &arena, &steps, round % 2) {
                Ok(pass) => pass,
                Err(AppleRefusal::ChainWaits(_)) => {
                    while let Some((_, rows, pass)) = live.pop_front() {
                        let (records, _) = engine.complete_chained(pass).expect("it completes");
                        for (seat, record) in rows.iter().zip(records) {
                            chained[seat - seats].push(record);
                        }
                    }
                    engine.chains_completed();
                    // every seat's token is its pick of the round before, read back
                    let given: Vec<(usize, usize, u32, Option<usize>)> = seats_of
                        .iter()
                        .map(|&seat| {
                            let token = chained[seat - seats].last().expect("a round before")[0];
                            (seat, PROMPT + round, token, None)
                        })
                        .collect();
                    engine
                        .enqueue_chained(device, &arena, &given, round % 2)
                        .expect("a chained round after the drain")
                }
                Err(refusal) => panic!("a chained round: {refusal:?}"),
            };
            live.push_back((round, seats_of, pass));
            if live.len() == 2 {
                let (_, rows, pass) = live.pop_front().expect("a round");
                let (records, _) = engine.complete_chained(pass).expect("it completes");
                for (seat, record) in rows.iter().zip(records) {
                    chained[seat - seats].push(record);
                }
            }
        }
        while let Some((_, rows, pass)) = live.pop_front() {
            let (records, _) = engine.complete_chained(pass).expect("it completes");
            for (seat, record) in rows.iter().zip(records) {
                chained[seat - seats].push(record);
            }
        }
        engine.chains_completed();
        for seat in 0..seats {
            for (step, (want, got)) in unchained[seat].iter().zip(&chained[seat]).enumerate() {
                assert_eq!(want, got, "{seats} seats: seat {seat}, step {step}");
            }
            assert_eq!(chained[seat].len(), STEPS);
        }
        println!(
            "GEMMA4CHAINED {seats} seats: {STEPS} steps a seat, the last tokens {:?}",
            next
        );
    }
}

/// **A Gemma 4 decode step's time chained against unchained, one seat** (diagnostic, never a gate): after a prompt of
/// 2,048 tokens, `DECODE_STEPS` greedy steps picked on the device one after another, then as many chained rounds two on
/// the device at once (each enqueued before the one before it is collected), the mean wall time a step of each; each
/// road run twice, the first warming it.
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_chained_step_time() {
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    let (mut engine, weights) = load(device, image, 1, 2_048 + 4 * DECODE_STEPS + 2);
    let arena = arena(&weights);
    let tokens = prompt(9, 2_048);
    let mut token = engine
        .step_from(device, &arena, 0, 0, &tokens, PASS, Pick::Greedy)
        .expect("the prompt")
        .picks[0]
        .token;
    let mut at = 2_048;
    for round in 0..2 {
        let started = std::time::Instant::now();
        for _ in 0..DECODE_STEPS {
            token = engine
                .step_batch(device, &arena, &[(0, at, token)], PASS, &[Pick::Greedy])
                .expect("a decode step")
                .picks[0]
                .token;
            at += 1;
        }
        let seconds = started.elapsed().as_secs_f64() / DECODE_STEPS as f64;
        println!(
            "GEMMA4CHAINTIME round {round} unchained: {:.3} ms a step, {:.1} tokens a second",
            seconds * 1e3,
            1.0 / seconds
        );
        let started = std::time::Instant::now();
        let mut live = std::collections::VecDeque::new();
        for step in 0..DECODE_STEPS {
            let source = if live.is_empty() { None } else { Some(0) };
            let given = if live.is_empty() { token } else { 0 };
            // a ring breaks its chain every 16 rounds: the rounds on the device drain and the round goes again with the
            // token read back
            let pass =
                match engine.enqueue_chained(device, &arena, &[(0, at, given, source)], step % 2) {
                    Ok(pass) => pass,
                    Err(AppleRefusal::ChainWaits(_)) => {
                        while let Some(pass) = live.pop_front() {
                            token = engine.complete_chained(pass).expect("it completes").0[0][0];
                        }
                        engine.chains_completed();
                        engine
                            .enqueue_chained(device, &arena, &[(0, at, token, None)], step % 2)
                            .expect("a chained round after the drain")
                    }
                    Err(refusal) => panic!("a chained round: {refusal:?}"),
                };
            live.push_back(pass);
            at += 1;
            if live.len() == 2 {
                let pass = live.pop_front().expect("a round");
                token = engine.complete_chained(pass).expect("it completes").0[0][0];
            }
        }
        while let Some(pass) = live.pop_front() {
            token = engine.complete_chained(pass).expect("it completes").0[0][0];
        }
        engine.chains_completed();
        let seconds = started.elapsed().as_secs_f64() / DECODE_STEPS as f64;
        println!(
            "GEMMA4CHAINTIME round {round} chained: {:.3} ms a step, {:.1} tokens a second",
            seconds * 1e3,
            1.0 / seconds
        );
    }
}

/// **The W8A8 block product is its definition, bit for bit** (2026-12-07, `i8_block_gemm`): over E2B's first and last
/// candidate planes (`Q4_0`) and the 31B 4-bit and 8-bit releases' (MLX affine), for 40, 77 and 200 tokens (both token
/// tiles, a last tile cut short) of activations with a few columns thirty times the rest: the device's quantised input
/// is [`crate::test_support::q8_blocks`]' codes, scales and sums, and every output is
/// [`crate::test_support::i8_block_product`]'s bits. No plane is copied: the product reads the image's planes.
///
/// **Mutation.** Read a `Q4_0` block's high nibble for its low, drop an affine plane's bias, or scale a block by the
/// next block's activation scale: the outputs differ and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_w8a8_block_product_is_its_definition() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut images = Vec::new();
    if let Some(image) = Image::get() {
        images.push(("e2b q4_0", image));
    }
    let releases = [
        ("31b 4-bit", Image::g31b_4bit()),
        ("31b 8-bit", Image::g31b_8bit()),
    ];
    let held: Vec<(&str, Image)> = releases
        .into_iter()
        .filter_map(|(name, image)| image.map(|image| (name, image)))
        .collect();
    images.extend(held.iter().map(|(name, image)| (*name, image)));
    assert!(!images.is_empty(), "an image to hold the product to");
    let mut state = 0x5eed_1b0c_u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    for (name, image) in images {
        let planes = gemma4_i8_candidates(&image.metadata).expect("the planes");
        for plane in [planes[0], *planes.last().expect("a plane")] {
            let format = crate::engine::format_of(plane.kind).expect("a format");
            let shape =
                crate::shape::GemvShape::new(format, plane.rows as u32, plane.columns as u32)
                    .and_then(|shape| shape.with_group_shift(plane.group_shift))
                    .expect("a shape");
            let bytes =
                &image.weights[plane.offset as usize..plane.offset as usize + shape.weight_bytes()];
            let weights = filled(device, bytes);
            for tokens in [40_usize, 77, 200] {
                let input: Vec<f32> = (0..tokens * plane.columns)
                    .map(|at| {
                        next()
                            * if at % plane.columns % 97 == 5 {
                                30.0
                            } else {
                                1.0
                            }
                    })
                    .collect();
                let staged = filled(device, &f32_bytes(&input));
                let count = tokens * plane.columns;
                let mut codes = device.allocate(count).expect("codes");
                let mut scales = device.allocate(count / 32 * 4).expect("scales");
                let mut sums = device.allocate(count / 32 * 4).expect("sums");
                let mut output = device.allocate(tokens * plane.rows * 4).expect("output");
                device
                    .run(&[kernels
                        .quantize_act_q8_blocks(
                            (tokens as u32, plane.columns as u32),
                            &staged,
                            &mut codes,
                            &mut scales,
                            &mut sums,
                        )
                        .expect("the quantisation")])
                    .expect("it runs");
                device
                    .run(&[kernels
                        .i8_block_gemm(
                            shape,
                            tokens as u32,
                            &weights,
                            &codes,
                            &scales,
                            &sums,
                            &mut output,
                        )
                        .expect("the product")])
                    .expect("it runs");
                let (want_codes, want_scales, want_sums): (Vec<i8>, Vec<f32>, Vec<f32>) = {
                    let (mut c, mut s, mut u) = (Vec::new(), Vec::new(), Vec::new());
                    for row in input.chunks(plane.columns) {
                        let (codes, scales, sums) = crate::test_support::q8_blocks(row);
                        c.extend(codes);
                        s.extend(scales);
                        u.extend(sums);
                    }
                    (c, s, u)
                };
                let got_codes: Vec<i8> = codes.as_bytes()[..count]
                    .iter()
                    .map(|byte| i8::from_ne_bytes([*byte]))
                    .collect();
                assert_eq!(
                    got_codes, want_codes,
                    "{name}: the codes of {tokens} tokens"
                );
                let bits = |values: &[f32]| {
                    values
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>()
                };
                assert_eq!(
                    bits(&read_f32s(&scales)[..count / 32]),
                    bits(&want_scales),
                    "{name}: the scales"
                );
                assert_eq!(
                    bits(&read_f32s(&sums)[..count / 32]),
                    bits(&want_sums),
                    "{name}: the sums"
                );
                let want = crate::test_support::i8_block_product(
                    format,
                    bytes,
                    (plane.rows, plane.columns, plane.group_shift),
                    &input,
                );
                let got = read_f32s(&output);
                for (at, (got, want)) in got[..want.len()].iter().zip(&want).enumerate() {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{name}: plane at {} token {} row {}: {got} against {want}",
                        plane.offset,
                        at / plane.rows,
                        at % plane.rows
                    );
                }
            }
        }
        println!("{name}: the block product held to its definition bit for bit");
    }
}

/// [`a_gemma4_w8a8_rows_bits_do_not_depend_on_where_the_passes_are_cut`] on the 31B's 4-bit MLX release.
#[test]
#[ignore = "opens the Metal device"]
fn a_31b_4bit_release_w8a8_rows_bits_do_not_depend_on_where_the_passes_are_cut() {
    let Some(image) = Image::g31b_4bit() else {
        return;
    };
    w8a8_rows_bits_do_not_depend_on_where_the_passes_are_cut(&image);
}

/// [`a_gemma4_w8a8_rows_bits_do_not_depend_on_where_the_passes_are_cut`] on the 31B's 8-bit MLX release.
#[test]
#[ignore = "opens the Metal device"]
fn a_31b_8bit_release_w8a8_rows_bits_do_not_depend_on_where_the_passes_are_cut() {
    let Some(image) = Image::g31b_8bit() else {
        return;
    };
    w8a8_rows_bits_do_not_depend_on_where_the_passes_are_cut(&image);
}

/// **Under the W8A8 plan a prompt row's bits do not depend on where its passes are cut** (the int8 product's sums are
/// exact integers and its scales a token's and a row's own): a prompt of [`LONG_PROMPT`] whole (the engine's pass and
/// its tail) and in passes of 16 (under the matrix product's floor of 32 rows: a prompt chunk takes the int8 product at
/// any row count) and of 200, its last row and four greedy decode steps after it, bit for bit; and the prompt's row is
/// not the half-precision product's (the plan is taken).
///
/// **Mutation.** Leave a prompt chunk of fewer than 32 rows to the half-precision product (`!self.prompt_rows` dropped in
/// `encode_i8_product`): the passes of 16 answer other bits and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_gemma4_w8a8_rows_bits_do_not_depend_on_where_the_passes_are_cut() {
    let Some(image) = Image::get() else { return };
    w8a8_rows_bits_do_not_depend_on_where_the_passes_are_cut(image);
}

/// [`a_gemma4_w8a8_rows_bits_do_not_depend_on_where_the_passes_are_cut`] on the 31B.
#[test]
#[ignore = "opens the Metal device"]
fn a_31b_w8a8_rows_bits_do_not_depend_on_where_the_passes_are_cut() {
    let Some(image) = Image::g31b() else { return };
    w8a8_rows_bits_do_not_depend_on_where_the_passes_are_cut(image);
}

fn w8a8_rows_bits_do_not_depend_on_where_the_passes_are_cut(image: &Image) {
    let Opened { device, .. } = &open!();
    let tokens = prompt(91, LONG_PROMPT);
    let (mut engine, weights) = load(device, image, 1, SEAT_WINDOW);
    let arena = arena(&weights);
    let half = {
        engine.set_prompt_rows(true);
        let row = engine
            .step_from(device, &arena, 0, 0, &tokens, PASS, Pick::Logits)
            .expect("the half-precision prompt")
            .rows;
        engine.set_prompt_rows(false);
        row
    };
    engine.set_prompt_int8(true).expect("the W8A8 product");
    let cut = |engine: &mut DenseEngine, chunk: usize| {
        engine.set_prompt_rows(true);
        let mut rows = vec![
            engine
                .step_from(device, &arena, 0, 0, &tokens, chunk, Pick::Logits)
                .expect("the prompt")
                .rows,
        ];
        engine.set_prompt_rows(false);
        for step in 0..4 {
            let token = argmax(&rows[step]) as u32;
            rows.push(
                engine
                    .step(device, &arena, 0, &[token], Pick::Logits)
                    .expect("a decode step")
                    .rows,
            );
        }
        rows
    };
    let whole = cut(&mut engine, PASS);
    assert_ne!(
        bits(&whole[0]),
        bits(&half),
        "the prompt's row under the W8A8 plan is the half-precision product's: the plan was not taken"
    );
    for chunk in [16, 200] {
        let rows = cut(&mut engine, chunk);
        for (step, (got, want)) in rows.iter().zip(&whole).enumerate() {
            assert_eq!(bits(got), bits(want), "passes of {chunk}: row {step}");
        }
    }
    let (relative, _) = difference(&whole[0], &half);
    println!(
        "{} tokens whole, in passes of 16 and of 200: the same bits; the int8 row against the half one {relative:.3e}",
        tokens.len()
    );
}

/// **The W8A8 plan holds the CPU oracle's bound** (2026-12-07, the block product): the oracle's prompts and twelve
/// greedy decode steps, the prompt in the engine's pass under the plan, each row's relative difference to the exact
/// oracle over the oracle's own drift drawn in the integer `Q8` arithmetic (`gemma4_oracle::DeclaredProducts::IntegerQ8`,
/// the CPU's prompt product, attention in half: NVIDIA's declaration), beside the half-precision product's; the worst
/// ratio of the prompt rows and of every row, and how many greedy tokens agree with the oracle's. Every road and the
/// oracle read the half product's greedy decode tokens, so all rows are of one sequence. Every row is finite and the
/// W8A8 road's worst ratio is within [`DRIFT_FACTOR`].
///
/// **Mutation.** Quantise the input under one scale a token (the copy road this product replaced): the 31B's prompt
/// rows read 1.7 to 5.5 times the drift and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_e2b_w8a8_against_the_oracle() {
    let Some(image) = Image::get() else { return };
    w8a8_against_the_oracle(image);
}

/// [`gemma4_e2b_w8a8_against_the_oracle`] on E4B.
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_e4b_w8a8_against_the_oracle() {
    let Some(image) = Image::e4b() else { return };
    w8a8_against_the_oracle(image);
}

/// [`gemma4_e2b_w8a8_against_the_oracle`] on the 12B.
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_12b_w8a8_against_the_oracle() {
    let Some(image) = Image::g12b() else { return };
    w8a8_against_the_oracle(image);
}

/// [`gemma4_e2b_w8a8_against_the_oracle`] on the 31B.
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_31b_w8a8_against_the_oracle() {
    let Some(image) = Image::g31b() else { return };
    w8a8_against_the_oracle(image);
}

fn w8a8_against_the_oracle(image: &Image) {
    let Opened { device, .. } = &open!();
    let decodes = 12;
    let mut prompts = vec![prompt(11, 7), prompt(12, 40), prompt(13, LONG_PROMPT)];
    prompts.push(TEXT_PROMPT.to_vec());
    let window = prompts
        .iter()
        .map(|prompt| prompt.len() + decodes + 1)
        .max()
        .unwrap_or(0)
        .max(SEAT_WINDOW)
        .next_multiple_of(crate::placement::METAL_BLOCK_POSITIONS as usize);
    let integer = gemma4_oracle::DeclaredArithmetic {
        products: gemma4_oracle::DeclaredProducts::IntegerQ8,
        attention_in_half: true,
    };
    // a road's rows over the given decode tokens, or its own greedy picks where none are given, so every road answers rows
    // of one sequence: `false` the half product, `true` the W8A8 product
    let rows_of = |w8a8: bool, prompt: &[u32], fed: Option<&[u32]>| {
        let (mut engine, weights) = load(device, image, 1, window);
        let arena = arena(&weights);
        if w8a8 {
            engine.set_prompt_int8(true).expect("the W8A8 product");
        }
        engine.set_prompt_rows(true);
        let mut rows = vec![
            engine
                .step_from(device, &arena, 0, 0, prompt, PASS, Pick::Logits)
                .expect("the prompt")
                .rows,
        ];
        engine.set_prompt_rows(false);
        let mut picked = Vec::new();
        for step in 0..decodes {
            let token = fed.map_or_else(|| argmax(&rows[step]) as u32, |fed| fed[step]);
            picked.push(token);
            rows.push(
                engine
                    .step(device, &arena, 0, &[token], Pick::Logits)
                    .expect("a decode step")
                    .rows,
            );
        }
        (rows, picked)
    };
    let roads = [("half", false), ("w8a8", true)];
    // per road: the worst prompt-row ratio, the worst ratio, greedy agreements
    let mut summary = vec![(0.0_f32, 0.0_f32, 0_usize); roads.len()];
    let mut total = 0;
    println!(
        "| prompt | row | oracle's Q8 drift | {} |",
        roads
            .iter()
            .map(|(name, _)| format!("{name} (ratio, greedy)"))
            .collect::<Vec<_>>()
            .join(" | ")
    );
    for prompt in &prompts {
        // the half product's greedy sequence, fed to the oracle and every other road
        let (half, fed) = rows_of(false, prompt, None);
        let oracle = gemma4_oracle::model_logits(
            &image.metadata,
            &image.constants,
            &image.weights,
            window,
            prompt,
            &fed,
        )
        .expect("the oracle");
        let drawn: Vec<Vec<Vec<f32>>> = (0..gemma4_oracle::DRIFT_DRAWS)
            .map(|draw| {
                gemma4_oracle::model_logits_drawn(
                    &image.metadata,
                    &image.constants,
                    &image.weights,
                    window,
                    prompt,
                    &fed,
                    draw,
                    integer,
                )
                .expect("a draw of the oracle's drift")
            })
            .collect();
        let answered: Vec<Vec<Vec<f32>>> = std::iter::once(half)
            .chain(
                roads[1..]
                    .iter()
                    .map(|(_, road)| rows_of(*road, prompt, Some(&fed)).0),
            )
            .collect();
        for (row, want) in oracle.iter().enumerate() {
            let drift = drawn
                .iter()
                .map(|run| difference(&run[row], want).0)
                .fold(0.0_f32, f32::max);
            total += 1;
            let mut cells = Vec::new();
            for (road, rows) in answered.iter().enumerate() {
                let got = &rows[row];
                assert!(
                    got.iter().all(|v| v.is_finite()),
                    "{}: prompt {} row {row} is not finite",
                    roads[road].0,
                    prompt.len()
                );
                let ratio = difference(got, want).0 / drift;
                let agrees = argmax(got) == argmax(want);
                let held = &mut summary[road];
                if row == 0 {
                    held.0 = held.0.max(ratio);
                }
                held.1 = held.1.max(ratio);
                held.2 += usize::from(agrees);
                cells.push(format!("{ratio:.3}, {agrees}"));
            }
            if row == 0 || row == decodes {
                println!(
                    "| {} | {} | {drift:.3e} | {} |",
                    prompt.len(),
                    if row == 0 {
                        "prompt".to_owned()
                    } else {
                        format!("decode {row}")
                    },
                    cells.join(" | ")
                );
            }
        }
    }
    for ((name, _), (prompt_rows, every, agree)) in roads.iter().zip(&summary) {
        println!(
            "{name}: worst ratio to the Q8 drift, prompt rows {prompt_rows:.3}, every row {every:.3} (bound {DRIFT_FACTOR}); \
             greedy as the oracle's {agree} of {total}"
        );
    }
    let (_, every, _) = summary[1];
    assert!(
        every <= DRIFT_FACTOR,
        "the W8A8 road's worst row is {every:.3} times the oracle's drift, past {DRIFT_FACTOR}"
    );
}

/// **Gemma 4 31B's 32K prompt, pass by pass, with a family of kernels left out** (diagnostic, never a gate): the 4-bit
/// MLX release's prompt of 32,768 tokens in passes of 512, each pass's wall time read; whole, then with the full
/// layers' attention, the sliding layers' attention and the affine products left out in turn
/// ([`crate::device::ABLATED`]), 30 s of rest before each run. A pass's time against its index says where the run's
/// time grows: the attention's reach, or the device's rate under sustained load. The rows are wrong where a family is
/// left out; only the time is read.
#[test]
#[ignore = "opens the Metal device"]
fn a_31b_4bit_release_long_prompt_by_family() {
    const TOKENS: usize = 32_768;
    let families: [(&str, &[&str]); 4] = [
        ("whole", &[]),
        (
            "no full attention",
            &[
                "gemma4_attention_prompt_f16_512",
                "gemma4_attention_prompt_512",
                "gemma4_attention_prompt_32_f16_512",
                "gemma4_attention_prompt_32_512",
            ],
        ),
        (
            "no sliding attention",
            &[
                "gemma4_attention_prompt_f16_256",
                "gemma4_attention_prompt_256",
                "gemma4_attention_prompt_32_f16_256",
                "gemma4_attention_prompt_32_256",
            ],
        ),
        (
            "no affine products",
            &["nax_affine_gemm_b4_g64", "nax_affine_gemm_one_b4_g64"],
        ),
    ];
    let Some(image) = Image::g31b_4bit() else {
        return;
    };
    let Opened { device, .. } = &open!();
    let (mut engine, weights) = load(device, &image, 1, TOKENS + PASS);
    let arena = arena(&weights);
    let tokens = prompt(11, TOKENS);
    for (family, names) in families {
        std::thread::sleep(std::time::Duration::from_secs(30));
        crate::device::ABLATED.with(|ablated| {
            *ablated.borrow_mut() = names.iter().map(|name| (*name).to_owned()).collect();
        });
        let mut passes = Vec::new();
        for (index, part) in tokens.chunks(PASS).enumerate() {
            let started = std::time::Instant::now();
            engine
                .step_from(device, &arena, 0, index * PASS, part, PASS, Pick::Nothing)
                .expect("a pass");
            passes.push(started.elapsed().as_secs_f64());
        }
        let total: f64 = passes.iter().sum();
        let at = |pass: usize| passes[pass - 1] * 1e3;
        println!(
            "LONGPROMPT [{family}] {total:.2} s; pass 1 {:.0} ms, 8 {:.0}, 16 {:.0}, 32 {:.0}, 48 {:.0}, 64 {:.0}; first 8 {:.2} s, last 8 {:.2} s",
            at(1),
            at(8),
            at(16),
            at(32),
            at(48),
            at(64),
            passes[..8].iter().sum::<f64>(),
            passes[56..].iter().sum::<f64>(),
        );
    }
    crate::device::ABLATED.with(|ablated| ablated.borrow_mut().clear());
}

/// **A prompt pass that fails while the passes behind it are on the device has the effect of a prompt stopped there**:
/// a prompt of three passes and a deciding one in one call, a device fault injected at the completion of each pass in
/// turn (`fault_at_prompt_pass`; the first with the second on the device, the second with the third, the third with the
/// deciding pass behind it). The call fails, the seat holds the passes before the fault and no position past them, and
/// the prompt resumed from there answers the last row of the whole prompt run unhurt, bit for bit. With a drafter
/// attached (its follows behind the passes) its context holds no position past the seat's either, and the prompt resumed
/// leaves it the unhurt run's keys and values, bit for bit.
///
/// **Mutation.** Commit a pass's positions at its enqueue and keep them past a fault, answer the deciding pass where a
/// pass before it failed, or keep the drafter's context past the seat's (`dflash_hold_at_most`): the held positions,
/// the call's answer or the drafter's context are wrong, and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_failed_prompt_pass_leaves_its_seat_at_the_passes_before_it() {
    failed_prompt_pass_leaves_its_seat(false);
}

/// [`a_failed_prompt_pass_leaves_its_seat_at_the_passes_before_it`] with a drafter attached.
#[test]
#[ignore = "opens the Metal device"]
fn a_failed_drafted_prompt_pass_leaves_its_seat_and_drafter_at_the_passes_before_it() {
    failed_prompt_pass_leaves_its_seat(true);
}

fn failed_prompt_pass_leaves_its_seat(drafted: bool) {
    use crate::hybrid::DflashDrive as _;
    let Some(image) = Image::get() else { return };
    let Opened { device, .. } = &open!();
    let tokens = prompt(73, 3 * PASS + 37);
    let window = tokens
        .len()
        .next_multiple_of(crate::placement::METAL_BLOCK_POSITIONS as usize);
    let (mut engine, weights) = load(device, image, 1, window);
    let arena = arena(&weights);
    if drafted {
        let hidden = image.hidden();
        let (drafter_shape, drafter_image) = crate::real_model_tests::synthetic_dflash_of(
            image.vocabulary(),
            crate::real_model_tests::SyntheticHead::Finite,
            hidden,
        );
        engine
            .attach_dflash_image(
                device,
                crate::hybrid::DflashImage::Bytes(&drafter_image),
                &drafter_shape,
                tenta_execution_artifact::DFlashEncoding::Q8_0,
            )
            .expect("the drafter attached");
    }
    let drafter_held = |engine: &DenseEngine| {
        engine
            .dflash_slot()
            .as_ref()
            .and_then(|state| state.held_at(0))
    };
    let want = bits(
        &engine
            .step_from(device, &arena, 0, 0, &tokens, PASS, Pick::Logits)
            .expect("the prompt")
            .rows,
    );
    let want_context = engine.dflash_context_of(device, 0);
    assert_eq!(drafted, want_context.is_some(), "the drafter's context");
    for fault in 0..3 {
        engine.fault_at_prompt_pass = Some(fault);
        let refused = engine.step_from(device, &arena, 0, 0, &tokens, PASS, Pick::Logits);
        engine.fault_at_prompt_pass = None;
        assert!(
            refused.is_err(),
            "a fault at pass {fault}: the call answered"
        );
        assert_eq!(
            engine.seats().held(0),
            fault * PASS,
            "a fault at pass {fault}: the seat holds positions no completed pass wrote"
        );
        assert!(
            drafter_held(&engine).is_none_or(|held| held <= fault * PASS),
            "a fault at pass {fault}: the drafter's context reaches past the seat's"
        );
        let resumed = engine
            .step_from(
                device,
                &arena,
                0,
                fault * PASS,
                &tokens[fault * PASS..],
                PASS,
                Pick::Logits,
            )
            .expect("the prompt resumed");
        assert!(
            bits(&resumed.rows) == want,
            "a fault at pass {fault}: the resumed prompt's last row differs from the prompt run unhurt"
        );
        if drafted {
            assert!(
                engine.dflash_context_of(device, 0) == want_context,
                "a fault at pass {fault}: the drafter's keys and values differ from the prompt run unhurt"
            );
        }
        println!(
            "a fault at prompt pass {fault}: refused, the seat held {} positions, the resumed prompt bit for bit",
            fault * PASS
        );
    }
}

// ---------------------------------------------------------------------------------------------
// **Muse Glimmer 1.5 30B on the same program** (ADR-0016 amendment of 2026-12-19): Meta's INT4 Q4_K GGUF against the
// oracle's goldens (`tenta-reference`'s `muse_glimmer_oracle` test, `evidence/TF-P02-141/muse-glimmer-oracle-goldens.txt`:
// three chat prompts over the template's 135-token system turn, fed whole, then 32 greedy steps, each line the step's
// greedy token and its eight highest capped logits, `20 · tanh(z / 20)`), and its rows' bits alone and in any pass.
// ---------------------------------------------------------------------------------------------

const GOLDENS: &str =
    include_str!("../../../../evidence/TF-P02-141/muse-glimmer-oracle-goldens.txt");

/// The head's cap (the block's `soft_cap`, ABI 71's word).
const CAP: f32 = 20.0;

/// **The largest difference of a capped logit from the golden's**, of the eight it lists. The engine's products read
/// their activations rounded to half (the matrix units' operand) where the oracle's are `f32`, so a row moves by the
/// rounding of 52 layers' inputs; a dropped gate, norm, scale or rotary pairing moves it by whole units.
const BOUND: f32 = 0.1;

/// One golden line: the step's greedy token and its eight highest `(id, capped logit)`.
struct Golden {
    token: u32,
    top: Vec<(usize, f32)>,
}

fn goldens(release: &str, prompt: usize) -> Vec<Golden> {
    GOLDENS
        .lines()
        .map(|line| line.split(' ').collect::<Vec<_>>())
        .filter(|fields| fields[0] == release && fields[1] == prompt.to_string())
        .map(|fields| Golden {
            token: fields[3].parse().expect("a token"),
            top: fields[4..]
                .iter()
                .map(|pair| {
                    let (id, logit) = pair.split_once(':').expect("an id and a logit");
                    (id.parse().expect("an id"), logit.parse().expect("a logit"))
                })
                .collect(),
        })
        .collect()
}

fn capped(row: &[f32]) -> Vec<f32> {
    row.iter().map(|z| CAP * (z / CAP).tanh()).collect()
}

/// **Meta's file on the exact road against the `int4-q4_k` goldens**: each prompt's last row and 32 decode rows, each
/// decode token the golden's own (so a row's input is the oracle's); every listed logit within [`BOUND`] of the
/// golden's, and every greedy token the golden's where its top-two gap exceeds twice [`BOUND`] (a nearer tie is reported).
///
/// **Mutation.** Leave out the attention gate, the embedding norm or the head's `logit_scale`, turn the halves instead
/// of the adjacent pairs, rotate a full layer, norm the values, take the post norms at the model's epsilon instead of
/// 1e-8 or run GELU for SiLU: a listed logit moves past the bound or a greedy token changes.
#[test]
#[ignore = "opens the Metal device"]
fn muse_glimmer_answers_the_oracles_goldens() {
    glimmer_answers_the_goldens("int4-q4_k", false);
}

/// **Meta's file on the per-token INT8 road, its serving default, against the `int4-q4_k-int8-half-kv` goldens** (the
/// oracle's per-token INT8 reading with its attention in half: every product's input and the head's read
/// as `tenta_quant::token_int8`, the attention's queries, keys and values as half, as this device reads them). A
/// half-precision attention moves the products' codes and the move grows layer by layer, so no listed logit is held
/// (the worst is printed): every greedy token is the golden's where the golden's top-two gap and the device's own are
/// both at least [`INT8_TIE`] (the coordinator's rulings of 2026-12-19; the per-class digests hold the road's bits, the
/// quality texts its likelihood).
///
/// **Mutation.** Turn the road off (the exact road's rows against the INT8 goldens), or quantise a group's input once
/// for the whole layer: a greedy token changes.
#[test]
#[ignore = "opens the Metal device"]
fn muse_glimmer_answers_the_int8_oracles_goldens() {
    glimmer_answers_the_goldens("int4-q4_k-int8-half-kv", true);
}

/// Muse Glimmer's image and engine on the per-token INT8 road where `int8`, else on the exact road.
fn load_glimmer(
    device: &MetalDevice,
    int8: bool,
    window: usize,
) -> Option<(&'static Image, DenseEngine, MetalBuffer)> {
    let image = if int8 {
        Image::glimmer()
    } else {
        Image::glimmer_as_filed()
    }?;
    let (engine, weights) = if int8 {
        load(device, image, 1, window)
    } else {
        load_exact(device, image, 1, window)
    };
    Some((image, engine, weights))
}

/// The top-two gap (the golden's or the device's own) under which the INT8 road's greedy token may differ from the
/// golden's.
const INT8_TIE: f32 = 1.0;

/// **Muse Glimmer's one-client decode step on each road, and on the INT8 road with a family of kernels left out**
/// (diagnostic, never a gate; no instrument): after a prompt of 1,024 tokens, 48 greedy steps picked on the card a round,
/// the mean wall time and device time a step; the rows are wrong where a family is left out, only the time is read.
#[test]
#[ignore = "opens the Metal device"]
fn muse_glimmer_decode_step_split() {
    const STEPS: usize = 48;
    let families: [(&str, &[&str]); 6] = [
        ("whole step", &[]),
        ("int8 quantiser", &["token_int8_quantize"]),
        (
            "int8 products",
            &["token_int8_q4k_vec", "token_int8_q4k_gemm"],
        ),
        (
            "attention",
            &["gemma4_attention_partials", "gemma4_attention_combine"],
        ),
        (
            "norms, rotary and pool",
            &[
                "gemma4_post_norm",
                "gemma4_head_norm",
                "rms_norm_f32",
                "gemma4_pool_append",
            ],
        ),
        (
            "gates",
            &["sigmoid_gate", "gemma4_gate_f32", "scale_in_place"],
        ),
    ];
    let Opened { device, .. } = &open!();
    for int8 in [false, true] {
        let rounds: &[(&str, &[&str])] = if int8 { &families } else { &families[..1] };
        let window = 1_024 + 2 * (rounds.len() + 1) * STEPS + 2;
        let Some((_, mut engine, weights)) = load_glimmer(device, int8, window) else {
            return;
        };
        let arena = arena(&weights);
        engine
            .step_from(device, &arena, 0, 0, &prompt(9, 1_024), PASS, Pick::Nothing)
            .expect("the prompt");
        let mut token = 1_000_u32;
        for warm in [true, false] {
            for (family, names) in rounds {
                crate::device::ABLATED.with(|ablated| {
                    *ablated.borrow_mut() = names.iter().map(|name| (*name).to_owned()).collect();
                });
                let (mut wall, mut device_nanos) = (0.0_f64, 0_u64);
                for _ in 0..STEPS {
                    let started = std::time::Instant::now();
                    let answer = engine
                        .step(device, &arena, 0, &[token], Pick::Greedy)
                        .expect("a decode step");
                    if names.is_empty() {
                        token = answer.picks[0].token;
                    }
                    wall += started.elapsed().as_secs_f64();
                    device_nanos += crate::pool_view::ArenaHost::pool(&engine).occupancy(0);
                }
                if !warm {
                    println!(
                        "GLIMMERDECODE {} {family}: wall {:.3} ms a step ({:.1} t/s), device {:.3} ms",
                        if int8 { "int8" } else { "exact" },
                        wall / STEPS as f64 * 1e3,
                        STEPS as f64 / wall,
                        device_nanos as f64 / STEPS as f64 / 1e6
                    );
                }
            }
        }
        crate::device::ABLATED.with(|ablated| ablated.borrow_mut().clear());
    }
}

/// **The INT8 road's quality guard** (`tenta_reference::muse_glimmer::QUALITY_TEXTS`, the coordinator's provisional bound
/// of 2026-12-19): each text's first token a prompt, every later one the decode step that was asked to predict it, the
/// mean negative log-likelihood of the next token on the exact road and on the per-token INT8 road. The exact road
/// stands within [`QUALITY_EXACT_SPREAD`] of the oracle's exact reading ([`QUALITY_ORACLE_EXACT_NLL`]), and the INT8
/// road's mean is at most the exact road's times [`QUALITY_INT8_RATIO`]. Measured on 2026-12-19: exact 1.09546, INT8
/// 1.11645 (the oracle's exact 1.09544, its INT8 1.11201, its INT8 with half attention 1.12360).
///
/// **Mutation.** Quantise a product's input with a scale twice as coarse, or read the INT8 codes of the input before
/// the one the product reads: the INT8 road's mean passes the bound.
#[test]
#[ignore = "opens the Metal device"]
fn muse_glimmer_int8_road_holds_the_quality_guard() {
    let Opened { device, .. } = &open!();
    let mut means = Vec::new();
    for (name, int8) in [("exact", false), ("int8", true)] {
        let Some((_, mut engine, weights)) = load_glimmer(device, int8, 1_024) else {
            return;
        };
        let arena = arena(&weights);
        let mut nll = Vec::new();
        for text in QUALITY_TEXTS {
            engine.set_prompt_rows(true);
            let mut row = engine
                .step_from(
                    device,
                    &arena,
                    0,
                    0,
                    &text[..1],
                    crate::placement::METAL_PROMPT_PASS as usize,
                    Pick::Logits,
                )
                .expect("the first token")
                .rows;
            engine.set_prompt_rows(false);
            let mut total = 0.0_f64;
            for (at, next) in text.iter().enumerate().skip(1) {
                let logits = capped(&row);
                let most = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum: f64 = logits
                    .iter()
                    .map(|logit| f64::from(logit - most).exp())
                    .sum();
                total += f64::from(most) + sum.ln() - f64::from(logits[*next as usize]);
                if at + 1 < text.len() {
                    row = engine
                        .step(device, &arena, 0, &[*next], Pick::Logits)
                        .expect("the step")
                        .rows;
                }
            }
            nll.push(total / (text.len() - 1) as f64);
        }
        let mean = nll.iter().sum::<f64>() / nll.len() as f64;
        println!(
            "muse-glimmer quality apple-gpu {name}: mean_nll english={:.5} polish={:.5} python={:.5} mean={mean:.5}",
            nll[0], nll[1], nll[2]
        );
        means.push(mean);
    }
    let (exact, int8) = (means[0], means[1]);
    assert!(
        (exact - QUALITY_ORACLE_EXACT_NLL).abs() <= QUALITY_EXACT_SPREAD * QUALITY_ORACLE_EXACT_NLL,
        "the exact road's mean NLL {exact} stands off the oracle's {QUALITY_ORACLE_EXACT_NLL}"
    );
    assert!(
        int8 <= exact * QUALITY_INT8_RATIO,
        "the INT8 road's mean NLL {int8} passes the exact road's {exact} times {QUALITY_INT8_RATIO}"
    );
}

/// Meta's file against `release`'s goldens, on the per-token INT8 road where `int8`, else the exact road.
fn glimmer_answers_the_goldens(release: &str, int8: bool) {
    let Opened { device, .. } = &open!();
    let window = (ORACLE_SYSTEM.len() + 32 + ORACLE_STEPS + 1).next_multiple_of(1_024);
    let tie = if int8 { INT8_TIE } else { 2.0 * BOUND };
    let Some((_, mut engine, weights)) = load_glimmer(device, int8, window) else {
        return;
    };
    let arena = arena(&weights);
    assert_eq!(engine.token_int8_runs(), int8);
    let (mut worst, mut ties, mut differing) = (0.0_f32, 0_usize, Vec::new());
    for (prompt, turn) in ORACLE_TURNS.iter().enumerate() {
        let tokens: Vec<u32> = ORACLE_SYSTEM.iter().chain(turn.iter()).copied().collect();
        let golden = goldens(release, prompt);
        assert_eq!(
            golden.len(),
            ORACLE_STEPS + 1,
            "prompt {prompt}'s golden lines"
        );
        engine.set_prompt_rows(true);
        let mut row = engine
            .step_from(
                device,
                &arena,
                0,
                0,
                &tokens,
                crate::placement::METAL_PROMPT_PASS as usize,
                Pick::Logits,
            )
            .expect("the prompt")
            .rows;
        engine.set_prompt_rows(false);
        let mut prompt_worst = 0.0_f32;
        for (step, line) in golden.iter().enumerate() {
            let ours = capped(&row);
            let difference = line
                .top
                .iter()
                .map(|(id, logit)| (ours[*id] - logit).abs())
                .fold(0.0_f32, f32::max);
            prompt_worst = prompt_worst.max(difference);
            let gap = line.top[0].1 - line.top[1].1;
            // the INT8 road's own top two too: a device cannot hold a pick it ties on (the coordinator's ruling of
            // 2026-12-19, the GB10's prompt 0 step 30)
            let own_gap = if int8 {
                let (first, second) = ours.iter().fold(
                    (f32::NEG_INFINITY, f32::NEG_INFINITY),
                    |(first, second), &logit| {
                        if logit > first {
                            (logit, first)
                        } else {
                            (first, second.max(logit))
                        }
                    },
                );
                first - second
            } else {
                f32::INFINITY
            };
            if argmax(&ours) as u32 != line.token {
                if gap >= tie && own_gap >= tie {
                    differing.push((prompt, step, argmax(&ours) as u32, line.token, gap));
                } else {
                    ties += 1;
                    println!(
                        "prompt {prompt} step {step}: a near-tie (gap {gap:.4}, ours {own_gap:.4}), ours {} against {}",
                        argmax(&ours) as u32,
                        line.token
                    );
                }
            }
            if step < ORACLE_STEPS {
                row = engine
                    .step(device, &arena, 0, &[line.token], Pick::Logits)
                    .expect("the decode step")
                    .rows;
            }
        }
        println!("prompt {prompt}: worst listed logit {prompt_worst:.4} from the golden's");
        worst = worst.max(prompt_worst);
    }
    println!(
        "{release}: worst {worst:.4}, near-ties {ties} (gap under {tie}), differing {differing:?}"
    );
    assert!(
        differing.is_empty(),
        "greedy tokens off the golden's: {differing:?}"
    );
    assert!(
        int8 || worst <= BOUND,
        "a listed logit {worst} from the golden's"
    );
}

/// The fewest tokens of the greedy continuation a draft of Muse Glimmer's drafter proposes on average: 2.44 on the M5
/// Max, 1.27 where the drafter's query and key rows were rotated by adjacent pairs.
const GLIMMER_DRAFTED_FLOOR: f64 = 2.0;

/// **Muse Glimmer's own DFlash2 drafter drafts its greedy continuation** (Meta's `Q4_K` GGUF drafter, its projections
/// kept in their blocks, its query and key rows laid out by halves and rotated so, its head the target's on the exact
/// road): attached beside the INT8 road, it follows each oracle prompt and the greedy steps after it, and a draft
/// before every fourth step proposes on average at least [`GLIMMER_DRAFTED_FLOOR`] tokens of the continuation. A
/// drafter rotated by adjacent pairs, the wrong layout, proposes about half of that (TF-P02-141).
#[test]
#[ignore = "opens the Metal device"]
fn muse_glimmer_q4k_drafter_proposes_the_greedy_continuation() {
    use crate::hybrid::DflashDrive as _;
    use tenta_device::plugin::repr::{DraftProposalRepr, SamplingParamsRepr};
    const STEPS: usize = 64;
    const EVERY: usize = 4;
    let Some(image) = Image::glimmer() else {
        return;
    };
    let entry = tenta_serving::dflash::drafter_by_id(
        tenta_serving::dflash::CATALOGUE,
        tenta_serving::dflash::SERVING_MUSE_GLIMMER_DFLASH,
    )
    .expect("the entry");
    let directory = std::path::PathBuf::from(tenta_test_models::path("muse-glimmer/meta-gguf"));
    let drafter = match tenta_serving::dflash::load_pinned(entry, &directory, 8) {
        Ok(drafter) => drafter,
        Err(error) => {
            eprintln!(
                "\n!!!!!! SKIPPED, NOT PASSED: Muse Glimmer's drafter under muse-glimmer/meta-gguf: {error}\n"
            );
            return;
        }
    };
    let Opened { device, .. } = &open!();
    let window = (ORACLE_SYSTEM.len() + 32 + STEPS + 1).next_multiple_of(1_024);
    let (mut engine, weights) = load(device, image, 1, window);
    let arena = arena(&weights);
    assert!(engine.token_int8_runs(), "the served road");
    engine
        .attach_dflash_image(
            device,
            crate::hybrid::DflashImage::Bytes(&drafter.bytes),
            &drafter.shape,
            drafter.layout.projections(),
        )
        .expect("the drafter attached");
    let (mut drafts, mut proposed, mut strayed) = (0_usize, 0_usize, 0_usize);
    for (prompt, turn) in ORACLE_TURNS.iter().enumerate() {
        let tokens: Vec<u32> = ORACLE_SYSTEM.iter().chain(turn.iter()).copied().collect();
        engine.set_prompt_rows(true);
        let mut row = engine
            .step_from(
                device,
                &arena,
                0,
                0,
                &tokens,
                crate::placement::METAL_PROMPT_PASS as usize,
                Pick::Logits,
            )
            .expect("the prompt")
            .rows;
        engine.set_prompt_rows(false);
        let mut continuation = Vec::with_capacity(STEPS + 1);
        let mut asked = Vec::new();
        for step in 0..STEPS {
            let token = argmax(&row) as u32;
            continuation.push(token);
            if step % EVERY == 0 {
                let proposals = engine
                    .dflash_draft_one(device, &arena, 0, token, 15)
                    .expect("a draft");
                assert!(
                    !proposals.is_empty(),
                    "prompt {prompt} step {step}: no proposal"
                );
                // (ABI 46) under a draw each proposal is its record's own, drawn at its own position; a cold draw and a seat
                // that drafts greedily again propose the greedy tokens
                for (temperature, greedy) in [(0.7, false), (1.0e-3, true)] {
                    let draw = SamplingParamsRepr {
                        temperature,
                        top_p: 0.95,
                        seed: 11 + step as u64,
                        position: (tokens.len() + step) as u64,
                        ..SamplingParamsRepr::default()
                    };
                    engine.dflash_draft_under(0, Some(draw));
                    let drawn = engine
                        .dflash_draft_one(device, &arena, 0, token, 15)
                        .expect("a drawn draft");
                    let mut records = vec![DraftProposalRepr::default(); drawn.len()];
                    let written = engine.dflash_drawn(0, token, &drawn, &mut records);
                    assert_eq!(written, drawn.len());
                    for (at, (record, token)) in records.iter().zip(&drawn).enumerate() {
                        assert_eq!(record.token, *token, "prompt {prompt} step {step} row {at}");
                        record
                            .admit(u32::MAX, &draw.at_row(at as u64), true)
                            .expect("a record drawn under its own row's draw");
                    }
                    assert!(
                        !greedy || drawn == proposals,
                        "a cold draw is the greedy walk"
                    );
                    strayed += usize::from(drawn != proposals);
                }
                engine.dflash_draft_under(0, None);
                let again = engine
                    .dflash_draft_one(device, &arena, 0, token, 15)
                    .expect("a draft");
                assert_eq!(
                    again, proposals,
                    "prompt {prompt} step {step}: greedy again"
                );
                asked.push((step, proposals));
            }
            row = engine
                .step(device, &arena, 0, &[token], Pick::Logits)
                .expect("the decode step")
                .rows;
        }
        continuation.push(argmax(&row) as u32);
        let mut prompt_proposed = 0;
        for (step, proposals) in &asked {
            prompt_proposed += proposals
                .iter()
                .zip(&continuation[step + 1..])
                .take_while(|(proposal, token)| proposal == token)
                .count();
        }
        println!(
            "prompt {prompt}: {prompt_proposed} tokens of the continuation over {} drafts",
            asked.len()
        );
        drafts += asked.len();
        proposed += prompt_proposed;
    }
    assert!(
        strayed * 2 > drafts,
        "the draws hardly left the greedy path: {strayed} of {drafts}"
    );
    let mean = proposed as f64 / drafts as f64;
    println!(
        "Muse Glimmer's drafter: {mean:.3} tokens of the continuation a draft over {drafts} drafts"
    );
    assert!(
        mean >= GLIMMER_DRAFTED_FLOOR,
        "{mean:.3} tokens a draft, under {GLIMMER_DRAFTED_FLOOR}"
    );
}

/// **Diagnostic: what Muse Glimmer's draft pass costs and the head's share of it** (the coordinator's question of
/// 2026-12-19): after a 1,024-token prompt on the INT8 road, the wall of a draft of fifteen proposals beside the target's
/// decode step, then the draft with the drafter's head (the target's 202,048-row `Q4_K` head, the exact road) left out.
/// Prints; holds nothing.
#[test]
#[ignore = "opens the Metal device"]
fn muse_glimmer_draft_split() {
    use crate::hybrid::DflashDrive as _;
    const DRAFTS: usize = 32;
    let Some(image) = Image::glimmer() else {
        return;
    };
    let entry = tenta_serving::dflash::drafter_by_id(
        tenta_serving::dflash::CATALOGUE,
        tenta_serving::dflash::SERVING_MUSE_GLIMMER_DFLASH,
    )
    .expect("the entry");
    let directory = std::path::PathBuf::from(tenta_test_models::path("muse-glimmer/meta-gguf"));
    let Ok(drafter) = tenta_serving::dflash::load_pinned(entry, &directory, 8) else {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: Muse Glimmer's drafter under muse-glimmer/meta-gguf\n"
        );
        return;
    };
    let Opened { device, .. } = &open!();
    let (mut engine, weights) = load(device, image, 1, 2_048);
    let arena = arena(&weights);
    engine
        .attach_dflash_image(
            device,
            crate::hybrid::DflashImage::Bytes(&drafter.bytes),
            &drafter.shape,
            drafter.layout.projections(),
        )
        .expect("the drafter attached");
    engine.set_prompt_rows(true);
    engine
        .step_from(device, &arena, 0, 0, &prompt(9, 1_024), PASS, Pick::Nothing)
        .expect("the prompt");
    engine.set_prompt_rows(false);
    let mut token = engine
        .step(device, &arena, 0, &[1_000], Pick::Greedy)
        .expect("a decode step")
        .picks[0]
        .token;
    for warm in [true, false] {
        // fewer steps than the drafter's idle passes, so the seat stays fed
        const STEPS: usize = 16;
        let started = std::time::Instant::now();
        for _ in 0..STEPS {
            token = engine
                .step(device, &arena, 0, &[token], Pick::Greedy)
                .expect("a decode step")
                .picks[0]
                .token;
        }
        let step = started.elapsed().as_secs_f64() / STEPS as f64;
        for (label, ablated) in [
            ("whole draft", &[][..]),
            ("draft without the head", &["drafter_head"][..]),
        ] {
            crate::device::ABLATED.with(|names| {
                *names.borrow_mut() = ablated.iter().map(|name| (*name).to_owned()).collect();
            });
            let started = std::time::Instant::now();
            for _ in 0..DRAFTS {
                engine
                    .dflash_draft_one(device, &arena, 0, token, 15)
                    .expect("a draft");
            }
            let wall = started.elapsed().as_secs_f64() / DRAFTS as f64;
            if !warm {
                println!(
                    "GLIMMERDRAFT {label}: {:.3} ms (a decode step {:.3} ms)",
                    wall * 1e3,
                    step * 1e3
                );
            }
        }
        crate::device::ABLATED.with(|names| names.borrow_mut().clear());
    }
}

/// [`a_gemma4_rows_bits_do_not_depend_on_the_pass`] on Muse Glimmer.
#[test]
#[ignore = "opens the Metal device"]
fn a_muse_glimmer_rows_bits_do_not_depend_on_the_pass() {
    let Some(image) = Image::glimmer() else {
        return;
    };
    rows_bits_do_not_depend_on_the_pass(image);
}

/// [`a_gemma4_rows_bits_do_not_depend_on_where_the_passes_are_cut`] on Muse Glimmer.
#[test]
#[ignore = "opens the Metal device"]
fn a_muse_glimmer_rows_bits_do_not_depend_on_where_the_passes_are_cut() {
    let Some(image) = Image::glimmer() else {
        return;
    };
    rows_bits_do_not_depend_on_where_the_passes_are_cut(image);
}

/// [`gemma4_e2b_answers_its_device_classs_golden_digests`] on Muse Glimmer's serving default (the per-token INT8 road),
/// against `evidence/TF-P02-141/muse-glimmer-30b-q4k-int8-digests-apple-<class>.txt`: one file for the tile and the lone
/// decode row, since a `Q4_K` plane's lone row reads the same product.
#[test]
#[ignore = "opens the Metal device"]
fn muse_glimmer_answers_its_device_classs_golden_digests() {
    let Some(image) = Image::glimmer() else {
        return;
    };
    let Opened { device, .. } = &open!();
    let class = crate::capability::opened_device_class().expect("a device with matrix units");
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../../evidence/TF-P02-141/muse-glimmer-30b-q4k-int8-digests-apple-{class}.txt"
    ));
    for lone in [false, true] {
        golden_digests(
            device,
            image,
            ("muse-glimmer-30b-q4k-int8", lone),
            class,
            &file,
        );
    }
}
