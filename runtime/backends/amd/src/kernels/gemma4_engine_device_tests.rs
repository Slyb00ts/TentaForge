// =============================================================================
// File: gemma4_engine_device_tests.rs
// Description: AMD's Gemma 4 engine on card 0 over the E2B file's own image (ADR-0016 amendment of 2026-12-02, slice 5): logits held to the CPU oracle's within a stated tolerance, a seat's rows the same bits alone and in a batch, in one chunk or several, with and without the prefill skip, and the position promise refusing a run before any effect. Opens /dev/kfd on card 0 and is ignored by the gate.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib gemma4_engine_device -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::gemma4::{
    Gemma4Engine, Gemma4PoolView, Gemma4Run, Gemma4Weights, Picked, RowDraw, StepAnswers,
};
use crate::memory::{CacheArena, MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use tenta_backend_cpu::oracle_rows::{OracleRows, relative_to};
use tenta_device::plugin::repr::SamplingParamsRepr;
use tenta_execution_artifact::{BindingSchemaExpectation, ResidentMetadata};
use tenta_schedule::shared_kv::RowsRead;

/// The E2B file under the test-models directory.
const E2B: &str = "bench/gemma-4-E2B_q4_0-it.gguf";

/// The E4B file under the test-models directory: two key heads, a hidden row of 2,560, 42 layers.
const E4B: &str = "bench/gemma-4-E4B_q4_0-it.gguf";

/// The 12B file under the test-models directory: sixteen query heads over eight key heads on a sliding layer and one on
/// a full one, whose values are its keys', a window of 1,024, a hidden row of 3,840, 48 layers, no per-layer input.
const TWELVE: &str = "bench/gemma-4-12b-it-qat-q4_0.gguf";

/// The 31B file under the test-models directory: thirty-two query heads over sixteen key heads on a sliding layer and
/// four on a full one, whose values are its keys', a window of 1,024, a hidden row of 5,376, 60 layers, no per-layer
/// input.
const THIRTY_ONE: &str = "bench/gemma-4-31B_q4_0-it.gguf";

/// The 31B's 4-bit MLX release (a directory) under the test-models directory: the 31B's shape, its matrices affine
/// planes of 4 bits at group 64 with `BF16` scales and biases, its token table too (the release door's ADR-0016 amendment of 2026-12-07, its note of 2026-12-11).
const THIRTY_ONE_4BIT: &str = "mlx/gemma-4-31b-it-4bit";

/// Google's 12B release in `BF16` (a directory, `gemma4_unified_text`) under the test-models directory: the 12B's shape,
/// every matrix and the tied word table `BF16` as released, read by the `BF16` products in the resident layout under the
/// engine's `2^8` widening (`GEMMA4_BF16_WIDEN`).
const TWELVE_BF16: &str = "hf-new/google__gemma-4-12b-it";

/// **The image a load of the E2B file carries**: its resident metadata (the serving crate's, the `decode-v1` binding)
/// and its weights and constants spans, every source's bytes copied from the file as stored.
pub(crate) struct Image {
    pub(crate) metadata: ResidentMetadata,
    pub(crate) weights: Vec<u8>,
    pub(crate) constants: Vec<u8>,
}

impl Image {
    /// The image of `model`: a GGUF file, or (a directory) an MLX release through [`Self::read_release`].
    pub(crate) fn read(model: &str) -> Self {
        if std::path::Path::new(tenta_test_models::path(model)).is_dir() {
            return Self::read_release(model);
        }
        use tenta_model_formats::{
            GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, GgufReadOutcome,
        };
        let path = tenta_test_models::path(model);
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
            assert_eq!(
                source.source_byte_length, source.destination_length,
                "{}",
                source.name
            );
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
        Self {
            metadata,
            weights,
            constants,
        }
    }

    /// **The image of a release directory** (MLX or `BF16`): its resident metadata through the release door, each affine
    /// matrix written into its resident steps from its codes and sidecars (`write_affine_resident`, exact, as the load
    /// writes it), every other source written into its destination layout (`write_resident_tensor`: a `BF16` matrix's
    /// interleaved steps, a vector copied as stored).
    fn read_release(model: &str) -> Self {
        use tenta_execution_artifact::{AffineScaleEncoding, AffineSource, write_affine_resident};
        let path = std::path::Path::new(tenta_test_models::path(model));
        let (document, files) = tenta_model_formats::read_release(path).expect("the release");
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
        let stored = |name: &str| {
            let source = metadata
                .sources
                .iter()
                .find(|source| source.name == name)
                .expect("a source");
            let mut bytes = vec![0_u8; source.source_byte_length as usize];
            files
                .read_exact_at(&mut bytes, source.source_byte_offset)
                .expect("the source's bytes");
            (bytes, source.source_encoding)
        };
        for source in &metadata.sources {
            if source.destination_length == 0 {
                continue;
            }
            let into = if source.destination_span == 0 {
                &mut weights
            } else {
                &mut constants
            };
            let at = source.destination_offset as usize;
            let destination = &mut into[at..at + source.destination_length as usize];
            let (codes, _) = stored(&source.name);
            if source.source_encoding == tenta_core_types::encoding_code::MLX_AFFINE_SOURCE {
                let (scales_name, biases_name) =
                    tenta_execution_artifact::affine_sidecar_names(&source.name).expect("a matrix");
                let ((scales, scale_encoding), (biases, _)) =
                    (stored(&scales_name), stored(&biases_name));
                let encoding = match scale_encoding {
                    0 => AffineScaleEncoding::F32,
                    1 => AffineScaleEncoding::Bf16,
                    _ => AffineScaleEncoding::F16,
                };
                write_affine_resident(
                    &AffineSource {
                        layout: tenta_schedule::dense::affine_of(source, AffineScaleEncoding::F32)
                            .expect("an affine setting"),
                        rows: source.source_dimensions[1] as usize,
                        columns: source.destination_columns as usize,
                        words: &codes,
                        scales: &scales,
                        biases: &biases,
                        encoding,
                    },
                    destination,
                )
                .expect("the affine steps");
            } else {
                tenta_execution_artifact::write_resident_tensor(source, &codes, destination)
                    .expect("the source's resident bytes");
            }
        }
        Self {
            metadata,
            weights,
            constants,
        }
    }

    /// The engine over this image on `context`'s card beside a test pool of `size`, the arena whole on the card.
    fn engine(&self, context: &NativeContext, size: PoolSize) -> Rig {
        self.engine_placed(context, size, false, false)
    }

    /// The engine over this image beside a test pool of `size`: the arena whole on the card, or (`table_in_host`) its
    /// head there and the per-layer token table's part in registered host pages, as `place_gather_part` places it
    /// where the card is short; its FP8 prompt products built where `fp8_prompt` says (a prompt word reads them).
    fn engine_placed(
        &self,
        context: &NativeContext,
        size: PoolSize,
        table_in_host: bool,
        fp8_prompt: bool,
    ) -> Rig {
        let [_, part] =
            tenta_execution_artifact::gemma4_weight_parts(&self.metadata).expect("the parts");
        let on_card = if table_in_host {
            part.offset as usize
        } else {
            self.weights.len()
        };
        let mut card = MemoryBuffer::allocate(
            context,
            (on_card as u64).next_multiple_of(4096),
            MemoryKind::DeviceData,
        )
        .expect("the weights arena");
        card.write(0, &self.weights[..on_card])
            .expect("the weights");
        let table = table_in_host.then(|| {
            let host = &self.weights[on_card..];
            let (mut pages, _) = MemoryBuffer::allocate_user_pages(
                context,
                (host.len() as u64).next_multiple_of(4096),
                MemoryKind::UserPages,
            )
            .expect("the table's host pages");
            pages.write(0, host).expect("the table");
            pages
        });
        let engine = Gemma4Engine::new(
            context,
            &self.metadata,
            Gemma4Weights {
                card: card.va(),
                card_bytes: card.size() as u64,
                table: table
                    .as_ref()
                    .map(|pages| (pages.va(), pages.size() as u64)),
                on_card: u64::MAX,
                stage: None,
            },
            &self.constants,
            size.positions,
            None,
            fp8_prompt,
        )
        .expect("the engine");
        let pool = TestPool::new(context, &engine, size);
        Rig {
            engine,
            pool,
            _weights: (card, table),
        }
    }
}

/// **The test's pool**: what the dense machinery's `SeatPool` gives the program in serving (a fixture, not an engine):
/// one key and one value arena a lane's slot (`Gemma4Engine::lanes`), a block table of a row a seat's lane, seats of
/// whole table rows and a free list. A lane holds its blocks from position zero and never drops one (a ring lane read
/// as a full one: the program reads a ring's window, so its bits are the ring's).
struct TestPool {
    /// The lanes a seat holds, a table row each.
    lanes: usize,
    /// What holds the arenas: the test's own buffers, or the dense engine's pool cut.
    _buffers: Vec<MemoryBuffer>,
    _cut: Vec<CacheArena>,
    keys: Vec<u64>,
    values: Vec<u64>,
    table: MemoryBuffer,
    row_bytes: u64,
    entries: usize,
    free: Vec<u32>,
    /// Each open seat's blocks, lane by lane, and the positions it holds.
    seats: Vec<Option<(Vec<Vec<u32>>, usize)>>,
}

/// The test pool's blocks (a lane's), seats and positions a seat reaches.
#[derive(Clone, Copy)]
struct PoolSize {
    blocks: usize,
    seats: usize,
    positions: usize,
}

impl TestPool {
    fn new(context: &NativeContext, engine: &Gemma4Engine, size: PoolSize) -> Self {
        let rows = engine.rows();
        let lanes = engine.lanes();
        let lane_count = lanes.lanes().len();
        let blocks = size.blocks * lane_count;
        let row_bytes = (rows.row_elements() * 2) as u64;
        let arena = || {
            let mut buffer = MemoryBuffer::allocate(
                context,
                (blocks as u64 * 16 * row_bytes).next_multiple_of(4096),
                MemoryKind::DeviceData,
            )
            .expect("an arena");
            buffer.zero().expect("zeroed");
            buffer
        };
        let entries = size.positions.div_ceil(16);
        let mut table = MemoryBuffer::allocate(
            context,
            ((size.seats * lane_count * entries * 4) as u64).next_multiple_of(4096),
            MemoryKind::DeviceData,
        )
        .expect("the table");
        table.zero().expect("zeroed");
        let keys: Vec<MemoryBuffer> = (0..lanes.width()).map(|_| arena()).collect();
        let values: Vec<MemoryBuffer> = (0..lanes.width()).map(|_| arena()).collect();
        Self {
            lanes: lane_count,
            keys: keys.iter().map(MemoryBuffer::va).collect(),
            values: values.iter().map(MemoryBuffer::va).collect(),
            _buffers: keys.into_iter().chain(values).collect(),
            _cut: Vec::new(),
            table,
            row_bytes,
            entries,
            free: (0..blocks as u32).rev().collect(),
            seats: vec![None; size.seats],
        }
    }

    /// The table rows of `seat`'s lanes, as a run names them.
    fn tables(&self, seat: usize) -> Vec<u64> {
        (0..self.lanes)
            .map(|lane| self.table.va() + ((seat * self.lanes + lane) * self.entries * 4) as u64)
            .collect()
    }

    /// `seat`'s every lane mapped through `end` positions (at most a row's entries), from the free list.
    fn map_through(&mut self, seat: usize, end: usize) -> std::io::Result<()> {
        let (entries, lanes) = (self.entries, self.lanes);
        let Some(Some((blocks, _))) = self.seats.get_mut(seat) else {
            return Err(std::io::Error::other("a seat that is not open"));
        };
        for (lane, held) in blocks.iter_mut().enumerate() {
            while held.len() < end.div_ceil(16).min(entries) {
                let Some(block) = self.free.pop() else {
                    return Err(std::io::Error::other("the test pool is short of blocks"));
                };
                let entry = (seat * lanes + lane) * entries + held.len();
                self.table
                    .write(entry * 4, &block.to_le_bytes())
                    .expect("the table");
                held.push(block);
            }
        }
        Ok(())
    }

    /// The positions `seat`'s lanes are mapped through.
    fn mapped(&self, seat: usize) -> usize {
        self.seats[seat]
            .as_ref()
            .and_then(|(blocks, _)| blocks.first())
            .map_or(0, |blocks| blocks.len() * 16)
    }

    /// **The pool the dense engine cuts for Gemma 4's rows** (`chunk::cut_dense_pool`, the one cut the Bielik program's
    /// constructor asks): a geometry whose row is `KvRows::row_elements`, a key and a value arena a `KvRows` row, half
    /// precision, `size.blocks` blocks behind `size.seats` regions of `size.positions`, and its block table, a row of
    /// `blocks_per_region` entries a seat.
    fn cut_by_the_dense_engine(
        context: &NativeContext,
        engine: &Gemma4Engine,
        size: PoolSize,
    ) -> Self {
        use crate::kernels::chunk::{
            DensePoolAsk, budget_baseline, cut_dense_pool, dense_geometry_of,
        };
        let rows = engine.rows();
        let lanes = engine.lanes();
        let lane_count = lanes.lanes().len();
        let blocks = size.blocks * lane_count;
        let geometry =
            dense_geometry_of(size.seats * lane_count, size.positions, rows.row_elements())
                .expect("the geometry");
        let pool = crate::kernels::chunk::KvPoolSize::Positions(blocks * 16);
        let cut = cut_dense_pool(DensePoolAsk {
            context,
            geometry,
            pool,
            started_with: budget_baseline(context, pool).expect("the baseline"),
            cache_layers: lanes.width(),
            kv_in_host: 0,
            streams: crate::kernels::catalogue::CacheStreams::HALF,
            budget: None,
            whole_on_one_card: true,
            rank_of_a_group: false,
            weights_stream: false,
            sequences: size.seats * lane_count,
            stage_sets: rows.stage_sets(lanes),
            block_offset: tenta_pool_runtime::BlockOffset::Bits64,
        })
        .expect("the dense engine's pool cut");
        assert_eq!(cut.key_cache.len(), lanes.width());
        assert_eq!(cut.map.pool_blocks(), blocks);
        // every arena spans the pool's blocks at the model's own row: a block is 16 positions of `row_elements` halves
        let block_bytes = (16 * rows.row_elements() * 2) as u64;
        for arena in cut.key_cache.iter().chain(&cut.value_cache) {
            assert!(
                arena.size() >= blocks as u64 * block_bytes,
                "an arena of {} bytes under {blocks} blocks of {block_bytes}",
                arena.size(),
            );
        }
        Self {
            lanes: lane_count,
            keys: cut.key_cache.iter().map(CacheArena::va).collect(),
            values: cut.value_cache.iter().map(CacheArena::va).collect(),
            table: cut.block_table,
            row_bytes: (rows.row_elements() * 2) as u64,
            entries: cut.map.blocks_per_region(),
            // (the highest blocks first: the steps reach the arenas' far ends)
            free: (0..blocks as u32).collect(),
            seats: vec![None; size.seats],
            _buffers: Vec::new(),
            _cut: cut.key_cache.into_iter().chain(cut.value_cache).collect(),
        }
    }

    fn view(&self) -> Gemma4PoolView {
        Gemma4PoolView {
            keys: self.keys.clone(),
            values: self.values.clone(),
            row_bytes: self.row_bytes,
            tiles: Vec::new(),
            codes: false,
        }
    }
}

/// One run the test asks: a seat of the test pool, its tokens, their first position and whether its logits are read.
struct Ask<'a> {
    seat: usize,
    tokens: &'a [u32],
    first: usize,
    logits: bool,
}

/// The engine and the test's pool.
struct Rig {
    engine: Gemma4Engine,
    pool: TestPool,
    /// The weights' memory the engine reads: the arena on the card and the table's host pages.
    _weights: (MemoryBuffer, Option<MemoryBuffer>),
}

impl Rig {
    fn open_seat(&mut self) -> Option<usize> {
        let free = self.pool.seats.iter().position(Option::is_none)?;
        self.pool.seats[free] = Some((vec![Vec::new(); self.pool.lanes], 0));
        Some(free)
    }

    fn close_seat(&mut self, seat: usize) {
        if let Some((blocks, _)) = self.pool.seats[seat].take() {
            self.pool.free.extend(blocks.into_iter().flatten().rev());
        }
    }

    fn held(&self, seat: usize) -> Option<usize> {
        self.pool.seats.get(seat)?.as_ref().map(|(_, held)| *held)
    }

    /// The asks' blocks mapped (the caller's room for the pass), then one step of the program; the seats hold the
    /// positions written after it.
    fn step(&mut self, asks: &[Ask<'_>]) -> std::io::Result<Vec<Option<Vec<f32>>>> {
        self.step_drawn(asks, &[]).map(|(rows, _)| rows)
    }

    /// [`Self::step`] with each row read answered as `draws` says.
    fn step_drawn(&mut self, asks: &[Ask<'_>], draws: &[RowDraw]) -> std::io::Result<StepAnswers> {
        for ask in asks {
            self.pool
                .map_through(ask.seat, ask.first + ask.tokens.len())?;
        }
        let runs: Vec<Gemma4Run<'_>> = asks
            .iter()
            .map(|ask| {
                let (_, held) = self.pool.seats[ask.seat].as_ref().expect("an open seat");
                Gemma4Run {
                    tables: self.pool.tables(ask.seat),
                    held: *held,
                    mapped: self.pool.mapped(ask.seat),
                    tokens: ask.tokens,
                    first: ask.first,
                    logits: if ask.logits {
                        RowsRead::Last
                    } else {
                        RowsRead::None
                    },
                }
            })
            .collect();
        let answers = self
            .engine
            .step_drawn(&self.pool.view(), &runs, None, draws)?;
        for ask in asks {
            if let Some(Some((_, held))) = self.pool.seats.get_mut(ask.seat) {
                *held = ask.first + ask.tokens.len();
            }
        }
        Ok(answers)
    }

    /// [`Self::step`]'s blocks mapped, then a pass of one token an ask left on the card behind the chained passes
    /// before it (`Gemma4Engine::chained_submit`), `sources[i]` the row of the pass before it whose pick is ask `i`'s
    /// token (or `CHAIN_SOURCE_NONE`), picked by `draws[i]`; the seats hold the positions written at once.
    fn chained(
        &mut self,
        asks: &[Ask<'_>],
        sources: &[u32],
        draws: &[RowDraw],
    ) -> std::io::Result<()> {
        for ask in asks {
            self.pool
                .map_through(ask.seat, ask.first + ask.tokens.len())?;
        }
        let runs: Vec<Gemma4Run<'_>> = asks
            .iter()
            .map(|ask| {
                let (_, held) = self.pool.seats[ask.seat].as_ref().expect("an open seat");
                Gemma4Run {
                    tables: self.pool.tables(ask.seat),
                    held: *held,
                    mapped: self.pool.mapped(ask.seat),
                    tokens: ask.tokens,
                    first: ask.first,
                    logits: RowsRead::Last,
                }
            })
            .collect();
        self.engine
            .chained_submit(&self.pool.view(), &runs, sources, draws)
            .map_err(|refused| match refused {
                crate::kernels::schedule::ChainRefused::Refused(error)
                | crate::kernels::schedule::ChainRefused::Failed(error) => error,
            })?;
        for ask in asks {
            if let Some(Some((_, held))) = self.pool.seats.get_mut(ask.seat) {
                *held = ask.first + ask.tokens.len();
            }
        }
        Ok(())
    }
}

fn card() -> NativeContext {
    NativeContext::open(crate::discovery::Device::First).expect("card 0")
}

/// `count` tokens of the vocabulary from `seed`, below the tokens the file reserves at its top.
pub(crate) fn tokens(count: usize, seed: u64) -> Vec<u32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 200_000) as u32 + 100
        })
        .collect()
}

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

const POOL: PoolSize = PoolSize {
    blocks: 256,
    seats: 4,
    positions: 2048,
};

/// Every logits row of one seat: its prompt in steps of `chunk` tokens (the last asking for logits), then each
/// decode token alone.
fn seat_rows(engine: &mut Rig, prompt: &[u32], chunk: usize, decodes: &[u32]) -> Vec<Vec<f32>> {
    let seat = engine.open_seat().expect("a seat");
    let mut rows = Vec::new();
    let mut at = 0;
    while at < prompt.len() {
        let end = (at + chunk).min(prompt.len());
        let answers = engine
            .step(&[Ask {
                seat,
                tokens: &prompt[at..end],
                first: at,
                logits: end == prompt.len(),
            }])
            .expect("a prompt step");
        if end == prompt.len() {
            rows.push(answers[0].clone().expect("the prompt's logits"));
        } else {
            assert!(answers[0].is_none());
        }
        at = end;
    }
    for (index, token) in decodes.iter().enumerate() {
        let answers = engine
            .step(&[Ask {
                seat,
                tokens: std::slice::from_ref(token),
                first: prompt.len() + index,
                logits: true,
            }])
            .expect("a decode step");
        rows.push(answers[0].clone().expect("the decode's logits"));
    }
    engine.close_seat(seat);
    rows
}

pub(crate) fn argmax(row: &[f32]) -> usize {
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
}

/// **The chat-template question the real-text check asks**: `<bos><|turn>user\nWhat is the capital of France?<turn|>\n
/// <|turn>model\n` as E2B's tokenizer writes it, llama.cpp's and the release's `tokenizers` alike
/// (`crates/tokenizer/tests/fixtures/gemma4-e2b-chat-corpus-v1.tsv`, `chat/en-user-only`).
pub(crate) const CAPITAL_OF_FRANCE: [u32; 16] = [
    2, 105, 2364, 107, 3689, 563, 506, 5279, 529, 7001, 236_881, 106, 107, 105, 4368, 107,
];

/// The oracle over `image` in a seat of 2,048 positions, its drift kept under the test-models directory.
pub(crate) fn oracle_of(image: &Image) -> OracleRows<'_> {
    OracleRows::of(
        &image.metadata,
        &image.constants,
        &image.weights,
        2048,
        "amd",
        tenta_test_models::path("oracle-rows").as_ref(),
    )
    .expect("the oracle")
}

/// **The engine answers each row of the CPU oracle's logits within twice the oracle's own drift on that row, and its
/// greedy token wherever the oracle's top two are no near-tie** (the 3090's ruling of 2026-12-03 for slices 5 and 6,
/// the near-tie tightened the same day): the oracle (the exact `f32` product since 2026-12-05) and its drift on a row,
/// the largest distance from its twelve draws (`gemma4_oracle::model_logits_drawn`: the norms' last-bit fault at three
/// phases in the exact arithmetic, then at nine patterns in AMD's declared one, `gemma4_oracle::DECLARED_ARITHMETIC`;
/// ADR-0016 amendment of 2026-12-05, one definition for every device), measured on the same rows. A row is a near-tie, reported and not failed, only where the
/// gap between the oracle's top two logits is smaller than twice that gap's largest change over the draws;
/// everywhere else the greedy token is equal. The drift is kept between runs (`OracleRows`); [`the_oracles_drift_is_kept`]
/// draws it without a card. Prompts of 1, 2, 8 and 64 tokens, one of 530 (past the sliding window of
/// 512 and two tiles of 256) with four decode tokens, and the real question of [`CAPITAL_OF_FRANCE`] in the chat
/// template with the oracle's own four greedy tokens after it, on E2B's image, on E4B's, on the 12B's and on the 31B's. The products are the dense engine's over half-precision activations (the amendment's slice 5 row as
/// amended on 2026-12-03), the norms, the gates and the attention the card's own reductions.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_engine_answers_the_cpu_oracle_within_its_tolerance() {
    let context = card();
    for model in [E2B, E4B, TWELVE, THIRTY_ONE] {
        engine_answers_the_oracle(&context, model);
    }
}

/// [`the_engine_answers_the_cpu_oracle_within_its_tolerance`] on `model`'s image.
fn engine_answers_the_oracle(context: &NativeContext, model: &str) {
    let image = Image::read(model);
    let oracle = oracle_of(&image);
    let cases = oracle_cases(&oracle, model);
    let mut engine = image.engine(context, POOL);
    let (mut past_the_bound, mut greedy_differing, mut near_ties) = (0, 0, 0);
    for (name, prompt, decodes) in &cases {
        let got = seat_rows(&mut engine, prompt, prompt.len(), decodes);
        let want = oracle.held(prompt, decodes).expect("the oracle");
        for (row, (got, held)) in got.iter().zip(&want).enumerate() {
            assert!(
                got.iter().all(|value| value.is_finite()),
                "{name} row {row}"
            );
            let (want, drift, bound) = (&held.logits, held.drift, held.bound());
            let (gap, gap_change, near_tie) = (held.gap(), held.gap_change, held.near_tie());
            let error = relative_to(got, want);
            let greedy_equal = argmax(got) == argmax(want);
            println!(
                "gemma4_engine_against_oracle model={model} case={name} prompt={} row={row} relative={error:.3e} \
                 oracle_drift={drift:.3e} bound={bound:.3e} top_two_gap={gap:.3e} gap_change={gap_change:.3e} \
                 greedy={} oracle_greedy={} near_tie={near_tie}",
                prompt.len(),
                argmax(got),
                argmax(want)
            );
            past_the_bound += usize::from(error > bound);
            if near_tie {
                near_ties += 1;
            } else {
                greedy_differing += usize::from(!greedy_equal);
            }
        }
    }
    println!(
        "gemma4_engine_against_oracle model={model} past_the_bound={past_the_bound} greedy_differing={greedy_differing} \
         near_ties={near_ties}"
    );
    assert_eq!(past_the_bound, 0, "{model}");
    assert_eq!(greedy_differing, 0, "{model}");
}

/// A case's name, its prompt and the decode tokens after it.
type OracleCase = (&'static str, Vec<u32>, Vec<u32>);

/// The cases of [`the_engine_answers_the_cpu_oracle_within_its_tolerance`] on `model`.
fn oracle_cases(oracle: &OracleRows<'_>, model: &str) -> Vec<OracleCase> {
    let mut cases: Vec<OracleCase> = [1_usize, 2, 8, 64]
        .into_iter()
        .map(|length| ("tokens", tokens(length, 3), Vec::new()))
        .collect();
    cases.push(("tokens", tokens(530, 3), tokens(4, 5)));
    // past the 12B's and the 31B's sliding window of 1,024
    if [TWELVE, TWELVE_BF16, THIRTY_ONE].contains(&model) {
        cases.push(("tokens", tokens(1100, 3), tokens(2, 5)));
    }
    let answer = oracle.greedy(&CAPITAL_OF_FRANCE, 4).expect("the oracle");
    cases.push(("capital-of-france", CAPITAL_OF_FRANCE.to_vec(), answer));
    cases
}

/// **The oracle's drift on every case of this module's tests is kept**: no card is opened, so an hour of the CPU's holds
/// none.
#[test]
#[ignore = "an hour of the CPU's; reads six Gemma 4 images"]
fn the_oracles_drift_is_kept() {
    for model in [E2B, E4B, TWELVE, THIRTY_ONE, THIRTY_ONE_4BIT, TWELVE_BF16] {
        let image = Image::read(model);
        let oracle = oracle_of(&image);
        for (name, prompt, decodes) in oracle_cases(&oracle, model) {
            let rows = oracle.held(&prompt, &decodes).expect("the oracle");
            let drift = rows.iter().fold(0.0_f64, |most, row| most.max(row.drift));
            println!(
                "oracle_drift model={model} case={name} prompt={} largest={drift:.3e}",
                prompt.len()
            );
        }
    }
}

/// **The gfx1201 golden**: the FNV-1a digest of every logits row's bits, each row finite, for the question of
/// [`CAPITAL_OF_FRANCE`] with the oracle's four greedy tokens after it, and for a prompt of 530 tokens with four decode
/// tokens; frozen from card 1 (an R9700, gfx1201) on 2026-12-03 with the products the dense engine's, the 530 tokens'
/// again the same day with the full layers' walk shared over `gemma4_walk_rule`'s ranges (its rows past the first range
/// fold the pairs; the question's rows all lie inside it and kept their digest), and again the same day with the sliding
/// layers' walk shared by four waves over ranges of 64 (the question's rows lie inside its first range and kept their
/// digest), and again on 2026-12-04 with both walks spread over workgroups (`gemma4_walk_rule`'s `groups` and
/// `sliding_groups`: the 530 tokens' rows past a sliding walk's first workgroup's 256 positions fold two workgroups; the
/// oracle's check held `past_the_bound=0`, two near-ties, no greedy token moved; the question kept its digest). Bits are
/// equal within an architecture, not across: another target keeps its own table. **E4B's** (slice 9) frozen from card 1 on
/// 2026-12-04 from finite rows, the same two cases (the oracle's greedy answer to the question is E2B's four tokens), its
/// rows held to the oracle's bound with the drift the largest of the three phases (`past_the_bound=0`, two near-ties, no
/// greedy token moved). **Both models' 530 tokens again on 2026-12-04** with the full layers' ranges of 128 positions
/// (`gemma4_walk_rule`'s gfx1201 row: their rows past 128 fold the pairs at other places; E2B's from
/// `0xefcd_2ccd_5b7d_a339`, E4B's from `0x37e7_72ca_91e1_d7e2`), the oracle's check held; the question's rows all lie
/// inside the first range and kept their digests. **The 12B's** frozen from card 1 on 2026-12-04 from finite rows, the
/// same two cases, its rows held to the oracle's bound (`past_the_bound=0`, ten near-ties on the random-token prompts,
/// no greedy token moved). **The 31B's** frozen from card 1 on 2026-12-05 from finite rows, the same two cases, its rows
/// held to the oracle's bound (`past_the_bound=0`, six near-ties, no greedy token moved). A digest moves only with a
/// numerics change the amendment names; a speed step never refills it.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_engines_logits_answer_the_gfx1201_golden() {
    const GOLDEN: [(&str, [(&str, u64); 2]); 4] = [
        (
            E2B,
            [
                ("capital-of-france", 0xab59_af0d_1833_89fe),
                ("tokens-530", 0x9e6b_ba64_efc0_389c),
            ],
        ),
        (
            E4B,
            [
                ("capital-of-france", 0x5360_7ece_d72a_7d60),
                ("tokens-530", 0x4133_9b3b_76aa_398b),
            ],
        ),
        (
            TWELVE,
            [
                ("capital-of-france", 0xa221_0f7a_d7b3_7c48),
                ("tokens-530", 0xf533_96aa_3c7b_632e),
            ],
        ),
        (
            THIRTY_ONE,
            [
                ("capital-of-france", 0x7cd0_502a_7b08_0a72),
                ("tokens-530", 0x472f_3992_e859_2078),
            ],
        ),
    ];
    let context = card();
    let mut moved = 0;
    for (model, golden) in GOLDEN {
        moved += golden_moved(&context, model, golden);
    }
    moved += deep_golden_moved(&context);
    assert_eq!(moved, 0, "a golden digest moved");
}

/// **The 31B's 4-bit MLX release answers the CPU oracle within its tolerance**:
/// [`the_engine_answers_the_cpu_oracle_within_its_tolerance`] on the release's image (the release door's ADR-0016 amendment of 2026-12-07, its note of 2026-12-11).
/// The oracle reads the affine planes in their resident steps (`gemma4_engine::affine_product`, the exact product of
/// `fma(s, q, b)`), the engine's products are the affine tiles over half-precision activations
/// (`gemma4_affine_tiles_answer_one_bits`). The 8-bit release's 32.6 GB of planes do not fit one card beside a pool: a
/// tensor group serves it.
#[test]
#[ignore = "opens /dev/kfd and reads the 31B's 4-bit MLX release"]
fn the_mlx_release_answers_the_cpu_oracle_within_its_tolerance() {
    engine_answers_the_oracle(&card(), THIRTY_ONE_4BIT);
}

/// **The 31B's 4-bit MLX release's gfx1201 golden**: [`the_engines_logits_answer_the_gfx1201_golden`]'s two cases on the
/// release; frozen from card 1 (an R9700, gfx1201) on 2026-12-11 from finite rows, its rows held to the oracle's bound
/// by [`the_mlx_release_answers_the_cpu_oracle_within_its_tolerance`].
#[test]
#[ignore = "opens /dev/kfd and reads the 31B's 4-bit MLX release"]
fn the_mlx_releases_logits_answer_the_gfx1201_golden() {
    const GOLDEN: [(&str, u64); 2] = [
        ("capital-of-france", 0x0f5d_df57_9514_98e8),
        ("tokens-530", 0xd063_7788_bead_953e),
    ];
    let moved = golden_moved(&card(), THIRTY_ONE_4BIT, GOLDEN);
    assert_eq!(moved, 0, "a golden digest moved");
}

/// **A seat's rows over an MLX release are the same bits alone, in a batch, in chunks and past the skip**:
/// [`a_seats_rows_are_the_same_bits_alone_in_a_batch_in_chunks_and_past_the_skip`] on the 31B's 4-bit release. A decode
/// step alone runs its one row as the sixteen-token affine tile's token zero, so every decode row alone against the
/// batch holds the engine's one-row choice to the tile's bits.
#[test]
#[ignore = "opens /dev/kfd and reads the 31B's 4-bit MLX release"]
fn an_mlx_releases_seat_rows_are_the_same_bits_alone_and_in_a_batch() {
    seat_rows_alone_and_in_a_batch(&card(), THIRTY_ONE_4BIT);
}

/// **The 12B's `BF16` release answers the CPU oracle within its tolerance**:
/// [`the_engine_answers_the_cpu_oracle_within_its_tolerance`] on the release's image (2026-12-15). The oracle reads the
/// `BF16` planes widened exactly (`gemma4_engine::bf16_product`); the engine's products are the `BF16` tiles over
/// half-precision activations, each weight times `2^8` narrowed to half (exact for every value of the release, whose
/// largest is 4.125), the sums times `2^-8`.
#[test]
#[ignore = "opens /dev/kfd and reads the 12B's BF16 release"]
fn the_bf16_release_answers_the_cpu_oracle_within_its_tolerance() {
    engine_answers_the_oracle(&card(), TWELVE_BF16);
}

/// **The 12B's `BF16` release's gfx1201 golden**: [`the_engines_logits_answer_the_gfx1201_golden`]'s two cases on the
/// release; frozen from card 0 (an R9700, gfx1201) on 2026-12-15 from finite rows, its rows held to the oracle's bound
/// by [`the_bf16_release_answers_the_cpu_oracle_within_its_tolerance`].
#[test]
#[ignore = "opens /dev/kfd and reads the 12B's BF16 release"]
fn the_bf16_releases_logits_answer_the_gfx1201_golden() {
    const GOLDEN: [(&str, u64); 2] = [
        ("capital-of-france", 0x014d_2b6c_599a_42e8),
        ("tokens-530", 0x699b_f9ee_5d56_455f),
    ];
    let moved = golden_moved(&card(), TWELVE_BF16, GOLDEN);
    assert_eq!(moved, 0, "a golden digest moved");
}

/// **A seat's rows over the 12B's `BF16` release are the same bits alone, in a batch, in chunks and past the skip**:
/// [`a_seats_rows_are_the_same_bits_alone_in_a_batch_in_chunks_and_past_the_skip`] on the release: every width's `BF16`
/// tile, a single row a sixteen-token tile's column.
#[test]
#[ignore = "opens /dev/kfd and reads the 12B's BF16 release"]
fn a_bf16_releases_seat_rows_are_the_same_bits_alone_and_in_a_batch() {
    seat_rows_alone_and_in_a_batch(&card(), TWELVE_BF16);
}

/// **The 31B's deep golden** (2026-12-08, the deep walk of `gemma4_walk_rule`): the digest of every logits row's bits, each
/// row finite, for a prompt of 8,300 tokens in steps of 512 with four decode tokens after it, its last rows and its
/// decode rows past the full layers' depth of 8,192 positions (their keys from there walked by sixteen units); frozen
/// from card 0 (an R9700, gfx1201) on 2026-12-08 from finite rows. The deep walk moved no other digest: every row of
/// the two cases above lies below the depth.
const THIRTY_ONE_DEEP: u64 = 0xcd26_bf0d_b97d_73d5;

/// The digest of [`THIRTY_ONE_DEEP`]'s case: 1 where it moved.
fn deep_golden_moved(context: &NativeContext) -> usize {
    let image = Image::read(THIRTY_ONE);
    let mut engine = image.engine(
        context,
        PoolSize {
            blocks: 640,
            seats: 1,
            positions: 8320,
        },
    );
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for (row, values) in seat_rows(&mut engine, &tokens(8300, 37), 512, &tokens(4, 41))
        .iter()
        .enumerate()
    {
        assert!(
            values.iter().all(|value| value.is_finite()),
            "deep row {row}"
        );
        for byte in values.iter().flat_map(|value| value.to_le_bytes()) {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    println!(
        "gemma4_golden model={THIRTY_ONE} case=tokens-8300 digest={hash:#018x} frozen={THIRTY_ONE_DEEP:#018x}"
    );
    usize::from(hash != THIRTY_ONE_DEEP)
}

/// The digests of `model`'s cases against `golden`: how many moved.
fn golden_moved(context: &NativeContext, model: &str, golden: [(&str, u64); 2]) -> usize {
    let image = Image::read(model);
    let mut engine = image.engine(context, POOL);
    let cases = [
        (CAPITAL_OF_FRANCE.to_vec(), vec![818, 5279, 529, 7001]),
        (tokens(530, 3), tokens(4, 5)),
    ];
    let mut moved = 0;
    for ((name, frozen), (prompt, decodes)) in golden.into_iter().zip(&cases) {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for (row, values) in seat_rows(&mut engine, prompt, prompt.len(), decodes)
            .iter()
            .enumerate()
        {
            assert!(
                values.iter().all(|value| value.is_finite()),
                "{name} row {row}"
            );
            for byte in values.iter().flat_map(|value| value.to_le_bytes()) {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        println!(
            "gemma4_golden model={model} case={name} digest={hash:#018x} frozen={frozen:#018x}"
        );
        moved += usize::from(hash != frozen);
    }
    moved
}

/// **A seat's rows are the same bits alone, in a batch of three, in chunks and with or without the skip**: three seats'
/// prompts (37, 300 and 5 tokens) and four decode steps, each alone; the three stepped together (the prompts in one
/// step, each decode step's three tokens in one step); the three again with each prompt a step after the one before, so a
/// step carries one seat's prompt rows beside the others' decode rows; the first seat's prompt in chunks of 16 (the last
/// of five); and the batch again with the skip off (every row carried through the shared layers).
///
/// **Mutation caught.** The skip's kept rows read from the wave's first rows instead of the rows read moves the
/// batch's prompt logits.
#[test]
#[ignore = "opens /dev/kfd"]
fn a_seats_rows_are_the_same_bits_alone_in_a_batch_in_chunks_and_past_the_skip() {
    let context = card();
    for model in [E2B, E4B, TWELVE, THIRTY_ONE] {
        seat_rows_alone_and_in_a_batch(&context, model);
    }
}

/// **[`a_seats_rows_are_the_same_bits_alone_in_a_batch_in_chunks_and_past_the_skip`] on the machine's second card**, over
/// the 12B and the 31B: a decode step alone runs the one-row `Q4_0` product (`Q40GemmF16T1c`) where the batch runs the
/// sixteen-token tile, so every decode row alone against the batch holds the one-row walk to the tile's bits.
#[test]
#[ignore = "opens /dev/kfd on card 1 and reads the Gemma 4 12B and 31B files"]
fn a_seats_rows_are_the_same_bits_alone_and_in_a_batch_on_the_second_card() {
    let context = NativeContext::open(crate::discovery::Device::Second).expect("card 1");
    for model in [TWELVE, THIRTY_ONE] {
        seat_rows_alone_and_in_a_batch(&context, model);
    }
}

/// [`a_seats_rows_are_the_same_bits_alone_in_a_batch_in_chunks_and_past_the_skip`] on `model`'s image.
fn seat_rows_alone_and_in_a_batch(context: &NativeContext, model: &str) {
    let image = Image::read(model);
    let mut engine = image.engine(context, POOL);
    let prompts = [tokens(37, 11), tokens(300, 13), tokens(5, 17)];
    let decodes = [tokens(4, 19), tokens(4, 23), tokens(4, 29)];
    let alone: Vec<Vec<Vec<u32>>> = prompts
        .iter()
        .zip(&decodes)
        .map(|(prompt, decode)| {
            seat_rows(&mut engine, prompt, prompt.len(), decode)
                .iter()
                .map(|row| bits(row))
                .collect()
        })
        .collect();
    let chunked: Vec<Vec<u32>> = seat_rows(&mut engine, &prompts[0], 16, &decodes[0])
        .iter()
        .map(|row| bits(row))
        .collect();
    // the three seats stepped together, seat `i` beginning its prompt at step `i · lag`: with a lag of one, a step
    // carries one seat's prompt beside the others' decode rows
    let together = |engine: &mut Rig, lag: usize| -> Vec<Vec<Vec<u32>>> {
        let seats: Vec<usize> = (0..3)
            .map(|_| engine.open_seat().expect("a seat"))
            .collect();
        let mut got = vec![Vec::new(), Vec::new(), Vec::new()];
        for step in 0..=decodes[0].len() + 2 * lag {
            let mut asked = Vec::new();
            let runs: Vec<Ask<'_>> = (0..3)
                .filter_map(|index| {
                    let own = step.checked_sub(index * lag)?;
                    let ask = if own == 0 {
                        Ask {
                            seat: seats[index],
                            tokens: &prompts[index],
                            first: 0,
                            logits: true,
                        }
                    } else {
                        Ask {
                            seat: seats[index],
                            tokens: std::slice::from_ref(decodes[index].get(own - 1)?),
                            first: prompts[index].len() + own - 1,
                            logits: true,
                        }
                    };
                    asked.push(index);
                    Some(ask)
                })
                .collect();
            let answers = engine.step(&runs).expect("a step of three");
            for (index, answer) in asked.into_iter().zip(answers) {
                got[index].push(bits(&answer.expect("logits")));
            }
        }
        for seat in seats {
            engine.close_seat(seat);
        }
        got
    };
    let batch = together(&mut engine, 0);
    let mixed = together(&mut engine, 1);
    engine.engine.skip = false;
    let unskipped = together(&mut engine, 0);
    engine.engine.skip = true;
    let differing = |a: &[Vec<Vec<u32>>], b: &[Vec<Vec<u32>>]| -> usize {
        a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .map(|(x, y)| x.iter().zip(y).filter(|(x, y)| x != y).count())
            .sum()
    };
    let (batch_differing, skip_differing) =
        (differing(&alone, &batch), differing(&alone, &unskipped));
    let chunk_differing = differing(&alone[..1], &[chunked]);
    let mixed_differing = differing(&alone, &mixed);
    println!(
        "gemma4_engine_bits model={model} alone_against_batch={batch_differing} alone_against_mixed={mixed_differing} alone_against_chunks={chunk_differing} skip_against_none={skip_differing}"
    );
    assert_eq!(
        (
            batch_differing,
            mixed_differing,
            chunk_differing,
            skip_differing
        ),
        (0, 0, 0, 0)
    );
}

/// **A prompt past the sliding window and past a full walk's first workgroup answers the same bits whatever its
/// chunks**: a prompt of 1,100 tokens in one step (five waves, each a record whose rows start where the wave before
/// stopped), in chunks of 100 and in chunks of 77 (neither a multiple of a tile of sixteen, so a chunk's rows start at
/// every offset of the key grid and a tile of queries holds rows of two chunks' grids), then two decode tokens; every
/// logits row of each is the one-step prompt's bits. Its rows past 256 positions fold a sliding walk's two workgroups,
/// its rows past 1,024 a full walk's (`gemma4_walk_rule`'s `groups`), so the prompt's tiles and the decode's rows of one
/// are the same bits.
///
/// **Mutation caught.** The walk's end counted from a tile's first query rather than its last stops a chunk's later
/// rows one key tile short where the chunk starts off the grid; a spread walk's fold in arrival order rather than
/// workgroup order.
#[test]
#[ignore = "opens /dev/kfd"]
fn a_long_prompt_answers_the_same_bits_at_every_chunk_alignment() {
    let context = card();
    for model in [E2B, E4B, TWELVE] {
        long_prompt_at_every_alignment(&context, model);
    }
}

/// [`a_long_prompt_answers_the_same_bits_at_every_chunk_alignment`] on `model`'s image.
fn long_prompt_at_every_alignment(context: &NativeContext, model: &str) {
    let image = Image::read(model);
    let mut engine = image.engine(context, POOL);
    let prompt = tokens(1_100, 31);
    let decodes = tokens(2, 37);
    let rows_of = |engine: &mut Rig, chunk: usize| -> Vec<Vec<u32>> {
        seat_rows(engine, &prompt, chunk, &decodes)
            .iter()
            .map(|row| bits(row))
            .collect()
    };
    let whole = rows_of(&mut engine, prompt.len());
    for chunk in [100_usize, 77] {
        let got = rows_of(&mut engine, chunk);
        let differing: usize = whole
            .iter()
            .zip(&got)
            .map(|(a, b)| a.iter().zip(b).filter(|(a, b)| a != b).count())
            .sum();
        println!(
            "gemma4_engine_chunks model={model} prompt={} chunk={chunk} rows={} differing={differing}",
            prompt.len(),
            got.len()
        );
        assert_eq!(got.len(), whole.len());
        assert_eq!(differing, 0, "chunks of {chunk}");
    }
}

/// **The position promise refuses a run before any effect**: a run starting past what its seat holds, a run past the
/// positions the caller mapped for it, a token past the vocabulary, a pool not laid out by the model's rows, one seat
/// named twice in a step and a second run whose table row overlaps the first's (a staged row one entry in) are each
/// refused by name; the seat steps on after them with the bits a fresh step answers.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_position_promise_refuses_a_run_before_any_effect() {
    let image = Image::read(E2B);
    let context = card();
    let mut rig = image.engine(
        &context,
        PoolSize {
            blocks: 8,
            seats: 2,
            positions: 2048,
        },
    );
    let prompt = tokens(40, 31);
    let seat = rig.open_seat().expect("a seat");
    let ask_once = [Ask {
        seat,
        tokens: &prompt,
        first: 0,
        logits: true,
    }];
    let want = rig.step(&ask_once).expect("a prompt")[0]
        .clone()
        .expect("logits");
    let view = rig.pool.view();
    let tables = rig.pool.tables(seat);
    let run = |tokens: &'static [u32], first: usize, held: usize, mapped: usize| Gemma4Run {
        tables: tables.clone(),
        held,
        mapped,
        tokens,
        first,
        logits: RowsRead::Last,
    };
    let mut narrow = view.clone();
    narrow.row_bytes /= 2;
    let refusals = [
        rig.engine.step(&view, &[run(&[100], 41, 40, 48)], None),
        rig.engine.step(&view, &[run(&[100; 9], 40, 40, 48)], None),
        rig.engine.step(&view, &[run(&[262_144], 40, 40, 48)], None),
        rig.engine.step(&narrow, &[run(&[100], 40, 40, 48)], None),
        rig.engine.step(
            &view,
            &[run(&[100], 40, 40, 48), run(&[101], 40, 40, 48)],
            None,
        ),
        rig.engine.step(
            &view,
            &[
                run(&[100], 40, 40, 48),
                Gemma4Run {
                    tables: tables.iter().map(|table| table + 4).collect(),
                    ..run(&[101], 0, 0, 16)
                },
            ],
            None,
        ),
    ];
    for answer in &refusals {
        if let Err(error) = answer {
            println!("gemma4_engine_refusal {error}");
        }
    }
    assert_eq!(
        refusals.iter().filter(|answer| answer.is_err()).count(),
        refusals.len()
    );
    assert_eq!(rig.held(seat), Some(40));
    let again = rig.step(&ask_once).expect("the prompt again")[0]
        .clone()
        .expect("logits");
    assert_eq!(bits(&again), bits(&want));
}

/// **A step that fails part way has no effect**: one seat's decode row beside another seat's prompt of 600 rows (three
/// waves), the third wave failed by the engine's test fault after its dispatches are queued; the seats hold what they
/// held, and the same step stepped again answers the bits a rig that never saw the failure answers, running as many
/// dispatches as it does there.
///
/// **Mutation caught.** Without the discard the failed wave's queued dispatches run at the next step's flush (the bits
/// still agree: the next step rewrites every row they touch), so the next step runs more dispatches than the clean
/// rig's.
#[test]
#[ignore = "opens /dev/kfd"]
fn a_step_that_fails_part_way_has_no_effect() {
    let image = Image::read(E2B);
    let context = card();
    let first = tokens(40, 41);
    let decode = tokens(1, 43);
    let second = tokens(600, 47);
    let run = |rig: &mut Rig, fail: Option<usize>| {
        let (a, b) = (rig.open_seat().expect("a"), rig.open_seat().expect("b"));
        rig.step(&[Ask {
            seat: a,
            tokens: &first,
            first: 0,
            logits: true,
        }])
        .expect("a prompt");
        let both = [
            Ask {
                seat: a,
                tokens: &decode,
                first: 40,
                logits: true,
            },
            Ask {
                seat: b,
                tokens: &second,
                first: 0,
                logits: true,
            },
        ];
        if fail.is_some() {
            rig.engine.fail_after_waves = fail;
            let error = rig.step(&both).expect_err("the test fault");
            println!("gemma4_engine_failed_step {error}");
            assert_eq!((rig.held(a), rig.held(b)), (Some(40), Some(0)));
        }
        let before = rig.engine.dispatched();
        let answers = rig.step(&both).expect("the step");
        let ran = rig.engine.dispatched() - before;
        let rows = answers
            .into_iter()
            .map(|answer| bits(&answer.expect("logits")))
            .collect::<Vec<_>>();
        (rows, ran)
    };
    let mut clean = image.engine(&context, POOL);
    let want = run(&mut clean, None);
    drop(clean);
    let mut failed = image.engine(&context, POOL);
    let got = run(&mut failed, Some(2));
    println!(
        "gemma4_engine_after_failure dispatched={} clean={}",
        got.1, want.1
    );
    assert_eq!(got, want);
}

/// **The per-layer token table read from host memory answers the card's bits** (ADR-0016 amendment of 2026-12-02,
/// decision 5): with the arena's head on the card and the table's part in registered host pages (where
/// `place_gather_part` sends it when the card is short), a prompt of 300 tokens and four decode tokens answer every
/// logits bit of the arena whole on the card; a table part shorter than the table is refused.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_table_read_from_host_memory_answers_the_cards_bits() {
    let image = Image::read(E2B);
    let context = card();
    let (prompt, decodes) = (tokens(300, 53), tokens(4, 59));
    let mut whole = image.engine_placed(&context, POOL, false, false);
    let want: Vec<Vec<u32>> = seat_rows(&mut whole, &prompt, prompt.len(), &decodes)
        .iter()
        .map(|row| bits(row))
        .collect();
    drop(whole);
    let mut split = image.engine_placed(&context, POOL, true, false);
    let got: Vec<Vec<u32>> = seat_rows(&mut split, &prompt, prompt.len(), &decodes)
        .iter()
        .map(|row| bits(row))
        .collect();
    let differing: usize = want
        .iter()
        .flatten()
        .zip(got.iter().flatten())
        .filter(|(a, b)| a != b)
        .count();
    println!("gemma4_engine_table_in_host differing={differing}");
    assert_eq!(differing, 0);
    let [_, part] =
        tenta_execution_artifact::gemma4_weight_parts(&image.metadata).expect("the parts");
    let card_bytes = part.offset as usize;
    let mut card_arena = MemoryBuffer::allocate(
        &context,
        (card_bytes as u64).next_multiple_of(4096),
        MemoryKind::DeviceData,
    )
    .expect("the arena");
    card_arena
        .write(0, &image.weights[..card_bytes])
        .expect("the weights");
    let (short, _) =
        MemoryBuffer::allocate_user_pages(&context, 4096, MemoryKind::UserPages).expect("pages");
    let refused = Gemma4Engine::new(
        &context,
        &image.metadata,
        Gemma4Weights {
            card: card_arena.va(),
            card_bytes: card_arena.size() as u64,
            table: Some((short.va(), short.size() as u64)),
            on_card: u64::MAX,
            stage: None,
        },
        &image.constants,
        POOL.positions,
        None,
        false,
    );
    match refused {
        Ok(_) => panic!("a table part past its host pages was taken"),
        Err(refusal) => assert!(
            refusal.to_string().contains("lies outside its host part"),
            "{refusal}"
        ),
    }
}

/// **The dense engine's one pool cut holds Gemma 4's rows** (the owner's order of 2026-12-02: kind 16 in AMD's dense
/// machinery, not beside it): the pool `chunk::cut_dense_pool` cuts over the model's `KvRows` (9 rows of 512 for E2B,
/// half precision) and its block table answer two seats' prompts and decodes, stepped together, with the bits the
/// test's own pool answers.
///
/// **Mutation caught:** the geometry cut at half the model's row: the arenas span half the pool's blocks and the cut's
/// own size check fails (the bits alone did not catch it: the granule rounding kept the far blocks readable).
#[test]
#[ignore = "opens /dev/kfd"]
fn the_dense_engines_pool_cut_holds_gemma4s_rows_with_the_test_pools_bits() {
    let image = Image::read(E2B);
    let context = card();
    let first = tokens(70, 61);
    let second = tokens(33, 67);
    let decodes = tokens(3, 71);
    let run = |rig: &mut Rig| {
        let (a, b) = (rig.open_seat().expect("a"), rig.open_seat().expect("b"));
        let mut rows = Vec::new();
        let prompt = rig
            .step(&[
                Ask {
                    seat: a,
                    tokens: &first,
                    first: 0,
                    logits: true,
                },
                Ask {
                    seat: b,
                    tokens: &second,
                    first: 0,
                    logits: true,
                },
            ])
            .expect("the prompts");
        rows.extend(prompt.into_iter().map(|row| row.expect("logits")));
        for (index, token) in decodes.iter().enumerate() {
            let step = rig
                .step(&[
                    Ask {
                        seat: a,
                        tokens: std::slice::from_ref(token),
                        first: first.len() + index,
                        logits: true,
                    },
                    Ask {
                        seat: b,
                        tokens: std::slice::from_ref(token),
                        first: second.len() + index,
                        logits: true,
                    },
                ])
                .expect("a decode");
            rows.extend(step.into_iter().map(|row| row.expect("logits")));
        }
        rows
    };
    let want = run(&mut image.engine(&context, POOL));
    let mut cut = image.engine(&context, POOL);
    cut.pool = TestPool::cut_by_the_dense_engine(&context, &cut.engine, POOL);
    let got = run(&mut cut);
    let differing: usize = want
        .iter()
        .zip(&got)
        .map(|(want, got)| {
            bits(want)
                .iter()
                .zip(bits(got))
                .filter(|(a, b)| **a != *b)
                .count()
        })
        .sum();
    println!(
        "gemma4_engine_dense_pool_cut rows={} entries={} differing={differing}",
        cut.engine.rows().rows(),
        cut.pool.entries
    );
    assert_eq!(want.len(), got.len());
    assert_eq!(differing, 0);
}

/// **Gemma 4 as a program of the dense engine** (the owner's order of 2026-12-02): `NativePrefillEngine::with_gemma4`
/// cuts the engine's one pool over the model's rows, places the weights arena (whole on the card, and with the
/// per-layer token table alone in host memory under a card ask that ends where the table begins), and its step over
/// the engine's own seats and block table answers the bits of the program over the test pool, prompts and decodes of
/// two seats in one pass; and so does a card ask that leaves layers past the card (slice 5's host tier): 2 MiB short of
/// the table, and half the head before it, whose later layers the prompt pass (103 rows) copies to the staging slot and
/// the decode passes (2 rows) read in place.
///
/// Fails on: a row the engine's road maps differently from the test pool's (a seat's table row, the arenas' rows),
/// the table's host part read from the wrong address, a staged layer read at the wrong place in its slot or the slot
/// read for a layer it does not hold.
#[test]
#[ignore = "opens /dev/kfd on card 0 and reads the Gemma 4 E2B file"]
fn the_dense_engine_runs_gemma4s_program_with_the_test_pools_bits() {
    use crate::kernels::chunk::{CacheExtent, KvPoolSize, NativePrefillEngine};
    use tenta_core_types::seat::Seat;
    use tenta_placement::WeightsOnCard;
    let image = Image::read(E2B);
    let context = card();
    let first = tokens(70, 61);
    let second = tokens(33, 67);
    let decodes = tokens(3, 71);
    let asks = |index: Option<usize>| -> Vec<(usize, Vec<u32>, usize)> {
        match index {
            None => vec![(0, first.clone(), 0), (1, second.clone(), 0)],
            Some(index) => vec![
                (0, vec![decodes[index]], first.len() + index),
                (1, vec![decodes[index]], second.len() + index),
            ],
        }
    };
    let mut want = Vec::new();
    {
        let mut rig = image.engine(&context, POOL);
        let (a, b) = (rig.open_seat().expect("a"), rig.open_seat().expect("b"));
        assert_eq!((a, b), (0, 1));
        for index in std::iter::once(None).chain((0..decodes.len()).map(Some)) {
            let runs = asks(index);
            let step: Vec<Ask<'_>> = runs
                .iter()
                .map(|(seat, tokens, first)| Ask {
                    seat: *seat,
                    tokens,
                    first: *first,
                    logits: true,
                })
                .collect();
            want.extend(
                rig.step(&step)
                    .expect("a step")
                    .into_iter()
                    .map(|row| row.expect("logits")),
            );
        }
    }
    let [_, part] = tenta_execution_artifact::gemma4_weight_parts(&image.metadata).expect("parts");
    let extent = CacheExtent {
        regions: POOL.seats,
        positions: POOL.positions,
        pool: KvPoolSize::Positions(POOL.blocks * 16),
    };
    let dense = |on_card: WeightsOnCard| {
        NativePrefillEngine::with_gemma4(
            image.metadata.clone(),
            crate::kernels::working::CHUNK_TOKENS,
            extent,
            on_card,
            0,
            Some(context.clone()),
            None,
            None,
            false,
            crate::kernels::precision::TokenInt8::NONE,
            crate::kernels::catalogue::CacheStreams::HALF,
        )
    };
    // (the arena whole on the card; its table alone in host memory; and its tail past the card's 2 MiB short of the
    // table, the last layers' planes and the table read over the bus: slice 5's host tier)
    // and the card holding half the head before the table, its later layers copied to the staging slot once a pass
    let tail = part.offset - 2 * 1024 * 1024;
    let half = (part.offset / 2) & !(2 * 1024 * 1024 - 1);
    for (on_card, table_in_host) in [
        (WeightsOnCard::Whole, false),
        (WeightsOnCard::AtMost(part.offset), true),
        (WeightsOnCard::AtMost(tail), true),
        (WeightsOnCard::AtMost(half), true),
    ] {
        let mut engine = dense(on_card).expect("the dense engine");
        let placed = engine.placement().expect("the placement").0;
        // the split placement puts the table in host memory and nothing else: the card part ends at its offset; the
        // tail's, the table and the planes before it past the card's part
        if on_card == WeightsOnCard::AtMost(tail) || on_card == WeightsOnCard::AtMost(half) {
            let WeightsOnCard::AtMost(at_most) = on_card else {
                unreachable!()
            };
            assert!(placed.weights_on_card() <= at_most, "{placed:?}");
            assert!(
                placed.weights_in_host() > image.weights.len() as u64 - part.offset,
                "{placed:?}"
            );
        } else if table_in_host {
            assert!(placed.weights_in_host() > 0, "{placed:?}");
            assert_eq!(placed.weights_on_card(), part.offset, "{placed:?}");
        } else {
            assert_eq!(placed.weights_in_host(), 0, "{placed:?}");
        }
        engine.load_weights(0, &image.weights).expect("the weights");
        engine
            .make_gemma4_resident(&image.constants, None)
            .expect("the program");
        let mut got = Vec::new();
        for index in std::iter::once(None).chain((0..decodes.len()).map(Some)) {
            let runs = asks(index);
            let step: Vec<(Seat, &[u32], usize, RowsRead)> = runs
                .iter()
                .map(|(seat, tokens, first)| {
                    (
                        Seat::admitted(*seat),
                        tokens.as_slice(),
                        *first,
                        RowsRead::Last,
                    )
                })
                .collect();
            got.extend(
                engine
                    .gemma4_step(&step)
                    .expect("a step")
                    .into_iter()
                    .map(|row| row.expect("logits")),
            );
        }
        let differing: usize = want
            .iter()
            .zip(&got)
            .map(|(want, got)| {
                bits(want)
                    .iter()
                    .zip(bits(got))
                    .filter(|(a, b)| **a != *b)
                    .count()
            })
            .sum();
        println!(
            "gemma4_dense_program table_in_host={table_in_host} rows={} differing={differing} placement={placed:?}",
            got.len()
        );
        assert_eq!(want.len(), got.len());
        assert_eq!(differing, 0);
    }
    // **a verify pass** (the dense engine's `verify_rows`, the flattened streams of both seats): every decode token of
    // each seat in one run, each row the bits that token answered as a step of its own
    let mut engine = dense(WeightsOnCard::Whole).expect("the dense engine");
    engine.load_weights(0, &image.weights).expect("the weights");
    engine
        .make_gemma4_resident(&image.constants, None)
        .expect("the program");
    let prompts = asks(None);
    let step: Vec<(Seat, &[u32], usize, RowsRead)> = prompts
        .iter()
        .map(|(seat, tokens, first)| {
            (
                Seat::admitted(*seat),
                tokens.as_slice(),
                *first,
                RowsRead::Last,
            )
        })
        .collect();
    engine.gemma4_step(&step).expect("the prompts");
    let mut tokens = Vec::new();
    let mut streams = Vec::new();
    for (seat, prompt) in [(0_u32, first.len()), (1, second.len())] {
        for (index, token) in decodes.iter().enumerate() {
            tokens.push(*token);
            streams.push(crate::kernels::chunk::BatchStream {
                position: (prompt + index) as u32,
                region: seat,
            });
        }
    }
    engine
        .verify_rows(&tokens, &streams)
        .expect("the verify pass");
    let vocabulary = image.metadata.gemma4.as_ref().expect("block").vocabulary as usize;
    let mut verified = vec![vec![0.0_f32; vocabulary]; tokens.len()];
    let mut rows: Vec<&mut [f32]> = verified.iter_mut().map(Vec::as_mut_slice).collect();
    assert_eq!(
        engine
            .run_output_head_batch_logits_rows(&mut rows)
            .expect("the rows"),
        tokens.len()
    );
    // `want`: both prompts' rows, then each decode step's row of seat 0 and of seat 1
    let differing: usize = (0..2)
        .flat_map(|seat| (0..decodes.len()).map(move |index| (seat, index)))
        .map(|(seat, index)| &want[2 + 2 * index + seat])
        .zip(&verified)
        .map(|(want, got)| {
            bits(want)
                .iter()
                .zip(bits(got))
                .filter(|(a, b)| **a != *b)
                .count()
        })
        .sum();
    println!(
        "gemma4_dense_verify rows={} differing={differing}",
        verified.len()
    );
    assert_eq!(differing, 0);
    // **a run past its seat's holding** is refused before a block is mapped: seat 2 was never written, so a run at
    // position 32 of it reads blocks no step wrote; the seat still holds nothing after the refusal
    let past: &[u32] = &decodes[..1];
    let refusal = engine
        .gemma4_step(&[(Seat::admitted(2), past, 32, RowsRead::Last)])
        .expect_err("a run past its seat's holding");
    assert!(
        refusal
            .to_string()
            .contains("starting past what its seat holds"),
        "{refusal}"
    );
    assert!(
        engine
            .gemma4_step(&[(Seat::admitted(2), past, 0, RowsRead::Last)])
            .expect("the seat's first position")[0]
            .is_some()
    );
}

/// **The device's and the host's time of each phase of the cells** (`--diagnostics gpu-stamps`; diagnostic, never a
/// gate): one prompt of 2,048 tokens, one of 8,192, one of 32,768, then 32 decode steps of one seat, of eight and of
/// thirty-two seats, each seat past a 2,048-token prompt (the cells' decode ladder). The stamped run prices every dispatch on the card's clock (a
/// stamp before each one keeps every dispatch behind the one before it, as every Gemma 4 dispatch already is) and
/// splits each flush into the host's build, publish and wait; the unstamped run gives each phase's wall time without
/// the stamps' own cost. `model` is E2B's, E4B's or the 12B's file. The 12B's pool is 4,200 blocks (about 23 GB at its
/// 344,064 bytes a position): 32 seats of 2,080 positions, or the 32K prompt alone, the phases running one after another.
fn profile_the_phases(model: &str, stamped: bool) {
    if stamped {
        crate::diagnostics::gpu_stamps();
    }
    let context = card();
    let image = Image::read(model);
    let mut engine = image.engine(
        &context,
        PoolSize {
            blocks: if model == TWELVE {
                4_200
            } else {
                2_200 + 32 * 140
            },
            seats: 33,
            positions: 32_768 + 64,
        },
    );
    let phase = |engine: &mut Rig, name: &str, asks: &mut dyn FnMut(&mut Rig)| {
        engine.engine.report_profile("setup");
        let began = std::time::Instant::now();
        asks(engine);
        let seconds = began.elapsed().as_secs_f64();
        engine.engine.report_profile(name);
        eprintln!("tenta profile_wall phase={name} stamped={stamped} seconds={seconds:.4}");
    };
    for (name, length) in [
        ("prompt-2k", 2_048),
        ("prompt-8k", 8_192),
        ("prompt-32k", 32_768),
    ] {
        let prompt = tokens(length, length as u64);
        let seat = engine.open_seat().expect("a seat");
        phase(&mut engine, name, &mut |engine| {
            engine
                .step(&[Ask {
                    seat,
                    tokens: &prompt,
                    first: 0,
                    logits: true,
                }])
                .expect("the prompt");
        });
        engine.close_seat(seat);
    }
    for clients in [1_usize, 8, 32] {
        let seats: Vec<usize> = (0..clients)
            .map(|index| {
                let seat = engine.open_seat().expect("a seat");
                let prompt = tokens(2_048, 7 + index as u64);
                engine
                    .step(&[Ask {
                        seat,
                        tokens: &prompt,
                        first: 0,
                        logits: true,
                    }])
                    .expect("a prompt");
                seat
            })
            .collect();
        let name = format!("decode-{clients}");
        let steps = 32;
        phase(&mut engine, &name, &mut |engine| {
            for step in 0..steps {
                let held: Vec<[u32; 1]> = seats
                    .iter()
                    .map(|seat| [tokens(1, (step * 31 + seat) as u64)[0]])
                    .collect();
                let asks: Vec<Ask<'_>> = seats
                    .iter()
                    .zip(&held)
                    .map(|(seat, token)| Ask {
                        seat: *seat,
                        tokens: token,
                        first: 2_048 + step,
                        logits: true,
                    })
                    .collect();
                engine.step(&asks).expect("a decode step");
            }
        });
        for seat in seats {
            engine.close_seat(seat);
        }
    }
}

#[test]
#[ignore = "opens /dev/kfd on card 0 and reads the Gemma 4 E2B file; a diagnostic profile"]
fn gemma4_phases_priced_by_the_device_stamps() {
    profile_the_phases(E2B, true);
}

#[test]
#[ignore = "opens /dev/kfd on card 0 and reads the Gemma 4 E2B file; a diagnostic profile"]
fn gemma4_phases_wall_time_without_stamps() {
    profile_the_phases(E2B, false);
}

#[test]
#[ignore = "opens /dev/kfd on card 0 and reads the Gemma 4 E4B file; a diagnostic profile"]
fn gemma4_e4b_phases_priced_by_the_device_stamps() {
    profile_the_phases(E4B, true);
}

#[test]
#[ignore = "opens /dev/kfd on card 0 and reads the Gemma 4 E4B file; a diagnostic profile"]
fn gemma4_e4b_phases_wall_time_without_stamps() {
    profile_the_phases(E4B, false);
}

#[test]
#[ignore = "opens /dev/kfd on card 0 and reads the Gemma 4 12B file; a diagnostic profile"]
fn gemma4_12b_phases_priced_by_the_device_stamps() {
    profile_the_phases(TWELVE, true);
}

#[test]
#[ignore = "opens /dev/kfd on card 0 and reads the Gemma 4 12B file; a diagnostic profile"]
fn gemma4_12b_phases_wall_time_without_stamps() {
    profile_the_phases(TWELVE, false);
}

/// **A decode step of 32 seats over a pool whose blocks lie in order, and over one whose blocks are scattered**
/// (diagnostic, never a gate): 32 seats each past a 2,048-token prompt, then 32 decode steps of all 32, timed on the
/// wall, the pool's free list handed out ascending or in a fixed scatter (block `i` taken `i * 7919` modulo the pool's
/// blocks, a stride coprime with them). Served, a seat's blocks come from a free list that many seats draw on.
fn decode_over_a_scattered_pool(model: &str, scattered: bool) {
    let context = card();
    let image = Image::read(model);
    let mut engine = image.engine(
        &context,
        PoolSize {
            blocks: 4_200,
            seats: 33,
            positions: 2_048 + 64,
        },
    );
    if scattered {
        let blocks = engine.pool.free.len();
        assert_eq!(gcd(7_919, blocks), 1, "the stride is coprime with the pool");
        engine.pool.free = (0..blocks)
            .map(|index| ((index * 7_919) % blocks) as u32)
            .rev()
            .collect();
    }
    let seats: Vec<usize> = (0..32_usize)
        .map(|index| {
            let seat = engine.open_seat().expect("a seat");
            let prompt = tokens(2_048, 7 + index as u64);
            engine
                .step(&[Ask {
                    seat,
                    tokens: &prompt,
                    first: 0,
                    logits: true,
                }])
                .expect("a prompt");
            seat
        })
        .collect();
    let began = std::time::Instant::now();
    let steps = 32;
    for step in 0..steps {
        let held: Vec<[u32; 1]> = seats
            .iter()
            .map(|seat| [tokens(1, (step * 31 + seat) as u64)[0]])
            .collect();
        let asks: Vec<Ask<'_>> = seats
            .iter()
            .zip(&held)
            .map(|(seat, token)| Ask {
                seat: *seat,
                tokens: token,
                first: 2_048 + step,
                logits: true,
            })
            .collect();
        engine.step(&asks).expect("a decode step");
    }
    let seconds = began.elapsed().as_secs_f64();
    eprintln!(
        "tenta decode_pool model={model} scattered={scattered} seats=32 steps={steps} ms_a_step={:.2}",
        seconds * 1_000.0 / steps as f64
    );
}

const fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

#[test]
#[ignore = "opens /dev/kfd on card 0 and reads the Gemma 4 12B file; a diagnostic"]
fn gemma4_12b_decode_over_a_pool_in_order_and_scattered() {
    decode_over_a_scattered_pool(TWELVE, false);
    decode_over_a_scattered_pool(TWELVE, true);
}

/// **A pick made on the card is the one definition of the row it picks from** (ADR-0063, ABI 45 group 42): three
/// seats' decode rows answered whole, then the same step stepped again with the first row picked greedily, the second
/// drawn under its parameters and the third answered whole; the greedy record is `GreedyPickRepr::of_row` of the first
/// row, the drawn one `SampledPickRepr::of_row` of the second under the same parameters, and the third row the same
/// bits.
///
/// **Mutation caught.** A pick pointed at another row of the head (the record of the wrong seat), a sampled pick handed
/// the greedy program, or a record read before the pass that writes it (an armed record refused).
#[test]
#[ignore = "opens /dev/kfd"]
fn a_pick_on_the_card_is_the_one_definition_of_its_row() {
    use tenta_device::plugin::repr::{GreedyPickRepr, SampledPickRepr, SamplingParamsRepr};
    let image = Image::read(E2B);
    let context = card();
    let mut rig = image.engine(
        &context,
        PoolSize {
            blocks: 24,
            seats: 3,
            positions: 2048,
        },
    );
    let prompts = [tokens(40, 51), tokens(73, 53), tokens(17, 57)];
    let decode = [tokens(1, 61), tokens(1, 67), tokens(1, 71)];
    let seats: Vec<usize> = (0..3).map(|_| rig.open_seat().expect("a seat")).collect();
    for (seat, prompt) in seats.iter().zip(&prompts) {
        rig.step(&[Ask {
            seat: *seat,
            tokens: prompt,
            first: 0,
            logits: false,
        }])
        .expect("a prompt");
    }
    let asks: Vec<Ask<'_>> = seats
        .iter()
        .zip(prompts.iter().zip(&decode))
        .map(|(seat, (prompt, token))| Ask {
            seat: *seat,
            tokens: token,
            first: prompt.len(),
            logits: true,
        })
        .collect();
    let rows: Vec<Vec<f32>> = rig
        .step(&asks)
        .expect("the rows")
        .into_iter()
        .map(|row| row.expect("a row"))
        .collect();
    let params = SamplingParamsRepr {
        temperature: 0.8,
        top_p: 0.95,
        top_k: 64,
        soft_cap: 0.0,
        seed: 0x5eed,
        position: 41,
    };
    let (answered, picked) = rig
        .step_drawn(
            &asks,
            &[RowDraw::Greedy, RowDraw::Sampled(params), RowDraw::Row],
        )
        .expect("the picks");
    let want_greedy = GreedyPickRepr::of_row(&rows[0]);
    let want_sampled = SampledPickRepr::of_row(&rows[1], &params);
    println!(
        "gemma4_pick greedy={:?} sampled={:?} picked={picked:?}",
        want_greedy, want_sampled
    );
    assert_eq!(
        picked,
        vec![Picked::Greedy(want_greedy), Picked::Sampled(want_sampled)]
    );
    assert!(answered[0].is_none() && answered[1].is_none());
    assert_eq!(
        bits(answered[2].as_ref().expect("the third row")),
        bits(&rows[2])
    );
}

/// **A NaN hidden row on the 31B's FP8 prompt road reaches its own no-token pick and no other seat's row** (the rule
/// that a NaN propagates to the no-token pick on every road, for Gemma 4 31B's FP8 prompt mode): one token's embedding
/// is made NaN (a Q6_K block's scale, or a half-precision element where the image holds the table so), and a seat
/// whose 200-token prompt holds it at position 100 runs as a prompt word, its 256-token FP8 tile through every layer.
/// Its last row (100 positions past the NaN, reading its keys and values on the sliding and the full layers) answers a
/// row of nothing but NaN alone and the greedy pick's no-token record ([`GreedyPickRepr::NONE_TOKEN`]) alone and in a
/// batch; a second seat's prompt in the same step answers the bits it answers alone, every value finite but the
/// poisoned token's own logit (the head is the embedding's table).
///
/// **Mutations caught.** A token scale taken over the tile instead of the token (the NaN token's scale reaching every
/// row) or a walk that reads another seat's blocks makes the second seat's row NaN; a clamp that turned a NaN key code
/// into a number answers the first seat a finite row.
#[test]
#[ignore = "opens /dev/kfd"]
fn a_nan_hidden_row_on_the_fp8_prompt_road_reaches_its_own_no_token_pick() {
    use tenta_device::plugin::repr::GreedyPickRepr;
    const POISONED: u32 = 1_000;
    let mut image = Image::read(THIRTY_ONE);
    // the 31B's hidden row and Gemma 4's vocabulary
    let (hidden, vocabulary) = (5376_usize, 262_144_usize);
    let table = image
        .metadata
        .sources
        .iter()
        .find(|source| source.name == "token_embd.weight" && source.destination_span == 0)
        .expect("the embedding");
    let (at, bytes) = (
        table.destination_offset as usize,
        table.destination_length as usize,
    );
    assert!(bytes.is_multiple_of(vocabulary), "the table's rows");
    let row_bytes = bytes / vocabulary;
    let row = at + POISONED as usize * row_bytes;
    if row_bytes == hidden * 2 {
        // a half-precision table (either half form): its first element NaN
        image.weights[row..row + 2].copy_from_slice(&0x7fc0_u16.to_le_bytes());
    } else {
        // Q6_K: 210 bytes a 256-value block, its scale the last two
        assert_eq!(row_bytes, hidden / 256 * 210, "the table's encoding");
        image.weights[row + 208..row + 210].copy_from_slice(&0x7e00_u16.to_le_bytes());
    }
    let context = card();
    let mut rig = image.engine_placed(
        &context,
        PoolSize {
            blocks: 64,
            seats: 4,
            positions: 256,
        },
        false,
        true,
    );
    let mut poisoned = tokens(200, 83);
    poisoned[100] = POISONED;
    let clean = tokens(200, 89);
    assert!(!clean.contains(&POISONED));
    let prompt = |rig: &mut Rig, asks: &[(usize, &[u32])], draws: &[RowDraw]| -> StepAnswers {
        let asks: Vec<Ask<'_>> = asks
            .iter()
            .map(|(seat, tokens)| Ask {
                seat: *seat,
                tokens,
                first: 0,
                logits: true,
            })
            .collect();
        rig.engine.prompt_word = true;
        let answers = rig.step_drawn(&asks, draws).expect("a prompt word");
        rig.engine.prompt_word = false;
        answers
    };
    let seats: Vec<usize> = (0..4).map(|_| rig.open_seat().expect("a seat")).collect();
    let (rows, _) = prompt(&mut rig, &[(seats[0], &poisoned)], &[RowDraw::Row]);
    let alone = rows[0].clone().expect("the poisoned row");
    let (_, picked_alone) = prompt(&mut rig, &[(seats[1], &poisoned)], &[RowDraw::Greedy]);
    let (rows, _) = prompt(&mut rig, &[(seats[2], &clean)], &[RowDraw::Row]);
    let clean_alone = rows[0].clone().expect("the clean row");
    for seat in &seats {
        rig.close_seat(*seat);
    }
    let seats: Vec<usize> = (0..2).map(|_| rig.open_seat().expect("a seat")).collect();
    let (rows, picked_batch) = prompt(
        &mut rig,
        &[(seats[0], &poisoned), (seats[1], &clean)],
        &[RowDraw::Greedy, RowDraw::Row],
    );
    let clean_batch = rows[1].clone().expect("the clean row in the batch");
    let none = GreedyPickRepr::of_row(&alone);
    let nan = alone.iter().filter(|value| value.is_nan()).count();
    let differ = bits(&clean_alone)
        .iter()
        .zip(bits(&clean_batch))
        .filter(|(a, b)| **a != *b)
        .count();
    // (the head is the embedding's table, so every row's logit of the poisoned token is NaN)
    let finite_but_the_poisoned = |row: &[f32]| {
        row.iter()
            .enumerate()
            .all(|(token, value)| value.is_finite() != (token == POISONED as usize))
    };
    println!(
        "gemma4_fp8_nan_row nan={nan} of={} pick_alone={picked_alone:?} pick_batch={picked_batch:?} clean_finite_but_the_poisoned={} clean_differ={differ}",
        alone.len(),
        finite_but_the_poisoned(&clean_alone),
    );
    assert_eq!(nan, alone.len(), "the poisoned row holds a number");
    assert_eq!(none.token, GreedyPickRepr::NONE_TOKEN);
    assert_eq!(picked_alone, vec![Picked::Greedy(none)]);
    assert_eq!(picked_batch, vec![Picked::Greedy(none)]);
    assert!(finite_but_the_poisoned(&clean_alone));
    assert_eq!(differ, 0, "the clean seat's row moved beside the NaN row");
}

/// **A sampled pick under a soft-cap is the one definition of its capped row** (ABI 71, ADR-0016 amendment of
/// 2026-12-02 decision 8): three seats' decode rows answered whole, then the same step stepped again under caps of 30
/// (the model's), 4 and 0.5 (rows of logits large against the cap, where the tanh is far from the identity and rounds
/// many logits to one value) and four seeds each, two seats drawn and the third answered whole. Every drawn record is
/// `SampledPickRepr::of_row` of the raw row under the capped parameters (the token, its draws, the value's bits), the
/// row answered whole keeps the head's bits, and the cap moves picks off the uncapped draw's.
///
/// **Mutation caught.** The cap's dispatch dropped (the uncapped draw: the first wave, under the model's own cap of 30,
/// answers other tokens).
#[test]
#[ignore = "opens /dev/kfd on card 0 and reads the Gemma 4 E2B file"]
fn a_sampled_pick_under_a_soft_cap_is_the_one_definition_of_its_capped_row() {
    use tenta_device::plugin::repr::{SampledPickRepr, SamplingParamsRepr};
    let image = Image::read(E2B);
    let context = card();
    let mut rig = image.engine(
        &context,
        PoolSize {
            blocks: 24,
            seats: 3,
            positions: 2048,
        },
    );
    let prompts = [tokens(40, 151), tokens(73, 153), tokens(17, 157)];
    let decode = [tokens(1, 161), tokens(1, 167), tokens(1, 171)];
    let seats: Vec<usize> = (0..3).map(|_| rig.open_seat().expect("a seat")).collect();
    for (seat, prompt) in seats.iter().zip(&prompts) {
        rig.step(&[Ask {
            seat: *seat,
            tokens: prompt,
            first: 0,
            logits: false,
        }])
        .expect("a prompt");
    }
    let asks: Vec<Ask<'_>> = seats
        .iter()
        .zip(prompts.iter().zip(&decode))
        .map(|(seat, (prompt, token))| Ask {
            seat: *seat,
            tokens: token,
            first: prompt.len(),
            logits: true,
        })
        .collect();
    let rows: Vec<Vec<f32>> = rig
        .step(&asks)
        .expect("the rows")
        .into_iter()
        .map(|row| row.expect("a row"))
        .collect();
    let largest = rows
        .iter()
        .flatten()
        .fold(0.0_f32, |most, value| most.max(value.abs()));
    let (mut draws, mut moved) = (0_u32, 0_u32);
    for cap in [30.0_f32, 4.0, 0.5] {
        for seed in [0x5eed_u64, 7, 0xdead_beef, 1 << 40] {
            let params = |position: u64| SamplingParamsRepr {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 0,
                soft_cap: cap,
                seed,
                position,
            };
            let (first, second) = (params(41), params(42));
            let (answered, picked) = rig
                .step_drawn(
                    &asks,
                    &[
                        RowDraw::Sampled(first),
                        RowDraw::Sampled(second),
                        RowDraw::Row,
                    ],
                )
                .expect("the capped picks");
            let want = [
                SampledPickRepr::of_row(&rows[0], &first),
                SampledPickRepr::of_row(&rows[1], &second),
            ];
            assert_eq!(
                picked,
                vec![Picked::Sampled(want[0]), Picked::Sampled(want[1])],
                "cap {cap}, seed {seed:#x}"
            );
            assert!(answered[0].is_none() && answered[1].is_none());
            assert_eq!(
                bits(answered[2].as_ref().expect("the third row")),
                bits(&rows[2]),
                "cap {cap}: the row answered whole keeps the head's bits"
            );
            for (row, (params, pick)) in rows.iter().zip([first, second].iter().zip(&want)) {
                let plain = SampledPickRepr::of_row(
                    row,
                    &SamplingParamsRepr {
                        soft_cap: 0.0,
                        ..*params
                    },
                );
                draws += 1;
                moved += u32::from(plain.token != pick.token);
            }
        }
    }
    // the caps of a step are dispatched a run of adjacent rows under one cap at a time: a run broken by a row answered
    // whole, and adjacent rows under different caps, each still read their own capped rows
    let mut runs = 0_u32;
    for seed in [0x5eed_u64, 0xdead_beef] {
        let params = |cap: f32, position: u64| SamplingParamsRepr {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 0,
            soft_cap: cap,
            seed,
            position,
        };
        let (a, b) = (params(4.0, 41), params(4.0, 43));
        let (answered, picked) = rig
            .step_drawn(
                &asks,
                &[RowDraw::Sampled(a), RowDraw::Row, RowDraw::Sampled(b)],
            )
            .expect("a run broken by a whole row");
        assert_eq!(
            picked,
            vec![
                Picked::Sampled(SampledPickRepr::of_row(&rows[0], &a)),
                Picked::Sampled(SampledPickRepr::of_row(&rows[2], &b)),
            ],
            "seed {seed:#x}: a run broken by a whole row"
        );
        assert_eq!(
            bits(answered[1].as_ref().expect("the middle row")),
            bits(&rows[1]),
            "the whole row between two capped rows keeps the head's bits"
        );
        let mixed = [params(30.0, 41), params(0.5, 42), params(30.0, 43)];
        let (_, picked) = rig
            .step_drawn(&asks, &mixed.map(RowDraw::Sampled))
            .expect("adjacent rows under different caps");
        let want: Vec<Picked> = rows
            .iter()
            .zip(&mixed)
            .map(|(row, params)| Picked::Sampled(SampledPickRepr::of_row(row, params)))
            .collect();
        assert_eq!(
            picked, want,
            "seed {seed:#x}: adjacent rows under different caps"
        );
        runs += 1;
    }
    println!("gemma4_soft_cap largest={largest} draws={draws} moved={moved} runs={runs}");
    assert!(moved > 0, "the cap moved no pick of {draws}");
}

/// **A speculative row is judged on the card by the one definition** (ABI 46 group 42): three seats' decode rows
/// answered whole, then the same step stepped again with two rows judging a proposal and one answered whole, uncapped
/// and under the soft-caps of 30 and 4, over four seeds and five proposals a row (the drafter's own draw of sixteen
/// candidates, and the point masses of prompt lookup on the row's first, second and an unlikely token, and no
/// proposal: a run's last row). Every record is `SpeculativePickRepr::of_row` of the raw row, tokens are kept and
/// refused, and the row answered whole keeps the head's bits.
///
/// **Mutation caught.** The cap's dispatch skipping a judged row, or a judged row's record read as a sampled one.
#[test]
#[ignore = "opens /dev/kfd on card 0 and reads the Gemma 4 E2B file"]
fn a_speculative_row_is_judged_on_the_card_by_the_one_definition() {
    use crate::kernels::schedule::plain_speculative;
    use tenta_device::plugin::repr::{
        DraftProposalRepr, SPECULATIVE_KEPT, SPECULATIVE_RESIDUAL, SpeculativePickRepr,
    };
    let image = Image::read(E2B);
    let context = card();
    let mut rig = image.engine(
        &context,
        PoolSize {
            blocks: 24,
            seats: 3,
            positions: 2048,
        },
    );
    let prompts = [tokens(40, 151), tokens(73, 153), tokens(17, 157)];
    let decode = [tokens(1, 161), tokens(1, 167), tokens(1, 171)];
    let seats: Vec<usize> = (0..3).map(|_| rig.open_seat().expect("a seat")).collect();
    for (seat, prompt) in seats.iter().zip(&prompts) {
        rig.step(&[Ask {
            seat: *seat,
            tokens: prompt,
            first: 0,
            logits: false,
        }])
        .expect("a prompt");
    }
    let asks: Vec<Ask<'_>> = seats
        .iter()
        .zip(prompts.iter().zip(&decode))
        .map(|(seat, (prompt, token))| Ask {
            seat: *seat,
            tokens: token,
            first: prompt.len(),
            logits: true,
        })
        .collect();
    let rows: Vec<Vec<f32>> = rig
        .step(&asks)
        .expect("the rows")
        .into_iter()
        .map(|row| row.expect("a row"))
        .collect();
    let tops: Vec<Vec<u32>> = rows
        .iter()
        .map(|row| {
            let mut ranked: Vec<u32> = (0..row.len() as u32).collect();
            ranked.sort_unstable_by(|a, b| row[*b as usize].total_cmp(&row[*a as usize]));
            ranked.truncate(16);
            ranked
        })
        .collect();
    let (mut kept, mut refused, mut drawn) = (0_u32, 0_u32, 0_u32);
    for cap in [0.0_f32, 30.0, 4.0] {
        for seed in [0x5eed_u64, 7, 0xdead_beef, 1 << 40] {
            for kind in 0..5 {
                let judged = |row: usize| {
                    let params = SamplingParamsRepr {
                        temperature: 1.0,
                        top_p: 0.95,
                        top_k: 0,
                        soft_cap: cap,
                        seed,
                        position: 41 + row as u64,
                    };
                    // a drafter flatter than the row it drafts for, so some of its tokens are refused
                    let scores: Vec<f32> = tops[row]
                        .iter()
                        .map(|id| rows[row][*id as usize] / 2.0)
                        .collect();
                    let proposal = match kind {
                        0 => DraftProposalRepr::drawn(&tops[row], &scores, &params),
                        1 => Some(DraftProposalRepr::point(tops[row][0])),
                        2 => Some(DraftProposalRepr::point(tops[row][1])),
                        3 => Some(DraftProposalRepr::point(tops[row][15] ^ 1)),
                        _ => None,
                    };
                    (params, proposal)
                };
                let asked = [judged(0), judged(2)];
                let draw = |(params, proposal): &(_, Option<DraftProposalRepr>)| {
                    RowDraw::speculative(*params, proposal.as_ref(), rows[0].len())
                };
                let (answered, picked) = rig
                    .step_drawn(&asks, &[draw(&asked[0]), RowDraw::Row, draw(&asked[1])])
                    .expect("the judged step");
                assert_eq!(picked.len(), 2);
                for ((pick, (params, proposal)), row) in
                    picked.iter().zip(&asked).zip([&rows[0], &rows[2]])
                {
                    let record = match pick {
                        Picked::Judged(record) => *record,
                        Picked::Sampled(record) => plain_speculative(*record),
                        Picked::Greedy(record) => panic!("a scan of a judged row: {record:?}"),
                    };
                    let want = SpeculativePickRepr::of_row(row, params, proposal.as_ref());
                    assert_eq!(
                        (record.token, record.verdict, record.candidates),
                        (want.token, want.verdict, want.candidates),
                        "cap {cap}, seed {seed:#x}, proposal {kind}"
                    );
                    match want.verdict {
                        SPECULATIVE_KEPT => kept += 1,
                        SPECULATIVE_RESIDUAL => refused += 1,
                        _ => drawn += 1,
                    }
                }
                assert_eq!(
                    bits(answered[1].as_ref().expect("the middle row")),
                    bits(&rows[1]),
                    "the row answered whole keeps the head's bits"
                );
            }
        }
    }
    println!("gemma4_judged kept={kept} refused={refused} drawn={drawn}");
    assert!(kept > 0 && refused > 0 && drawn > 0);
}

/// **A chained greedy pass is the unchained greedy step, bit for bit** (ABI 44 group 41): three seats past their
/// prompts decode eight steps as ordinary greedy steps, each fed the pick before it; then the same seats again, from
/// the same prompts, as chained passes, each queued behind the one on the card and reading its picks there (`ChainIds`
/// from the pass before's page), the rows in another order every pass so a row reads its seat's pick by its source,
/// never by its place. Every record (the token, the candidates, the value's bits) is the unchained step's. Then one
/// seat alone, the one-row pass the served one-client decode runs, against its own unchained steps.
///
/// **Mutation caught.** A pass's ids read from its own page (no previous pick: token zero, then the armed word), the
/// gather pointed at the host's ids (the previous pick never read), a source taken as the row's own place, or the
/// lanes' row tables, records or pages shared (the pass behind overwrites the pass on the card).
#[test]
#[ignore = "opens /dev/kfd on card 0 and reads the Gemma 4 E2B file"]
fn a_chained_pass_is_the_unchained_greedy_step_bit_for_bit() {
    chained_passes_answer_the_unchained_picks(&[None, None, None], &[3, 1]);
}

/// **A chained pass of greedy and sampled rows is the unchained drawn step, bit for bit** (ABI 70, chained sampled
/// picks): one greedy seat and two seats sampled at other temperatures, bounds and seeds, each step's parameters at
/// its own draw counter, decode eight steps unchained (`step_drawn`), then again as chained passes in a turning row
/// order, each row reading its seat's pick of either kind on the card. Every record (greedy: the token, the candidates,
/// the value's bits; sampled: the token, the candidates, the draws) is the unchained step's. Then one sampled seat
/// alone.
///
/// **Mutation caught.** A chained pass's rows all drawn greedy (the sampled records read past the greedy ones), or a
/// sampled row's record read as a greedy record: the records differ from the unchained step's.
#[test]
#[ignore = "opens /dev/kfd on card 0 and reads the Gemma 4 E2B file"]
fn a_chained_pass_of_sampled_rows_is_the_unchained_drawn_step_bit_for_bit() {
    let draw = |temperature: f32, top_p: f32, top_k: u32, seed: u64| SamplingParamsRepr {
        temperature,
        top_p,
        top_k,
        soft_cap: 0.0,
        seed,
        position: 0,
    };
    chained_passes_answer_the_unchained_picks(
        &[
            None,
            Some(draw(0.8, 0.95, 0, 0x5eed)),
            Some(draw(1.3, 1.0, 40, 0x00dd_5eed)),
        ],
        &[3, 1],
    );
}

/// **The body of the two chained card tests**: `count` seats of `kinds` (`None` a greedy seat, `Some` a seat drawn
/// under its parameters, its counter moved on by its step) decode eight steps unchained and then chained, for each
/// count of `counts` (the first seats of `kinds`, or for a count of one the last), every record held to the unchained
/// step's.
fn chained_passes_answer_the_unchained_picks(
    kinds: &[Option<SamplingParamsRepr>; 3],
    counts: &[usize],
) {
    use crate::kernels::schedule::CHAIN_SOURCE_NONE;
    let image = Image::read(E2B);
    let context = card();
    let mut rig = image.engine(
        &context,
        PoolSize {
            blocks: 64,
            seats: 4,
            positions: 2048,
        },
    );
    let all_prompts = [tokens(37, 101), tokens(80, 103), tokens(19, 107)];
    let all_first = [tokens(1, 109)[0], tokens(1, 113)[0], tokens(1, 127)[0]];
    let steps = 8;
    let key = |record: &Picked| match record {
        Picked::Greedy(record) => (false, record.token, record.candidates, record.value),
        Picked::Sampled(record) => (true, record.token, record.candidates, record.draws),
        Picked::Judged(record) => panic!("a step of no draft judged one: {record:?}"),
    };
    for &count in counts {
        // a lone seat is the last of `kinds` (a sampled one where any is), several seats the first
        let picked_seats: Vec<usize> = if count == 1 {
            vec![2]
        } else {
            (0..count).collect()
        };
        let prompts: Vec<&Vec<u32>> = picked_seats
            .iter()
            .map(|index| &all_prompts[*index])
            .collect();
        let first: Vec<u32> = picked_seats.iter().map(|index| all_first[*index]).collect();
        let draw_of = |index: usize, step: usize| match kinds[picked_seats[index]] {
            None => RowDraw::Greedy,
            Some(params) => RowDraw::Sampled(SamplingParamsRepr {
                position: 17 + 3 * picked_seats[index] as u64 + step as u64,
                ..params
            }),
        };
        let open = |rig: &mut Rig| -> Vec<usize> {
            let seats: Vec<usize> = (0..count)
                .map(|_| rig.open_seat().expect("a seat"))
                .collect();
            for (seat, prompt) in seats.iter().zip(&prompts) {
                rig.step(&[Ask {
                    seat: *seat,
                    tokens: prompt,
                    first: 0,
                    logits: false,
                }])
                .expect("a prompt");
            }
            seats
        };
        // the unchained road: one drawn step a round, every seat fed its own pick
        let seats = open(&mut rig);
        let mut fed: Vec<u32> = first.clone();
        let mut want: Vec<Vec<(bool, u32, u32, u32)>> = vec![Vec::new(); count];
        for step in 0..steps {
            let held: Vec<[u32; 1]> = fed.iter().map(|token| [*token]).collect();
            let asks: Vec<Ask<'_>> = seats
                .iter()
                .enumerate()
                .map(|(index, seat)| Ask {
                    seat: *seat,
                    tokens: &held[index],
                    first: prompts[index].len() + step,
                    logits: true,
                })
                .collect();
            let draws: Vec<RowDraw> = (0..count).map(|index| draw_of(index, step)).collect();
            let (_, picked) = rig.step_drawn(&asks, &draws).expect("an unchained step");
            for (index, pick) in picked.iter().enumerate() {
                want[index].push(key(pick));
                fed[index] = key(pick).1;
            }
        }
        for seat in &seats {
            rig.close_seat(*seat);
        }
        // the chained road: every pass queued behind the one on the card, its rows in a turning order
        let seats = open(&mut rig);
        let mut got: Vec<Vec<(bool, u32, u32, u32)>> = vec![Vec::new(); count];
        // the order of the pass on the card: its row r is seat index order[r]
        let mut on_card: Option<Vec<usize>> = None;
        for step in 0..=steps {
            if step < steps {
                let order: Vec<usize> = (0..count).map(|row| (row + step) % count).collect();
                let held: Vec<[u32; 1]> = order
                    .iter()
                    .map(|index| [if step == 0 { first[*index] } else { 0 }])
                    .collect();
                let asks: Vec<Ask<'_>> = order
                    .iter()
                    .enumerate()
                    .map(|(row, index)| Ask {
                        seat: seats[*index],
                        tokens: &held[row],
                        first: prompts[*index].len() + step,
                        logits: true,
                    })
                    .collect();
                let sources: Vec<u32> = order
                    .iter()
                    .map(|index| match &on_card {
                        Some(before) => before
                            .iter()
                            .position(|seat| seat == index)
                            .expect("the seat in the pass before")
                            as u32,
                        None => CHAIN_SOURCE_NONE,
                    })
                    .collect();
                let draws: Vec<RowDraw> = order.iter().map(|index| draw_of(*index, step)).collect();
                rig.chained(&asks, &sources, &draws)
                    .expect("a chained pass");
                // the pass before is collected once this one is queued behind it
                if let Some(before) = on_card.replace(order) {
                    let (records, _) = rig.engine.complete_chained().expect("its picks");
                    for (row, index) in before.iter().enumerate() {
                        got[*index].push(key(&records[row]));
                    }
                }
            } else if let Some(before) = on_card.take() {
                let (records, _) = rig.engine.complete_chained().expect("the last picks");
                for (row, index) in before.iter().enumerate() {
                    got[*index].push(key(&records[row]));
                }
            }
        }
        println!("gemma4_chained seats={count} picks={got:?}");
        assert_eq!(
            got, want,
            "{count} seats: the chained picks against the unchained"
        );
        for seat in &seats {
            rig.close_seat(*seat);
        }
    }
}

/// **Gemma 4 12B's one-seat decode step with each family left out in turn** (a diagnostic, never a gate; the
/// coordinator's order of 2026-12-05): one seat past a 2,048-token prompt, 64 decode steps timed on the wall, unstamped,
/// first whole and then with the dispatches of one family not queued (`whisper_runner::ABLATED`). A step's time less
/// a family's ablated time is that family's cost in place.
#[test]
#[ignore = "opens /dev/kfd on card 0 and reads the Gemma 4 12B file; a diagnostic"]
fn gemma4_12b_one_seat_step_by_family_in_place() {
    one_seat_step_by_family(TWELVE);
}

/// [`gemma4_12b_one_seat_step_by_family_in_place`] over the 31B (a diagnostic, never a gate).
#[test]
#[ignore = "opens /dev/kfd on card 0 and reads the Gemma 4 31B file; a diagnostic"]
fn gemma4_31b_one_seat_step_by_family_in_place() {
    one_seat_step_by_family(THIRTY_ONE);
}

/// [`gemma4_31b_one_seat_step_by_family_in_place`] on the machine's second card, so it runs beside another session's
/// work on the first (a diagnostic, never a gate).
#[test]
#[ignore = "opens /dev/kfd on card 1 and reads the Gemma 4 31B file; a diagnostic"]
fn gemma4_31b_one_seat_step_by_family_on_the_second_card() {
    one_seat_step_by_family_on(THIRTY_ONE, crate::discovery::Device::Second);
}

/// **The device's time of each dispatch of a one-seat decode step** (`--diagnostics gpu-stamps`; a diagnostic, never a
/// gate): one seat past a 2,048-token prompt, 32 decode steps, each dispatch priced on the card's clock by its label
/// (a product's kind and shape, a program's name).
#[test]
#[ignore = "opens /dev/kfd on card 0 and reads the Gemma 4 12B file; a diagnostic"]
fn gemma4_12b_one_seat_step_priced_by_the_device_stamps() {
    one_seat_step_stamped(TWELVE);
}

/// [`gemma4_12b_one_seat_step_priced_by_the_device_stamps`] over the 31B (a diagnostic, never a gate).
#[test]
#[ignore = "opens /dev/kfd on card 0 and reads the Gemma 4 31B file; a diagnostic"]
fn gemma4_31b_one_seat_step_priced_by_the_device_stamps() {
    one_seat_step_stamped(THIRTY_ONE);
}

/// One seat of `model` past a 2,048-token prompt on a pool of 4,096 positions.
fn one_seat_past_a_prompt(context: &NativeContext, image: &Image) -> (Rig, usize) {
    let mut engine = image.engine(
        context,
        PoolSize {
            blocks: 320,
            seats: 2,
            positions: 4_096,
        },
    );
    let seat = engine.open_seat().expect("a seat");
    let prompt = tokens(2_048, 7);
    engine
        .step(&[Ask {
            seat,
            tokens: &prompt,
            first: 0,
            logits: true,
        }])
        .expect("a prompt");
    (engine, seat)
}

fn one_seat_step_stamped(model: &str) {
    crate::diagnostics::gpu_stamps();
    let context = card();
    let image = Image::read(model);
    let (mut engine, seat) = one_seat_past_a_prompt(&context, &image);
    let mut at = 2_048;
    for (name, steps) in [("settle", 2), ("decode-1", 32)] {
        engine.engine.report_profile("setup");
        for _ in 0..steps {
            let token = [tokens(1, at as u64)[0]];
            engine
                .step(&[Ask {
                    seat,
                    tokens: &token,
                    first: at,
                    logits: true,
                }])
                .expect("a decode step");
            at += 1;
        }
        engine.engine.report_profile(name);
    }
}

/// **Gemma 4 31B's one-seat decode step priced by the device's stamps past a 1K, an 8K and a 32K prompt**, on the
/// machine's second card (`--diagnostics gpu-stamps`; a diagnostic, never a gate): each prompt written in chunks of
/// 2,048 to a fresh engine, then 2 settling and 32 timed decode steps, each dispatch priced by its label.
#[test]
#[ignore = "opens /dev/kfd on card 1 and reads the Gemma 4 31B file; a diagnostic"]
fn gemma4_31b_one_seat_step_stamped_by_context_on_the_second_card() {
    crate::diagnostics::gpu_stamps();
    let context = NativeContext::open(crate::discovery::Device::Second).expect("card 1");
    let image = Image::read(THIRTY_ONE);
    for length in [1_024_usize, 8_192, 32_768] {
        let positions = (length + 1_024).next_multiple_of(4_096);
        let mut engine = image.engine(
            &context,
            PoolSize {
                blocks: positions / 16 + 64,
                seats: 2,
                positions,
            },
        );
        let seat = engine.open_seat().expect("a seat");
        let prompt = tokens(length, 7);
        for first in (0..length).step_by(2_048) {
            let end = (first + 2_048).min(length);
            engine
                .step(&[Ask {
                    seat,
                    tokens: &prompt[first..end],
                    first,
                    logits: end == length,
                }])
                .expect("a prompt chunk");
        }
        let mut at = length;
        for (name, steps) in [("settle", 2), ("decode-1", 32)] {
            engine.engine.report_profile("setup");
            for _ in 0..steps {
                let token = [tokens(1, at as u64)[0]];
                engine
                    .step(&[Ask {
                        seat,
                        tokens: &token,
                        first: at,
                        logits: true,
                    }])
                    .expect("a decode step");
                at += 1;
            }
            engine
                .engine
                .report_profile(&format!("{name}-after-{length}"));
        }
    }
}

/// **The packets of a one-seat decode step that acquire nothing** (`kernels::fences`, a diagnostic): eight decode steps
/// past a 2,048-token prompt on the first card, the packets published and those that skipped their acquire.
#[test]
#[ignore = "opens /dev/kfd"]
fn gemma4_31b_one_seat_steps_skip_their_acquires_diagnostic() {
    for model in [E2B, THIRTY_ONE] {
        let context = NativeContext::open(crate::discovery::Device::First).expect("card 0");
        let image = Image::read(model);
        let (mut engine, seat) = one_seat_past_a_prompt(&context, &image);
        let before = engine.engine.acquires_skipped();
        for at in 2_048..2_048 + 8 {
            let token = [tokens(1, at as u64)[0]];
            engine
                .step(&[Ask {
                    seat,
                    tokens: &token,
                    first: at,
                    logits: true,
                }])
                .expect("a decode step");
        }
        let after = engine.engine.acquires_skipped();
        println!(
            "gemma4_acquires model={model} steps=8 packets={} skipped={}",
            after.1 - before.1,
            after.0 - before.0
        );
    }
}

fn one_seat_step_by_family(model: &str) {
    one_seat_step_by_family_on(model, crate::discovery::Device::First);
}

/// **The families a by-family diagnostic leaves out in turn**, each its programs' names (`whisper_runner::ABLATED`): every
/// tiled attention program, the 31B's and the shares' too (the list named only E2B's, E4B's and the 12B's before
/// 2026-12-07, so the 31B's attention was never left out).
fn ablation_families() -> Vec<(&'static str, Vec<String>)> {
    let names = |programs: &[&str]| programs.iter().map(|name| name.to_string()).collect();
    let attention: Vec<String> = crate::emitter::gemma4_program::Gemma4Kernel::ALL
        .into_iter()
        .filter(|kernel| kernel.tiled_shape().is_some())
        .map(|kernel| format!("{kernel:?}"))
        .collect();
    vec![
        ("whole", Vec::new()),
        (
            "q4_0-products",
            names(&["Q40", "Q40T48", "Q40T32", "Q40T16", "Q40T1c"]),
        ),
        (
            "head-q6_k",
            names(&["Q6", "Q6T48", "Q6T32", "Q6T16", "Q6T1c"]),
        ),
        ("norms", names(&["Norm", "NormWide", "HeadNorm"])),
        ("attention", attention),
        ("gelu", names(&["GeluGate"])),
        ("gather-scale", names(&["Gather", "ScaleAdd", "Half"])),
        (
            "picks-copy",
            names(&[
                "CopyFlat",
                "ArgmaxPick",
                "SampledPick",
                "SpeculativePick",
                "ChainIds",
                "SoftCap",
            ]),
        ),
        ("whole-again", Vec::new()),
    ]
}

fn one_seat_step_by_family_on(model: &str, device: crate::discovery::Device) {
    use crate::kernels::whisper_runner::ABLATED;
    let context = NativeContext::open(device).expect("the card");
    let image = Image::read(model);
    let (mut engine, seat) = one_seat_past_a_prompt(&context, &image);
    let steps = 64;
    let mut at = 2_048;
    for (name, programs) in ablation_families() {
        ABLATED.with(|ablated| *ablated.borrow_mut() = programs);
        // (one step to settle, then the timed ones)
        let timed = |count: usize, at: &mut usize, engine: &mut Rig| {
            let began = std::time::Instant::now();
            for _ in 0..count {
                let token = [tokens(1, *at as u64)[0]];
                engine
                    .step(&[Ask {
                        seat,
                        tokens: &token,
                        first: *at,
                        logits: true,
                    }])
                    .expect("a decode step");
                *at += 1;
            }
            began.elapsed().as_secs_f64()
        };
        timed(2, &mut at, &mut engine);
        let seconds = timed(steps, &mut at, &mut engine);
        eprintln!(
            "tenta gemma4_ablation family={name} steps={steps} ms_a_step={:.3}",
            seconds * 1e3 / steps as f64
        );
    }
    ABLATED.with(|ablated| ablated.borrow_mut().clear());
}

/// **Gemma 4 31B's 8K prompt with each family left out in turn**, on the machine's second card (a diagnostic, never a
/// gate): one seat's 8,192-token prompt timed on the wall, unstamped, whole and then with the dispatches of one family
/// not queued, a fresh seat each time. A prompt's time less a family's ablated time is that family's cost in place.
#[test]
#[ignore = "opens /dev/kfd on card 1 and reads the Gemma 4 31B file; a diagnostic"]
fn gemma4_31b_prompt_by_family_on_the_second_card() {
    use crate::kernels::whisper_runner::ABLATED;
    let context = NativeContext::open(crate::discovery::Device::Second).expect("the card");
    let image = Image::read(THIRTY_ONE);
    let length = 8_192;
    let mut engine = image.engine(
        &context,
        PoolSize {
            blocks: 640,
            seats: 2,
            positions: length + 64,
        },
    );
    let prompt = tokens(length, 7);
    for (name, programs) in ablation_families() {
        ABLATED.with(|ablated| *ablated.borrow_mut() = programs);
        let seat = engine.open_seat().expect("a seat");
        let began = std::time::Instant::now();
        engine
            .step(&[Ask {
                seat,
                tokens: &prompt,
                first: 0,
                logits: true,
            }])
            .expect("the prompt");
        let seconds = began.elapsed().as_secs_f64();
        engine.close_seat(seat);
        eprintln!(
            "tenta gemma4_prompt_ablation family={name} tokens={length} seconds={seconds:.4}"
        );
    }
    ABLATED.with(|ablated| ablated.borrow_mut().clear());
}

/// **A prompt pass cut at its layers' ends answers the bits of the pass run whole** (ABI 80, ADR-0013 amendment of
/// 2026-12-10 on a prompt pass cut by its layers): a seat's second prompt chunk run with a cut budget too short for one
/// layer stops after every segment, another seat's decode step runs between every two segments (its waves write the
/// residual scratch the cut kept its rows out of), and the same chunk asked again goes on from the layer it left; the
/// prompt's logits row and the decoder's rows are each the bits of the uncut road. A step of the cut seat's own that is
/// not the cut run gives the cut up, and the run asked again starts from its first layer with the same bits. E2B (its
/// per-layer inputs kept across the cut too) and the 31B, on card 1.
///
/// **Mutation caught.** A continuation that skips restoring the residual rows reads the decoder's last residual; a
/// cut whose last layer chains into the next layer's norm leaves the tile stale for the next segment.
#[test]
#[ignore = "opens /dev/kfd on card 1 and reads the Gemma 4 E2B and 31B files"]
fn a_prompt_pass_cut_at_its_layers_answers_the_uncut_bits() {
    let context = NativeContext::open(crate::discovery::Device::Second).expect("card 1");
    for model in [E2B, THIRTY_ONE] {
        prompt_pass_cut_bits(&context, model);
    }
}

/// [`a_prompt_pass_cut_at_its_layers_answers_the_uncut_bits`] on `model`'s image.
fn prompt_pass_cut_bits(context: &NativeContext, model: &str) {
    let image = Image::read(model);
    let mut engine = image.engine(context, POOL);
    let (prefix, chunk) = (tokens(200, 41), tokens(200, 43));
    let (decoder_prompt, decodes) = (tokens(60, 47), tokens(64, 53));
    // the cut seat's prompt and a decoder beside it, (cut) the chunk run in segments with a decode step between each
    let run = |engine: &mut Rig, cut: bool, abandon: bool| -> (Vec<u32>, Vec<Vec<u32>>, usize) {
        let (seat, decoder) = (
            engine.open_seat().expect("a seat"),
            engine.open_seat().expect("a seat"),
        );
        engine
            .step(&[Ask {
                seat,
                tokens: &prefix,
                first: 0,
                logits: false,
            }])
            .expect("the prefix");
        engine
            .step(&[Ask {
                seat: decoder,
                tokens: &decoder_prompt,
                first: 0,
                logits: false,
            }])
            .expect("the decoder's prompt");
        let (mut rows, mut segments, mut next) = (Vec::new(), 0, 0);
        let decode = |engine: &mut Rig, rows: &mut Vec<Vec<u32>>, next: &mut usize| {
            engine.engine.prompt_cut = None;
            let answers = engine
                .step(&[Ask {
                    seat: decoder,
                    tokens: std::slice::from_ref(&decodes[*next]),
                    first: decoder_prompt.len() + *next,
                    logits: true,
                }])
                .expect("a decode step");
            rows.push(bits(&answers[0].clone().expect("the decode's row")));
            *next += 1;
        };
        let answered = loop {
            engine.engine.prompt_cut = cut.then_some(std::time::Duration::from_nanos(1));
            match engine.step(&[Ask {
                seat,
                tokens: &chunk,
                first: prefix.len(),
                logits: true,
            }]) {
                Ok(answers) => break bits(&answers[0].clone().expect("the prompt's row")),
                Err(error) if crate::kernels::gemma4::is_prompt_pass_cut(&error) => {
                    segments += 1;
                    if abandon && segments == 3 {
                        // the cut seat's own other step: an empty run of no tokens is refused, so the cut is given
                        // up by a cut step of the decoder's (one kept set of rows), which runs whole
                        engine.engine.prompt_cut = Some(std::time::Duration::from_secs(1));
                        let answers = engine
                            .step(&[Ask {
                                seat: decoder,
                                tokens: std::slice::from_ref(&decodes[next]),
                                first: decoder_prompt.len() + next,
                                logits: true,
                            }])
                            .expect("a decode step");
                        rows.push(bits(&answers[0].clone().expect("the decode's row")));
                        next += 1;
                    } else {
                        decode(engine, &mut rows, &mut next);
                    }
                }
                Err(error) => panic!("the cut prompt step: {error}"),
            }
        };
        engine.engine.prompt_cut = None;
        while next < decodes.len() {
            decode(engine, &mut rows, &mut next);
        }
        engine.close_seat(seat);
        engine.close_seat(decoder);
        (answered, rows, segments)
    };
    let (whole, whole_rows, none) = run(&mut engine, false, false);
    let (cut, cut_rows, segments) = run(&mut engine, true, false);
    let (abandoned, abandoned_rows, again) = run(&mut engine, true, true);
    let differing = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(x, y)| x != y).count();
    let rows_differing = |a: &[Vec<u32>], b: &[Vec<u32>]| -> usize {
        a.iter().zip(b).map(|(x, y)| differing(x, y)).sum()
    };
    println!(
        "gemma4_prompt_cut model={model} segments={segments} abandoned_segments={again} prompt_cut={} prompt_abandoned={} decode_cut={} decode_abandoned={}",
        differing(&whole, &cut),
        differing(&whole, &abandoned),
        rows_differing(&whole_rows, &cut_rows),
        rows_differing(&whole_rows, &abandoned_rows),
    );
    assert_eq!(none, 0);
    // (a segment a layer up to the skip's layer, the layers past it in the last)
    assert!(segments >= 8, "{segments}");
    assert!(again > segments, "{again} against {segments}");
    assert_eq!(
        (
            differing(&whole, &cut),
            differing(&whole, &abandoned),
            rows_differing(&whole_rows, &cut_rows),
            rows_differing(&whole_rows, &abandoned_rows),
        ),
        (0, 0, 0, 0)
    );
}
