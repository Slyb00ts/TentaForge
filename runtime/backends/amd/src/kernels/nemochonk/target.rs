// =============================================================================
// File: target.rs
// Description: A loaded NemoChonk target with one seat: its upload, its bound matrices, its prompt blocks and its steps.
// Example: let mut target = upload.finish()?; let logits = target.prompt_block(&tokens, true)?;
// =============================================================================

use super::block::{ExpertBank, UNIT_ROWS, UnitLayer, VISIT_STRIDE, VISITS, VisitPlace};
use super::decode::{self, Cards, Desk, Lone, Model};
use super::host::{self, Attended, Decays, IndexNorm, Landed, QueryNorm, StoredRowDecoder, Team};
use super::lead::{UnitRoom, Units};
use super::matrix::lane_table;
use super::plan::{
    self, BlockBuffers, DECAYS, FAULT, HEAD_BANDS, HEAD_WORDS, HeadPlanes, ProductMatrix,
    ProductPair, RECURRENT_MATRICES, RecurrentHome, Sheet, SparseHome, Stages, TILE_TOKENS,
};
use super::price::{
    CardPrice, DENSE_PAIR, Directory, EXPERT_BANKS, GAIN, MatrixShape, NemochonkQuote,
    PlacedTensor, READOUT, ROUTED_MATRICES, SHARED_PAIR, SPARSE_MATRICES, TAPS, copy_end,
    index_room, mapped_bytes, named, residual_vectors,
};
use super::rows::VISIT_WORDS;
use super::sparse::{
    HEADS, INDEX_WORDS, LedPlanes, NANO_CHOSEN_POSITIONS, NANO_INDEX_COLUMNS, NANO_INDEX_HEADS,
    listed_at,
};
use super::{
    BLOCK_ROWS, LATENT_WORDS, NANO, PAIR_CARDS, QUERY_WORDS, STREAM_WORDS, malformed, other,
    refused,
};
use crate::kernels::program::Dispatch;
use crate::kernels::qwen::{DispatchRunner, SubmittedPlan};
use crate::memory::{ChargedAs, MemoryBuffer};
use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};
use tenta_core_types::ContentHash;
use tenta_execution_artifact::{
    COMPONENT_METADATA, MAX_CHUNK_BYTES, NEMOCHONK_EXPERTS, ResidentMetadataContext, chunk_hash,
    nemochonk_branches,
};
use tenta_schedule::nemochonk::{RowOperators, RowSpace, advance_rows, hand_out, prompt_cuts};
use tenta_tensor_parallel::nemochonk::{
    NanoGdpLayout, NanoRankLayout, NanoUpload, target_sparse_row,
};
use tenta_tensor_parallel::partition::{GRID_BLOCK_POSITIONS, slice_positions};

/// Words of a block's rows one host thread sends to a card at a time.
const SENT_WORDS: usize = TILE_TOKENS * STREAM_WORDS;

/// One card of the target. Each buffer has the size of its price.
pub(super) struct PairCard {
    /// The heads of the recurrent layers it steps.
    heads: Range<usize>,
    /// The rows of the readout it takes in a one-token step, from its copy.
    readout: Range<usize>,
    arena: MemoryBuffer,
    copies: Option<MemoryBuffer>,
    maps: BTreeMap<u32, MemoryBuffer>,
    input: MemoryBuffer,
    hidden: MemoryBuffer,
    staged: MemoryBuffer,
    table: MemoryBuffer,
    /// The staged results after their copy, in host memory.
    results: MemoryBuffer,
    /// Keys and values, where the card owns positions of the seat.
    sparse: Option<[MemoryBuffer; 2]>,
    /// The index rows of all positions, on the last card.
    index: Option<MemoryBuffer>,
    /// The recurrent planes, state matrices and past rows of the card's heads, where it has any.
    recurrence: Option<[MemoryBuffer; 3]>,
    pub(super) runner: DispatchRunner,
    /// The plan a one-token step has in flight.
    flight: Option<SubmittedPlan>,
}

/// A buffer of a priced size, refused where the allocator maps more.
fn priced(
    bytes: u64,
    allocate: impl FnOnce(u64) -> io::Result<MemoryBuffer>,
) -> io::Result<MemoryBuffer> {
    let buffer = allocate(bytes)?;
    if bytes == 0 || buffer.size() as u64 != mapped_bytes(bytes)? {
        return Err(refused("a buffer is not the size it was priced at"));
    }
    Ok(buffer)
}

impl PairCard {
    /// The prompt and decode paths share a queue. Poll both so a prompt
    /// does not immediately sleep on an event left by a previous step.
    /// The normal wait still checks retirement, handles faults and drains
    /// the pending plan on every exit, including a failed signal read.
    pub(super) fn finish_plan(
        &mut self,
        ticket: &SubmittedPlan,
        plan: &[Dispatch],
    ) -> io::Result<()> {
        let start = std::time::Instant::now();
        let observed = loop {
            match self.runner.deferred_done(ticket) {
                Ok(true) => break Ok(()),
                Err(error) => break Err(error),
                Ok(false) if start.elapsed() >= std::time::Duration::from_millis(50) => {
                    break Ok(());
                }
                Ok(false) => std::hint::spin_loop(),
            }
        };
        let waited = self.runner.wait_deferred(ticket, plan);
        waited.and(observed)
    }

    /// The seat's buffers are charged as `seat` says, which is the pool's word where the caller has their grant.
    fn open(
        runner: DispatchRunner,
        price: &CardPrice,
        results: u64,
        seat: ChargedAs,
    ) -> io::Result<Self> {
        let device = |bytes: u64| priced(bytes, |n| runner.allocate_device(n));
        let weights = |bytes: u64| Ok::<_, io::Error>(device(bytes)?.held_as(ChargedAs::Weights));
        let held = |bytes: u64, held| Ok::<_, io::Error>(device(bytes)?.held_as(held));
        let registry = tenta_quant::NumericRegistry::with_standard_formats().map_err(other)?;
        let mut maps = BTreeMap::new();
        for (&code, &bytes) in &price.maps {
            let lanes = lane_table(&registry, code)?;
            if lanes.len() as u64 != bytes {
                return Err(refused("a lane table is not the size it was priced at"));
            }
            let mut map = weights(bytes)?;
            map.write(0, &lanes)?;
            maps.insert(code, map);
        }
        let mut input = device(price.input)?;
        // A row that sees no more than it attends to reads the card's positions in order.
        let positions = (0..NANO_CHOSEN_POSITIONS as u32).flat_map(u32::to_le_bytes);
        input.write(0, &positions.collect::<Vec<_>>())?;
        let mut results = priced(results, |n| runner.allocate(n))?;
        results.write_u32_volatile(FAULT * 4, 0)?;
        let [keys, values, index] = price.sparse;
        let sparse = match [keys, values] {
            [0, 0] => None,
            [keys, values] => Some([held(keys, seat)?, held(values, seat)?]),
        };
        let mut recurrence = match price.recurrence {
            [0, 0, 0] => None,
            [planes, states, history] => Some([
                held(planes, ChargedAs::Fixed)?,
                held(states, seat)?,
                held(history, seat)?,
            ]),
        };
        if let Some([planes, ..]) = &mut recurrence {
            planes.write_f32(HeadPlanes::of(&price.heads).ones * 4, &[1.; 256])?;
        }
        Ok(Self {
            heads: price.heads.clone(),
            readout: price.readout.clone(),
            arena: weights(price.arena)?,
            copies: (price.copies > 0)
                .then(|| weights(price.copies))
                .transpose()?,
            maps,
            input,
            hidden: device(price.hidden)?,
            staged: device(price.staged)?,
            table: device(price.table)?,
            results,
            sparse,
            index: (index > 0).then(|| held(index, seat)).transpose()?,
            recurrence,
            runner,
            flight: None,
        })
    }
    fn buffers(&self) -> BlockBuffers {
        BlockBuffers {
            input: self.input.va(),
            hidden: self.hidden.va(),
            results: self.staged.va(),
        }
    }
    fn desk(&self) -> Desk {
        Desk {
            buffers: self.buffers(),
            host: self.results.va(),
        }
    }
    fn sheet(&self) -> Sheet {
        Sheet::at(self.table.va())
    }
    /// Writes token rows `first` words behind the start of the launch's rows. The card is idle.
    fn write_rows(&mut self, first: usize, rows: &[f32]) -> io::Result<()> {
        if first + rows.len() > plan::INPUT_WORDS - NANO_CHOSEN_POSITIONS {
            return Err(refused("the rows of a block pass their buffer"));
        }
        self.input
            .write_f32((NANO_CHOSEN_POSITIONS + first) * 4, rows)
    }
    /// Writes words of the activations, `word` words behind their start. The card is idle.
    fn note(&mut self, word: usize, words: impl Iterator<Item = u32>) -> io::Result<()> {
        let bytes = words.flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        self.hidden.write(word * 4, &bytes)
    }
    /// Puts the tile records of the next launches in place. The card is idle.
    fn record(&mut self, sheet: &Sheet) -> io::Result<()> {
        let bytes = sheet.bytes();
        if !bytes.is_empty() {
            self.table.write(0, &bytes)?;
        }
        Ok(())
    }
    /// The packets of a launch with its tile records in place. The card is idle.
    fn landed(
        &mut self,
        sheet: Option<&Sheet>,
        stages: Stages,
        words: usize,
    ) -> io::Result<Vec<Dispatch>> {
        if let Some(sheet) = sheet {
            self.record(sheet)?;
        }
        plan::landed(stages, self.results.va(), self.staged.va(), words)
    }
    /// Stores the keys and the values of consecutive rows from `local`. No packet in flight reads them.
    pub(super) fn store_run(&mut self, local: usize, codes: &[[u8; 640]]) -> io::Result<()> {
        let Some([keys, values]) = &mut self.sparse else {
            return Err(refused("a position on no card"));
        };
        keys.write(local * 256, &part_of(codes, 0..256))?;
        values.write(local * 256, &part_of(codes, 256..512))
    }
    /// Stores the index codes of consecutive positions from the index row `row`. No packet in flight reads them.
    pub(super) fn index_run(&mut self, row: usize, codes: &[[u8; 640]]) -> io::Result<()> {
        let index = self.index.as_mut();
        index
            .ok_or_else(|| refused("index codes for a card without the index"))?
            .write(row * NANO_INDEX_COLUMNS, &part_of(codes, 512..640))
    }
    /// Writes each row's exponents of the card's heads. A launch that reads no rate may run.
    fn write_exponents(&mut self, exponents: &[[f32; DECAYS]]) -> io::Result<()> {
        let rates = HeadPlanes::of(&self.heads).rates;
        let Some([planes, ..]) = &mut self.recurrence else {
            return Err(refused("exponents for a card without heads"));
        };
        for (row, exponents) in exponents.iter().enumerate() {
            planes.write_f32(rates.row(row) * 4, &exponents[self.heads.clone()])?;
        }
        Ok(())
    }
}

/// The same codes of every row, one row behind the other.
fn part_of(codes: &[[u8; 640]], run: Range<usize>) -> Vec<u8> {
    let rows = codes.iter().flat_map(|row| &row[run.clone()]);
    rows.copied().collect()
}

/// A copied range of the first card's arena, and where a card keeps it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Twin {
    pub(super) source: Range<u64>,
    pub(super) copy: u64,
}

/// The parts of a write of `length` bytes at `offset` that the copies want too: the bytes of the write, and where
/// they go. The twins ascend and do not overlap.
pub(super) fn twin_parts(twins: &[Twin], offset: u64, length: u64) -> Vec<(Range<usize>, usize)> {
    let end = offset.saturating_add(length);
    let first = twins.partition_point(|twin| twin.source.end <= offset);
    twins
        .iter()
        .skip(first)
        .take_while(|twin| twin.source.start < end)
        .map(|twin| {
            let (from, to) = (twin.source.start.max(offset), twin.source.end.min(end));
            let part = (from - offset) as usize..(to - offset) as usize;
            (part, (twin.copy + (from - twin.source.start)) as usize)
        })
        .collect()
}

/// Where the pieces of the card `rank` lie in the first arena and in its copies, by ascending source.
fn twins(
    directory: &Directory,
    layout: &NanoRankLayout,
    rank: usize,
    card: &CardPrice,
) -> io::Result<Vec<Twin>> {
    let mut twins = Vec::new();
    let mut end = 0u64;
    for piece in card.pieces(rank)? {
        let (rows, columns) = piece.shape;
        let stored = directory.shaped(&piece.name, rows, columns)?;
        let count = piece.rows.len();
        let (owner, local, bytes) = located(layout, stored, piece.rows)?;
        if owner != 0 {
            return Err(refused(&format!("{} is off the first card", piece.name)));
        }
        end = copy_end(end, stored, count)?;
        twins.push(Twin {
            source: local..local + bytes,
            copy: end - bytes,
        });
    }
    twins.sort_by_key(|twin| twin.source.start);
    Ok(twins)
}

/// Rank, arena offset and bytes of whole stored rows.
fn located(
    layout: &NanoRankLayout,
    stored: &PlacedTensor,
    rows: Range<usize>,
) -> io::Result<(usize, u64, u64)> {
    layout
        .locate_rows(
            stored.span,
            stored.offset,
            rows.start as u64,
            rows.len() as u64,
        )
        .map_err(other)
}

/// The destinations of a load.
struct Arenas {
    cards: Vec<PairCard>,
    /// Each card's copies.
    twins: Vec<Vec<Twin>>,
    /// The planes of the blocks on the matrix units, where they are priced.
    room: Option<UnitRoom>,
    fault: Fault,
}

impl Arenas {
    /// Places one authenticated part. What the copies of any card need goes to them from the same bytes.
    fn write(&mut self, rank: usize, offset: u64, bytes: &[u8]) -> io::Result<()> {
        let at = usize::try_from(offset).map_err(other)?;
        self.cards
            .get_mut(rank)
            .ok_or_else(|| refused("a write to no card"))?
            .arena
            .write(at, bytes)?;
        if rank != 0 {
            return Ok(());
        }
        for (card, twins) in self.cards.iter_mut().zip(&self.twins) {
            for (part, to) in twin_parts(twins, offset, bytes.len() as u64) {
                card.copies
                    .as_mut()
                    .ok_or_else(|| refused("a card without room for its copies"))?
                    .write(to, &bytes[part])?;
            }
        }
        Ok(())
    }
}

type Writer = fn(&mut Arenas, usize, u64, &[u8]) -> Result<(), String>;

/// A card's own refusal. The shared upload carries text, so the error waits here for the caller.
type Fault = Arc<Mutex<Option<io::Error>>>;

/// The card's refusal behind a failed upload call, or the call's own: bytes that are not the manifest's.
fn refusal_of(fault: &Fault, refusal: impl std::fmt::Display) -> io::Error {
    let kept = fault.lock().unwrap_or_else(PoisonError::into_inner).take();
    kept.unwrap_or_else(|| malformed(refusal))
}

/// A target whose buffers are allocated and whose weights are still arriving. Any error ends the load.
pub(crate) struct NemochonkUpload {
    receiver: NanoUpload<'static, Arenas, Writer>,
    fault: Fault,
    directory: Directory,
    positions: usize,
}

impl NemochonkUpload {
    /// Allocates what `quote` names over `cards`, a runner for each card it was asked for, and takes the metadata.
    /// Each card's seat buffers are charged as `seats` says of it.
    ///
    /// # Errors
    ///
    /// A card named twice, a manifest that is not the quote's, metadata that is not its own, or a card's refusal.
    pub(crate) fn open(
        cards: Vec<DispatchRunner>,
        context: &ResidentMetadataContext<'_>,
        address: &ContentHash,
        metadata: &[u8],
        quote: NemochonkQuote,
        seats: &[ChargedAs],
    ) -> io::Result<Self> {
        let ids = cards.iter().map(|card| card.context().gpu_id());
        if cards.is_empty() || ids.collect::<BTreeSet<_>>().len() != cards.len() {
            return Err(refused("no card, or one card twice"));
        }
        let NemochonkQuote {
            directory,
            arena,
            price,
            positions,
        } = quote;
        if [cards.len(), seats.len()] != [price.cards.len(); 2] {
            return Err(refused("one card a rank of the price"));
        }
        let fault = Fault::default();
        let writer: Writer = |arenas, rank, offset, bytes| {
            arenas.write(rank, offset, bytes).map_err(|error| {
                let text = error.to_string();
                *arenas.fault.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
                text
            })
        };
        let allocate = |layout: &NanoRankLayout| -> io::Result<Arenas> {
            if layout.arena_bytes() != arena {
                return Err(malformed("another manifest than the priced one"));
            }
            let twins = price
                .cards
                .iter()
                .enumerate()
                .map(|(rank, card)| twins(&directory, layout, rank, card))
                .collect::<io::Result<Vec<_>>>()?;
            // The topology may have changed since pricing. Start no workers
            // until the host and every card fit, and bind the quoted limit.
            tenta_cpu_simd::WorkerPool::global_under(price.workers as usize).map_err(|need| {
                io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    format!(
                        "NemoChonk: workers need {need} bytes, reserved {}",
                        price.workers
                    ),
                )
            })?;
            let cards = cards
                .into_iter()
                .zip(price.cards.iter().zip(seats))
                .map(|(runner, (card, &seat))| PairCard::open(runner, card, price.results, seat))
                .collect::<io::Result<Vec<_>>>()?;
            let room = match cards.as_slice() {
                [first, second] if price.units() => Some(UnitRoom::open(
                    [&first.runner, &second.runner],
                    [first.heads.clone(), second.heads.clone()],
                    positions,
                )?),
                _ => None,
            };
            Ok(Arenas {
                cards,
                twins,
                room,
                fault: Arc::clone(&fault),
            })
        };
        let mut receiver = NanoUpload::open(context, address, metadata, &arena, writer, |layout| {
            allocate(layout).map_err(|error| {
                let text = error.to_string();
                *fault.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
                text
            })
        })
        .map_err(|error| refusal_of(&fault, error))?;
        for (i, piece) in metadata.chunks(MAX_CHUNK_BYTES).enumerate() {
            let hash = chunk_hash(piece).map_err(malformed)?;
            let offset = (i * MAX_CHUNK_BYTES) as u64;
            receiver
                .put(COMPONENT_METADATA, offset, piece, &hash)
                .map_err(|error| refusal_of(&fault, error))?;
        }
        Ok(Self {
            receiver: receiver.into_payload().map_err(malformed)?,
            fault,
            directory,
            positions,
        })
    }

    /// Takes one chunk of the weights or the constants.
    ///
    /// # Errors
    ///
    /// Bytes that are not the manifest's, or a card's failed write. The load cannot go on after either.
    pub(crate) fn put(
        &mut self,
        component: u32,
        offset: u64,
        bytes: &[u8],
        hash: &ContentHash,
    ) -> io::Result<()> {
        self.receiver
            .put(component, offset, bytes, hash)
            .map_err(|error| refusal_of(&self.fault, error))
    }

    /// Binds every matrix and vector once all weights arrived.
    ///
    /// # Errors
    ///
    /// Missing chunks, a malformed vector, or a card's refusal.
    pub(crate) fn finish(self) -> io::Result<NemochonkTarget> {
        let (layout, arenas) = self.receiver.finish().map_err(malformed)?;
        let Arenas {
            cards, twins, room, ..
        } = arenas;
        let mut grid = Grid { cards };
        let vectors = grid.vectors(&layout, &self.directory)?;
        let decays = grid.decays(&layout, &self.directory, &vectors)?;
        let binder = Binder {
            cards: &grid.cards,
            layout: &layout,
            directory: &self.directory,
            twins: &twins,
            vectors: &vectors,
            positions: self.positions,
        };
        let layers = binder.layers(decays)?;
        let units = room.map(|room| binder.units(room, &layers)).transpose()?;
        let (name, rows, columns) = READOUT;
        let output = binder.matrix(name, rows, columns)?;
        let readout = binder.readout()?;
        let embedding = binder.embedding()?;
        let desks = grid.cards.iter().map(PairCard::desk).collect();
        let lone = Lone::of(&layers, desks, &readout)?;
        Ok(NemochonkTarget {
            grid,
            units,
            tiled: self.directory.tiled()?,
            layers,
            lone,
            vectors,
            embedding,
            output,
            space: RowSpace::default(),
            retained: Retained::default(),
            positions: self.positions,
            position: 0,
            failed: false,
        })
    }
}

/// One layer's vectors on the host, by name without the layer's prefix. A list of them ends with those of no layer.
pub(super) type Vectors = BTreeMap<String, Vec<f32>>;

/// The layer and the key of a tensor's full name. The layer past the last one holds the tensors of no layer.
pub(super) fn layer_key(name: &str) -> io::Result<(usize, &str)> {
    let Some(rest) = name.strip_prefix("blk.") else {
        return Ok((NANO.layers, name));
    };
    rest.split_once('.')
        .and_then(|(id, key)| Some((id.parse::<usize>().ok()?, key)))
        .filter(|&(id, _)| id < NANO.layers)
        .ok_or_else(|| refused(&format!("{name} names no layer")))
}

/// A vector of an exact length.
pub(super) fn vector<'a>(
    vectors: &'a [Vectors],
    id: usize,
    key: &str,
    words: usize,
) -> io::Result<&'a [f32]> {
    vectors
        .get(id)
        .and_then(|layer| layer.get(key))
        .filter(|row| row.len() == words)
        .map(Vec::as_slice)
        .ok_or_else(|| refused(&format!("layer {id} has no {key} of {words} words")))
}

/// A recurrent layer: the part of each card that steps some of its heads, the first card's output and its decays.
pub(super) struct RecurrentLayer {
    pub(super) homes: Vec<RecurrentHome>,
    pub(super) output: ProductMatrix,
    pub(super) decays: Decays,
}

pub(super) struct SparseLayer {
    pub(super) id: usize,
    /// Query, key, value and index over the residual row.
    pub(super) inputs: [ProductMatrix; 4],
    pub(super) output: ProductMatrix,
    pub(super) norm: IndexNorm,
    /// The layer's keys and values on each card.
    pub(super) homes: Vec<Option<SparseHome>>,
    /// The index's query over the row this norm leaves, and the weights of its heads over the residual row.
    pub(super) asking: QueryNorm,
    pub(super) asked: ProductMatrix,
    pub(super) weights: ProductMatrix,
    /// The layer's codes in the index on the last card, and their first row among those of all layers.
    pub(super) index: u64,
    pub(super) index_row: usize,
}

impl SparseLayer {
    /// The card that keeps the key and the value of a position in a seat of `window`, and their row there.
    pub(super) fn place(&self, position: usize, window: usize) -> io::Result<(usize, usize)> {
        target_sparse_row(self.id, position, window, self.homes.len()).map_err(other)
    }
}

pub(super) struct ExpertLayer {
    /// The router and the way into the experts' width, both over the shortcut row.
    pub(super) inputs: [ProductMatrix; 2],
    pub(super) widen: ProductMatrix,
    pub(super) bias: Vec<f32>,
    pub(super) gain: Vec<f32>,
    /// Each card's own matrices of the shared pair.
    pub(super) shared: Vec<ProductPair>,
    pub(super) experts: Vec<ProductPair>,
}

pub(super) enum TokenMixer {
    Recurrent(Box<RecurrentLayer>),
    Sparse(Box<SparseLayer>),
}

pub(super) enum Forward {
    None,
    Dense(Box<ProductPair>),
    Routed(Box<ExpertLayer>),
}

pub(super) struct TargetLayer {
    pub(super) attention: TokenMixer,
    pub(super) forward: Forward,
}

/// The stored rows of the token embeddings on the first card.
pub(super) struct EmbeddingRows {
    pub(super) address: u64,
    pub(super) stride: usize,
    pub(super) decoder: StoredRowDecoder,
}

/// What the layers are bound from, once the weights lie on their cards.
struct Binder<'a> {
    cards: &'a [PairCard],
    layout: &'a NanoRankLayout,
    directory: &'a Directory,
    twins: &'a [Vec<Twin>],
    vectors: &'a [Vectors],
    positions: usize,
}

impl Binder<'_> {
    fn card(&self, rank: usize) -> io::Result<&PairCard> {
        self.cards
            .get(rank)
            .ok_or_else(|| refused("a tensor on no card"))
    }
    /// Rows of a tensor on their card. `matrix` holds everything but the place.
    fn placed(
        &self,
        stored: &PlacedTensor,
        first: usize,
        matrix: ProductMatrix,
    ) -> io::Result<ProductMatrix> {
        let (rank, local, bytes) = located(self.layout, stored, first..first + matrix.rows)?;
        let card = self.card(rank)?;
        if local + bytes > card.arena.size() as u64
            || matrix.stride() as u64 != stored.geometry.stride
        {
            return Err(refused("a matrix past its arena or of another row size"));
        }
        ProductMatrix {
            rank,
            weights: card.arena.va() + local,
            map: self.map(rank, matrix)?,
            ..matrix
        }
        .checked()
    }
    fn map(&self, rank: usize, matrix: ProductMatrix) -> io::Result<u64> {
        if !matrix.storage.indexed() {
            return Ok(0);
        }
        self.card(rank)?
            .maps
            .get(&matrix.storage.code)
            .map(MemoryBuffer::va)
            .ok_or_else(|| refused("a matrix without its lane table"))
    }
    /// The address of a card's own copy of whole stored rows of the first card.
    fn copy(&self, rank: usize, stored: &PlacedTensor, rows: Range<usize>) -> io::Result<u64> {
        let (owner, local, bytes) = located(self.layout, stored, rows)?;
        let twins = self.twins.get(rank).map(Vec::as_slice).unwrap_or_default();
        let twin = twins
            .binary_search_by_key(&local, |twin| twin.source.start)
            .ok()
            .map(|at| &twins[at])
            .filter(|twin| owner == 0 && twin.source.end == local + bytes);
        match (twin, &self.card(rank)?.copies) {
            (Some(twin), Some(copies)) if twin.copy + bytes <= copies.size() as u64 => {
                Ok(copies.va() + twin.copy)
            }
            _ => Err(refused("a card without its copy of a tensor")),
        }
    }
    /// The `run` of a matrix of the first card where the card `rank` reads it: in the arena, or in its own copy.
    fn matrix_on(
        &self,
        rank: usize,
        name: &str,
        (rows, columns): (usize, usize),
        run: Range<usize>,
    ) -> io::Result<ProductMatrix> {
        let (stored, storage) = self.directory.matrix(name, rows, columns)?;
        let part = ProductMatrix {
            rank,
            rows: run.len(),
            columns,
            weights: 0,
            map: 0,
            storage,
        };
        if rank == 0 {
            let part = self.placed(stored, run.start, part)?;
            if part.rank != 0 {
                return Err(refused(&format!("{name} is off the first card")));
            }
            return Ok(part);
        }
        if part.stride() as u64 != stored.geometry.stride {
            return Err(refused("a copied matrix of another row size"));
        }
        ProductMatrix {
            weights: self.copy(rank, stored, run)?,
            map: self.map(rank, part)?,
            ..part
        }
        .checked()
    }
    /// A whole matrix, which lies on the first card.
    fn matrix(&self, name: &str, rows: usize, columns: usize) -> io::Result<ProductMatrix> {
        self.matrix_on(0, name, (rows, columns), 0..rows)
    }
    fn of_layer<const N: usize>(
        &self,
        id: usize,
        shapes: &[MatrixShape; N],
    ) -> io::Result<[ProductMatrix; N]> {
        let mut all = Vec::with_capacity(N);
        for &(key, rows, columns) in shapes {
            all.push(self.matrix(&named(id, &format!("{key}.weight")), rows, columns)?);
        }
        all.try_into()
            .map_err(|_| refused("a layer without a matrix"))
    }
    fn pair(&self, id: usize, shapes: &[MatrixShape; 2]) -> io::Result<ProductPair> {
        let [up, down] = self.of_layer(id, shapes)?;
        ProductPair { up, down }.checked()
    }
    /// The first card's shared pair, then every other card's copy of it.
    fn shared(&self, id: usize) -> io::Result<Vec<ProductPair>> {
        (0..self.cards.len())
            .map(|rank| {
                let [up, down] = SHARED_PAIR.map(|(key, rows, columns)| {
                    let name = named(id, &format!("{key}.weight"));
                    self.matrix_on(rank, &name, (rows, columns), 0..rows)
                });
                ProductPair {
                    up: up?,
                    down: down?,
                }
                .checked()
            })
            .collect()
    }
    fn experts(&self, id: usize) -> io::Result<Vec<ProductPair>> {
        let [up, down] = EXPERT_BANKS.map(|(key, rows, columns)| {
            let name = named(id, &format!("{key}.weight"));
            let (stored, storage) = self.directory.matrix(&name, rows, columns)?;
            let one = ProductMatrix {
                rank: 0,
                rows: rows / NEMOCHONK_EXPERTS,
                columns,
                weights: 0,
                map: 0,
                storage,
            };
            Ok::<_, io::Error>((stored, one))
        });
        let (up, down) = (up?, down?);
        (0..NEMOCHONK_EXPERTS)
            .map(|expert| {
                let half = |(stored, one): (&PlacedTensor, ProductMatrix)| {
                    self.placed(stored, expert * one.rows, one)
                };
                ProductPair {
                    up: half(up)?,
                    down: half(down)?,
                }
                .checked()
            })
            .collect()
    }
    /// The address of a tensor of the first card that a card reads in binary32: where it lies, or in the reader's own
    /// copy of the `runs`, which have to follow each other there.
    fn single(
        &self,
        rank: usize,
        id: usize,
        (key, rows, columns): MatrixShape,
        runs: Vec<Range<usize>>,
    ) -> io::Result<u64> {
        let name = named(id, &format!("{key}.weight"));
        let stored = self.directory.shaped(&name, rows, columns)?;
        let (owner, local, bytes) = located(self.layout, stored, 0..rows)?;
        if stored.geometry.ggml_type != 0 || owner != 0 || bytes != (rows * columns * 4) as u64 {
            return Err(refused(&format!(
                "{name} is not binary32 on the first card"
            )));
        }
        let taken = runs.iter().map(Range::len).sum::<usize>();
        if rank == 0 && taken == rows {
            return Ok(self.card(0)?.arena.va() + local);
        }
        let mut place = None;
        for run in runs {
            let bytes = (run.len() * columns * 4) as u64;
            let from = self.copy(rank, stored, run)?;
            let (first, end) = place.unwrap_or((from, from));
            if from != end {
                return Err(refused(&format!("the copied rows of {name} lie apart")));
            }
            place = Some((first, end + bytes));
        }
        place
            .map(|(first, _)| first)
            .ok_or_else(|| refused(&format!("a card reads no row of {name}")))
    }
    /// The part of a recurrent layer that belongs to one card's heads.
    fn home(&self, id: usize, rank: usize, gdp: &NanoGdpLayout) -> io::Result<RecurrentHome> {
        let card = self.card(rank)?;
        let [planes, states, history] = card
            .recurrence
            .as_ref()
            .ok_or_else(|| refused("no recurrent state on a card with heads"))?;
        let [state, past] = gdp.ranges(id).map_err(other)?;
        if state.end > states.size() || past.end > history.size() {
            return Err(refused("a recurrent layer past its state"));
        }
        let heads = card.heads.clone();
        let mut inputs: [Vec<ProductMatrix>; 5] = Default::default();
        let shapes = RECURRENT_MATRICES.into_iter().zip(HEAD_BANDS);
        for (matrix, ((key, rows, columns), (bands, width))) in inputs.iter_mut().zip(shapes) {
            let name = named(id, &format!("{key}.weight"));
            for run in plan::head_runs(bands, width, &heads) {
                matrix.push(self.matrix_on(rank, &name, (rows, columns), run)?);
            }
        }
        // The gain is one stored row, which a card copies whole.
        let gain = self.single(rank, id, GAIN, std::iter::once(0..GAIN.1).collect())?;
        Ok(RecurrentHome {
            inputs,
            planes: planes.va(),
            history: history.va() + past.start as u64,
            state: states.va() + state.start as u64,
            conv: self.single(rank, id, TAPS, plan::channel_runs(&heads))?,
            gain: plan::past(gain, heads.start * HEAD_WORDS),
            heads,
        })
    }
    fn recurrent(
        &self,
        id: usize,
        gdp: &[NanoGdpLayout],
        decays: Decays,
    ) -> io::Result<RecurrentLayer> {
        let homes = gdp.iter().enumerate();
        let homes = homes.map(|(rank, gdp)| self.home(id, rank, gdp));
        let [.., (key, rows, columns)] = RECURRENT_MATRICES;
        Ok(RecurrentLayer {
            homes: homes.collect::<io::Result<_>>()?,
            output: self.matrix(&named(id, &format!("{key}.weight")), rows, columns)?,
            decays,
        })
    }
    fn sparse(&self, id: usize) -> io::Result<SparseLayer> {
        let [query, key, value, index, output, asked, weights] =
            self.of_layer(id, &SPARSE_MATRICES)?;
        let asking = QueryNorm::checked(
            vector(self.vectors, id, "indexer.q_norm.weight", STREAM_WORDS)?.to_vec(),
            vector(self.vectors, id, "indexer.q_norm.bias", STREAM_WORDS)?.to_vec(),
        )?;
        let norm = IndexNorm::checked(
            vector(self.vectors, id, "indexer.k_norm.weight", 128)?.to_vec(),
            vector(self.vectors, id, "indexer.k_norm.bias", 128)?.to_vec(),
        )?;
        let ordinal = NANO
            .recurrence
            .ok_or_else(|| refused("a target without its schedule"))?
            .attention_layers(id);
        let ranks = self.cards.len();
        let whole = self.positions.next_multiple_of(GRID_BLOCK_POSITIONS);
        let homes = self.cards.iter().enumerate().map(|(rank, card)| {
            // The planes pack a card's rows of all sparse layers, as `target_sparse_row` counts them.
            let room = slice_positions(whole, rank, ranks);
            card.sparse.as_ref().map(|[keys, values]| SparseHome {
                keys: keys.va() + (ordinal * room * 256) as u64,
                values: values.va() + (ordinal * room * 256) as u64,
            })
        });
        let index_row = ordinal * index_room(self.positions);
        let codes = self.cards.last().and_then(|card| card.index.as_ref());
        let codes = codes.ok_or_else(|| refused("a target without its index"))?;
        Ok(SparseLayer {
            id,
            inputs: [query, key, value, index],
            output,
            norm,
            homes: homes.collect(),
            asking,
            asked,
            weights,
            index: codes.va() + (index_row * NANO_INDEX_COLUMNS) as u64,
            index_row,
        })
    }
    fn routed(&self, id: usize) -> io::Result<ExpertLayer> {
        let [router, narrow, widen] = self.of_layer(id, &ROUTED_MATRICES)?;
        Ok(ExpertLayer {
            inputs: [router, narrow],
            widen,
            bias: vector(self.vectors, id, "exp_probs_b.bias", NEMOCHONK_EXPERTS)?.to_vec(),
            gain: vector(self.vectors, id, "ffn_routed_norm.weight", LATENT_WORDS)?.to_vec(),
            shared: self.shared(id)?,
            experts: self.experts(id)?,
        })
    }
    /// Every layer. `decays` holds those of the recurrent layers in order.
    fn layers(&self, decays: Vec<Decays>) -> io::Result<Vec<TargetLayer>> {
        let mut decays = decays.into_iter();
        let stepping = self.cards.iter().filter(|card| !card.heads.is_empty());
        let gdp = NanoGdpLayout::for_ranks(stepping.count()).map_err(other)?;
        vector(self.vectors, NANO.layers, "hc_head_read.weight", 3)?;
        vector(
            self.vectors,
            NANO.layers,
            "output_norm.weight",
            STREAM_WORDS,
        )?;
        let mut layers = Vec::with_capacity(NANO.layers);
        for id in 0..NANO.layers {
            let (sparse, forward) =
                nemochonk_branches(id).ok_or_else(|| refused("a layer of no kind"))?;
            for (key, words) in residual_vectors(forward) {
                vector(self.vectors, id, key, words)?;
            }
            let attention = if sparse {
                TokenMixer::Sparse(Box::new(self.sparse(id)?))
            } else {
                let decays = decays
                    .next()
                    .ok_or_else(|| refused("a recurrent layer without its decays"))?;
                TokenMixer::Recurrent(Box::new(self.recurrent(id, &gdp, decays)?))
            };
            let forward = match forward {
                0 => Forward::None,
                1 => Forward::Dense(Box::new(self.pair(id, &DENSE_PAIR)?)),
                _ => Forward::Routed(Box::new(self.routed(id)?)),
            };
            layers.push(TargetLayer { attention, forward });
        }
        Ok(layers)
    }
    /// The rows of the readout on each card that takes some, in the order of the vocabulary. The first card has the rows
    /// before the others'.
    fn readout(&self) -> io::Result<Vec<ProductMatrix>> {
        let (name, rows, columns) = READOUT;
        let others = self.cards.iter().enumerate().skip(1);
        let others = others.filter(|(_, card)| !card.readout.is_empty());
        let mut parts = vec![(0, 0..rows)];
        parts.extend(others.map(|(rank, card)| (rank, card.readout.clone())));
        if let [(_, first), (_, second), ..] = parts.as_mut_slice() {
            first.end = second.start;
        }
        let parts = parts.into_iter();
        parts
            .map(|(rank, run)| self.matrix_on(rank, name, (rows, columns), run))
            .collect()
    }
    /// The blocks on the matrix units: what they read beside the layers goes to its place on the first card.
    fn units(&self, mut room: UnitRoom, layers: &[TargetLayer]) -> io::Result<Units> {
        let first = *room.first();
        let mut end = first.constants + (VISITS * VISIT_STRIDE) as u64;
        let mut gain = |room: &mut UnitRoom, words: &[f32]| {
            let at = end;
            room.write_words(0, at, words)?;
            end += (words.len() * 4) as u64;
            Ok::<_, io::Error>(at)
        };
        let hidden = |id: usize, key: &str| vector(self.vectors, id, key, STREAM_WORDS);
        // What a branch reads: its coefficients and gain, and those of the experts' row beside an attention.
        let mut reads = Vec::with_capacity(VISITS);
        let mut units = Vec::with_capacity(layers.len());
        for (id, layer) in layers.iter().enumerate() {
            let routed = matches!(layer.forward, Forward::Routed(_));
            let own = |key| vector(self.vectors, id, key, 3);
            let shortcut = if routed {
                let at = gain(&mut room, hidden(id, "ffn_pre_exp_norm.weight")?)?;
                Some((own("hc_moe_read.weight")?, at))
            } else {
                None
            };
            let at = gain(&mut room, hidden(id, "attn_norm.weight")?)?;
            reads.push(((own("hc_attn_read.weight")?, at), shortcut));
            if !matches!(layer.forward, Forward::None) {
                let at = gain(&mut room, hidden(id, "ffn_norm.weight")?)?;
                reads.push(((own("hc_ffn_read.weight")?, at), None));
            }
            let (mut betas, mut decays, mut asking) = (Vec::new(), None, [0; 2]);
            if let TokenMixer::Sparse(layer) = &layer.attention {
                asking = [
                    gain(&mut room, &layer.asking.gain)?,
                    gain(&mut room, &layer.asking.bias)?,
                ];
            } else {
                let name = named(id, "ssm_alpha.weight");
                let shape = (DECAYS, STREAM_WORDS);
                decays = Some(self.matrix_on(0, &name, shape, 0..DECAYS)?);
                let (key, rows, columns) = RECURRENT_MATRICES[3];
                let name = named(id, &format!("{key}.weight"));
                let (bands, width) = HEAD_BANDS[3];
                for card in self.cards {
                    let runs = plan::head_runs(bands, width, &card.heads).into_iter();
                    let runs = runs.map(|run| self.matrix_on(0, &name, (rows, columns), run));
                    betas.push(runs.collect::<io::Result<Vec<_>>>()?);
                }
            }
            let (mut sum, mut banks) = (0, Vec::new());
            if let Forward::Routed(layer) = &layer.forward {
                sum = gain(&mut room, &layer.gain)?;
                for rank in 0..PAIR_CARDS {
                    banks.push(ExpertBank::of(rank, &layer.experts)?);
                }
            }
            units.push(UnitLayer {
                betas,
                decays,
                asking,
                gain: sum,
                banks,
            });
        }
        let last = NANO.layers;
        let at = gain(&mut room, hidden(last, "output_norm.weight")?)?;
        reads.push((
            (vector(self.vectors, last, "hc_head_read.weight", 3)?, at),
            None,
        ));
        // The start adds nothing. Behind a branch the streams mix, and then the next branch reads them.
        let mut changes = vec![None];
        for (id, layer) in layers.iter().enumerate() {
            changes.push(Some((id, "hc_attn_mix.weight", "hc_attn_write.weight")));
            if !matches!(layer.forward, Forward::None) {
                changes.push(Some((id, "hc_ffn_mix.weight", "hc_ffn_write.weight")));
            }
        }
        if changes.len() != reads.len() || reads.len() > VISITS {
            return Err(refused("branches and reads that do not pair up"));
        }
        let mut visits = Vec::with_capacity(reads.len());
        for (change, ((read, gain), shortcut)) in changes.into_iter().zip(reads) {
            let mut words = Vec::with_capacity(VISIT_WORDS);
            match change {
                Some((id, mix, write)) => {
                    words.extend_from_slice(vector(self.vectors, id, mix, 9)?);
                    words.extend_from_slice(vector(self.vectors, id, write, 3)?);
                }
                None => words.resize(12, 0.),
            }
            words.extend_from_slice(read);
            words.extend_from_slice(shortcut.map_or(&[0.; 3], |(words, _)| words));
            let constants = first.constants + (visits.len() * VISIT_STRIDE) as u64;
            room.write_words(0, constants, &words)?;
            visits.push(VisitPlace {
                constants,
                gain,
                shortcut: shortcut.map(|(_, gain)| gain),
            });
        }
        Units::of(room, units, visits, layers)
    }
    fn embedding(&self) -> io::Result<EmbeddingRows> {
        let name = "token_embd.weight";
        let stored = self.directory.shaped(name, NANO.vocabulary, STREAM_WORDS)?;
        let (rank, local, _) = located(self.layout, stored, 0..NANO.vocabulary)?;
        if rank != 0 {
            return Err(refused("the token embeddings are off the first card"));
        }
        Ok(EmbeddingRows {
            address: self.card(0)?.arena.va() + local,
            stride: usize::try_from(stored.geometry.stride).map_err(other)?,
            decoder: decoder(name, stored)?,
        })
    }
}

/// The host's decoder of a tensor, or its refusal by name and type.
pub(super) fn decoder(name: &str, stored: &PlacedTensor) -> io::Result<StoredRowDecoder> {
    let code = stored.geometry.ggml_type;
    StoredRowDecoder::of(code)?.ok_or_else(|| {
        refused(&format!(
            "{name} is stored in GGUF type {code}, which the host does not decode"
        ))
    })
}

/// The residual rows of a block, `[rows, 3072]`.
fn rows_of(x: &[f32]) -> io::Result<usize> {
    let rows = x.len() / STREAM_WORDS;
    if !x.len().is_multiple_of(STREAM_WORDS) || !(1..=BLOCK_ROWS).contains(&rows) {
        return Err(refused("a block of no whole rows or of too many"));
    }
    Ok(rows)
}

pub(super) const NO_NUMBER: &str = "a block's result is no number";

/// The host rows a layer keeps from one of its launches to a later one. Each buffer stays between layers for its pages.
#[derive(Default)]
struct Retained {
    /// A routed layer's shared rows, to which its expanded experts are added.
    shared: Vec<f32>,
    /// A routed layer's reduced expert rows.
    latents: Vec<f32>,
    /// A sparse layer's turned query rows, and its attended heads.
    queries: Vec<f32>,
    heads: Vec<f32>,
}

impl Retained {
    fn reserve(&mut self, rows: usize) -> io::Result<()> {
        for (buffer, width) in [
            (&mut self.shared, STREAM_WORDS),
            (&mut self.latents, LATENT_WORDS),
            (&mut self.queries, QUERY_WORDS),
            (&mut self.heads, QUERY_WORDS),
        ] {
            buffer
                .try_reserve_exact((rows * width).saturating_sub(buffer.len()))
                .map_err(|_| refused("cannot reserve the retained prompt rows"))?;
        }
        Ok(())
    }
}

#[test]
fn retained_rows_stay_inside_the_plan_after_a_short_cut() {
    let mut kept = Retained::default();
    for count in [255, 256, 1, 256] {
        kept.reserve(count).unwrap();
        for (buffer, width) in [
            (&mut kept.shared, STREAM_WORDS),
            (&mut kept.latents, LATENT_WORDS),
            (&mut kept.queries, QUERY_WORDS),
            (&mut kept.heads, QUERY_WORDS),
        ] {
            buffer.resize(count * width, 0.);
            assert!(buffer.capacity() <= BLOCK_ROWS * width);
        }
    }
}

/// The cards, in rank order. No launch is in flight between two calls.
struct Grid {
    cards: Vec<PairCard>,
}

impl Grid {
    fn first(&mut self) -> io::Result<&mut PairCard> {
        self.cards
            .first_mut()
            .ok_or_else(|| refused("a target on no card"))
    }

    fn card(&mut self, rank: usize) -> io::Result<&mut PairCard> {
        self.cards
            .get_mut(rank)
            .ok_or_else(|| refused("a rank without its card"))
    }

    /// One submission a card, all in flight together, then one wait for all of them. Every submission is waited
    /// for, also behind an error, so the cards are idle when this returns.
    fn launch(&mut self, plans: &[(usize, Vec<Dispatch>)]) -> io::Result<()> {
        self.launch_beside(plans, |_| Ok(()))
    }

    /// [`Self::launch`] with `work` on the host while the cards run. It may write what no packet of them touches.
    fn launch_beside(
        &mut self,
        plans: &[(usize, Vec<Dispatch>)],
        work: impl FnOnce(&mut [PairCard]) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut outcome = Ok(());
        let mut pending = Vec::with_capacity(plans.len());
        for (rank, plan) in plans {
            let submitted = match self.cards.get_mut(*rank) {
                Some(card) => card.runner.submit_deferred(plan),
                None => Err(refused("a launch on no card")),
            };
            match submitted {
                Ok(ticket) => pending.push((*rank, ticket, plan)),
                Err(error) => {
                    outcome = Err(error);
                    break;
                }
            }
        }
        if outcome.is_ok() {
            outcome = work(&mut self.cards);
        }
        for (rank, ticket, plan) in pending {
            let waited = self.cards[rank].finish_plan(&ticket, plan);
            outcome = outcome.and(waited);
        }
        outcome
    }

    /// The words each card left in host memory.
    fn landed(&mut self, used: &[usize]) -> io::Result<Vec<&[f32]>> {
        let mut all: Vec<&[f32]> = Vec::with_capacity(self.cards.len());
        for (card, &words) in self.cards.iter_mut().zip(used) {
            all.push(if words == 0 {
                &[]
            } else {
                card.results.f32_window_mut(0, words)?
            });
        }
        Ok(all)
    }

    /// Writes words the first card left in host memory to the start of every card's rows. The cards are idle.
    fn relay(&mut self, words: Range<usize>) -> io::Result<()> {
        let (first, others) = self
            .cards
            .split_first_mut()
            .ok_or_else(|| refused("a target on no card"))?;
        let PairCard { input, results, .. } = first;
        let rows: &[f32] = results
            .f32_window_mut(0, words.end)?
            .get(words)
            .ok_or_else(|| refused("relayed rows of no words"))?;
        input.write_f32(NANO_CHOSEN_POSITIONS * 4, rows)?;
        for card in others {
            card.write_rows(0, rows)?;
        }
        Ok(())
    }

    /// Runs the first card's stages. The answer is the words they leave, where they landed: the next launch on that
    /// card writes over them.
    fn alone(
        &mut self,
        team: &Team,
        sheet: &Sheet,
        stages: Stages,
        words: usize,
    ) -> io::Result<&[f32]> {
        let plan = self.first()?.landed(Some(sheet), stages, words)?;
        self.launch(&[(0, plan)])?;
        self.numbers(team, words)
    }

    /// The words the first card's last launch left in host memory, all of them numbers.
    fn numbers(&mut self, team: &Team, words: usize) -> io::Result<&[f32]> {
        let rows: &[f32] = self.first()?.results.f32_window_mut(0, words)?;
        if !host::finite_block(team, rows) {
            return Err(refused(NO_NUMBER));
        }
        Ok(rows)
    }

    /// Every matrix over every row of `x`, in one submission on the first card. The rows of one matrix lie together,
    /// one matrix behind the other.
    fn project<const N: usize>(
        &mut self,
        team: &Team,
        matrices: &[ProductMatrix; N],
        x: &[f32],
    ) -> io::Result<[&[f32]; N]> {
        let columns = matrices.first().map_or(0, |matrix| matrix.columns);
        if columns == 0
            || x.is_empty()
            || !x.len().is_multiple_of(columns)
            || matrices
                .iter()
                .any(|matrix| matrix.rank != 0 || matrix.columns != columns)
        {
            return Err(refused("a product over rows of another width"));
        }
        let rows = x.len() / columns;
        let card = self.first()?;
        card.write_rows(0, x)?;
        let mut sheet = card.sheet();
        let (stage, used) = plan::product_stage(rows, card.buffers(), matrices, &mut sheet)?;
        let mut rest = self.alone(team, &sheet, vec![stage], used)?;
        Ok(matrices.map(|matrix| {
            let (own, tail) = rest.split_at(rows * matrix.rows);
            rest = tail;
            own
        }))
    }

    /// Writes the same rows to the start of the rows of the first `count` cards, which are idle. The threads of the
    /// team share the parts of all cards, every card's first part before any second one.
    fn send(&mut self, team: &Team, count: usize, rows: &[f32]) -> io::Result<()> {
        if rows.len() > plan::INPUT_WORDS - NANO_CHOSEN_POSITIONS {
            return Err(refused("the rows of a block pass their buffer"));
        }
        let mut parts = Vec::with_capacity(count * rows.len().div_ceil(SENT_WORDS));
        for card in self.cards.iter_mut().take(count) {
            let own =
                card.input
                    .f32_parts_mut(NANO_CHOSEN_POSITIONS * 4, rows.len(), SENT_WORDS)?;
            parts.extend(own.into_iter().zip(rows.chunks(SENT_WORDS)).enumerate());
        }
        parts.sort_by_key(|(place, _)| *place);
        hand_out(team, parts.into_iter(), |_, (_, (mut part, rows))| {
            part.write(0, rows).ok()
        })
        .ok_or_else(|| refused("a block's rows did not reach their cards"))
    }

    /// Brings the normed heads the other cards left in host memory to their places in the first card's plane. The
    /// cards are idle.
    fn gather(&mut self, team: &Team, rows: usize, homes: &[RecurrentHome]) -> io::Result<()> {
        let (first, others) = self
            .cards
            .split_first_mut()
            .ok_or_else(|| refused("a target on no card"))?;
        let mut left: Vec<(usize, usize, &[f32])> = Vec::with_capacity(others.len());
        for (card, home) in others.iter_mut().zip(homes.iter().skip(1)) {
            let width = home.heads.len() * HEAD_WORDS;
            let words: &[f32] = card.results.f32_window_mut(0, rows * width)?;
            left.push((home.heads.start * HEAD_WORDS, width, words));
        }
        let normed = HeadPlanes::of(&first.heads).normed;
        let Some([planes, ..]) = &mut first.recurrence else {
            return Err(refused("no recurrent state on the first card"));
        };
        let parts = planes.f32_parts_mut(normed.first * 4, rows * normed.stride, normed.stride)?;
        hand_out(team, parts.into_iter(), |row, mut part| {
            left.iter().try_for_each(|&(place, width, words)| {
                part.write(place, words.get(row * width..(row + 1) * width)?)
                    .ok()
            })
        })
        .ok_or_else(|| refused("normed heads did not reach the first card"))
    }

    /// The recurrent attention of one layer over a block. The programs walk the rows in order, from the state the
    /// last block left. Each card steps its own heads in two launches, and the host computes the exponents while the
    /// first one runs. The first card then multiplies the normed rows of all heads by the output matrix.
    fn recurrent(&mut self, team: &Team, layer: &RecurrentLayer, x: &[f32]) -> io::Result<&[f32]> {
        let rows = rows_of(x)?;
        let words = rows * STREAM_WORDS;
        let count = layer.homes.len();
        self.send(team, count, x)?;
        let mut mixed = Vec::with_capacity(count);
        let mut stepped = Vec::with_capacity(count);
        let mut closing = None;
        for (rank, (card, home)) in self.cards.iter_mut().zip(&layer.homes).enumerate() {
            let buffers = card.buffers();
            let mut sheet = card.sheet();
            let mut stages = plan::recurrent_stages(rows, buffers, home, &mut sheet)?;
            let mut left = rows * home.heads.len() * HEAD_WORDS;
            if rank == 0 {
                let output = plan::recurrent_output(rows, buffers, home, layer.output, &mut sheet)?;
                if count == 1 {
                    stages.stepped.push(output);
                    left = words;
                } else {
                    closing = Some(output);
                    left = 0;
                }
            }
            card.record(&sheet)?;
            mixed.push((rank, plan::kept(stages.mixed)?));
            let plan = if left == 0 {
                plan::kept(stages.stepped)?
            } else {
                card.landed(None, stages.stepped, left)?
            };
            stepped.push((rank, plan));
        }
        self.launch_beside(&mixed, |cards| {
            let exponents = host::abreast(team, rows, |row| {
                layer
                    .decays
                    .exponents(&x[row * STREAM_WORDS..][..STREAM_WORDS])
            })
            .ok_or_else(|| refused("a row without its exponents"))?;
            cards
                .iter_mut()
                .take(count)
                .try_for_each(|card| card.write_exponents(&exponents))
        })?;
        self.launch(&stepped)?;
        if let Some(output) = closing {
            self.gather(team, rows, &layer.homes)?;
            let plan = self.first()?.landed(None, vec![output], words)?;
            self.launch(&[(0, plan)])?;
        }
        self.numbers(team, words)
    }

    /// Stores the coded positions of a block from position `first` of a seat of `window`.
    fn keep(
        &mut self,
        layer: &SparseLayer,
        (first, window): (usize, usize),
        codes: &[[u8; 640]],
    ) -> io::Result<()> {
        store(&mut self.cards, layer, (first, window), codes)
    }

    /// The positions each row of a block from position `first` attends to, on the last card, which has the index. Its own
    /// lists stay among its activations. The first card's go there from the host.
    fn choose(
        &mut self,
        team: &Team,
        layer: &SparseLayer,
        first: usize,
        x: &[f32],
    ) -> io::Result<()> {
        let rows = rows_of(x)?;
        let mut asking = vec![0.; x.len()];
        host::abreast_into(team, &mut asking, STREAM_WORDS, |row, out| {
            layer.asking.normed(&x[row * STREAM_WORDS..], out)
        })
        .ok_or_else(|| refused("a row the index is asked with is no number"))?;
        let mut queries = vec![0.; rows * INDEX_WORDS];
        let [asked] = self.project(team, &[layer.asked], &asking)?;
        host::abreast_into(team, &mut queries, INDEX_WORDS, |row, out| {
            host::turned_row(
                &asked[row * INDEX_WORDS..][..INDEX_WORDS],
                NANO_INDEX_HEADS,
                out,
            )
        })
        .ok_or_else(|| refused("the index is asked with a row of another width"))?;
        let [weights] = self.project(team, &[layer.weights], x)?;
        let weights = weights.to_vec();
        let [near, far] = self.cards.as_mut_slice() else {
            return Err(refused("a choice of positions off a pair of cards"));
        };
        let [seen, shares, sought] = LedPlanes::asked(0);
        far.note(seen, (0..rows).map(|row| (first + row + 1) as u32))?;
        far.hidden.write_f32(shares * 4, &weights)?;
        far.hidden.write_f32(sought * 4, &queries)?;
        let at_once = LedPlanes::chosen_at_once(first + rows);
        for start in (0..rows).step_by(at_once) {
            let run = start..(start + at_once).min(rows);
            let fault = plan::past(far.results.va(), FAULT);
            let (stages, words) = LedPlanes(far.buffers()).choice(
                layer.index,
                run.clone(),
                first + run.end,
                fault,
            )?;
            let plan = far.landed(None, stages, words)?;
            let ticket = far.runner.submit_deferred(&plan)?;
            far.finish_plan(&ticket, &plan)?;
            if far.results.read_u32_volatile(FAULT * 4)? != 0 {
                return Err(refused("the index scores a position with no number"));
            }
            let [lists, counts] = LedPlanes::lists(run.start);
            let words: &[f32] = far.results.f32_window_mut(0, words)?;
            near.hidden.write_f32(counts * 4, &words[..run.len()])?;
            near.hidden
                .write_f32(lists * 4, &words[listed_at(run.len())..])?;
        }
        Ok(())
    }

    /// The sparse attention of one layer over a block that starts at position `first` of a seat of `positions`. All
    /// its positions are stored before the first row reads, and each row's own count keeps the later ones out of its
    /// sight.
    fn sparse(
        &mut self,
        team: &Team,
        layer: &SparseLayer,
        (first, positions): (usize, usize),
        retained: &mut Retained,
        x: &[f32],
    ) -> io::Result<&[f32]> {
        let rows = rows_of(x)?;
        let ranks = self.cards.len();
        let Retained { queries, heads, .. } = retained;
        let [query, key, value, index] = self.project(team, &layer.inputs, x)?;
        // The next launches write over the landed rows.
        queries.resize(rows * QUERY_WORDS, 0.);
        host::abreast_into(team, queries, QUERY_WORDS, |row, out| {
            host::turned_row(&query[row * QUERY_WORDS..][..QUERY_WORDS], HEADS, out)
        })
        .ok_or_else(|| refused("a query of another width"))?;
        let stored = host::abreast(team, rows, |row| {
            let (key, value) = (&key[row * 256..][..256], &value[row * 256..][..256]);
            layer
                .norm
                .stored_row(key, value, &index[row * 128..][..128])
        })
        .and_then(|rows| rows.into_iter().collect::<Option<Vec<_>>>())
        .ok_or_else(|| refused("a cache row is no number"))?;
        self.keep(layer, (first, positions), &stored)?;
        let chosen = first + rows > NANO_CHOSEN_POSITIONS;
        if chosen {
            self.choose(team, layer, first, x)?;
        }
        let mut used = vec![0; ranks];
        let mut plans = Vec::with_capacity(ranks);
        for (rank, card) in self.cards.iter_mut().enumerate() {
            let longest = slice_positions(first + rows, rank, ranks).min(NANO_CHOSEN_POSITIONS);
            let Some(home) = layer.homes[rank].filter(|_| longest > 0) else {
                continue;
            };
            card.write_rows(0, queries)?;
            if !chosen {
                let [_, counts] = LedPlanes::lists(0);
                let own = |row| slice_positions(first + row + 1, rank, ranks) as u32;
                card.note(counts, (0..rows).map(own))?;
            }
            let (stages, words) =
                LedPlanes(card.buffers()).attention(home, rows, longest, chosen)?;
            plans.push((rank, card.landed(None, stages, words)?));
            used[rank] = words;
        }
        self.launch(&plans)?;
        heads.resize(rows * QUERY_WORDS, 0.);
        let raw = self.landed(&used)?;
        host::abreast_into(team, heads, QUERY_WORDS, |row, out| {
            let mut parts = Vec::with_capacity(ranks);
            for words in raw.iter().filter(|words| !words.is_empty()) {
                let (marks, sums) = words.split_at_checked(rows * 2 * HEADS)?;
                parts.push(Attended::apart(
                    &marks[row * 2 * HEADS..][..2 * HEADS],
                    sums.get(row * QUERY_WORDS..)?.get(..QUERY_WORDS)?,
                )?);
            }
            host::fold_row(&parts, out)
        })
        .ok_or_else(|| refused("the attention of a card is malformed"))?;
        let [out] = self.project(team, &[layer.output], heads)?;
        Ok(out)
    }

    /// The dense feed-forward pair: every up with its activation, then every down.
    fn dense(&mut self, team: &Team, pair: &ProductPair, y: &[f32]) -> io::Result<&[f32]> {
        let rows = rows_of(y)?;
        let card = self.first()?;
        card.write_rows(0, y)?;
        let mut sheet = card.sheet();
        let stages = plan::pair_stages(rows, card.buffers(), pair, &mut sheet)?;
        self.alone(team, &sheet, stages, rows * STREAM_WORDS)
    }

    /// The routed feed-forward over a block. Every row is routed first. Then each card runs the picks of its own
    /// experts, all rows of one expert next to each other, and its part of the shared pair. Each row reads its picks
    /// where the cards left them.
    fn routed<'r>(
        &mut self,
        team: &Team,
        layer: &ExpertLayer,
        retained: &'r mut Retained,
        y: &[f32],
        shortcut: &[f32],
    ) -> io::Result<&'r [f32]> {
        let rows = rows_of(y)?;
        let [scores, narrow] = self.project(team, &layer.inputs, shortcut)?;
        let (weights, order) = host::route_block(team, scores, &layer.bias, rows)
            .ok_or_else(|| refused("a row without its experts"))?;
        let narrow = scores.len()..scores.len() + narrow.len();
        let shares = plan::level_shares(rows, &order, &layer.shared, &layer.experts)?;
        self.relay(narrow.clone())?;
        for (card, share) in self.cards.iter_mut().zip(&shares) {
            let own = share.rows.start * STREAM_WORDS..share.rows.end * STREAM_WORDS;
            card.write_rows(narrow.len(), &y[own])?;
        }
        let buffers = self.cards.iter().map(PairCard::buffers).collect::<Vec<_>>();
        let picks = plan::routed_picks(rows, &order, &shares, &layer.experts, &buffers)?;
        let mut plans = Vec::with_capacity(picks.len());
        for (rank, (card, picks)) in self.cards.iter_mut().zip(&picks).enumerate() {
            if picks.used > 0 {
                let mut sheet = card.sheet();
                let stages = picks.stages(&mut sheet)?;
                plans.push((rank, card.landed(Some(&sheet), stages, picks.used)?));
            }
        }
        self.launch(&plans)?;
        let Retained {
            shared, latents, ..
        } = retained;
        shared.resize(rows * STREAM_WORDS, 0.);
        latents.resize(rows * LATENT_WORDS, 0.);
        let used = picks.iter().map(|picks| picks.used).collect::<Vec<_>>();
        Landed::find(&picks, &self.landed(&used)?, rows, &order)
            .and_then(|landed| landed.reduce(team, &weights, &layer.gain, shared, latents))
            .ok_or_else(|| refused(NO_NUMBER))?;
        let [wide] = self.project(team, &[layer.widen], latents)?;
        host::add_rows(team, shared, wide)
            .ok_or_else(|| refused("a routed block does not reduce"))?;
        Ok(shared.as_slice())
    }

    /// Bytes of the first card's memory, read through card copies: the host reads card memory itself at tens of
    /// megabytes a second.
    fn fetch(&mut self, ranges: &[(u64, usize)]) -> io::Result<Vec<Vec<u8>>> {
        let mut all = Vec::with_capacity(ranges.len());
        while all.len() < ranges.len() {
            let rest = &ranges[all.len()..];
            let card = self.first()?;
            let fetch = plan::fetch(rest, card.staged.va())?;
            let plan = card.landed(None, vec![fetch.stage], fetch.words)?;
            self.launch(&[(0, plan)])?;
            let results = &self.first()?.results;
            for (&(_, bytes), &place) in rest.iter().zip(&fetch.places) {
                let mut row = vec![0; bytes];
                results.read(place, &mut row)?;
                all.push(row);
            }
        }
        Ok(all)
    }

    /// The host's vectors, decoded.
    fn vectors(
        &mut self,
        layout: &NanoRankLayout,
        directory: &Directory,
    ) -> io::Result<Vec<Vectors>> {
        let base = self.first()?.arena.va();
        let named = directory.vectors().collect::<Vec<_>>();
        let mut ranges = Vec::with_capacity(named.len());
        for (_, stored) in &named {
            ranges.push(first_range(layout, stored, base)?);
        }
        let mut vectors: Vec<Vectors> = vec![BTreeMap::new(); NANO.layers + 1];
        for ((name, stored), raw) in named.into_iter().zip(self.fetch(&ranges)?) {
            let words = stored.geometry.rows * stored.geometry.columns;
            let mut row = vec![0.; usize::try_from(words).map_err(other)?];
            decoder(name, stored)?
                .decode(&raw, &mut row)
                .ok_or_else(|| refused(&format!("{name} holds no numbers")))?;
            let (layer, key) = layer_key(name)?;
            vectors[layer].insert(key.to_owned(), row);
        }
        Ok(vectors)
    }

    /// The decays of the recurrent layers, in layer order.
    fn decays(
        &mut self,
        layout: &NanoRankLayout,
        directory: &Directory,
        vectors: &[Vectors],
    ) -> io::Result<Vec<Decays>> {
        let base = self.first()?.arena.va();
        let mut all = Vec::new();
        for id in 0..NANO.layers {
            if nemochonk_branches(id).is_none_or(|(sparse, _)| sparse) {
                continue;
            }
            let name = named(id, "ssm_alpha.weight");
            let stored = directory.shaped(&name, DECAYS, STREAM_WORDS)?;
            let raw = self.fetch(&[first_range(layout, stored, base)?])?.concat();
            let mut alpha = vec![0.; DECAYS * STREAM_WORDS];
            decoder(&name, stored)?
                .decode(&raw, &mut alpha)
                .ok_or_else(|| refused(&format!("{name} holds no numbers")))?;
            all.push(Decays::checked(
                alpha,
                vector(vectors, id, "ssm_dt.bias", DECAYS)?.to_vec(),
                vector(vectors, id, "ssm_a.weight", DECAYS)?.to_vec(),
            )?);
        }
        Ok(all)
    }
}

impl Cards for Grid {
    fn write(&mut self, rank: usize, word: usize, row: &[f32]) -> io::Result<()> {
        self.card(rank)?.write_rows(word, row)
    }
    fn plane(&mut self, rank: usize, word: usize, row: &[f32]) -> io::Result<()> {
        let Some([planes, ..]) = &mut self.card(rank)?.recurrence else {
            return Err(refused("recurrent words for a card without heads"));
        };
        planes.write_f32(word * 4, row)
    }
    fn note(&mut self, rank: usize, word: usize, words: &[u32]) -> io::Result<()> {
        self.card(rank)?.note(word, words.iter().copied())
    }
    fn keep(
        &mut self,
        layer: &SparseLayer,
        seat: (usize, usize),
        codes: &[u8; 640],
    ) -> io::Result<()> {
        Grid::keep(self, layer, seat, std::slice::from_ref(codes))
    }
    fn faulted(&mut self, rank: usize) -> io::Result<bool> {
        Ok(self.card(rank)?.results.read_u32_volatile(FAULT * 4)? != 0)
    }
    fn submit(&mut self, rank: usize, plan: &[Dispatch]) -> io::Result<()> {
        let card = self.card(rank)?;
        card.flight = Some(card.runner.submit_deferred(plan)?);
        Ok(())
    }
    fn land(&mut self, rank: usize, plan: &[Dispatch]) -> io::Result<()> {
        let card = self.card(rank)?;
        let Some(flight) = card.flight.take() else {
            return Ok(());
        };
        card.finish_plan(&flight, plan)
    }
    fn results(&mut self, spans: &[Range<usize>]) -> io::Result<Vec<&[f32]>> {
        let cards = self.cards.iter_mut().zip(spans);
        let rows = cards.map(|(card, span)| -> io::Result<&[f32]> {
            if span.is_empty() {
                return Ok(&[]);
            }
            if card.flight.is_some() {
                return Err(refused("a host read before the result buffer was idle"));
            }
            Ok(card.results.f32_window_mut(span.start * 4, span.len())?)
        });
        rows.collect()
    }
}

/// Stores the coded rows of a block from position `first` of a seat of `window` on their cards, runs of them at a time. No
/// packet in flight reads them.
pub(super) fn store(
    cards: &mut [PairCard],
    layer: &SparseLayer,
    (first, window): (usize, usize),
    codes: &[[u8; 640]],
) -> io::Result<()> {
    let astray = || refused("a position on no card");
    let mut row = 0;
    while row < codes.len() {
        let (rank, local) = layer.place(first + row, window)?;
        let mut end = row + 1;
        while end < codes.len() && layer.place(first + end, window)? == (rank, local + end - row) {
            end += 1;
        }
        cards
            .get_mut(rank)
            .ok_or_else(astray)?
            .store_run(local, &codes[row..end])?;
        row = end;
    }
    cards
        .last_mut()
        .ok_or_else(astray)?
        .index_run(layer.index_row + first, codes)
}

/// The address and the bytes of a whole tensor of the first card.
fn first_range(
    layout: &NanoRankLayout,
    stored: &PlacedTensor,
    base: u64,
) -> io::Result<(u64, usize)> {
    let rows = usize::try_from(stored.geometry.rows).map_err(other)?;
    let (rank, local, bytes) = located(layout, stored, 0..rows)?;
    if rank != 0 {
        return Err(refused("a host vector off the first card"));
    }
    Ok((base + local, usize::try_from(bytes).map_err(other)?))
}

impl EmbeddingRows {
    /// The embeddings of a block's tokens, `[rows, 3072]`.
    fn rows(&self, team: &Team, grid: &mut Grid, tokens: &[u32]) -> io::Result<Vec<f32>> {
        let ranges = tokens
            .iter()
            .map(|&token| {
                (
                    self.address + u64::from(token) * self.stride as u64,
                    self.stride,
                )
            })
            .collect::<Vec<_>>();
        let raw = grid.fetch(&ranges)?;
        let mut rows = vec![0.; tokens.len() * STREAM_WORDS];
        host::abreast_into(team, &mut rows, STREAM_WORDS, |i, row| {
            self.decoder.decode(&raw[i], row)
        })
        .ok_or_else(|| refused("a token embedding is no number"))?;
        Ok(rows)
    }
}

/// The operators of one block, over the cards and the host rows its layers keep.
struct Hands<'a> {
    grid: &'a mut Grid,
    retained: &'a mut Retained,
    team: &'a Team,
    layers: &'a [TargetLayer],
    /// The block's first position, and the seat's window.
    seat: (usize, usize),
}

impl RowOperators<io::Error> for Hands<'_> {
    fn attention(&mut self, layer: usize, _: bool, x: &[f32]) -> io::Result<&[f32]> {
        match self.layers.get(layer).map(|layer| &layer.attention) {
            Some(TokenMixer::Recurrent(layer)) => self.grid.recurrent(self.team, layer, x),
            Some(TokenMixer::Sparse(layer)) => {
                self.grid
                    .sparse(self.team, layer, self.seat, self.retained, x)
            }
            None => Err(refused("an attention of no layer")),
        }
    }
    fn feed_forward(
        &mut self,
        layer: usize,
        y: &[f32],
        shortcut: Option<&[f32]>,
    ) -> io::Result<&[f32]> {
        match (self.layers.get(layer).map(|layer| &layer.forward), shortcut) {
            (Some(Forward::Dense(pair)), None) => self.grid.dense(self.team, pair, y),
            (Some(Forward::Routed(layer)), Some(shortcut)) => {
                self.grid
                    .routed(self.team, layer, self.retained, y, shortcut)
            }
            _ => Err(refused("a feed-forward of no layer")),
        }
    }
}

/// A loaded target with one seat.
pub(crate) struct NemochonkTarget {
    grid: Grid,
    /// The prompt blocks on the integer matrix unit, where the plan asked for them. Without them a prompt runs the exact
    /// products in the blocks the host leads.
    units: Option<Units>,
    /// Whether every type has a tile program. Without them an exact prompt goes token by token.
    tiled: bool,
    layers: Vec<TargetLayer>,
    /// The packets of a one-token step over those layers.
    lone: Lone,
    vectors: Vec<Vectors>,
    embedding: EmbeddingRows,
    output: ProductMatrix,
    /// The host rows of a block, kept for their pages.
    space: RowSpace,
    retained: Retained,
    /// The seat's window, and the tokens it holds.
    positions: usize,
    position: usize,
    failed: bool,
}

impl NemochonkTarget {
    /// The tokens the seat holds.
    pub(crate) fn position(&self) -> usize {
        self.position
    }

    /// The most tokens it may hold.
    pub(crate) fn window(&self) -> usize {
        self.positions
    }

    /// What each card holds of the seat: its keys and values, its index rows, then its state matrices and past rows.
    pub(crate) fn seats(&self) -> impl Iterator<Item = [&[MemoryBuffer]; 3]> {
        self.grid.cards.iter().map(|card| {
            [
                card.sparse.as_ref().map_or(&[][..], |rows| rows),
                card.index.as_slice(),
                // The first of the three is written over by every block.
                card.recurrence
                    .as_ref()
                    .map_or(&[][..], |[_, kept @ ..]| kept),
            ]
        })
    }

    /// Whether an earlier pass broke off. Its layers stand at different positions, so nothing here answers any more.
    pub(crate) fn failed(&self) -> bool {
        self.failed
    }

    /// Consumes consecutive prompt tokens in blocks of up to 256 rows that end at multiples of 256, or of 1,024 on the
    /// matrix units. The answer is the last token's vocabulary row where `last` asks for it. The seat's bits do not depend on how a prompt is
    /// cut between calls.
    ///
    /// # Errors
    ///
    /// No tokens, more than the seat has room for, or a token outside the vocabulary: refused before anything is
    /// submitted, and the seat goes on. Any later error leaves the layers at different positions, so the target
    /// answers nothing afterwards and has to be loaded again.
    pub(crate) fn prompt_block(
        &mut self,
        tokens: &[u32],
        last: bool,
    ) -> io::Result<Option<Vec<f32>>> {
        self.prompt_blocks_of(tokens, last, self.most_rows())
    }

    /// Whether a prompt runs on the integer matrix unit.
    pub(crate) fn codes_prompt(&self) -> bool {
        self.units.is_some()
    }

    /// The most rows of one block.
    pub(crate) fn most_rows(&self) -> usize {
        self.units.as_ref().map_or(BLOCK_ROWS, |_| UNIT_ROWS)
    }

    /// [`Self::prompt_block`] in blocks of at most `most` rows, which a test cuts smaller.
    pub(super) fn prompt_blocks_of(
        &mut self,
        tokens: &[u32],
        last: bool,
        most: usize,
    ) -> io::Result<Option<Vec<f32>>> {
        self.admit(tokens)?;
        let start = self.position;
        let end = start + tokens.len();
        let cuts = Some(most)
            .filter(|&most| most <= self.most_rows())
            .and_then(|most| prompt_cuts(start..end, most))
            .ok_or_else(|| refused("a block of no or too many rows"))?;
        if self.units.is_none() && !self.tiled {
            let mut logits = None;
            for &token in tokens {
                logits = Some(self.decode(token)?);
            }
            return Ok(logits.filter(|_| last));
        }
        if self.units.is_none() {
            self.retained.reserve(tokens.len().min(most))?;
        }
        // A worker can unwind after a state write. Only a completed pass may reopen the seat.
        self.failed = true;
        let team = Team::lease();
        let mut logits = None;
        for cut in cuts {
            let wanted = last && cut.end == end;
            logits = self.block(&team, &tokens[cut.start - start..cut.end - start], wanted)?;
            self.position = cut.end;
        }
        drop(team);
        self.failed = false;
        Ok(logits)
    }

    /// Consumes one token, usually the one picked from the last row, and answers its vocabulary row. The row and the seat
    /// have the bits a [`Self::prompt_block`] of that token gives them, so prompts and steps may follow each other in any
    /// order. The host waits for each submitted plan before reading its card's results.
    ///
    /// # Errors
    ///
    /// As [`Self::prompt_block`]: a full seat or a token outside the vocabulary is refused before anything is submitted,
    /// and any later error ends the target.
    pub(crate) fn decode(&mut self, token: u32) -> io::Result<Vec<f32>> {
        self.admit(&[token])?;
        // As for a block: only a completed step may reopen the seat.
        self.failed = true;
        let model = Model {
            layers: &self.layers,
            vectors: &self.vectors,
            embedding: &self.embedding,
            lone: &self.lone,
        };
        let seat = (self.position, self.positions);
        let logits = decode::step(&mut self.grid, model, token, seat)?;
        self.position += 1;
        self.failed = false;
        Ok(logits)
    }

    /// Refuses what the seat cannot take, before anything is submitted.
    fn admit(&self, tokens: &[u32]) -> io::Result<()> {
        self.admit_at(self.position, tokens)
    }

    /// Refuses tokens the seat could not take if it held `position` of them. It changes nothing.
    ///
    /// # Errors
    ///
    /// A target that failed, no tokens, more than the window has room for, or a token outside the vocabulary.
    pub(crate) fn admit_at(&self, position: usize, tokens: &[u32]) -> io::Result<()> {
        if self.failed {
            return Err(refused("the target failed and has to be loaded again"));
        }
        if tokens.is_empty() || tokens.len() > self.positions.saturating_sub(position) {
            return Err(refused(&format!(
                "{} tokens behind {position} of a seat of {}",
                tokens.len(),
                self.positions
            )));
        }
        if tokens
            .iter()
            .any(|&token| token as usize >= NANO.vocabulary)
        {
            return Err(refused("a token outside the vocabulary"));
        }
        Ok(())
    }

    /// One block at the seat's position.
    fn block(&mut self, team: &Team, tokens: &[u32], last: bool) -> io::Result<Option<Vec<f32>>> {
        let embeddings = self.embedding.rows(team, &mut self.grid, tokens)?;
        if let Some(units) = &mut self.units {
            let seat = (self.position, self.positions);
            let cards = &mut self.grid.cards;
            let hidden = units.run(cards, team, &self.layers, seat, &embeddings)?;
            if !last {
                return Ok(None);
            }
            let [logits] = self.grid.project(team, &[self.output], &hidden)?;
            return Ok(Some(logits.to_vec()));
        }
        let rows = tokens.len();
        let vectors = &self.vectors;
        let mut hands = Hands {
            grid: &mut self.grid,
            retained: &mut self.retained,
            team,
            layers: &self.layers,
            seat: (self.position, self.positions),
        };
        let hidden = advance_rows(
            team,
            &mut self.space,
            &embeddings,
            rows - usize::from(last)..rows,
            |layer, key| {
                vectors
                    .get(layer.unwrap_or(NANO.layers))
                    .and_then(|layer| layer.get(key))
                    .map(Vec::as_slice)
                    .ok_or_else(|| refused(&format!("no vector {key}")))
            },
            &mut hands,
            || refused("a residual row is no number"),
        )?;
        if !last {
            return Ok(None);
        }
        let [logits] = self.grid.project(team, &[self.output], &hidden)?;
        Ok(Some(logits.to_vec()))
    }

    /// Empties the seat for another prompt.
    ///
    /// # Errors
    ///
    /// A target that failed, or a card's refusal.
    pub(crate) fn reset(&mut self) -> io::Result<()> {
        if self.failed {
            return Err(refused("the target failed and has to be loaded again"));
        }
        let kept = self.grid.cards.iter_mut();
        let cleared = kept
            .filter_map(|card| card.recurrence.as_mut())
            .try_for_each(|[_, states, history]| states.zero().and_then(|()| history.zero()));
        // Stored keys and values past the position are never read, so they stay.
        match cleared {
            Ok(()) => self.position = 0,
            Err(_) => self.failed = true,
        }
        cleared
    }
}

#[cfg(test)]
impl NemochonkTarget {
    /// Takes the blocks on the matrix units out, so prompts run the exact products, or puts them back.
    pub(super) fn with_units(&mut self, units: Option<Units>) -> Option<Units> {
        std::mem::replace(&mut self.units, units)
    }

    /// How many cards step heads of the recurrent layers.
    pub(super) fn stepping(&self) -> usize {
        let cards = self.grid.cards.iter();
        cards.filter(|card| !card.heads.is_empty()).count()
    }

    /// Hash the state matrices, the past rows of the convolutions, every card's keys and values, and the index, each on
    /// its own. Heads are hashed in their own order, so the first two digests do not depend on the cards the heads lie on.
    /// This diagnostic deliberately excludes the transient recurrent product workspace.
    pub(super) fn state_digests(&self) -> io::Result<Vec<[u8; 32]>> {
        use sha2::{Digest, Sha256};
        let mut bytes = vec![0u8; 1024 * 1024];
        let mut take = |hash: &mut Sha256, buffer: &MemoryBuffer, range: Range<usize>| {
            for offset in range.clone().step_by(bytes.len()) {
                let count = bytes.len().min(range.end - offset);
                buffer.read(offset, &mut bytes[..count])?;
                hash.update(&bytes[..count]);
            }
            Ok::<_, io::Error>(())
        };
        let cards = self.grid.cards.iter();
        let homes = cards
            .filter_map(|card| Some((card.heads.len(), card.recurrence.as_ref()?)))
            .zip(NanoGdpLayout::for_ranks(self.stepping()).map_err(other)?)
            .collect::<Vec<_>>();
        let (mut matrices, mut lags) = (Sha256::new(), Sha256::new());
        for (id, layer) in self.layers.iter().enumerate() {
            if !matches!(layer.attention, TokenMixer::Recurrent(_)) {
                continue;
            }
            let mut pasts = Vec::with_capacity(homes.len());
            for ((heads, [_, states, history]), gdp) in &homes {
                let [state, past] = gdp.ranges(id).map_err(other)?;
                take(&mut matrices, states, state)?;
                pasts.push((*heads, history, past));
            }
            for lag in 0..plan::NANO_TAPS - 1 {
                // A band of all heads lies in runs of `width` words a head, `before` words a head into a card's row.
                let mut before = 0;
                for (bands, width) in HEAD_BANDS.into_iter().take(3) {
                    for _ in 0..bands {
                        for (heads, history, past) in &pasts {
                            let row = past.len() / (plan::NANO_TAPS - 1);
                            let start = past.start + lag * row + heads * before * 4;
                            take(&mut lags, history, start..start + heads * width * 4)?;
                        }
                        before += width;
                    }
                }
            }
        }
        let mut digests = vec![matrices.finalize().into(), lags.finalize().into()];
        for card in &self.grid.cards {
            for buffer in card.sparse.iter().flatten().chain(&card.index) {
                let mut hash = Sha256::new();
                take(&mut hash, buffer, 0..buffer.size())?;
                digests.push(hash.finalize().into());
            }
        }
        Ok(digests)
    }
}
