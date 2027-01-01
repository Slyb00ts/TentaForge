// =============================================================================
// File: target.rs
// Description: A loaded NemoChonk target with its seats: its upload, its bound matrices, its prompt blocks and its steps.
// Example: let mut target = upload.finish()?; let logits = target.prompt_block(seat, &tokens, true)?;
// =============================================================================

use super::block::{
    EmbeddingTable, ExpertBank, ForwardMatrices, LONE_ROWS, MixerMatrices, RowMatrices, UNIT_ROWS,
};
use super::drafts::{HeadRoom, LeftRows, RunAhead};
use super::host::{self, Attended, Decays, IndexNorm, Landed, QueryNorm, StoredRowDecoder, Team};
use super::lead::{UnitRoom, Units};
use super::matrix::{CodeWidth, lane_table, turns};
use super::plan::{
    self, BlockBuffers, DECAYS, ENTRY_AT, FAULT, HEAD_BANDS, HEAD_WORDS, HeadPlanes, ProductMatrix,
    ProductPair, RECURRENT_MATRICES, RecurrentHome, Sheet, SparseHome, Stages, TILE_TOKENS,
};
use super::price::{
    CardPrice, DECAY, DENSE_PAIR, Directory, EXPERT_BANKS, GAIN, MatrixShape, NemochonkQuote,
    OUTPUT, PlacedTensor, READOUT, ROUTED_MATRICES, SHARED_PAIR, SPARSE_MATRICES, TAPS, TOKEN_ROWS,
    copy_end, mapped_bytes, named, residual_vectors,
};
use super::prompt::{PlacedRows, PromptCall, VocabularyRows};
use super::round::{
    NextToken, Rounds, SeatRun, StepAnswer, StepAsk, StepRoom, StepSources, StepToken, WHOLE_ROWS,
};
use super::script::{Joint, LedPlaces, finished};
use super::seats::{
    BLOCK_POSITIONS, BlockHomes, CacheBlock, RecordShape, SeatRoom, SeatRoomShape, Shortage,
};
use super::single;
use super::sparse::{
    HEADS, INDEX_WORDS, LedPlanes, NANO_CHOSEN_POSITIONS, NANO_INDEX_HEADS, listed_at,
};
use super::step::{MOST_STEP_ROWS, embeds};
use super::tables::CardTables;
use super::unsure::{RUN_ROWS, UNSURE_ROWS, dealt};
use super::{
    BLOCK_ROWS, LATENT_WORDS, NANO, PAIR_CARDS, QUERY_WORDS, STREAM_WORDS, expert_shares,
    malformed, other, refused,
};
use crate::kernels::program::{Dispatch, MAX_DISPATCHES, Program};
use crate::kernels::qwen::DispatchRunner;
use crate::memory::{ChargedAs, F32Part, MemoryBuffer, MemoryKind, PoolLedger, system_bound};
use crate::submit::NativeContext;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io;
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;
use tenta_core_types::ContentHash;
use tenta_execution_artifact::{
    COMPONENT_METADATA, ExecutionManifest, LineOrder, MAX_CHUNK_BYTES, NEMOCHONK_EXPERTS,
    ResidentMetadataContext, chunk_hash, nemochonk_branches,
};
use tenta_schedule::nemochonk::{
    RowOperators, RowSpace, advance_rows, hand_out, writes_two_blocks,
};
use tenta_tensor_parallel::nemochonk::{NanoGdpLayout, NanoRankLayout, NanoUpload};
use tenta_tensor_parallel::partition::slice_positions;

/// Words of a block's rows one host thread sends to a card at a time.
const SENT_WORDS: usize = TILE_TOKENS * STREAM_WORDS;

/// One card of the target. Each buffer has the size of its price.
pub(super) struct PairCard {
    /// The heads of the recurrent layers it steps.
    pub(super) heads: Range<usize>,
    /// The rows of the readout among its weights.
    readout: Range<usize>,
    /// The last card reads the first one's rows of the output matrix for the picks of its drafts.
    arena: Joint,
    copies: Option<MemoryBuffer>,
    maps: BTreeMap<u32, MemoryBuffer>,
    input: MemoryBuffer,
    staged: MemoryBuffer,
    table: MemoryBuffer,
    /// The staged results after their copy, in host memory.
    pub(super) results: MemoryBuffer,
    /// What holds nothing between two layers of a block or two steps, for all of them: see [`Room`]. The other card writes
    /// there too.
    scratch: Joint,
    /// The planes of the blocks the host leads in it.
    led: LedPlaces,
    pub(super) runner: DispatchRunner,
    /// The queue the experts of a step run on, beside the one of everything else.
    pub(super) aside: DispatchRunner,
    /// Whether it fails to drop its answers.
    #[cfg(test)]
    pub(super) stuck: bool,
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
    fn open(
        mut runner: DispatchRunner,
        peer: Option<&NativeContext>,
        price: &CardPrice,
        results: u64,
    ) -> io::Result<Self> {
        let mut aside = runner.open_beside()?;
        // A step may start behind the one that runs.
        for runner in [&mut runner, &mut aside] {
            runner.open_chain_lane()?;
        }
        let device = |bytes: u64| priced(bytes, |n| runner.allocate_device(n));
        let weights = |bytes: u64| Ok::<_, io::Error>(device(bytes)?.held_as(ChargedAs::Weights));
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
        let mut results = priced(results, |n| runner.allocate(n))?;
        results.write_u32_volatile(FAULT * 4, 0)?;
        let mut scratch = Joint::of(device(price.scratch)?, peer)?;
        let led = LedPlaces::over(scratch.buffer.va(), &price.heads);
        // Every user of the scratch has its heads' planes in front, and the ones there are nobody's to write.
        scratch.buffer.write_f32(0, &[1.; plan::ONES])?;
        Ok(Self {
            heads: price.heads.clone(),
            readout: price.readout.clone(),
            arena: Joint::of(weights(price.arena)?, None)?,
            copies: (price.copies > 0)
                .then(|| weights(price.copies))
                .transpose()?,
            maps,
            input: device(price.input)?,
            staged: device(price.staged)?,
            table: device(price.table)?,
            results,
            scratch,
            led,
            runner,
            aside,
            #[cfg(test)]
            stuck: false,
        })
    }
    pub(super) fn buffers(&self) -> BlockBuffers {
        BlockBuffers {
            input: self.input.va(),
            hidden: self.led.hidden,
            results: self.staged.va(),
        }
    }
    /// Where the scratch starts.
    pub(super) fn scratch(&self) -> u64 {
        self.scratch.buffer.va()
    }
    pub(super) fn scratch_bytes(&self) -> u64 {
        self.scratch.buffer.size() as u64
    }
    /// Lets another card read the weights.
    pub(super) fn share_weights(&mut self, peer: &NativeContext) -> io::Result<()> {
        self.arena.share(peer)
    }
    /// Writes words at an address of the scratch, which no packet in flight reads.
    pub(super) fn write_scratch(&mut self, address: u64, words: &[f32]) -> io::Result<()> {
        let offset = self.scratch.offset(address)?;
        self.scratch.buffer.write_f32(offset, words)
    }
    /// [`Self::write_scratch`] for bytes.
    pub(super) fn write_scratch_bytes(&mut self, address: u64, bytes: &[u8]) -> io::Result<()> {
        let offset = self.scratch.offset(address)?;
        self.scratch.buffer.write(offset, bytes)
    }
    /// The next `words` from such an address on in parts, for several threads to write.
    pub(super) fn scratch_parts(
        &mut self,
        address: u64,
        words: usize,
        part: usize,
    ) -> io::Result<Vec<F32Part<'_>>> {
        let offset = self.scratch.offset(address)?;
        self.scratch.buffer.f32_parts_mut(offset, words, part)
    }
    fn sheet(&self) -> Sheet {
        Sheet::at(self.table.va())
    }
    /// The fault words of the next launch's BF16 products, one a row of the block.
    fn faults(&self) -> u64 {
        plan::past(self.results.va(), FAULT)
    }
    /// Takes the fault words back to zero, and answers whether one was not. The card is idle.
    fn take_faults(&mut self) -> io::Result<bool> {
        let mut any = false;
        for row in 0..BLOCK_ROWS {
            let at = (FAULT + row) * 4;
            if self.results.read_u32_volatile(at)? != 0 {
                any = true;
                self.results.write_u32_volatile(at, 0)?;
            }
        }
        Ok(any)
    }
    /// Writes over the answers it copied to the host, also those of products that noted nothing. They are no numbers until the next
    /// launch leaves its own. The card is idle.
    fn discard(&mut self) -> io::Result<()> {
        #[cfg(test)]
        if self.stuck {
            return Err(refused("a card keeps its answers"));
        }
        let answers = self.results.f32_window_mut(0, plan::RESULT_WORDS)?;
        answers.fill(f32::NAN);
        Ok(())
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
        let offset = self.scratch.offset(plan::past(self.led.hidden, word))?;
        self.scratch.buffer.write(offset, &bytes)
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
    /// Names the seat of the next launches: its entry, and the card's own positions of it in their order. The card is idle.
    fn seated(&mut self, entry: [u64; 2], ordered: &[u32]) -> io::Result<()> {
        let bytes = |words: &[u32]| {
            words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let entry = entry.into_iter().flat_map(u64::to_le_bytes);
        self.input.write(ENTRY_AT, &entry.collect::<Vec<_>>())?;
        // A row that sees no more than it attends to reads them in this order.
        let first = ordered.first().copied().unwrap_or(0);
        let mut list = ordered[..ordered.len().min(NANO_CHOSEN_POSITIONS)].to_vec();
        list.resize(NANO_CHOSEN_POSITIONS, first);
        self.input.write(0, &bytes(&list))
    }
    /// Writes each row's exponents of the card's heads. A launch that reads no rate may run.
    fn write_exponents(&mut self, exponents: &[[f32; DECAYS]]) -> io::Result<()> {
        let rates = HeadPlanes::of(&self.heads).rates;
        if self.heads.is_empty() {
            return Err(refused("exponents for a card without heads"));
        }
        for (row, exponents) in exponents.iter().enumerate() {
            let to = plan::past(self.led.heads, rates.row(row));
            self.write_scratch(to, &exponents[self.heads.clone()])?;
        }
        Ok(())
    }
}

/// Host memory of `bytes` for the token embeddings, `priced` where it is mapped, which every card reads. It is the driver's
/// own, never registered pages of the process: the driver stops the queues of a process whose registered pages the system
/// takes back.
fn token_rows(cards: &[NativeContext], bytes: u64, priced: u64) -> io::Result<Joint> {
    let (first, peers) = cards.split_first().ok_or_else(|| refused("no card"))?;
    if mapped_bytes(bytes)? != priced {
        return Err(refused(
            "the token embeddings are not the size they were priced at",
        ));
    }
    system_bound::admit(bytes, 1)?;
    let buffer = MemoryBuffer::allocate(first, bytes, MemoryKind::HostRegion).map_err(|error| {
        if system_bound::refused_by_kfd(&error) {
            system_bound::learn_from_refusal();
        }
        io::Error::new(
            error.kind(),
            format!("NemoChonk: {bytes} bytes of host memory for the token embeddings: {error}"),
        )
    })?;
    Joint::of(buffer, peers.first())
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
    /// The token embeddings, in memory of the driver's that every card reads.
    tokens: Joint,
    /// Each card's copies.
    twins: Vec<Vec<Twin>>,
    /// The planes of the blocks on the matrix units, where they are priced.
    room: Option<UnitRoom>,
    steps: StepRoom,
    seats: SeatRoom,
    fault: Fault,
}

impl Arenas {
    /// The cards' buffers at their price and the room of the steps and the seats, for the weights of `layout`.
    fn allocated(
        cards: Vec<DispatchRunner>,
        layout: &NanoRankLayout,
        quote: &NemochonkQuote,
        budgets: &[Option<PoolLedger>],
        fault: Fault,
    ) -> io::Result<Self> {
        let NemochonkQuote {
            directory,
            arena,
            price,
            room: shape,
            ..
        } = quote;
        let (shape, positions) = (*shape, shape.window);
        if layout.arena_bytes() != *arena {
            return Err(malformed("another manifest than the priced one"));
        }
        let twins = price
            .cards
            .iter()
            .enumerate()
            .map(|(rank, card)| twins(directory, layout, rank, card))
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
        let contexts = cards
            .iter()
            .map(|card| card.context().clone())
            .collect::<Vec<_>>();
        let tokens = token_rows(&contexts, layout.aside_bytes(), price.tokens)?;
        let cards = cards.into_iter().zip(&price.cards).enumerate();
        let cards = cards.map(|(rank, (runner, card))| {
            let peer = (contexts.len() == PAIR_CARDS).then(|| &contexts[1 - rank]);
            PairCard::open(runner, peer, card, price.results)
        });
        let cards = cards.collect::<io::Result<Vec<_>>>()?;
        let room = match cards.as_slice() {
            [first, second] if price.units() => Some(UnitRoom::open(
                [first, second],
                [first.heads.clone(), second.heads.clone()],
                positions,
            )?),
            _ => None,
        };
        let runners = cards.iter().map(|card| &card.runner).collect::<Vec<_>>();
        let heads = cards.iter().map(|card| card.heads.clone()).collect();
        let steps = StepRoom::open(&cards, heads, positions, price.products())?;
        let stepping = cards.iter().filter(|card| !card.heads.is_empty()).count();
        let records = NanoGdpLayout::for_ranks(stepping).map_err(other)?;
        let seats = SeatRoom::open(&runners, shape, &records, budgets)?;
        Ok(Arenas {
            cards,
            tokens,
            twins,
            room,
            steps,
            seats,
            fault,
        })
    }

    /// Places one authenticated part. What the copies of any card need goes to them from the same bytes.
    fn write(&mut self, rank: usize, offset: u64, bytes: &[u8]) -> io::Result<()> {
        let at = usize::try_from(offset).map_err(other)?;
        if rank == self.cards.len() {
            return self.tokens.buffer.write(at, bytes);
        }
        self.cards
            .get_mut(rank)
            .ok_or_else(|| refused("a write to no card"))?
            .arena
            .buffer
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
    quote: NemochonkQuote,
}

impl NemochonkUpload {
    /// Allocates what `quote` names over `cards`, a runner for each card it was asked for, and takes the metadata.
    /// What the seats take later is drawn from each card's account in `budgets`, where it has one.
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
        budgets: &[Option<PoolLedger>],
    ) -> io::Result<Self> {
        let ids = cards.iter().map(|card| card.context().gpu_id());
        if cards.is_empty() || ids.collect::<BTreeSet<_>>().len() != cards.len() {
            return Err(refused("no card, or one card twice"));
        }
        if [cards.len(), budgets.len()] != [quote.price.cards.len(); 2] {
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
        let shares = expert_shares(quote.arena.len())?;
        let cut = |manifest: &ExecutionManifest| quote.layout(manifest, &shares);
        let open = |layout: &NanoRankLayout| {
            let allocated = Arenas::allocated(cards, layout, &quote, budgets, Arc::clone(&fault));
            allocated.map_err(|error| {
                let text = error.to_string();
                *fault.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
                text
            })
        };
        let mut receiver = NanoUpload::open_with(context, address, metadata, cut, writer, open)
            .map_err(|error| refusal_of(&fault, error))?;
        if quote.turned() {
            receiver = receiver.turning(LineOrder::Strided);
        }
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
            quote,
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
        self.finish_over(|_| ())
    }

    /// [`Self::finish`] behind `change` of the cards, with which a test asks for rows that a card does not have.
    pub(super) fn finish_over(
        self,
        change: impl FnOnce(&mut [PairCard]),
    ) -> io::Result<NemochonkTarget> {
        let (layout, arenas) = self.receiver.finish().map_err(malformed)?;
        arenas.bound(&layout, self.quote, change)
    }
}

impl Arenas {
    /// The target over weights that have all arrived.
    fn bound(
        self,
        layout: &NanoRankLayout,
        quote: NemochonkQuote,
        change: impl FnOnce(&mut [PairCard]),
    ) -> io::Result<NemochonkTarget> {
        let (turned, single) = (quote.turned(), quote.single());
        let NemochonkQuote {
            directory, price, ..
        } = quote;
        let Self {
            mut cards,
            tokens,
            twins,
            room,
            mut steps,
            seats,
            ..
        } = self;
        change(&mut cards);
        let mut grid = PairCards {
            cards,
            single,
            noted: false,
            #[cfg(test)]
            watch: Default::default(),
        };
        // The price has the copies for either.
        let readers = if price.copied() { grid.cards.len() } else { 1 };
        let vectors = grid.vectors(layout, &directory)?;
        let decays = grid.decays(layout, &directory, &vectors)?;
        let binder = Binder {
            cards: &grid.cards,
            layout,
            directory: &directory,
            twins: &twins,
            tokens: &tokens,
            vectors: &vectors,
            seats: &seats,
            readers,
            turned,
        };
        let layers = binder.layers(decays)?;
        let heads = grid.cards.iter().map(|card| card.heads.clone());
        let heads = heads.collect::<Vec<_>>();
        let tables = CardTables::of(&layers, &vectors, &heads, &mut |rank, bytes| {
            steps.put(rank, bytes)
        })?;
        let units = room.map(|room| binder.units(room, &layers, &tables));
        let mut units = units.transpose()?;
        if let Some(units) = &mut units {
            units.widen(&grid.cards, seats.budgets(), (&layers, &tables))?;
        }
        let readout = binder.readout()?;
        let embedding = binder.embedding()?;
        let bound = StepSources {
            layers: &layers,
            tables: &tables,
            embedding: &embedding,
            readout: &readout,
        };
        let mut steps = Rounds::of(steps, &bound)?;
        if price.tries() {
            steps.tries(&grid.cards, seats.shape().window)?;
        }
        Ok(NemochonkTarget {
            grid,
            tokens,
            units,
            width: CodeWidth::Int8,
            tiled: directory.tiled()?,
            layers,
            tables,
            coded: steps.most(true) > 1,
            steps,
            head: None,
            under: VecDeque::new(),
            vectors,
            embedding,
            readout,
            space: RowSpace::default(),
            retained: Retained::default(),
            held: vec![Held::default(); seats.shape().seats],
            tried: vec![None; seats.shape().seats],
            seats,
            placed: Vec::new(),
            stopped: None,
            asked_beside: None,
            lent: None,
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

/// A recurrent layer: the part of each card that steps some of its heads, its output and its decays.
pub(super) struct RecurrentLayer {
    pub(super) homes: Vec<RecurrentHome>,
    /// The first card's output matrix, and the second one's copy where it has one ([`Binder::readers`]).
    pub(super) outputs: Vec<ProductMatrix>,
    pub(super) decays: Decays,
}

pub(super) struct SparseLayer {
    /// Its number among the sparse layers.
    pub(super) ordinal: usize,
    /// Query, key, value and index over the residual row.
    pub(super) inputs: [ProductMatrix; 4],
    pub(super) output: ProductMatrix,
    pub(super) norm: IndexNorm,
    /// The layer's keys and values on each card, in the first block of the pool.
    pub(super) homes: Vec<SparseHome>,
    /// The index's query over the row this norm leaves, and the weights of its heads over the residual row.
    pub(super) asking: QueryNorm,
    pub(super) asked: ProductMatrix,
    pub(super) weights: ProductMatrix,
    /// The layer's codes of the index in that block, on the last card.
    pub(super) index: u64,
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
    /// The experts of each card of a pair.
    pub(super) banks: Vec<ExpertBank>,
}

pub(super) enum TokenMixer {
    Recurrent(Box<RecurrentLayer>),
    Sparse(Box<SparseLayer>),
}

pub(super) enum Forward {
    None,
    /// The first card's pair, and the second one's copy where it has one ([`Binder::readers`]).
    Dense(Vec<ProductPair>),
    Routed(Box<ExpertLayer>),
}

pub(super) struct TargetLayer {
    pub(super) attention: TokenMixer,
    pub(super) forward: Forward,
}

/// The stored rows of the token embeddings, where every card reads them.
pub(super) struct EmbeddingRows {
    pub(super) address: u64,
    pub(super) stride: usize,
    pub(super) decoder: StoredRowDecoder,
    /// The program that computes them on the card, for a type that has one.
    pub(super) program: Option<Program>,
}

impl EmbeddingRows {
    /// What a card computes them with.
    pub(super) fn table(&self) -> Option<EmbeddingTable> {
        self.program
            .map(|program| (program, self.address, self.stride))
    }
}

/// The sparse layers in front of a layer.
fn attention_before(id: usize) -> io::Result<usize> {
    let schedule = NANO.recurrence;
    let schedule = schedule.ok_or_else(|| refused("a target without its schedule"))?;
    Ok(schedule.attention_layers(id))
}

/// The layers that are not sparse ones.
pub(super) fn recurrent_layers() -> io::Result<usize> {
    Ok(NANO.layers - attention_before(NANO.layers)?)
}

/// What the layers are bound from, once the weights lie on their cards.
struct Binder<'a> {
    cards: &'a [PairCard],
    layout: &'a NanoRankLayout,
    directory: &'a Directory,
    twins: &'a [Vec<Twin>],
    tokens: &'a Joint,
    vectors: &'a [Vectors],
    seats: &'a SeatRoom,
    /// How many cards have every matrix a row reads.
    readers: usize,
    /// Whether the load laid the experts' MXFP4 downs out by their columns.
    turned: bool,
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
        if local + bytes > card.arena.buffer.size() as u64
            || matrix.stride() as u64 != stored.geometry.stride
        {
            return Err(refused("a matrix past its arena or of another row size"));
        }
        ProductMatrix {
            rank,
            weights: card.arena.buffer.va() + local,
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
    /// The address of the `run` of a tensor where the card `rank` reads it: in its arena, or in its own copy of the first card's
    /// rows. Rows that lie on another card alone, or on two, are refused.
    fn lies(
        &self,
        rank: usize,
        name: &str,
        stored: &PlacedTensor,
        run: Range<usize>,
    ) -> io::Result<u64> {
        let (owner, local, bytes) = located(self.layout, stored, run.clone())?;
        if owner == rank {
            let arena = &self.card(rank)?.arena.buffer;
            let inside = local + bytes <= arena.size() as u64;
            return inside
                .then(|| arena.va() + local)
                .ok_or_else(|| refused("a tensor past its arena"));
        }
        if owner != 0 {
            return Err(refused(&format!(
                "{name}: rows {run:?} lie on card {owner} alone, and card {rank} asks for them"
            )));
        }
        self.copy(rank, stored, run)
    }
    /// The `run` of a matrix where the card `rank` reads it ([`Self::lies`]).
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
            skipped: 0,
        };
        if part.stride() as u64 != stored.geometry.stride {
            return Err(refused("a matrix of another row size"));
        }
        ProductMatrix {
            weights: self.lies(rank, name, stored, run)?,
            map: self.map(rank, part)?,
            ..part
        }
        .checked()
    }
    /// A layer's whole matrices where the card `rank` reads them.
    fn of_layer<const N: usize>(
        &self,
        rank: usize,
        id: usize,
        shapes: &[MatrixShape; N],
    ) -> io::Result<[ProductMatrix; N]> {
        let mut all = Vec::with_capacity(N);
        for &(key, rows, columns) in shapes {
            let name = named(id, &format!("{key}.weight"));
            all.push(self.matrix_on(rank, &name, (rows, columns), 0..rows)?);
        }
        all.try_into()
            .map_err(|_| refused("a layer without a matrix"))
    }
    fn pair(&self, rank: usize, id: usize, shapes: &[MatrixShape; 2]) -> io::Result<ProductPair> {
        let [up, down] = self.of_layer(rank, id, shapes)?;
        ProductPair { up, down }.checked()
    }
    /// The first card's shared pair, then every other card's copy of it.
    fn shared(&self, id: usize) -> io::Result<Vec<ProductPair>> {
        (0..self.cards.len())
            .map(|rank| self.pair(rank, id, &SHARED_PAIR))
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
                skipped: 0,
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
    /// The address of the `runs` of a binary32 tensor where a card reads them ([`Self::lies`]). They have to follow each other
    /// there.
    fn single(
        &self,
        rank: usize,
        id: usize,
        (key, rows, columns): MatrixShape,
        runs: Vec<Range<usize>>,
    ) -> io::Result<u64> {
        let name = named(id, &format!("{key}.weight"));
        let stored = self.directory.shaped(&name, rows, columns)?;
        if stored.geometry.ggml_type != 0 || stored.geometry.stride != columns as u64 * 4 {
            return Err(refused(&format!("{name} is not binary32")));
        }
        let mut place = None;
        for run in runs {
            let bytes = (run.len() * columns * 4) as u64;
            let from = self.lies(rank, &name, stored, run)?;
            let (first, end) = place.unwrap_or((from, from));
            if from != end {
                return Err(refused(&format!("a card's rows of {name} lie apart")));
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
        if card.heads.is_empty() {
            return Err(refused("a recurrent layer on a card without heads"));
        }
        let [state, past] = RecordShape::of(gdp).layer(gdp, id)?;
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
            ordinal: id - attention_before(id)?,
            inputs,
            planes: card.led.heads,
            history: past.start,
            state: state.start,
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
        let homes = homes.collect::<io::Result<Vec<_>>>()?;
        let outputs = (0..self.readers).map(|rank| {
            let [output] = self.of_layer(rank, id, &[OUTPUT])?;
            Ok(output)
        });
        Ok(RecurrentLayer {
            outputs: outputs.collect::<io::Result<_>>()?,
            homes,
            decays,
        })
    }
    /// The projections of the strengths of each home's heads where the card `rank` reads them.
    fn betas(
        &self,
        rank: usize,
        id: usize,
        homes: &[RecurrentHome],
    ) -> io::Result<Vec<Vec<ProductMatrix>>> {
        let (key, rows, columns) = RECURRENT_MATRICES[3];
        let name = named(id, &format!("{key}.weight"));
        let (bands, width) = HEAD_BANDS[3];
        let betas = homes.iter().map(|home| {
            let runs = plan::head_runs(bands, width, &home.heads).into_iter();
            let runs = runs.map(|run| self.matrix_on(rank, &name, (rows, columns), run));
            runs.collect()
        });
        betas.collect()
    }
    fn sparse(&self, id: usize) -> io::Result<SparseLayer> {
        let [query, key, value, index, output, asked, weights] =
            self.of_layer(0, id, &SPARSE_MATRICES)?;
        let asking = QueryNorm::checked(
            vector(self.vectors, id, "indexer.q_norm.weight", STREAM_WORDS)?.to_vec(),
            vector(self.vectors, id, "indexer.q_norm.bias", STREAM_WORDS)?.to_vec(),
        )?;
        let norm = IndexNorm::checked(
            vector(self.vectors, id, "indexer.k_norm.weight", 128)?.to_vec(),
            vector(self.vectors, id, "indexer.k_norm.bias", 128)?.to_vec(),
        )?;
        let ordinal = attention_before(id)?;
        let ranks = self.cards.len();
        let homes = (0..ranks).map(|rank| {
            let (shape, blocks) = (CacheBlock::of(rank, ranks), self.seats.blocks(rank));
            SparseHome {
                keys: blocks + shape.keys(ordinal) as u64,
                values: blocks + shape.values(ordinal) as u64,
            }
        });
        let last = CacheBlock::of(ranks - 1, ranks).index(ordinal) as u64;
        Ok(SparseLayer {
            ordinal,
            inputs: [query, key, value, index],
            output,
            norm,
            homes: homes.collect(),
            asking,
            asked,
            weights,
            index: self.seats.blocks(ranks - 1) + last,
        })
    }
    fn routed(&self, id: usize) -> io::Result<ExpertLayer> {
        let [router, narrow, widen] = self.of_layer(0, id, &ROUTED_MATRICES)?;
        let experts = self.experts(id)?;
        let pair = (0..self.cards.len()).filter(|_| self.cards.len() == PAIR_CARDS);
        let banks = pair.map(|rank| {
            let bank = ExpertBank::of(rank, &experts)?;
            Ok(ExpertBank {
                turned: self.turned && turns(&bank.base.down),
                ..bank
            })
        });
        Ok(ExpertLayer {
            banks: banks.collect::<io::Result<_>>()?,
            inputs: [router, narrow],
            widen,
            bias: vector(self.vectors, id, "exp_probs_b.bias", NEMOCHONK_EXPERTS)?.to_vec(),
            gain: vector(self.vectors, id, "ffn_routed_norm.weight", LATENT_WORDS)?.to_vec(),
            shared: self.shared(id)?,
            experts,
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
                1 => {
                    let pairs = (0..self.readers).map(|rank| self.pair(rank, id, &DENSE_PAIR));
                    Forward::Dense(pairs.collect::<io::Result<_>>()?)
                }
                _ => Forward::Routed(Box::new(self.routed(id)?)),
            };
            layers.push(TargetLayer { attention, forward });
        }
        Ok(layers)
    }
    /// The rows of the readout on each card that holds some, in the order of the vocabulary.
    fn readout(&self) -> io::Result<Vec<ProductMatrix>> {
        let (name, rows, columns) = READOUT;
        let (stored, storage) = self.directory.matrix(name, rows, columns)?;
        let runs = self.cards.iter().map(|card| card.readout.clone());
        let runs = runs.enumerate().filter(|(_, run)| !run.is_empty());
        runs.map(|(rank, run)| {
            let part = ProductMatrix {
                rank,
                rows: run.len(),
                columns,
                weights: 0,
                map: 0,
                storage,
                skipped: 0,
            };
            let part = self.placed(stored, run.start, part)?;
            if part.rank != rank {
                return Err(refused("rows of the readout on another card"));
            }
            Ok(part)
        })
        .collect()
    }
    /// The blocks on the matrix units, and what they read beside the layers and the tables.
    fn units(
        &self,
        room: UnitRoom,
        layers: &[TargetLayer],
        tables: &CardTables,
    ) -> io::Result<Units> {
        Units::of(
            room,
            [self.rows(0, layers)?, self.rows(1, layers)?],
            self.embedding()?.table(),
            (layers, tables),
        )
    }
    /// What the card `rank` multiplies its own rows of a block by.
    fn rows(&self, rank: usize, layers: &[TargetLayer]) -> io::Result<Vec<RowMatrices>> {
        let layers = layers.iter().enumerate().map(|(id, layer)| {
            let mixer = match &layer.attention {
                TokenMixer::Recurrent(layer) => {
                    let [decays, output] = self.of_layer(rank, id, &[DECAY, OUTPUT])?;
                    MixerMatrices::Recurrent {
                        decays,
                        betas: self.betas(rank, id, &layer.homes)?,
                        output,
                    }
                }
                TokenMixer::Sparse(_) => {
                    MixerMatrices::Sparse(Box::new(self.of_layer(rank, id, &SPARSE_MATRICES)?))
                }
            };
            let forward = match &layer.forward {
                Forward::None => ForwardMatrices::None,
                Forward::Dense(_) => ForwardMatrices::Dense(self.pair(rank, id, &DENSE_PAIR)?),
                Forward::Routed(_) => ForwardMatrices::Routed(
                    Box::new(self.of_layer(rank, id, &ROUTED_MATRICES)?),
                    self.pair(rank, id, &SHARED_PAIR)?,
                ),
            };
            Ok(RowMatrices { mixer, forward })
        });
        layers.collect()
    }
    fn embedding(&self) -> io::Result<EmbeddingRows> {
        let (name, rows, columns) = TOKEN_ROWS;
        let stored = self.directory.shaped(name, rows, columns)?;
        let (rank, local, _) = located(self.layout, stored, 0..rows)?;
        if rank != self.cards.len() {
            return Err(refused("the token embeddings are not beside the cards"));
        }
        Ok(EmbeddingRows {
            address: self.tokens.buffer.va() + local,
            stride: usize::try_from(stored.geometry.stride).map_err(other)?,
            decoder: decoder(name, stored)?,
            program: embeds(stored.geometry.ggml_type),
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
const NOTED: &str = "a BF16 product of a block noted a row";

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
pub(super) struct PairCards {
    pub(super) cards: Vec<PairCard>,
    /// Whether the blocks the host leads read activations of one BF16 term ([`single`]).
    single: bool,
    /// Whether a launch of the running block, which ended on every card, noted a row in its fault words. Nothing else went
    /// wrong then, and the block is of one seat.
    pub(super) noted: bool,
    #[cfg(test)]
    pub(super) watch: super::single_device_tests::Watch,
}

impl PairCards {
    fn first(&mut self) -> io::Result<&mut PairCard> {
        self.cards
            .first_mut()
            .ok_or_else(|| refused("a target on no card"))
    }

    /// One submission a card, all in flight together, then one wait for all of them. Every submission is waited
    /// for, also behind an error, so the cards are idle when this returns.
    pub(super) fn launch(&mut self, plans: &[(usize, Vec<Dispatch>)]) -> io::Result<()> {
        self.launch_beside(plans, |_| Ok(()))
    }

    /// [`Self::launch`] with `work` on the host while the cards run. It may write what no packet of them touches.
    fn launch_beside(
        &mut self,
        plans: &[(usize, Vec<Dispatch>)],
        work: impl FnOnce(&mut [PairCard]) -> io::Result<()>,
    ) -> io::Result<()> {
        #[cfg(test)]
        let clock = std::time::Instant::now();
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
            let waited = finished(&mut self.cards[rank].runner, &ticket, plan, None);
            outcome = outcome.and(waited);
        }
        #[cfg(test)]
        self.watch.cards(clock.elapsed());
        outcome
    }

    /// [`Self::launch_beside`] for packets among which BF16 products may be. The fault words of its cards are zero before it
    /// and read once all of them are idle, before anybody uses a result: no packet of the launch may. Behind a noted row no card
    /// keeps an answer.
    fn launch_noting(
        &mut self,
        plans: &[(usize, Vec<Dispatch>)],
        work: impl FnOnce(&mut [PairCard]) -> io::Result<()>,
    ) -> io::Result<()> {
        if !self.single {
            return self.launch_beside(plans, work);
        }
        for (rank, _) in plans {
            let card = self.cards.get_mut(*rank);
            let card = card.ok_or_else(|| refused("a launch on no card"))?;
            if card.take_faults()? {
                return Err(refused("a fault word nobody read"));
            }
        }
        for (rank, plan) in plans {
            single::checked(plan, self.cards[*rank].buffers().hidden)?;
        }
        #[cfg(test)]
        let tried = self.tried(plans)?;
        self.launch_beside(plans, work)?;
        #[cfg(test)]
        if let Some((rank, row)) = tried.or_else(|| self.watch.strikes(plans)) {
            self.cards[rank]
                .results
                .write_u32_volatile((FAULT + row) * 4, 1)?;
        }
        let mut any = false;
        for (rank, _) in plans {
            any |= self.cards[*rank].take_faults()?;
        }
        if any {
            // First: where a card fails to, that is no fault of the seat, and the target ends.
            self.cards.iter_mut().try_for_each(PairCard::discard)?;
            self.noted = true;
            return Err(refused(NOTED));
        }
        Ok(())
    }

    /// Runs the turns of BF16 products on some cards, each with the words of answers it leaves. A turn starts once no card noted a
    /// row in the one before it.
    fn launch_in_turns(
        &mut self,
        cards: Vec<(usize, single::ProductTurns, usize)>,
    ) -> io::Result<()> {
        for launch in single::launches(cards) {
            let mut plans = Vec::with_capacity(launch.len());
            for (rank, stages, words) in launch {
                let card = self.cards.get_mut(rank);
                let card = card.ok_or_else(|| refused("a launch on no card"))?;
                plans.push((rank, card.landed(None, stages, words)?));
            }
            self.launch_noting(&plans, |_| Ok(()))?;
        }
        Ok(())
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

    pub(super) fn cards(&self) -> usize {
        self.cards.len()
    }

    pub(super) fn cards_mut(&mut self) -> &mut [PairCard] {
        &mut self.cards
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
        self.project_from(team, matrices, N, x)
    }

    /// [`Self::project`] where the matrices from number `half` on take BF16 rows in a prompt that has them.
    fn project_from<const N: usize>(
        &mut self,
        team: &Team,
        matrices: &[ProductMatrix; N],
        half: usize,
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
        let used = self.multiply(matrices, half, rows, x)?;
        let mut rest = self.numbers(team, used)?;
        Ok(matrices.map(|matrix| {
            let (own, tail) = rest.split_at(rows * matrix.rows);
            rest = tail;
            own
        }))
    }

    /// Leaves the products of `rows` rows in the first card's host memory, and answers their words.
    fn multiply(
        &mut self,
        matrices: &[ProductMatrix],
        half: usize,
        rows: usize,
        x: &[f32],
    ) -> io::Result<usize> {
        let noting = self.single && half < matrices.len();
        let card = self.first()?;
        card.write_rows(0, x)?;
        let mut sheet = card.sheet();
        let noted = noting.then(|| (half, card.faults()));
        let (stage, used) = plan::product_stage(rows, card.buffers(), matrices, &mut sheet, noted)?;
        let plan = card.landed(Some(&sheet), vec![stage], used)?;
        self.launch_noting(&[(0, plan)], |_| Ok(()))?;
        Ok(used)
    }

    /// The vocabulary rows of hidden rows, none for one that holds a value that is no number.
    pub(super) fn read_out(
        &mut self,
        readout: &[ProductMatrix],
        hidden: &[f32],
    ) -> io::Result<VocabularyRows> {
        if hidden.is_empty() {
            return Ok(Vec::new());
        }
        let count = hidden.len() / STREAM_WORDS;
        let mut plans = Vec::with_capacity(readout.len());
        for part in readout {
            let card = &mut self.cards[part.rank];
            card.write_rows(0, hidden)?;
            let mut sheet = card.sheet();
            let own = std::slice::from_ref(part);
            let (stage, used) = plan::product_stage(count, card.buffers(), own, &mut sheet, None)?;
            plans.push((part.rank, card.landed(Some(&sheet), vec![stage], used)?));
        }
        self.launch(&plans)?;
        let mut rows = vec![Vec::with_capacity(NANO.vocabulary); count];
        for part in readout {
            let results = &mut self.cards[part.rank].results;
            let own: &[f32] = results.f32_window_mut(0, count * part.rows)?;
            for (row, own) in rows.iter_mut().zip(own.chunks_exact(part.rows)) {
                row.extend_from_slice(own);
            }
        }
        let rows = rows.into_iter();
        Ok(rows.map(|row| host::finite(&row).then_some(row)).collect())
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
        let to = plan::past(first.led.heads, normed.first);
        let parts = first.scratch_parts(to, rows * normed.stride, normed.stride)?;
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
    /// first one runs. The first card then multiplies the normed rows of all heads by the output matrix. Where the prompt has
    /// BF16 rows, the first launch is their products alone: no state is written before their fault words are read.
    fn recurrent(&mut self, team: &Team, layer: &RecurrentLayer, x: &[f32]) -> io::Result<&[f32]> {
        let rows = rows_of(x)?;
        let words = rows * STREAM_WORDS;
        let count = layer.homes.len();
        self.send(team, count, x)?;
        let mut mixed = Vec::with_capacity(count);
        let mut stepped = Vec::with_capacity(count);
        let mut closing = None;
        let noting = self.single;
        for (rank, (card, home)) in self.cards.iter_mut().zip(&layer.homes).enumerate() {
            let buffers = card.buffers();
            let mut sheet = card.sheet();
            let noted = noting.then(|| card.faults());
            let mut stages = plan::recurrent_stages(rows, buffers, home, &mut sheet, noted)?;
            let mut left = rows * home.heads.len() * HEAD_WORDS;
            if rank == 0 {
                let output = layer.outputs.first();
                let output = *output.ok_or_else(|| refused("a layer without its output"))?;
                let output =
                    plan::recurrent_output(rows, buffers, home, output, &mut sheet, noted)?;
                if count == 1 {
                    stages.stepped.push(output);
                    left = words;
                } else {
                    closing = Some(output);
                    left = 0;
                }
            }
            card.record(&sheet)?;
            let plan = if noting {
                // The products end beside each other, so a copy of one quad that nobody reads waits for them.
                card.landed(None, stages.mixed, 4)?
            } else {
                plan::kept(stages.mixed)?
            };
            mixed.push((rank, plan));
            let plan = if left == 0 {
                plan::kept(stages.stepped)?
            } else {
                card.landed(None, stages.stepped, left)?
            };
            stepped.push((rank, plan));
        }
        self.launch_noting(&mixed, |cards| {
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
        self.launch_noting(&stepped, |_| Ok(()))?;
        if let Some(output) = closing {
            self.gather(team, rows, &layer.homes)?;
            let plan = self.first()?.landed(None, vec![output], words)?;
            self.launch_noting(&[(0, plan)], |_| Ok(()))?;
        }
        self.numbers(team, words)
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
        far.write_scratch(plan::past(far.led.hidden, shares), &weights)?;
        far.write_scratch(plan::past(far.led.hidden, sought), &queries)?;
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
            finished(&mut far.runner, &ticket, &plan, None)?;
            if far.results.read_u32_volatile(FAULT * 4)? != 0 {
                return Err(refused("the index scores a position with no number"));
            }
            let [lists, counts] = LedPlanes::lists(run.start);
            let words: &[f32] = far.results.f32_window_mut(0, words)?;
            let to = [counts, lists].map(|word| plan::past(near.led.hidden, word));
            near.write_scratch(to[0], &words[..run.len()])?;
            near.write_scratch(to[1], &words[listed_at(run.len())..])?;
        }
        Ok(())
    }

    /// The sparse attention of one layer over a block that starts at position `first` of the seat `own`. All
    /// its positions are stored before the first row reads, and each row's own count keeps the later ones out of its
    /// sight.
    fn sparse(
        &mut self,
        team: &Team,
        layer: &SparseLayer,
        (seats, (own, first)): (&mut SeatRoom, (usize, usize)),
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
        seats.store(layer.ordinal, (own, first), &stored)?;
        let chosen = first + rows > NANO_CHOSEN_POSITIONS;
        if chosen {
            self.choose(team, layer, first, x)?;
        }
        let mut used = vec![0; ranks];
        let mut plans = Vec::with_capacity(ranks);
        for (rank, card) in self.cards.iter_mut().enumerate() {
            let longest = slice_positions(first + rows, rank, ranks).min(NANO_CHOSEN_POSITIONS);
            if longest == 0 {
                continue;
            }
            card.write_rows(0, queries)?;
            if !chosen {
                let [_, counts] = LedPlanes::lists(0);
                let own = |row| slice_positions(first + row + 1, rank, ranks) as u32;
                card.note(counts, (0..rows).map(own))?;
            }
            let (stages, words) =
                LedPlanes(card.buffers()).attention(layer.homes[rank], rows, longest, chosen)?;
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
                parts.push(Attended::of(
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
        let noting = self.single;
        let card = self.first()?;
        card.write_rows(0, y)?;
        if noting {
            let turns = single::pair_turns(rows, card.buffers(), pair, card.faults())?;
            self.launch_in_turns(vec![(0, turns, rows * STREAM_WORDS)])?;
            return self.numbers(team, rows * STREAM_WORDS);
        }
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
        let noting = self.single;
        // The router is exact in either prompt.
        let [scores, narrow] = self.project_from(team, &layer.inputs, 1, shortcut)?;
        let (weights, order) = host::route_block(team, scores, &layer.bias, rows)
            .ok_or_else(|| refused("a row without its experts"))?;
        let narrow = scores.len()..scores.len() + narrow.len();
        let level = if noting {
            single::level_shares
        } else {
            plan::level_shares
        };
        let shares = level(rows, &order, &layer.shared, &layer.experts)?;
        self.relay(narrow.clone())?;
        for (card, share) in self.cards.iter_mut().zip(&shares) {
            let own = share.rows.start * STREAM_WORDS..share.rows.end * STREAM_WORDS;
            card.write_rows(narrow.len(), &y[own])?;
        }
        let buffers = self.cards.iter().map(PairCard::buffers).collect::<Vec<_>>();
        let picks = plan::routed_picks(rows, &order, &shares, &layer.experts, &buffers)?;
        self.picked(&picks)?;
        let Retained {
            shared, latents, ..
        } = retained;
        shared.resize(rows * STREAM_WORDS, 0.);
        latents.resize(rows * LATENT_WORDS, 0.);
        let used = picks.iter().map(|picks| picks.used).collect::<Vec<_>>();
        Landed::find(&picks, &self.landed(&used)?, rows, &order)
            .and_then(|landed| landed.reduce(team, &weights, &layer.gain, shared, latents))
            .ok_or_else(|| refused(NO_NUMBER))?;
        let [wide] = self.project_from(team, &[layer.widen], 0, latents)?;
        host::add_rows(team, shared, wide)
            .ok_or_else(|| refused("a routed block does not reduce"))?;
        Ok(shared.as_slice())
    }

    /// Runs each card's picks of a block whose rows are in place, and leaves the answers in its host memory.
    pub(super) fn picked(&mut self, picks: &[plan::Picks]) -> io::Result<()> {
        let noting = self.single;
        let (mut plans, mut turns) = (Vec::with_capacity(picks.len()), Vec::new());
        for (rank, (card, picks)) in self.cards.iter_mut().zip(picks).enumerate() {
            if picks.used == 0 {
                continue;
            }
            let mut sheet = card.sheet();
            if noting {
                let own = single::routed_turns(picks, card.buffers(), &mut sheet, card.faults())?;
                card.record(&sheet)?;
                turns.push((rank, own, picks.used));
            } else {
                let stages = picks.stages(&mut sheet)?;
                plans.push((rank, card.landed(Some(&sheet), stages, picks.used)?));
            }
        }
        if noting {
            self.launch_in_turns(turns)
        } else {
            self.launch(&plans)
        }
    }

    /// Bytes that the first card reads, through card copies: the host reads card memory itself at tens of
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
        let base = self.first()?.arena.buffer.va();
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
        let base = self.first()?.arena.buffer.va();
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
    pub(super) fn rows(&self, team: &Team, memory: &Joint, tokens: &[u32]) -> io::Result<Vec<f32>> {
        let start = memory.offset(self.address)?;
        let mut raw = vec![0; tokens.len() * self.stride];
        for (&token, row) in tokens.iter().zip(raw.chunks_exact_mut(self.stride)) {
            memory
                .buffer
                .read(start + token as usize * self.stride, row)?;
        }
        let mut rows = vec![0.; tokens.len() * STREAM_WORDS];
        host::abreast_into(team, &mut rows, STREAM_WORDS, |i, row| {
            self.decoder
                .decode(&raw[i * self.stride..][..self.stride], row)
        })
        .ok_or_else(|| refused("a token embedding is no number"))?;
        Ok(rows)
    }
}

/// The operators of one block, over the cards and the host rows its layers keep.
struct Hands<'a> {
    grid: &'a mut PairCards,
    retained: &'a mut Retained,
    team: &'a Team,
    layers: &'a [TargetLayer],
    seats: &'a mut SeatRoom,
    /// The seat, and the block's first position.
    seat: (usize, usize),
}

impl RowOperators<io::Error> for Hands<'_> {
    fn attention(&mut self, layer: usize, _: bool, x: &[f32]) -> io::Result<&[f32]> {
        #[cfg(test)]
        self.grid
            .watch
            .begins(match self.layers.get(layer).map(|layer| &layer.attention) {
                Some(TokenMixer::Sparse(_)) => "sparse",
                _ => "recurrent",
            });
        match self.layers.get(layer).map(|layer| &layer.attention) {
            Some(TokenMixer::Recurrent(layer)) => self.grid.recurrent(self.team, layer, x),
            Some(TokenMixer::Sparse(layer)) => {
                let seat = (&mut *self.seats, self.seat);
                self.grid.sparse(self.team, layer, seat, self.retained, x)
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
        #[cfg(test)]
        self.grid
            .watch
            .begins(["dense", "routed"][usize::from(shortcut.is_some())]);
        match (self.layers.get(layer).map(|layer| &layer.forward), shortcut) {
            (Some(Forward::Dense(pairs)), None) => match pairs.first() {
                Some(pair) => self.grid.dense(self.team, pair, y),
                None => Err(refused("a layer without its pair")),
            },
            (Some(Forward::Routed(layer)), Some(shortcut)) => {
                self.grid
                    .routed(self.team, layer, self.retained, y, shortcut)
            }
            _ => Err(refused("a feed-forward of no layer")),
        }
    }
}

/// The next token of a seat, and what is asked of its row.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StepAsked {
    pub(crate) seat: usize,
    pub(crate) token: StepToken,
    pub(crate) ask: StepAsk,
    /// Where the normed hidden row goes that the prediction head reads.
    pub(crate) left: Option<LeftRows>,
}

/// A step whose answers nobody has taken yet: the seat of each row, and its place in the round where one runs for it.
#[derive(Debug)]
struct Under {
    rows: Vec<(usize, Option<usize>)>,
}

/// The rows of a seat that wait for what stays of them.
#[derive(Clone, Copy, Debug)]
struct Tried {
    /// The first of them among all that wait, unless the seat had ended and none ran.
    first: Option<usize>,
    rows: usize,
    /// How many of them were numbers.
    sound: usize,
}

/// What a seat holds.
#[derive(Clone, Copy, Debug, Default)]
struct Held {
    /// Its tokens.
    position: usize,
    /// Whether one of them left a value that is no number. Then nothing more is run for it.
    ended: bool,
    /// Whether some of them were a picture's rows.
    pictured: bool,
    /// The positions of an image that is on its way into it. It may be promised more.
    awaited: usize,
}

/// A loaded target with its seats.
pub(crate) struct NemochonkTarget {
    pub(super) grid: PairCards,
    /// The prompt blocks on the integer matrix unit, where the plan asked for them. Without them a prompt runs in the blocks
    /// the host leads, with the exact products or with those over one BF16 term.
    pub(super) units: Option<Units>,
    /// The codes the blocks on them read.
    pub(super) width: CodeWidth,
    /// Whether every type has a tile program. Without them an exact prompt goes token by token.
    pub(super) tiled: bool,
    pub(super) layers: Vec<TargetLayer>,
    /// What the cards read of the layers beside their matrices.
    pub(super) tables: CardTables,
    /// The steps over those layers, and whether they read codes.
    pub(super) steps: Rounds,
    coded: bool,
    /// The model's own prediction head, where it is attached.
    pub(super) head: Option<HeadRoom>,
    /// The steps under way, the oldest first.
    under: VecDeque<Under>,
    vectors: Vec<Vectors>,
    pub(super) embedding: EmbeddingRows,
    /// The memory they lie in.
    tokens: Joint,
    /// Each card's rows of the output matrix.
    pub(super) readout: Vec<ProductMatrix>,
    /// The host rows of a block, kept for their pages.
    space: RowSpace,
    retained: Retained,
    held: Vec<Held>,
    /// The rows of each seat's last verify, until it is said what stays of them.
    tried: Vec<Option<Tried>>,
    pub(super) seats: SeatRoom,
    /// The rows that stand in a prompt where its tokens name an image, for the call that is being made.
    placed: Vec<PlacedRows>,
    /// The prompt call that stopped behind a layer.
    pub(super) stopped: Option<PromptCall>,
    /// The seat for which the host was last asked for cached prefixes, and the blocks these held then.
    asked_beside: Option<(usize, usize)>,
    /// Whether the last wide block that asked for its memory got it.
    lent: Option<bool>,
    pub(super) failed: bool,
}

/// The most rows of a round of a step or a verify that asks for so many vocabulary rows: the host has room for those of
/// [`WHOLE_ROWS`].
const fn round_rows(whole: usize) -> usize {
    if whole > WHOLE_ROWS {
        RUN_ROWS
    } else {
        MOST_STEP_ROWS
    }
}

const _: () = assert!(RUN_ROWS <= WHOLE_ROWS);

impl NemochonkTarget {
    /// The tokens a seat holds.
    pub(crate) fn position(&self, seat: usize) -> usize {
        self.held.get(seat).map_or(0, |held| held.position)
    }

    /// How many seats there are, and the most tokens one may hold.
    pub(crate) fn shape(&self) -> (usize, usize) {
        let SeatRoomShape { seats, window, .. } = self.seats.shape();
        (seats, window)
    }

    /// Whether an earlier pass broke off. Its layers stand at different positions, so nothing here answers any more.
    pub(crate) fn failed(&self) -> bool {
        self.failed
    }

    /// Whether a prompt runs on the integer matrix unit.
    pub(crate) fn codes_prompt(&self) -> bool {
        self.units.is_some()
    }

    /// Whether steps run on INT16 activations.
    pub(crate) fn codes_steps(&self) -> bool {
        self.coded
    }

    /// Whether a step may go behind one that is under way: its embeddings are read on the card, by the pick before it.
    pub(crate) fn chains(&self) -> bool {
        self.embedding.program.is_some()
    }

    /// The most rows of one block.
    pub(crate) fn most_rows(&self) -> usize {
        self.units.as_ref().map_or(BLOCK_ROWS, |_| UNIT_ROWS)
    }

    /// The most rows of a block of one prompt while nobody waits for the cards.
    pub(crate) fn lone_rows(&self) -> usize {
        let units = self.units.as_ref();
        match units.and_then(Units::lone_bytes) {
            Some(_) => LONE_ROWS,
            None => self.most_rows(),
        }
    }

    /// Has the wide blocks get their memory out of what the seats leave idle. The answer is false where that is not enough. They
    /// keep it until a seat is short.
    pub(super) fn widens(&mut self) -> io::Result<bool> {
        let Some(units) = &self.units else {
            return Ok(false);
        };
        let Some(bytes) = units.lone_bytes() else {
            return Ok(false);
        };
        if units.has_lone() {
            return Ok(true);
        }
        let mut taken = false;
        if self.seats.leaves(&bytes) {
            self.settle();
            if self.seats.make_way(&bytes)? {
                let units = { self.units.as_mut() }.ok_or_else(|| refused("no matrix units"))?;
                taken = units.take_lone()?;
                self.note_lent();
            }
        }
        if self.lent != Some(taken) {
            self.lent = Some(taken);
            eprintln!(
                "tenta nano_loan lent={taken} bytes={bytes:?} idle={:?} cached_blocks={}",
                self.seats.idle_bytes(),
                self.seats.cached()
            );
        }
        Ok(taken)
    }

    /// **What a lone long prompt that opens for `seat` asks the host for beside its own positions**: the memory of the wide blocks, once
    /// more for as long as the host still gives a cached prefix. A host with none to give asks again and gets the seat without.
    fn asks_for_a_loan(&mut self, seat: usize, positions: usize) -> Option<Shortage> {
        let held = self.held[seat].position;
        // Where the blocks still have it from the prompt before, this one's own positions would take it back.
        let bytes = self.units.as_ref().and_then(Units::lone_bytes);
        let opens = !self.seats.is_promised(seat) && writes_two_blocks(positions, held, UNIT_ROWS);
        let short = bytes
            .filter(|_| opens)
            .and_then(|bytes| self.seats.short_of_a_loan(seat, positions, &bytes));
        let asked = short.as_ref().map(|(_, cached)| (seat, *cached));
        let again = asked.is_some() && asked == self.asked_beside;
        self.asked_beside = asked.filter(|_| !again);
        short.filter(|_| !again).map(|(short, _)| short)
    }

    /// Notes what the budgets lend now.
    fn note_lent(&mut self) {
        let units = self.units.as_ref().filter(|units| units.has_lone());
        let lone = units.and_then(Units::lone_bytes);
        self.seats.lends(&lone.unwrap_or(vec![0; PAIR_CARDS]));
    }

    /// Whether the wide blocks have their memory.
    #[cfg(test)]
    pub(super) fn wide(&self) -> bool {
        self.units.as_ref().is_some_and(Units::has_lone)
    }

    /// Takes the memory of the wide blocks back, which nothing reads between two prompts. The answer says whether they had any, so
    /// whether the seats have more room now.
    pub(super) fn narrows(&mut self) -> io::Result<bool> {
        let given = match &mut self.units {
            Some(units) => units.give_lone()?,
            None => false,
        };
        if given {
            self.note_lent();
        }
        Ok(given)
    }

    /// The most seats one round of these takes. More of them go one round after another.
    pub(super) fn most_seats(&self, asks: impl Iterator<Item = StepAsk>) -> usize {
        let whole = asks.filter(|ask| matches!(ask, StepAsk::Row));
        self.steps.most(self.coded).min(round_rows(whole.count()))
    }

    /// Consumes the next token of each of several different seats, usually the one picked from its last row, and answers what
    /// is asked of their rows. A row and its seat have the bits they get alone. A row that met a value that is no number has
    /// no answer, and neither has any later one of its seat ([`Self::ended`]). The other seats go on.
    ///
    /// # Errors
    ///
    /// As [`Self::prompt`]: no rows, a seat named twice, a full seat, a pool without a block for one, a token outside the
    /// vocabulary or a step that is under way is refused before anything is submitted and moves no seat. Any later error
    /// ends the target.
    pub(crate) fn step(&mut self, rows: &[StepAsked]) -> io::Result<Vec<StepAnswer>> {
        if !self.under.is_empty() {
            return Err(refused("a step beside one that is under way"));
        }
        self.admit_step(rows)?;
        self.written_by(rows.len());
        let most = self.most_seats(rows.iter().map(|row| row.ask));
        if rows.len() <= most {
            self.launch(rows)?;
            return self.finish().map(|(answers, _)| answers);
        }
        // Admitted as one step, so only a lost target ends it between two rounds.
        let mut answers = Vec::with_capacity(rows.len());
        for rows in rows.chunks(most) {
            self.launch(rows)?;
            answers.extend(self.finish()?.0);
        }
        Ok(answers)
    }

    /// Starts a step behind the ones under way, for [`Self::finish`] to answer. A row may go on from the pick of a row of the
    /// step before it. The seats have moved when this returns.
    ///
    /// # Errors
    ///
    /// As [`Self::step`]. More rows than one round takes and a step too many are refused too.
    pub(crate) fn start(&mut self, rows: &[StepAsked]) -> io::Result<()> {
        self.admit_step(rows)?;
        self.written_by(rows.len());
        self.launch(rows)
    }

    /// Whether a step may start behind those under way.
    pub(crate) fn takes_another(&self) -> bool {
        self.steps.takes_another() && self.chains()
    }

    /// The steps under way.
    pub(crate) fn under_way(&self) -> usize {
        self.under.len()
    }

    /// Whether the cards have run the `count` oldest steps under way.
    pub(crate) fn done(&self, count: usize) -> io::Result<bool> {
        self.steps.done(&self.grid.cards, count)
    }

    /// Waits until no step is on the cards. The answers stay for [`Self::finish`].
    pub(super) fn settle(&mut self) {
        self.rest();
        // Behind rows that did not all reach their records only a load helps.
        self.failed |= self.steps.settle(&mut self.grid.cards).is_err();
        self.failed |= self.seats.end_landings().is_err();
    }

    /// Whether rows of a verify wait for their commit, beside those of the seats that `drops` names. They lie in the scratch,
    /// which a prompt's blocks write.
    pub(crate) fn tries_wait(&self, drops: impl Fn(usize) -> bool) -> bool {
        let mut waiting = self.tried.iter().enumerate();
        waiting.any(|(seat, tried)| tried.is_some() && !drops(seat))
    }

    /// Waits until the cards have taken the rows that stay of the last verify into the seats' records.
    pub(super) fn takes_rows(&mut self) -> io::Result<()> {
        let taken = self.steps.taken(&mut self.grid.cards);
        self.failed |= taken.is_err();
        taken
    }

    /// Whether the rows of a verify have room to wait in.
    pub(crate) fn may_try(&self) -> bool {
        self.steps.may_try()
    }

    /// Whether the rows of a verify, `rows` for each of its runs, have room beside those that wait. `whole` of them are asked for
    /// their vocabulary rows.
    pub(crate) fn takes_tries(&self, rows: &[usize], whole: usize) -> bool {
        self.places(&dealt(rows, round_rows(whole)), rows).is_some()
    }

    /// The first row of each round among all that wait, or none where the room is held.
    fn places(&self, rounds: &[Vec<usize>], rows: &[usize]) -> Option<Vec<usize>> {
        let tried = self.tried.iter().flatten();
        let mut held = tried
            .filter_map(|tried| Some(tried.first?..tried.first? + tried.rows))
            .collect::<Vec<_>>();
        let places = rounds.iter().map(|round| {
            let count = round.iter().map(|&run| rows[run]).sum::<usize>();
            held.sort_unstable_by_key(|range| range.start);
            let mut at = 0;
            for range in &held {
                if at + count <= range.start {
                    break;
                }
                at = at.max(range.end);
            }
            held.push(at..at + count);
            (at + count <= UNSURE_ROWS).then_some(at)
        });
        places.collect()
    }

    /// Runs tokens a seat may not keep, and answers what is asked of their rows. The rows of a seat follow each other in
    /// `rows`, and have the bits of as many steps. No seat moves: [`Self::keep`] says what stays, before the seat takes
    /// anything else.
    ///
    /// Behind the runs of the seats of `ahead` the head makes its next draft, a token each, while the host still reads the
    /// answers: from the last row the target keeps, which the card finds by the picks. [`Self::drafted_ahead`] answers it. A
    /// verify of several rounds makes none, and no run does whose rows leave no readouts. The seats have the blocks of one
    /// position more than their runs have.
    ///
    /// # Errors
    ///
    /// As [`Self::step`]. No room beside the rows that wait, a seat with rows that wait, one that holds nothing and a pick
    /// for a token are refused before anything is submitted.
    pub(crate) fn verify(
        &mut self,
        rows: &[StepAsked],
        ahead: &[usize],
    ) -> io::Result<Vec<StepAnswer>> {
        let runs = { rows }
            .chunk_by(|a, b| a.seat == b.seat)
            .collect::<Vec<_>>();
        let counts = runs.iter().map(|run| run.len()).collect::<Vec<_>>();
        self.admit_tries(&runs)?;
        self.written_by(runs.len());
        let whole = rows.iter().filter(|row| matches!(row.ask, StepAsk::Row));
        let rounds = dealt(&counts, round_rows(whole.count()));
        let places = self.places(&rounds, &counts);
        let places = places.ok_or_else(|| refused("no room beside the rows that wait"))?;
        for run in &runs {
            self.place(run[0].seat, self.held[run[0].seat].position + run.len())?;
        }
        // A prompt that stopped behind a layer walks on a copy of the record.
        runs.iter().for_each(|run| self.lapse(run[0].seat));
        // The first row of each run in the caller's order.
        let starts = counts.iter().scan(0, |at, rows| {
            *at += rows;
            Some(*at - rows)
        });
        let starts = starts.collect::<Vec<_>>();
        let lost = std::mem::replace(&mut self.failed, true);
        let mut answers = (0..rows.len())
            .map(|_| StepAnswer::NoNumber)
            .collect::<Vec<_>>();
        let mut flights = VecDeque::with_capacity(rounds.len());
        for (round, at) in rounds.iter().zip(places) {
            let mut steps = Vec::with_capacity(MOST_STEP_ROWS);
            let mut tries = Vec::with_capacity(round.len());
            let mut asked = Vec::with_capacity(MOST_STEP_ROWS);
            let mut behind = Vec::new();
            for &run in round {
                let seat = runs[run][0].seat;
                let Held {
                    position, ended, ..
                } = self.held[seat];
                let first = (!ended).then_some(at + steps.len());
                self.tried[seat] = Some(Tried {
                    first,
                    rows: counts[run],
                    sound: 0,
                });
                let Some(first) = first else { continue };
                if rounds.len() == 1 && ahead.contains(&seat) {
                    behind.extend(RunAhead::of(runs[run], position, steps.len()));
                }
                tries.push(SeatRun {
                    seat,
                    first,
                    rows: counts[run],
                });
                for (i, row) in runs[run].iter().enumerate() {
                    asked.push(starts[run] + i);
                    steps.push(NextToken {
                        seat,
                        position: position + i,
                        token: row.token,
                        ask: row.ask,
                        left: row.left.map(|left| left.row(0)),
                    });
                }
            }
            if steps.is_empty() {
                continue;
            }
            if !(flights.is_empty() || self.takes_another()) {
                self.tried_round(&mut flights, &mut answers)?;
            }
            let told = self.head.as_ref().filter(|_| !behind.is_empty());
            let told = told.map(HeadRoom::picked);
            self.started(&steps, true, Some((at, &tries)), told)?;
            self.goes_ahead(&behind)?;
            flights.push_back(asked);
        }
        while !flights.is_empty() {
            self.tried_round(&mut flights, &mut answers)?;
        }
        self.failed = lost;
        for (run, start) in runs.iter().zip(starts) {
            let own = &mut answers[start..start + run.len()];
            let none = |answer: &StepAnswer| matches!(answer, StepAnswer::NoNumber);
            let sound = own.iter().position(none).unwrap_or(own.len());
            own[sound..].fill_with(|| StepAnswer::NoNumber);
            if let Some(tried) = &mut self.tried[run[0].seat] {
                tried.sound = sound;
            }
        }
        Ok(answers)
    }

    /// Waits for the oldest round of a verify and puts its answers where the caller's rows are.
    fn tried_round(
        &mut self,
        flights: &mut VecDeque<Vec<usize>>,
        answers: &mut [StepAnswer],
    ) -> io::Result<()> {
        let (landed, _) = self.steps.finish(&mut self.grid.cards)?;
        let asked = flights.pop_front().unwrap_or_default();
        for (at, answer) in asked.into_iter().zip(landed) {
            answers[at] = answer;
        }
        Ok(())
    }

    /// Refuses a verify that one of its seats cannot take.
    fn admit_tries(&self, runs: &[&[StepAsked]]) -> io::Result<()> {
        if runs.is_empty() || !self.under.is_empty() || !self.may_try() {
            return Err(refused(
                "a verify of no rows, beside a step or without its room",
            ));
        }
        for (i, run) in runs.iter().enumerate() {
            let tokens = run.iter().map(|row| match row.token {
                StepToken::Given(token) => Ok(token),
                StepToken::Picked(_) => Err(refused("a pick for a row that may be taken back")),
            });
            let seat = run[0].seat;
            self.admit(seat, &tokens.collect::<io::Result<Vec<_>>>()?)?;
            if self.held[seat].position == 0
                || run.len() > RUN_ROWS
                || runs[..i].iter().any(|before| before[0].seat == seat)
            {
                return Err(refused(
                    "a verify of an empty seat, of one twice or of too many rows",
                ));
            }
        }
        Ok(())
    }

    /// Moves seats behind the first rows of their last [`Self::verify`], as many as are named. The others are as if they had
    /// never run. A seat that keeps a row that was no number has ended.
    ///
    /// # Errors
    ///
    /// A seat without rows that wait, or more than its own: refused with no effect. A card's failure ends the target.
    pub(crate) fn keep(&mut self, kept: &[(usize, usize)]) -> io::Result<()> {
        if self.failed {
            return Err(refused("the target failed and has to be loaded again"));
        }
        for (i, &(seat, rows)) in kept.iter().enumerate() {
            let tried = self.tried.get(seat).copied().flatten();
            if tried.is_none_or(|tried| rows > tried.rows)
                || kept[..i].iter().any(|&(before, _)| before == seat)
            {
                return Err(refused("rows to keep of a seat that did not run them"));
            }
        }
        let mut runs = Vec::with_capacity(kept.len());
        for &(seat, rows) in kept {
            let Some(tried) = self.tried[seat].take() else {
                continue;
            };
            let held = &mut self.held[seat];
            held.position += rows;
            held.ended |= rows > tried.sound;
            if let Some(first) = tried.first.filter(|_| rows > 0) {
                runs.push(SeatRun { seat, first, rows });
            }
        }
        let taken =
            { &mut self.steps }.take(&mut self.grid.cards, &self.layers, &self.seats, &runs);
        self.failed |= taken.is_err();
        taken
    }

    /// Waits for the oldest step under way, and answers what it was asked and how long the cards had it.
    ///
    /// # Errors
    ///
    /// No step, or a card's failure, which ends the target.
    pub(crate) fn finish(&mut self) -> io::Result<(Vec<StepAnswer>, Duration)> {
        let under = self.under.pop_front();
        let under = under.ok_or_else(|| refused("no step is under way"))?;
        // As for a prompt: only a completed step may reopen its seats.
        let lost = std::mem::replace(&mut self.failed, true);
        let runs = under.rows.iter().any(|(_, row)| row.is_some());
        let (mut landed, took) = if runs {
            self.steps.finish(&mut self.grid.cards)?
        } else {
            Default::default()
        };
        self.failed = lost;
        let answers = under.rows.into_iter().map(|(seat, row)| {
            let held = &mut self.held[seat];
            let answer = row.and_then(|row| landed.get_mut(row));
            let answer = answer.filter(|_| !held.ended);
            let answer = answer.map_or(StepAnswer::NoNumber, |answer| {
                std::mem::replace(answer, StepAnswer::NoNumber)
            });
            held.ended |= matches!(answer, StepAnswer::NoNumber);
            answer
        });
        Ok((answers.collect(), took))
    }

    /// Refuses a step that one of its seats cannot take, and gives each the record and the block it needs.
    fn admit_step(&mut self, rows: &[StepAsked]) -> io::Result<()> {
        if rows.is_empty() {
            return Err(refused("a step for no seat"));
        }
        for (i, row) in rows.iter().enumerate() {
            let token = match row.token {
                StepToken::Given(token) => token,
                StepToken::Picked(_) => 0,
            };
            self.admit(row.seat, &[token])?;
            if rows[..i].iter().any(|before| before.seat == row.seat) {
                return Err(refused("a step names one seat twice"));
            }
        }
        for row in rows {
            self.hold(row.seat, self.held[row.seat].position + 1)?;
        }
        Ok(())
    }

    /// Puts an admitted step on the cards.
    fn launch(&mut self, rows: &[StepAsked]) -> io::Result<()> {
        // A pick is named by its row in the step before, and taken from its place in the round.
        let before = self.under.back().map(|under| under.rows.as_slice());
        let mut steps = Vec::with_capacity(rows.len());
        let mut under = Vec::with_capacity(rows.len());
        for row in rows {
            let Held {
                position, ended, ..
            } = self.held[row.seat];
            // A seat that ended has nothing to run, nor has one whose pick was none.
            let token = match row.token {
                StepToken::Given(_) => Some(row.token),
                StepToken::Picked(source) => {
                    let source = before.and_then(|rows| rows.get(source));
                    let source = source.ok_or_else(|| refused("a pick of no step under way"))?;
                    source.1.map(StepToken::Picked)
                }
            };
            let token = token.filter(|_| !ended);
            under.push((row.seat, token.map(|_| steps.len())));
            steps.extend(token.map(|token| NextToken {
                seat: row.seat,
                position,
                token,
                ask: row.ask,
                left: row.left.map(|left| left.row(0)),
            }));
        }
        let most = self.most_seats(steps.iter().map(|row| row.ask));
        if steps.len() > most || !(self.under.is_empty() || self.takes_another()) {
            return Err(refused("a step of too many rows, or one too many"));
        }
        rows.iter().for_each(|row| self.lapse(row.seat));
        let lost = std::mem::replace(&mut self.failed, true);
        let empty = steps.iter().filter(|row| row.position == 0);
        let copies = empty.map(|row| self.seats.started(row.seat));
        let copies = copies.collect::<io::Result<Vec<_>>>()?;
        self.grid.copy(&copies)?;
        if !steps.is_empty() {
            self.started(&steps, self.coded, None, None)?;
        }
        rows.iter()
            .for_each(|row| self.held[row.seat].position += 1);
        self.under.push_back(Under { rows: under });
        self.failed = lost;
        Ok(())
    }

    /// Starts one round of rows whose seats have the record and the block for them, and moves no seat.
    fn started(
        &mut self,
        rows: &[NextToken],
        coded: bool,
        unsure: Option<(usize, &[SeatRun])>,
        told: Option<u64>,
    ) -> io::Result<()> {
        self.rest();
        if self.embedding.program.is_none() {
            let given = rows.iter().map(|row| match row.token {
                StepToken::Given(token) => Ok(token),
                StepToken::Picked(_) => Err(refused("a pick for embeddings the host makes")),
            });
            let tokens = given.collect::<io::Result<Vec<_>>>()?;
            let embeddings = self.embedding.rows(&Team::lease(), &self.tokens, &tokens)?;
            self.steps.embed(self.grid.first()?, &embeddings)?;
        }
        let bound = StepSources {
            layers: &self.layers,
            tables: &self.tables,
            embedding: &self.embedding,
            readout: &self.readout,
        };
        self.steps.start(
            &mut self.grid.cards,
            &bound,
            &self.seats,
            (rows, coded),
            unsure,
            told,
        )
    }

    /// Runs one round as [`Self::started`] and answers it.
    pub(super) fn stepped(
        &mut self,
        rows: &[NextToken],
        coded: bool,
    ) -> io::Result<Vec<StepAnswer>> {
        self.started(rows, coded, None, None)?;
        self.steps
            .finish(&mut self.grid.cards)
            .map(|(answers, _)| answers)
    }

    /// Refuses what a seat cannot take, before anything is submitted.
    pub(super) fn admit(&self, seat: usize, tokens: &[u32]) -> io::Result<()> {
        let held = self.held.get(seat);
        let held = held.ok_or_else(|| refused("a seat the target does not have"))?;
        if self.waits(seat) {
            return Err(refused("tokens for a seat whose last rows wait"));
        }
        self.admit_at(held.position, tokens)
    }

    /// Whether rows of the seat wait for [`Self::keep`].
    pub(crate) fn waits(&self, seat: usize) -> bool {
        self.tried.get(seat).is_some_and(Option::is_some)
    }

    /// Refuses tokens a seat could not take if it held `position` of them. It changes nothing.
    ///
    /// # Errors
    ///
    /// A target that failed, no tokens, more than the window has room for, or a token outside the vocabulary.
    pub(crate) fn admit_at(&self, position: usize, tokens: &[u32]) -> io::Result<()> {
        if self.failed {
            return Err(refused("the target failed and has to be loaded again"));
        }
        let (_, window) = self.shape();
        if tokens.is_empty() || tokens.len() > window.saturating_sub(position) {
            return Err(refused(&format!(
                "{} tokens behind {position} of a seat of {window}",
                tokens.len(),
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

    /// Whether a prompt runs in blocks of rows, where image rows can stand among the embeddings.
    pub(crate) fn writes_rows(&self) -> bool {
        self.units.is_some() || self.tiled
    }

    /// Places FP16 rows that a seat's prompt takes from position `first` on in the place of its tokens' embeddings.
    pub(crate) fn place_rows(&mut self, seat: usize, first: usize, rows: &[u16]) {
        self.placed.push(PlacedRows {
            seat,
            first,
            rows: rows.to_vec(),
        });
    }

    /// Drops every placed row, and says of a seat that has read one that it holds a picture. A call that stopped begins its
    /// next block with the ones placed for the call that goes on.
    pub(crate) fn clear_rows(&mut self) {
        for rows in self.placed.drain(..) {
            let held = &mut self.held[rows.seat];
            held.pictured |= held.position > rows.first;
        }
    }

    /// The rows a block starts from: the embeddings of its tokens, and the placed rows over them. `parts` are the seats and
    /// positions of the tokens, in their order.
    pub(super) fn embedded(
        &mut self,
        team: &Team,
        tokens: &[u32],
        parts: &[(usize, Range<usize>)],
    ) -> io::Result<Vec<f32>> {
        let mut rows = self.embedding.rows(team, &self.tokens, tokens)?;
        super::prompt::overlay(&self.placed, parts, &mut rows);
        Ok(rows)
    }

    /// Whether a picture's row stands at a position of a seat in place of a token.
    pub(super) fn is_placed(&self, seat: usize, position: usize) -> bool {
        self.overlaid(&[(seat, position..position + 1)])
    }

    /// Whether the rows of a picture lie over any of these positions of seats.
    pub(super) fn overlaid(&self, parts: &[(usize, Range<usize>)]) -> bool {
        super::prompt::overlaid(&self.placed, parts)
    }

    /// The last `wanted` hidden rows of one block that the host leads, at a position of a seat. None where a BF16 product of it
    /// noted a row: the block is of this seat alone, so the seat has ended and its state is worth nothing, and every other
    /// seat goes on.
    pub(super) fn block(
        &mut self,
        team: &Team,
        seat: (usize, usize),
        tokens: &[u32],
        wanted: usize,
    ) -> io::Result<Option<Vec<f32>>> {
        let rows = tokens.len();
        let embeddings = self.embedded(team, tokens, &[(seat.0, seat.1..seat.1 + rows)])?;
        self.retained.reserve(rows)?;
        for (rank, card) in self.grid.cards.iter_mut().enumerate() {
            let own = slice_positions(seat.1 + rows, rank, self.seats.cards());
            let list = { &self.seats }.ordered(rank, seat.0, own.min(NANO_CHOSEN_POSITIONS))?;
            card.seated(self.seats.entry(rank, seat.0), &list)?;
        }
        let vectors = &self.vectors;
        self.grid.noted = false;
        let mut hands = Hands {
            grid: &mut self.grid,
            retained: &mut self.retained,
            team,
            layers: &self.layers,
            seats: &mut self.seats,
            seat,
        };
        let hidden = advance_rows(
            team,
            &mut self.space,
            &embeddings,
            rows - wanted..rows,
            |layer, key| {
                vectors
                    .get(layer.unwrap_or(NANO.layers))
                    .and_then(|layer| layer.get(key))
                    .map(Vec::as_slice)
                    .ok_or_else(|| refused(&format!("no vector {key}")))
            },
            &mut hands,
            || refused("a residual row is no number"),
        );
        match hidden {
            Err(_) if self.grid.noted => Ok(None),
            hidden => hidden.map(Some),
        }
    }

    // ---- the seats -------------------------------------------------------------------------------

    /// Gives a seat its record. The answer is false, with nothing taken, where the cards have no memory for one.
    ///
    /// # Errors
    ///
    /// A seat the target does not have, or a card's refusal. So for the words below.
    pub(crate) fn acquire(&mut self, seat: usize) -> io::Result<bool> {
        self.known(seat)?;
        self.settle();
        Ok(self.seats.acquire(seat)? || self.narrows()? && self.seats.acquire(seat)?)
    }

    /// Promises a seat the blocks of its first `positions` positions, or answers what is missing with nothing taken. The seat
    /// has its record. Beside `waiting` requests that hold no seat it is short, with nothing waited for either, where it would
    /// take the idle records they need ([`SeatRoom::missing_beside`]). A lone long prompt that opens is short where cached prefixes hold
    /// the memory of its wide blocks ([`Self::asks_for_a_loan`]).
    pub(crate) fn promise(
        &mut self,
        seat: usize,
        positions: usize,
        waiting: usize,
    ) -> io::Result<Option<Shortage>> {
        self.known(seat)?;
        if waiting == 0
            && let Some(missing) = self.asks_for_a_loan(seat, positions)
        {
            return Ok(Some(missing));
        }
        if let Some(missing) = self.seats.missing_beside(seat, positions, waiting) {
            return Ok(Some(missing));
        }
        // What is lent comes back before the records of those who wait are touched.
        if self.seats.needs_the_lent(seat, positions, waiting) {
            self.settle();
            self.narrows()?;
        }
        // A step under way reads no word of a list behind the blocks its seat had, so only what moves memory waits for it.
        if !self.seats.grows_in_place(seat, positions) {
            self.settle();
        }
        let ends = self.stopped.as_ref().and_then(|pass| pass.end_of(seat));
        if ends.is_some_and(|end| positions < end) {
            self.lapse(seat);
        }
        let held = self.held[seat].position;
        match self.seats.promise(seat, positions, held)? {
            Some(_) if self.narrows()? => self.seats.promise(seat, positions, held),
            missing => Ok(missing),
        }
    }

    /// Gives idle memory back where another workspace shares a card.
    ///
    /// # Errors
    ///
    /// A card's refusal.
    pub(crate) fn trim(&mut self) -> io::Result<()> {
        self.settle();
        if self.seats.shared() {
            self.narrows()?;
        }
        self.seats.trim()
    }

    /// The blocks a lone seat could have when the target was loaded, and those a seat could take now.
    pub(crate) fn blocks(&self) -> [usize; 2] {
        [self.seats.most(), self.seats.free()]
    }

    /// The blocks a seat has.
    pub(crate) fn held_blocks(&self, seat: usize) -> usize {
        self.seats.held(seat)
    }

    /// The seats that could be given a record now, and the bytes of one over all cards.
    pub(crate) fn record_supply(&self) -> (usize, u64) {
        self.seats.record_supply()
    }

    /// Empties a seat for another prompt, and answers how many blocks went. It keeps those it is promised.
    pub(crate) fn reset(&mut self, seat: usize) -> io::Result<usize> {
        self.known(seat)?;
        if self.failed {
            return Err(refused("the target failed and has to be loaded again"));
        }
        self.settle();
        self.lapse(seat);
        self.tried[seat] = None;
        self.seats.forget_kept(seat);
        let cleared = self.seats.clear(seat);
        match cleared {
            Ok(_) => self.held[seat] = Held::default(),
            Err(_) => self.failed = true,
        }
        cleared
    }

    /// Takes back all a seat has, and answers how many blocks went.
    pub(crate) fn retire(&mut self, seat: usize) -> io::Result<usize> {
        self.known(seat)?;
        self.settle();
        self.lapse(seat);
        self.tried[seat] = None;
        self.held[seat] = Held::default();
        let held = self.seats.held(seat);
        self.seats.promise(seat, 0, 0)?;
        self.seats.retire(seat);
        Ok(held)
    }

    // ---- what a prefix handle holds --------------------------------------------------------------

    /// Refuses a seat that neither stands at `positions`, whole blocks of them, nor has its state there kept, or that cannot give
    /// one: a call of it has stopped, a verify waits, or a value was no number. Nor does a seat that holds a picture give one:
    /// a handle is found again by its tokens, and they say nothing of a picture's rows. It changes nothing.
    pub(crate) fn admit_shared(&self, seat: usize, positions: usize) -> io::Result<()> {
        self.known(seat)?;
        let held = self.held[seat];
        let stands = held.position == positions || self.seats.is_kept(seat, positions);
        let whole = positions > 0 && positions.is_multiple_of(BLOCK_POSITIONS);
        if !stands || !whole || held.pictured || !self.rests(seat) {
            return Err(refused(&format!(
                "seat {seat} at {} cannot be kept at {positions}",
                held.position
            )));
        }
        Ok(())
    }

    /// Whether all that a seat holds is in its record and its blocks: no call of it has stopped, no verify waits, and no value
    /// was none.
    fn rests(&self, seat: usize) -> bool {
        let stopped = self.stopped.as_ref().and_then(|call| call.end_of(seat));
        !self.failed && !self.held[seat].ended && !self.waits(seat) && stopped.is_none()
    }

    /// Holds the blocks of a seat's first `positions` positions for a handle. The seat goes on where it is.
    pub(crate) fn share_prefix(&mut self, seat: usize, positions: usize) -> io::Result<Vec<u32>> {
        self.settle();
        self.admit_shared(seat, positions)?;
        self.seats.share(seat, positions)
    }

    /// Opens the queues on which kept states leave.
    pub(crate) fn open_landings(&mut self) -> io::Result<()> {
        self.seats.open_landings()
    }

    /// Waits until no state is on its way to a handle's pages. They may go only then.
    pub(crate) fn land(&mut self) -> io::Result<()> {
        let landed = self.seats.land();
        self.failed |= landed.is_err();
        landed
    }

    /// Copies the record of a seat at `positions` to `pages`, an address a card in the order of their ranks: the one that was
    /// kept, or else the seat's own, which then stands there. The one that was kept goes with it, and the copy goes on behind
    /// the answer until [`Self::land`].
    pub(crate) fn save_record(
        &mut self,
        seat: usize,
        positions: usize,
        pages: &[u64],
    ) -> io::Result<()> {
        self.settle();
        self.admit_shared(seat, positions)?;
        if self.seats.is_kept(seat, positions) {
            let left = self.seats.leave(seat, pages);
            self.failed |= left.is_err();
            return left;
        }
        let places = self.seats.record_places(seat, false)?;
        let places = places.into_iter().zip(pages);
        let copies = places.map(|(own, &page)| own.map(|(record, bytes)| (page, record, bytes)));
        self.grid.copy(&[copies.collect()])
    }

    /// Begins a seat that stores nothing with a handle's blocks. [`Self::load_record`] has to follow.
    pub(crate) fn adopt_prefix(&mut self, seat: usize, blocks: &[u32]) -> io::Result<()> {
        self.known(seat)?;
        self.settle();
        if self.failed || self.held[seat].position > 0 {
            return Err(refused("a prefix for a seat that has positions of its own"));
        }
        self.lapse(seat);
        self.tried[seat] = None;
        self.seats.begin_with(seat, blocks)
    }

    /// Copies `pages` over the record of a seat that has begun with a handle's blocks. It then stands at `positions`.
    pub(crate) fn load_record(
        &mut self,
        seat: usize,
        positions: usize,
        pages: &[u64],
    ) -> io::Result<()> {
        self.known(seat)?;
        if positions > self.held_blocks(seat) * BLOCK_POSITIONS {
            return Err(refused(
                "a record of more positions than its seat has blocks",
            ));
        }
        self.land()?;
        let places = self.seats.record_places(seat, false)?;
        let places = places.into_iter().zip(pages);
        let copies = places.map(|(own, &page)| own.map(|(record, bytes)| (record, page, bytes)));
        self.grid.copy(&[copies.collect()])?;
        self.held[seat] = Held {
            position: positions,
            ..Held::default()
        };
        Ok(())
    }

    /// Where each card keeps the blocks that a handle or a seat names.
    pub(crate) fn block_homes(&self) -> Vec<BlockHomes> {
        self.seats.block_homes()
    }

    /// Has an empty seat hold its record and the blocks of `positions` positions, for copies from outside that write both. It
    /// stands at none of them before [`Self::image_landed`], and [`Self::reset`] takes it back. The answer is what is missing
    /// where there is no room, with nothing taken.
    ///
    /// # Errors
    ///
    /// A seat that holds positions, or a card's refusal.
    pub(crate) fn awaits_image(
        &mut self,
        seat: usize,
        positions: usize,
    ) -> io::Result<Option<Shortage>> {
        self.known(seat)?;
        self.settle();
        if self.failed || self.held[seat].position > 0 {
            return Err(refused("an image for a seat with positions of its own"));
        }
        self.lapse(seat);
        self.tried[seat] = None;
        self.seats.forget_kept(seat);
        if !self.seats.acquire(seat)? {
            let [wanted, free] = [positions.div_ceil(BLOCK_POSITIONS), 0];
            return Ok(Some(Shortage { wanted, free }));
        }
        let missing = match self.seats.reserve(seat, positions)? {
            Some(_) if self.narrows()? => self.seats.reserve(seat, positions)?,
            missing => missing,
        };
        self.held[seat].awaited = missing.map_or(positions, |_| 0);
        Ok(missing)
    }

    /// The blocks of the image a seat awaits, which are the first of its own, and the number of its record.
    pub(crate) fn seat_places(&self, seat: usize) -> io::Result<(&[u32], u32)> {
        self.known(seat)?;
        let record = self.seats.record_slot(seat);
        let record = record.ok_or_else(|| refused("a seat without its record"))?;
        let blocks = self.held[seat].awaited / BLOCK_POSITIONS;
        let blocks = self.seats.blocks_of(seat).get(..blocks);
        let blocks = blocks.filter(|blocks| !blocks.is_empty());
        let blocks = blocks.ok_or_else(|| refused("a seat that awaits no image"))?;
        Ok((blocks, record))
    }

    /// The copies [`Self::awaits_image`] made room for are done: the seat stands at `positions`.
    ///
    /// # Errors
    ///
    /// A seat that holds positions, or one that awaits other ones.
    pub(crate) fn image_landed(&mut self, seat: usize, positions: usize) -> io::Result<()> {
        self.known(seat)?;
        let held = self.held[seat];
        if self.failed || held.position > 0 || held.awaited != positions {
            return Err(refused(
                "an image that landed in a seat that awaits another",
            ));
        }
        self.seats.came_back(seat, positions);
        self.held[seat] = Held {
            position: positions,
            ..Held::default()
        };
        Ok(())
    }

    /// Gives a handle's blocks back. The answer is how many nobody holds any more.
    pub(crate) fn drop_prefix(&mut self, blocks: &[u32]) -> io::Result<usize> {
        self.settle();
        self.seats.unshare(blocks)
    }

    /// How many of a handle's blocks and of a seat's have no other holder.
    pub(crate) fn held_alone(&self, blocks: &[u32], seat: usize) -> [usize; 2] {
        [blocks, self.seats.blocks_of(seat)].map(|blocks| self.seats.held_alone(blocks))
    }

    /// The bytes of a seat's record on each card.
    pub(crate) fn record_bytes(&self) -> Vec<usize> {
        self.seats.record_bytes()
    }

    // ---- a seat that leaves its cards ------------------------------------------------------------

    /// The bytes of all that a seat of `positions` positions keeps on each card.
    pub(crate) fn seat_bytes(&self, positions: usize) -> Vec<usize> {
        self.seats.seat_bytes(positions)
    }

    /// Whether a seat stands at `positions` and all it holds is in its record and its blocks.
    pub(crate) fn may_leave(&self, seat: usize, positions: usize) -> bool {
        let stands = self.held.get(seat).map(|held| held.position) == Some(positions);
        stands && positions > 0 && self.rests(seat)
    }

    /// Whether some of a seat's positions are a picture's rows.
    pub(crate) fn pictured(&self, seat: usize) -> bool {
        self.held.get(seat).is_some_and(|held| held.pictured)
    }

    /// Copies all that a seat at `positions` keeps to `pages`, an address a card in the order of their ranks. The seat stays
    /// what it is.
    ///
    /// # Errors
    ///
    /// A seat that [`Self::may_leave`] says no of, or a card's refusal.
    pub(crate) fn save_seat(
        &mut self,
        seat: usize,
        positions: usize,
        pages: &[u64],
    ) -> io::Result<()> {
        self.settle();
        if !self.may_leave(seat, positions) {
            return Err(refused("a seat that cannot leave its cards as it stands"));
        }
        self.seats.blank(seat, positions)?;
        self.move_seat((seat, positions), pages, false)
    }

    /// Has an empty seat hold what [`Self::save_seat`] left in `pages`, in the blocks it is promised and as many more as it
    /// lacks. It then stands where the other one stood, `pictured` as that one was. The answer is its blocks.
    ///
    /// # Errors
    ///
    /// A seat that holds positions, no room for its blocks, or a card's refusal. The seat has to be emptied then.
    pub(crate) fn load_seat(
        &mut self,
        seat: usize,
        (positions, pictured): (usize, bool),
        pages: &[u64],
    ) -> io::Result<Vec<u32>> {
        self.known(seat)?;
        self.settle();
        if self.failed || self.held[seat].position > 0 {
            return Err(refused("a seat that comes back to one with positions"));
        }
        self.lapse(seat);
        self.tried[seat] = None;
        self.hold(seat, positions)?;
        self.move_seat((seat, positions), pages, true)?;
        self.seats.came_back(seat, positions);
        self.held[seat] = Held {
            position: positions,
            pictured,
            ..Held::default()
        };
        Ok(self.seats.blocks_of(seat).to_vec())
    }

    fn move_seat(&mut self, seat: (usize, usize), pages: &[u64], back: bool) -> io::Result<()> {
        let copies = self.seats.moved(seat, pages, back)?;
        let mut launches = copies.chunks(MAX_DISPATCHES);
        launches.try_for_each(|copies| self.grid.copy(copies))
    }

    fn known(&self, seat: usize) -> io::Result<()> {
        if seat >= self.held.len() {
            return Err(refused("a seat the target does not have"));
        }
        Ok(())
    }

    /// Gives a seat its record and the blocks of its first `positions` positions, for a caller that did not promise them.
    pub(super) fn hold(&mut self, seat: usize, positions: usize) -> io::Result<()> {
        match self.place(seat, positions) {
            Err(error) if error.kind() == io::ErrorKind::OutOfMemory && self.narrows()? => {
                self.place(seat, positions)
            }
            held => held,
        }
    }

    /// [`Self::hold`] from what is free and idle alone.
    fn place(&mut self, seat: usize, positions: usize) -> io::Result<()> {
        let short = |what: String| {
            let text = format!("NemoChonk: no room for {what}");
            io::Error::new(io::ErrorKind::OutOfMemory, text)
        };
        if !self.seats.acquire(seat)? {
            return Err(short("a seat's record".to_owned()));
        }
        match self.seats.reserve(seat, positions)? {
            None => Ok(()),
            Some(Shortage { wanted, free }) => {
                Err(short(format!("{wanted} blocks of a seat, {free} are free")))
            }
        }
    }

    /// Notes what a seat holds behind a prompt call.
    pub(super) fn moved(&mut self, seat: usize, position: usize, ended: bool) {
        let held = &mut self.held[seat];
        (held.position, held.ended) = (position, ended);
    }

    /// Whether a seat met a value that is no number. Its rows are none until it is emptied.
    pub(crate) fn ended(&self, seat: usize) -> bool {
        self.held.get(seat).is_some_and(|held| held.ended)
    }
}

/// What the tests of BF16 products see of the cards.
#[cfg(test)]
impl PairCards {
    /// Tells the watch of a launch, and puts the fault it is to have in place: it marks every card's staged answers and writes over
    /// rows that the launch reads, or answers the word to set behind it.
    fn tried(&mut self, plans: &[(usize, Vec<Dispatch>)]) -> io::Result<Option<(usize, usize)>> {
        use super::single_device_tests::Trial;
        let cards = plans.iter().map(|(rank, plan)| {
            let hidden = self.cards[*rank].buffers().hidden;
            let own = plan
                .iter()
                .filter_map(|packet| single::activations(packet, hidden));
            let count = own.fold([0; 2], |count, own| {
                [0, 1].map(|at| count[at] + usize::from(own[at]))
            });
            (*rank, count)
        });
        let cards = cards.collect();
        let Some((rank, trial)) = self.watch.notes(cards) else {
            return Ok(None);
        };
        self.mark()?;
        match trial {
            Trial::Word(row) => Ok(Some((rank, row))),
            Trial::Rows(first, words) => {
                self.give(rank, first, &vec![3e38; words])?;
                Ok(None)
            }
        }
    }

    /// The bits of a staged answer that no product has written since.
    pub(super) const MARK: u32 = 0x7fc0_a5a5;

    pub(super) fn mark(&mut self) -> io::Result<()> {
        let marks = Self::MARK.to_le_bytes().repeat(plan::RESULT_WORDS);
        let mut cards = self.cards.iter_mut();
        cards.try_for_each(|card| card.staged.write(0, &marks))
    }

    /// A card's staged answers, and those it copied to the host.
    pub(super) fn answers(&self, rank: usize) -> io::Result<[Vec<u32>; 2]> {
        let card = &self.cards[rank];
        let mut all = [0; 2].map(|byte: u8| vec![byte; plan::RESULT_WORDS * 4]);
        card.staged.read(0, &mut all[0])?;
        card.results.read(0, &mut all[1])?;
        Ok(all.map(|bytes| {
            let words = bytes.as_chunks::<4>().0.iter();
            words.map(|&word| u32::from_le_bytes(word)).collect()
        }))
    }

    /// Writes rows where the next launch of a card reads them.
    pub(super) fn give(&mut self, rank: usize, first: usize, rows: &[f32]) -> io::Result<()> {
        self.cards[rank].write_rows(first, rows)
    }
}

#[cfg(test)]
impl NemochonkTarget {
    /// [`Self::step`] for the vocabulary rows, none for one that met a value that is no number.
    pub(super) fn decode(&mut self, rows: &[(usize, u32)]) -> io::Result<VocabularyRows> {
        let rows = rows.iter().map(|&(seat, token)| StepAsked {
            seat,
            token: StepToken::Given(token),
            ask: StepAsk::Row,
            left: None,
        });
        let answers = self.step(&rows.collect::<Vec<_>>())?;
        Ok(answers.into_iter().map(StepAnswer::row).collect())
    }

    /// The target of `quote` over what `fill` puts at the manifest's offsets of its weights. No hash is asked for.
    pub(super) fn placed_from(
        cards: Vec<DispatchRunner>,
        manifest: &ExecutionManifest,
        quote: NemochonkQuote,
        budgets: &[Option<PoolLedger>],
        fill: impl FnOnce(&mut dyn FnMut(u64, &[u8])),
    ) -> io::Result<Self> {
        let layout = quote.layout(manifest, &expert_shares(quote.arena.len())?);
        let layout = layout.map_err(malformed)?;
        let mut arenas = Arenas::allocated(cards, &layout, &quote, budgets, Fault::default())?;
        fill(&mut |offset, bytes| {
            let put = |rank: usize, at: u64, part: &[u8]| {
                let written = arenas.write(rank, at, part);
                written.map_err(|error| error.to_string())
            };
            layout.write_verified(0, offset, bytes, put).unwrap();
        });
        arenas.bound(&layout, quote, |_| ())
    }

    /// Whether the next prompts read one BF16 term, which the target was priced for.
    pub(super) fn prompt_in_bf16(&mut self, single: bool) {
        self.grid.single = single;
    }

    /// Whether the next steps of one row read codes. The target has room for both ways.
    pub(super) fn step_over_codes(&mut self, coded: bool) {
        self.coded = coded;
    }

    /// The codes the next blocks on the matrix units read.
    pub(super) fn coded_by(&mut self, width: CodeWidth) {
        self.width = width;
    }

    /// Whether the blocks on the matrix units take a recurrent layer's exponents from the same dots as a step.
    pub(super) fn wide_dots(&mut self, wide: bool) {
        if let Some(units) = &mut self.units {
            units.wide_dots = wide;
        }
    }

    /// How many cards step heads of the recurrent layers.
    pub(super) fn stepping(&self) -> usize {
        let cards = self.grid.cards.iter();
        cards.filter(|card| !card.heads.is_empty()).count()
    }

    /// The bytes of each card's arena.
    #[cfg(test)]
    pub(super) fn arena_bytes(&self) -> Vec<u64> {
        let cards = self.grid.cards.iter();
        cards.map(|card| card.arena.buffer.size() as u64).collect()
    }

    /// What every card's heads read of the matrices and the convolution: the card, the bytes, and the bytes of its arena.
    #[cfg(test)]
    pub(super) fn head_reads(&self) -> Vec<(usize, Range<u64>, Range<u64>)> {
        let recurrent = self
            .layers
            .iter()
            .filter_map(|layer| match &layer.attention {
                TokenMixer::Recurrent(layer) => Some(layer),
                TokenMixer::Sparse(_) => None,
            });
        let homes = recurrent.flat_map(|layer| layer.homes.iter().enumerate());
        let all = homes.flat_map(|(rank, home)| {
            let arena = &self.grid.cards[rank].arena.buffer;
            let arena = arena.va()..arena.va() + arena.size() as u64;
            // q, k, v and the gate; the strengths of a card behind the first lie among its copies
            let own = [0, 1, 2, 4].into_iter().flat_map(|kind| &home.inputs[kind]);
            let own = own.map(|matrix| (matrix.weights, matrix.rows * matrix.stride()));
            let taps = home.heads.len() * plan::HEAD_LANES * plan::NANO_TAPS * 4;
            let own = own.chain([(home.conv, taps)]);
            own.map(move |(at, bytes)| (rank, at..at + bytes as u64, arena.clone()))
        });
        all.collect()
    }

    /// Every card's two queues.
    #[cfg(test)]
    pub(super) fn queues_for_a_test(&self) -> impl Iterator<Item = &crate::queue::NativeQueue> {
        let cards = self.grid.cards.iter();
        cards.flat_map(|card| {
            [
                card.runner.queue_for_a_test(),
                card.aside.queue_for_a_test(),
            ]
        })
    }

    /// Whether the firmware ever saved waves of each of those queues.
    #[cfg(test)]
    pub(super) fn saved_waves(&mut self) -> io::Result<Vec<bool>> {
        let mut saved = Vec::new();
        for card in &mut self.grid.cards {
            for (from, bytes) in
                [&card.runner, &card.aside].map(|r| r.queue_for_a_test().saves_for_a_test())
            {
                let held = card.runner.allocate(bytes as u64)?;
                card.runner
                    .submit(&[plan::copied_quads(held.va(), from, bytes / 16)?])?;
                let mut words = vec![0; bytes];
                held.read(0, &mut words)?;
                saved.push(words.iter().any(|&byte| byte != 0));
            }
        }
        Ok(saved)
    }

    /// Hash what a seat keeps: the state matrices, the past rows of the convolutions, and every card's keys, values and
    /// index rows of its positions, each on its own. Heads are hashed in their own order, so the first two digests do not
    /// depend on the cards the heads lie on, and no digest does on the blocks the seat has.
    pub(super) fn state_digests(&self, seat: usize) -> io::Result<Vec<[u8; 32]>> {
        use sha2::{Digest, Sha256};
        let take = |hash: &mut Sha256, rank: usize, range: Range<usize>| {
            let mut bytes = vec![0; range.len()];
            self.seats
                .read_record(rank, seat, range.start, &mut bytes)?;
            hash.update(&bytes);
            Ok::<_, io::Error>(())
        };
        let layouts = NanoGdpLayout::for_ranks(self.stepping()).map_err(other)?;
        let cards = self.grid.cards.iter().map(|card| card.heads.len());
        let homes = cards.zip(&layouts).enumerate().collect::<Vec<_>>();
        let (mut matrices, mut lags) = (Sha256::new(), Sha256::new());
        for (id, layer) in self.layers.iter().enumerate() {
            if !matches!(layer.attention, TokenMixer::Recurrent(_)) {
                continue;
            }
            let mut pasts = Vec::with_capacity(homes.len());
            for &(rank, (heads, layout)) in &homes {
                let [state, past] = self.seats.record(rank).layer(layout, id)?;
                take(&mut matrices, rank, state)?;
                pasts.push((rank, heads, past));
            }
            for lag in 0..plan::NANO_TAPS - 1 {
                // A band of all heads lies in runs of `width` words a head, `before` words a head into a card's row.
                let mut before = 0;
                for (bands, width) in HEAD_BANDS.into_iter().take(3) {
                    for _ in 0..bands {
                        for (rank, heads, past) in &pasts {
                            let row = past.len() / (plan::NANO_TAPS - 1);
                            let start = past.start + lag * row + heads * before * 4;
                            take(&mut lags, *rank, start..start + heads * width * 4)?;
                        }
                        before += width;
                    }
                }
            }
        }
        let mut digests = vec![matrices.finalize().into(), lags.finalize().into()];
        for rank in 0..self.grid.cards.len() {
            let mut hashes = [const { None }; 3];
            let layers = self.layers.iter();
            for ordinal in 0..layers
                .filter(|l| matches!(l.attention, TokenMixer::Sparse(_)))
                .count()
            {
                let codes = { &self.seats }.read_codes(rank, seat, ordinal, self.position(seat))?;
                for (hash, codes) in hashes.iter_mut().zip(codes) {
                    if !codes.is_empty() {
                        hash.get_or_insert_with(Sha256::new).update(&codes);
                    }
                }
            }
            let hashes = hashes.into_iter().flatten();
            digests.extend(hashes.map(|hash| <[u8; 32]>::from(hash.finalize())));
        }
        Ok(digests)
    }

    /// Writes a value that is no number into a card's part of a seat's record.
    pub(super) fn spoil(&mut self, rank: usize, seat: usize) -> io::Result<()> {
        self.seats.spoil(rank, seat)
    }
}
