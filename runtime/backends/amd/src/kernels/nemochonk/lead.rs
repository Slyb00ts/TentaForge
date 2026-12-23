// =============================================================================
// File: lead.rs
// Description: The buffers of the prompt blocks that stay on a pair of cards, and the host's part of a block while both cards run it.
// Example: let hidden = units.run(&mut cards, &team, &layers, (first, positions), &embeddings)?;
// =============================================================================

//! The host submits a card's whole block once and then follows the first card through the layers: it reads what
//! [`BlockEvent::Landed`] says is there, writes what the cards wait for, and lowers their signal. The rows of a block are
//! shared out over the threads of the prompt call.
//!
//! **A block that breaks off** still ends: the host lowers every signal it owes, and the cards run to their last packet
//! over tables that name nothing past a plane. Then the target is lost, as after any broken pass.

use super::block::{
    Bench, BlockEvent, CardPlanes, ChoicePlanes, EVENTS, FirstPlanes, HostPlanes, POSITION_WORDS,
    PromptPlanes, RoutedTable, Script, UNIT_ROWS, UnitLayer, VisitPlace,
};
use super::host::{self, Team};
use super::plan::{DECAYS, HeadPlanes};
use super::rows::POWERS;
use super::sparse::{LIST_BYTES, NANO_CHOSEN_POSITIONS};
use super::target::{Forward, NO_NUMBER, PairCard, TargetLayer, TokenMixer, store};
use super::{NANO, PAIR_CARDS, STREAM_WORDS, refused};
use crate::kernels::group::{SIGNAL_KIND_USER, SIGNAL_STRIDE};
use crate::kernels::qwen::DispatchRunner;
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use std::io;
use std::mem::ManuallyDrop;
use std::ops::Range;
use std::sync::atomic::{Ordering, fence};
use std::time::{Duration, Instant};
use tenta_execution_artifact::NEMOCHONK_EXPERTS;
use tenta_schedule::nemochonk::hand_out;
use tenta_tensor_parallel::partition::slice_positions;

/// The longest a card may be on its way to one event. A whole block takes a part of a second.
const PATIENCE: Duration = Duration::from_secs(20);
/// Rows whose embeddings one host thread sends at a time.
const SENT_ROWS: usize = 8;

/// The bytes the blocks take of each card for its heads of the recurrent layers and a seat of `window` positions, and of
/// the host.
pub(super) fn unit_bytes(
    heads: [&Range<usize>; PAIR_CARDS],
    window: usize,
) -> ([u64; PAIR_CARDS], u64) {
    let cards = [0, 1].map(|rank| CardPlanes::at(0, rank, heads[rank], window).bytes);
    (cards, HostPlanes::of().1 + signal_bytes())
}

fn signal_bytes() -> u64 {
    (EVENTS * SIGNAL_STRIDE) as u64
}

/// A buffer both cards reach. It is given back only once the other card has let it go.
struct Joint {
    buffer: ManuallyDrop<MemoryBuffer>,
    peer: NativeContext,
}

impl Joint {
    fn of(buffer: MemoryBuffer, peer: &NativeContext) -> io::Result<Self> {
        // A mapping that fails half way leaves the buffer with the process, which the wrapper sees to.
        let buffer = ManuallyDrop::new(buffer);
        buffer.map_into_peer(peer)?;
        Ok(Self {
            buffer,
            peer: peer.clone(),
        })
    }
}

impl Drop for Joint {
    fn drop(&mut self) {
        if self.buffer.unmap_from_peer(&self.peer).is_ok() {
            // SAFETY: dropped once, here, and never used behind it.
            unsafe { ManuallyDrop::drop(&mut self.buffer) };
        }
    }
}

/// The buffers of the blocks, before the layers are bound.
pub(super) struct UnitRoom {
    cards: Vec<Joint>,
    signals: Joint,
    host: Joint,
    planes: [PromptPlanes; PAIR_CARDS],
    first: FirstPlanes,
    choice: Option<ChoicePlanes>,
    heads: [Range<usize>; PAIR_CARDS],
}

impl UnitRoom {
    /// Allocates what [`unit_bytes`] names.
    pub(super) fn open(
        runners: [&DispatchRunner; PAIR_CARDS],
        heads: [Range<usize>; PAIR_CARDS],
        window: usize,
    ) -> io::Result<Self> {
        let contexts = runners.map(DispatchRunner::context);
        let (bytes, _) = unit_bytes(heads.each_ref(), window);
        let mut cards = Vec::with_capacity(PAIR_CARDS);
        for (rank, runner) in runners.iter().enumerate() {
            let buffer = runner.allocate_device(bytes[rank])?;
            cards.push(Joint::of(buffer, contexts[1 - rank])?);
        }
        let mut signals =
            MemoryBuffer::allocate(contexts[0], signal_bytes(), MemoryKind::HostData)?;
        signals.zero()?;
        for slot in 0..EVENTS {
            signals.write_u64_volatile(slot * SIGNAL_STRIDE, SIGNAL_KIND_USER)?;
        }
        let at = |rank: usize| CardPlanes::at(cards[rank].buffer.va(), rank, &heads[rank], window);
        let (near, far) = (at(0), at(1));
        let mut room = Self {
            signals: Joint::of(signals, contexts[1])?,
            // The second card names the scores there that are no number.
            host: Joint::of(runners[0].allocate(HostPlanes::of().1)?, contexts[1])?,
            planes: [near.own, far.own],
            first: near.first,
            choice: far.choice,
            heads,
            cards,
        };
        let powers = POWERS.iter().flat_map(|power| power.to_le_bytes());
        let powers = powers.collect::<Vec<_>>();
        let order = (0..NANO_CHOSEN_POSITIONS as u32).flat_map(u32::to_le_bytes);
        let order = order.collect::<Vec<_>>();
        for rank in 0..PAIR_CARDS {
            let planes = room.planes[rank];
            let ones = HeadPlanes::over(&room.heads[rank], UNIT_ROWS).ones;
            room.write(rank, planes.powers, &powers)?;
            room.write(rank, planes.order, &order)?;
            // Whatever a block that breaks off leaves of the lists, each names stored positions.
            for row in 0..UNIT_ROWS {
                room.write(rank, planes.list(row), &[0; LIST_BYTES])?;
            }
            room.write_words(rank, planes.heads + (ones * 4) as u64, &[1.; 256])?;
        }
        Ok(room)
    }
    /// The first card's place of a layer's decay weights.
    pub(super) const fn first(&self) -> &FirstPlanes {
        &self.first
    }
    fn offset(&self, rank: usize, address: u64) -> io::Result<usize> {
        address
            .checked_sub(self.cards[rank].buffer.va())
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or_else(|| refused("a write in front of the block's planes"))
    }
    /// Writes bytes at an address of a card's planes, which no packet in flight reads.
    pub(super) fn write(&mut self, rank: usize, address: u64, bytes: &[u8]) -> io::Result<()> {
        let offset = self.offset(rank, address)?;
        self.cards[rank].buffer.write(offset, bytes)
    }
    pub(super) fn write_words(
        &mut self,
        rank: usize,
        address: u64,
        words: &[f32],
    ) -> io::Result<()> {
        let offset = self.offset(rank, address)?;
        self.cards[rank].buffer.write_f32(offset, words)
    }
}

/// The blocks of a pair, ready to run.
pub(super) struct Units {
    room: UnitRoom,
    layers: Vec<UnitLayer>,
    visits: Vec<VisitPlace>,
    /// The scripts of the last block, by its rows and by whether positions are chosen for them.
    scripts: Option<((usize, bool), [Script; PAIR_CARDS])>,
    table: RoutedTable,
}

impl Units {
    pub(super) fn of(
        room: UnitRoom,
        layers: Vec<UnitLayer>,
        visits: Vec<VisitPlace>,
        bound: &[TargetLayer],
    ) -> io::Result<Self> {
        let mut units = Self {
            room,
            layers,
            visits,
            scripts: None,
            table: RoutedTable::idle(),
        };
        // A file the blocks cannot take is refused here and not inside a prompt.
        units.script((UNIT_ROWS, units.room.choice.is_some()), bound)?;
        Ok(units)
    }

    fn script(&mut self, kind: (usize, bool), bound: &[TargetLayer]) -> io::Result<()> {
        if self.scripts.as_ref().is_some_and(|(held, _)| *held == kind) {
            return Ok(());
        }
        let (rows, chooses) = kind;
        if chooses && self.room.choice.is_none() {
            return Err(refused("a choice of positions in a window that has none"));
        }
        self.scripts = None;
        let bench = Bench {
            layers: bound,
            units: &self.layers,
            visits: &self.visits,
            cards: self.room.planes,
            first: self.room.first,
            choice: self.room.choice.filter(|_| chooses),
            heads: self.room.heads[0].clone(),
            host: (HostPlanes::of().0, self.room.host.buffer.va()),
            signals: self.room.signals.buffer.va(),
            rows,
        };
        let written = bench.scripts()?;
        let mut scripts = Vec::with_capacity(PAIR_CARDS);
        for (rank, card) in written.into_iter().enumerate() {
            for (address, bytes) in card.records {
                self.room.write(rank, address, &bytes)?;
            }
            scripts.push(card.script);
        }
        let scripts = scripts.try_into();
        self.scripts = Some((
            kind,
            scripts.map_err(|_| refused("a card without its script"))?,
        ));
        Ok(())
    }

    fn lower(&mut self, layer: usize, event: BlockEvent) -> io::Result<()> {
        // What was written for the cards goes first. Their memory is reached through write-combining buffers.
        fence(Ordering::SeqCst);
        let at = event.slot(layer) * SIGNAL_STRIDE + 8;
        self.room.signals.buffer.write_u64_volatile(at, 0)
    }

    fn lower_all(&mut self, events: &[BlockEvent]) -> io::Result<()> {
        for layer in 0..NANO.layers {
            for &event in events {
                self.lower(layer, event)?;
            }
        }
        Ok(())
    }

    fn landed(&self, layer: usize) -> io::Result<()> {
        let at = BlockEvent::Landed.slot(layer) * SIGNAL_STRIDE + 8;
        let start = Instant::now();
        while self.room.signals.buffer.read_u64_volatile(at)? != 0 {
            if start.elapsed() > PATIENCE {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!("NemoChonk: the first card did not reach layer {layer} of a block"),
                ));
            }
            std::hint::spin_loop();
        }
        fence(Ordering::Acquire);
        Ok(())
    }

    /// Runs one block from its embeddings, and answers its last hidden row. `seat` is the block's first position and
    /// the seat's window. The cards are idle before and behind it.
    ///
    /// # Errors
    ///
    /// A card's refusal or a row that is no number. The layers then stand at different positions.
    pub(super) fn run(
        &mut self,
        cards: &mut [PairCard],
        team: &Team,
        layers: &[TargetLayer],
        seat: (usize, usize),
        embeddings: &[f32],
    ) -> io::Result<Vec<f32>> {
        let rows = embeddings.len() / STREAM_WORDS;
        if cards.len() != PAIR_CARDS || !embeddings.len().is_multiple_of(STREAM_WORDS) {
            return Err(refused("a block of no whole rows or on no pair"));
        }
        let kind = (rows, seat.0 + rows > NANO_CHOSEN_POSITIONS);
        self.script(kind, layers)?;
        self.ready(team, seat.0, embeddings)?;
        let Some((_, mut scripts)) = self.scripts.take() else {
            return Err(refused("a block without its scripts"));
        };
        scripts
            .iter_mut()
            .try_for_each(|script| script.set(seat.0))?;
        let mut tickets = Vec::with_capacity(PAIR_CARDS);
        let mut outcome = cards
            .iter_mut()
            .zip(&scripts)
            .try_for_each(|(card, script)| {
                tickets.push(submitted(card, script)?);
                Ok(())
            });
        if outcome.is_ok() {
            outcome = self.follow(cards, team, layers, seat, rows);
            match &outcome {
                Ok(()) => {}
                // The first card stands still, so nobody else lowers what it owes the second one.
                Err(error) if error.kind() == io::ErrorKind::TimedOut => {
                    self.lower_all(&BlockEvent::ALL)?;
                }
                Err(_) => self.lower_all(&BlockEvent::HOST)?,
            }
        } else {
            // At most the first card runs, alone.
            self.lower_all(&BlockEvent::ALL)?;
        }
        // The second card ends first: the first one waits for it.
        for (rank, ticket) in tickets.iter().enumerate().rev() {
            let waited = cards[rank].finish_plan(ticket, &scripts[rank].plan);
            if waited.is_err() {
                self.lower_all(&BlockEvent::ALL)?;
            }
            outcome = outcome.and(waited);
        }
        self.scripts = Some((kind, scripts));
        outcome?;
        let planes = HostPlanes::of().0;
        if self.room.host.buffer.read_u32_volatile(planes.fault)? != 0 {
            return Err(refused(NO_NUMBER));
        }
        self.room.host.buffer.read_f32(planes.hidden, STREAM_WORDS)
    }

    /// Puts in place what a block starts from, and raises every signal.
    fn ready(&mut self, team: &Team, first: usize, embeddings: &[f32]) -> io::Result<()> {
        let rows = embeddings.len() / STREAM_WORDS;
        let seen = |count: &dyn Fn(usize) -> usize| {
            let counts = (0..rows).map(|row| count(first + row + 1) as u32);
            counts.flat_map(u32::to_le_bytes).collect::<Vec<_>>()
        };
        if let Some(choice) = self
            .room
            .choice
            .filter(|_| first + rows > NANO_CHOSEN_POSITIONS)
        {
            self.room
                .write(1, choice.visible, &seen(&|visible| visible))?;
        } else {
            for rank in 0..PAIR_CARDS {
                let counts = seen(&|visible| slice_positions(visible, rank, PAIR_CARDS));
                self.room
                    .write(rank, self.room.planes[rank].counts, &counts)?;
            }
        }
        let update = self.room.offset(0, self.room.first.update)?;
        let chunk = SENT_ROWS * STREAM_WORDS;
        let parts = self.room.cards[0]
            .buffer
            .f32_parts_mut(update, embeddings.len(), chunk)?;
        let parts = parts.into_iter().zip(embeddings.chunks(chunk));
        hand_out(team, parts, |_, (mut part, rows)| part.write(0, rows).ok())
            .ok_or_else(|| refused("a block's embeddings did not reach their card"))?;
        self.room
            .host
            .buffer
            .write_u32_volatile(HostPlanes::of().0.fault, 0)?;
        for slot in 0..EVENTS {
            let at = slot * SIGNAL_STRIDE + 8;
            self.room.signals.buffer.write_u64_volatile(at, 1)?;
        }
        fence(Ordering::SeqCst);
        Ok(())
    }

    /// The host's part of every layer, in order.
    fn follow(
        &mut self,
        cards: &mut [PairCard],
        team: &Team,
        layers: &[TargetLayer],
        seat: (usize, usize),
        rows: usize,
    ) -> io::Result<()> {
        let planes = HostPlanes::of().0;
        for (id, layer) in layers.iter().enumerate() {
            self.landed(id)?;
            match &layer.attention {
                TokenMixer::Recurrent(layer) => {
                    let dots = self
                        .room
                        .host
                        .buffer
                        .f32_window_mut(planes.dots, rows * DECAYS)?;
                    let dots = dots.as_chunks::<DECAYS>().0;
                    let exponents = host::abreast(team, rows, |row| {
                        layer.decays.exponents_of(&dots[row].map(f64::from))
                    })
                    .ok_or_else(|| refused("a row without its exponents"))?;
                    for rank in 0..PAIR_CARDS {
                        let heads = self.room.heads[rank].clone();
                        let rates = HeadPlanes::over(&heads, UNIT_ROWS).rates;
                        // The strengths behind a row's exponents are the card's to write, later.
                        let mut words = vec![0.; rows * rates.stride];
                        let rows = words.chunks_exact_mut(rates.stride);
                        for (row, exponents) in rows.zip(&exponents) {
                            row[..heads.len()].copy_from_slice(&exponents[heads.clone()]);
                        }
                        let to = self.room.planes[rank].heads + (rates.first * 4) as u64;
                        self.room.write_words(rank, to, &words)?;
                    }
                }
                TokenMixer::Sparse(layer) => {
                    let read = |i: usize| {
                        let words = rows * POSITION_WORDS[i];
                        self.room.host.buffer.read_f32(planes.positions[i], words)
                    };
                    let (keys, values, index) = (read(0)?, read(1)?, read(2)?);
                    let [key, value, code] = POSITION_WORDS;
                    let stored = host::abreast(team, rows, |row| {
                        layer.norm.stored_row(
                            &keys[row * key..][..key],
                            &values[row * value..][..value],
                            &index[row * code..][..code],
                        )
                    })
                    .and_then(|rows| rows.into_iter().collect::<Option<Vec<_>>>())
                    .ok_or_else(|| refused("a cache row is no number"))?;
                    store(cards, layer, seat, &stored)?;
                }
            }
            self.lower(id, BlockEvent::Stored)?;
            if let Forward::Routed(layer) = &layer.forward {
                let scores = self
                    .room
                    .host
                    .buffer
                    .f32_window_mut(planes.scores, rows * NEMOCHONK_EXPERTS)?;
                let (weights, order) = host::route_block(team, scores, &layer.bias, rows)
                    .ok_or_else(|| refused("a row without its experts"))?;
                for rank in 0..PAIR_CARDS {
                    let bank = self.layers[id]
                        .banks
                        .get(rank)
                        .ok_or_else(|| refused("a card without experts"))?;
                    self.table.fill(&order, &layer.experts, bank, &weights)?;
                    let words = self.table.words().iter();
                    let bytes = words
                        .flat_map(|word| word.to_le_bytes())
                        .collect::<Vec<_>>();
                    self.room
                        .write(rank, self.room.planes[rank].table, &bytes)?;
                }
                self.lower(id, BlockEvent::Routed)?;
            }
        }
        Ok(())
    }
}

fn submitted(
    card: &mut PairCard,
    script: &Script,
) -> io::Result<crate::kernels::qwen::SubmittedPlan> {
    if let Some(gate) = script.gate {
        card.runner.gate_next(gate);
    }
    let turns = script.turns.iter();
    let submitted = turns
        .copied()
        .try_for_each(|(after, posted, done)| card.runner.turn_to_host_after(after, posted, done))
        .and_then(|()| card.runner.submit_deferred(&script.plan));
    if submitted.is_err() {
        card.runner.unlink();
    }
    submitted
}
