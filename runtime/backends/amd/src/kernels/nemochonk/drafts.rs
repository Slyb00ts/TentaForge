// =============================================================================
// File: drafts.rs
// Description: The room of NemoChonk Nano's own prediction head on the last card of a target: the output matrix it picks its tokens by, the rings of the seats, the readouts the target's rows leave for it, and the drafts of several seats together.
// Example: target.attach_head(&head, image)?; let left = target.readouts(1, 0); let tokens = target.draft(&[HeadRun { ring, taken, rows, wants: 3, ends: true }])?;
// =============================================================================

//! **The whole head runs on the last card**, so a draft waits for nobody. That card has the head's image, a copy of the first
//! card's rows of the output matrix and the matrix's coarse copy ([`super::coarse`]). Only the embeddings of its tokens are
//! read from the first card.
//!
//! **A draft is a submission a token.** A pass reads the tokens and the rows the one before it left on the card. The host reads
//! only the picks, and sends the next pass for the seats that go on.
//!
//! **A readout** is the target's normed hidden row of a position. It lies in host memory, where either card writes it and the
//! last one reads it. Rows of one pass of a seat have places behind each other, and a place is another's once nobody names it.

use super::coarse::{COPY_BYTES, Vocabulary};
use super::head::{
    DOT_PLACES, HEAD_SCRIPTS, HeadBench, HeadForm, HeadLayer, HeadPlanes, MOST_ANSWERED, MOST_READ,
    RING_BYTES, TURNS, WrittenPass, head_entry,
};
use super::host::StoredRowDecoder;
use super::plan::{ONES, ProductMatrix, copied_quads};
use super::price::mapped_bytes;
use super::rows::READ_BEHIND;
use super::script::{Joint, Room, finished};
use super::sparse::NANO_CHOSEN_POSITIONS;
use super::target::{EmbeddingRows, NemochonkTarget, PairCard};
use super::{NANO, STREAM_WORDS, refused};
use crate::kernels::program::Dispatch;
use crate::kernels::schedule::CHAIN_SOURCE_NONE;
use crate::kernels::selection::{PICK_RECORDS_OFFSET, SELECTION_PAGE_BYTES};
use crate::memory::{ChargedAs, MemoryBuffer};
use std::cmp::Reverse;
use std::io;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use tenta_device::plugin::repr::GreedyPickRepr;
use tenta_execution_artifact::NanoMtpHead;
use tenta_pool_runtime::head_chance::DraftChance;
use tenta_pool_runtime::head_drafts::{HeadTokens, SEAT_READOUTS};
use tenta_quant::coarse_rows;

/// The most tokens of a draft, and the most rows and drafts of one call.
pub(crate) const DRAFTS: usize = TURNS;
pub(crate) const HEAD_ROWS: usize = MOST_READ;
pub(crate) const HEAD_SEATS: usize = MOST_ANSWERED;

/// How many seats the head knows rows of at a time, beside `seats` seats: as many as a call drafts for. A crowd that is larger
/// writes faster without drafts, and a ring for each of its seats would take the card the memory of their caches.
pub(crate) const fn head_rings(seats: usize) -> usize {
    if seats < HEAD_SEATS {
        seats
    } else {
        HEAD_SEATS
    }
}

/// The places the rows of prompts leave to those of rounds.
pub(crate) const SPARE_READOUTS: usize = 256;
const READOUT_BYTES: usize = STREAM_WORDS * 4;

/// How many readouts have a place beside `seats` seats.
const fn readout_places(seats: usize) -> usize {
    seats * SEAT_READOUTS + SPARE_READOUTS
}
/// Rows of the output matrix the host reads at a time: whole pools of the coarse copy.
const TAKEN_ROWS: usize = 1 << 14;

/// Of `rows` of the output matrix that lie on another card, those the head's card has a copy of: three quarters. It reads
/// the others over the link. A whole copy would leave that card less room for seats than the first one has.
const fn copied_rows(rows: usize) -> usize {
    (rows / 4 * 3).next_multiple_of(TAKEN_ROWS)
}
/// The bytes the passes of a draft leave the host: a page of picks for each, and a word a row that is not zero behind a value
/// that is no number.
const LANDED_BYTES: usize = TURNS * (SELECTION_PAGE_BYTES + MOST_READ * 4);

const fn page(turn: usize) -> usize {
    turn * SELECTION_PAGE_BYTES
}

const fn faults(turn: usize) -> usize {
    TURNS * SELECTION_PAGE_BYTES + turn * MOST_READ * 4
}

/// The places nobody names, as runs in ascending order that do not touch.
#[derive(Debug)]
struct Free(Vec<Range<usize>>);

impl Free {
    fn all(places: usize) -> Self {
        Self(std::iter::once(0..places).collect())
    }
    fn count(&self) -> usize {
        self.0.iter().map(Range::len).sum()
    }
    /// The first run of `most` places, or the longest one there is.
    fn take(&mut self, most: usize) -> Option<Range<usize>> {
        let fits = self.0.iter().position(|run| run.len() >= most);
        let longest = || (0..self.0.len()).max_by_key(|&at| self.0[at].len());
        let at = fits.or_else(longest).filter(|_| most > 0)?;
        let run = &mut self.0[at];
        let taken = run.start..run.end.min(run.start + most);
        run.start = taken.end;
        if run.start == run.end {
            self.0.remove(at);
        }
        Some(taken)
    }
    fn give(&mut self, run: Range<usize>) {
        let at = self.0.partition_point(|own| own.start < run.start);
        self.0.insert(at, run);
        for at in [Some(at), at.checked_sub(1)].into_iter().flatten() {
            let end = self.0[at].end;
            if let Some(next) = self.0.get(at + 1).filter(|next| next.start == end) {
                self.0[at].end = next.end;
                self.0.remove(at + 1);
            }
        }
    }
}

fn held(free: &Mutex<Free>) -> MutexGuard<'_, Free> {
    free.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A place, which goes back once no readout names it.
#[derive(Debug)]
struct Place {
    at: usize,
    base: u64,
    free: Arc<Mutex<Free>>,
}

impl Drop for Place {
    fn drop(&mut self) {
        held(&self.free).give(self.at..self.at + 1);
    }
}

/// The target's normed hidden row of a position.
#[derive(Clone, Debug)]
pub(crate) struct Readout(Arc<Place>);

impl Readout {
    fn address(&self) -> u64 {
        self.0.base + (self.0.at * READOUT_BYTES) as u64
    }
}

/// The places of the readouts of rows that follow each other, one at least.
#[derive(Clone, Debug)]
pub(crate) struct Readouts(Vec<Readout>);

impl Readouts {
    pub(crate) fn rows(&self) -> usize {
        self.0.len()
    }
    /// Where the rows go.
    pub(crate) fn left(&self) -> LeftRows {
        LeftRows {
            to: self.0.first().map_or(0, Readout::address),
            rows: self.rows(),
        }
    }
    /// The place of each row in their order.
    pub(crate) fn each(self) -> Vec<Readout> {
        self.0
    }
}

/// The address the normed hidden rows of the last `rows` tokens of a pass are copied to, behind each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LeftRows {
    to: u64,
    rows: usize,
}

impl LeftRows {
    /// Those of `rows` that belong to a part of a pass of `whole` tokens: the first of them in the part, and where they go.
    pub(super) fn within(self, part: Range<usize>, whole: usize) -> Option<(usize, Self)> {
        let first = whole.saturating_sub(self.rows);
        let own = part.start.max(first)..part.end;
        (!own.is_empty()).then(|| {
            let left = Self {
                to: self.to + ((own.start - first) * READOUT_BYTES) as u64,
                rows: own.len(),
            };
            (own.start - part.start, left)
        })
    }
    /// Some of them.
    pub(crate) const fn part(self, rows: Range<usize>) -> Self {
        Self {
            to: self.row(rows.start),
            rows: rows.end - rows.start,
        }
    }
    /// The copy of the rows, which lie at `from` on.
    pub(super) fn copied(self, from: u64) -> io::Result<Dispatch> {
        copied_quads(self.to, from, self.rows * STREAM_WORDS / 4)
    }
    pub(super) const fn rows(self) -> usize {
        self.rows
    }
    /// Where the row `row` of them goes.
    pub(super) const fn row(self, row: usize) -> u64 {
        self.to + (row * READOUT_BYTES) as u64
    }
}

/// A row the head reads: a token, and the readout of the position before it, none before the first.
pub(crate) type HeadInput<'a> = (u32, Option<&'a Readout>);

/// What a draft reads of a seat.
pub(crate) struct HeadRun<'a> {
    /// The ring that has the seat's rows, below [`head_rings`].
    pub(crate) ring: usize,
    /// The rows the ring has taken before.
    pub(crate) taken: usize,
    pub(crate) rows: Vec<HeadInput<'a>>,
    /// The tokens it wants behind the last of them.
    pub(crate) wants: usize,
    /// The draft ends where the head is unsure ([`DraftChance`]), and not only at that length.
    pub(crate) ends: bool,
}

/// A row of one pass.
#[derive(Clone, Copy)]
struct PassRow {
    ring: usize,
    /// How many rows its ring has taken before it.
    place: usize,
    /// Its token, or the row of the pass before whose pick it is.
    token: Result<u32, usize>,
    before: u64,
}

/// The rows of a draft's first pass, and how many of them answer: the first ones. `order` are the runs by falling number of
/// wanted tokens. A pass answers one row at least, also where nobody asks.
fn first_pass(runs: &[HeadRun<'_>], order: &[usize], planes: &HeadPlanes) -> (Vec<PassRow>, usize) {
    let wanting = order.iter().filter(|&&run| runs[run].wants > 0).count();
    let answered = wanting.max(1);
    let row = |run: usize, at: usize| {
        let HeadRun {
            ring,
            taken,
            ref rows,
            ..
        } = runs[run];
        let (token, before) = rows[at];
        PassRow {
            ring,
            place: taken + at,
            token: Ok(token),
            before: before.map_or(planes.none, Readout::address),
        }
    };
    let last = order[..answered]
        .iter()
        .map(|&run| row(run, runs[run].rows.len() - 1));
    let others = order.iter().enumerate().flat_map(|(at, &run)| {
        let read = runs[run].rows.len() - usize::from(at < answered);
        (0..read).map(move |at| row(run, at))
    });
    (last.chain(others).collect(), answered)
}

/// The rows of pass `turn` of a draft behind its first: `on` are the runs that go on, each with its row in the pass before.
fn next_pass(
    runs: &[HeadRun<'_>],
    on: &[(usize, usize)],
    turn: usize,
    planes: &HeadPlanes,
) -> Vec<PassRow> {
    let row = |&(run, at): &(usize, usize)| PassRow {
        ring: runs[run].ring,
        place: runs[run].taken + runs[run].rows.len() + turn - 1,
        token: Err(at),
        before: planes.answer(at),
    };
    on.iter().map(row).collect()
}

/// The places a pass counts with where its rows see up to `seen`: its packets are the same up to there.
fn counted(seen: usize) -> usize {
    { seen.next_power_of_two() }.clamp(DOT_PLACES, NANO_CHOSEN_POSITIONS)
}

/// The packets of a kind of pass, and when they last ran.
struct KeptPass {
    form: HeadForm,
    plan: Vec<Dispatch>,
    used: u64,
}

/// The head on its card, ready to draft.
pub(super) struct HeadRoom {
    layer: HeadLayer,
    vocabulary: Vocabulary,
    planes: HeadPlanes,
    kept: MemoryBuffer,
    /// [`head_rings`] of them.
    rings: MemoryBuffer,
    count: usize,
    landed: MemoryBuffer,
    readouts: Joint,
    free: Arc<Mutex<Free>>,
    /// By the number of their records' place.
    scripts: Vec<Option<KeptPass>>,
    clock: u64,
    /// The output matrix's copied rows and its coarse copy.
    _weights: Vec<MemoryBuffer>,
}

/// What the head's room takes of the last card beside its image and of the host, for `copied` bytes of the output matrix's
/// rows that lie on another card, and the scratch its passes need.
pub(super) fn head_bytes(seats: usize, copied: u64) -> io::Result<([u64; 2], u64)> {
    let Room { kept, scratch } = HeadPlanes::at(Room::default()).bytes;
    let own = [
        kept,
        (head_rings(seats) * RING_BYTES + READ_BEHIND) as u64,
        copied,
        (COPY_BYTES + READ_BEHIND) as u64,
    ];
    let host = [
        (readout_places(seats) * READOUT_BYTES) as u64,
        LANDED_BYTES as u64,
    ];
    let mapped = |parts: &[u64]| {
        parts.iter().try_fold(0, |sum, &part| {
            Ok::<_, io::Error>(sum + mapped_bytes(part)?)
        })
    };
    Ok(([mapped(&own)?, mapped(&host)?], scratch + (ONES * 4) as u64))
}

/// What a head takes of the last card beside its image, and of the host, for a target of two cards that nobody has loaded
/// yet: what it copies of the first card's half of the output matrix is priced as `Q8_0`, the widest type its coarse pick
/// reads.
pub(crate) fn head_room(seats: usize) -> io::Result<[u64; 2]> {
    let row = STREAM_WORDS / 32 * 34;
    let copied = copied_rows(NANO.vocabulary / 2) * row;
    Ok(head_bytes(seats, (copied + READ_BEHIND) as u64)?.0)
}

/// Brings the output matrix within reach of the last card, and lays its coarse copy there.
fn vocabulary(
    cards: &mut [PairCard],
    readout: &[ProductMatrix],
) -> io::Result<(Vec<MemoryBuffer>, Vocabulary)> {
    let last = cards.len() - 1;
    let first = readout
        .first()
        .ok_or_else(|| refused("a head without the output matrix"))?;
    let stride = first.stride();
    let code = first.storage.code;
    let decoder = StoredRowDecoder::of(code)?;
    let decoder = decoder.ok_or_else(|| {
        refused(&format!(
            "the host does not decode an output matrix of type {code}"
        ))
    })?;
    let weights = |bytes: usize, card: &PairCard| {
        let buffer = card.runner.allocate_device((bytes + READ_BEHIND) as u64)?;
        Ok::<_, io::Error>(buffer.held_as(ChargedAs::Weights))
    };
    let mut copy = weights(COPY_BYTES, &cards[last])?;
    // Each piece where it lies now, its rows, and the copy it gets.
    let mut pieces = Vec::with_capacity(readout.len() + 1);
    let mut start = 0;
    for part in readout {
        let copied = if part.rank == last {
            0
        } else {
            copied_rows(part.rows).min(part.rows)
        };
        for rows in [0..copied, copied..part.rows] {
            if rows.is_empty() {
                continue;
            }
            let own = (rows.end == copied).then(|| weights(rows.len() * stride, &cards[last]));
            let piece = ProductMatrix {
                rows: rows.len(),
                weights: part.weights + (rows.start * stride) as u64,
                ..*part
            };
            pieces.push((piece, start..start + rows.len(), own.transpose()?));
            start += rows.len();
        }
    }
    let parts = pieces.iter().map(|(piece, _, own)| ProductMatrix {
        rank: last,
        weights: own.as_ref().map_or(piece.weights, MemoryBuffer::va),
        ..*piece
    });
    let parts = parts.collect::<Vec<_>>();
    // Refused here, before anything is read.
    let vocabulary = Vocabulary::of(&parts, copy.va())?;
    let landing = cards
        .iter()
        .map(|card| card.runner.allocate((TAKEN_ROWS * stride + 16) as u64));
    let landing = landing.collect::<io::Result<Vec<_>>>()?;
    let mut stored = vec![0; TAKEN_ROWS * stride];
    let mut coarse = vec![0; coarse_rows::bytes(TAKEN_ROWS, STREAM_WORDS)];
    for from in (0..NANO.vocabulary).step_by(TAKEN_ROWS) {
        for (part, rows, own) in &mut pieces {
            let run = from.max(rows.start)..(from + TAKEN_ROWS).min(rows.end);
            if run.is_empty() {
                continue;
            }
            let at = (run.start - rows.start) * stride;
            let (card, host) = (&mut cards[part.rank], &landing[part.rank]);
            let bytes = run.len() * stride;
            let plan = [copied_quads(
                host.va(),
                part.weights + at as u64,
                bytes.div_ceil(16),
            )?];
            let ticket = card.runner.submit_deferred(&plan)?;
            finished(&mut card.runner, &ticket, &plan, None)?;
            let stored = &mut stored[(run.start - from) * stride..][..bytes];
            host.read(0, stored)?;
            if let Some(own) = own {
                own.write(at, stored)?;
            }
        }
        let decode =
            |row: usize, out: &mut [f32]| decoder.decode(&stored[row * stride..][..stride], out);
        coarse_rows::lay([TAKEN_ROWS, STREAM_WORDS], decode, &mut coarse)
            .ok_or_else(|| refused("a row of the output matrix is no number"))?;
        copy.write(coarse_rows::bytes(from, STREAM_WORDS), &coarse)?;
    }
    let weights = pieces.into_iter().filter_map(|(.., own)| own);
    let weights = weights.chain([copy]);
    Ok((weights.collect(), vocabulary))
}

const _: () = assert!(
    NANO.vocabulary.is_multiple_of(TAKEN_ROWS) && TAKEN_ROWS.is_multiple_of(coarse_rows::POOL)
);

impl HeadRoom {
    /// The head whose image lies at `image` on the last of `cards`, for `seats` seats.
    fn open(
        cards: &mut [PairCard],
        (head, image): (&NanoMtpHead, u64),
        readout: &[ProductMatrix],
        seats: usize,
    ) -> io::Result<Self> {
        let last = cards.len().checked_sub(1);
        let last = last.ok_or_else(|| refused("a head on no card"))?;
        let layer = HeadLayer::of(head, image, last)?;
        let (weights, vocabulary) = vocabulary(cards, readout)?;
        let card = &cards[last];
        let (_, scratch) = head_bytes(seats, 0)?;
        if scratch > card.scratch_bytes() {
            return Err(refused(&format!(
                "a head whose passes need {scratch} bytes of a scratch of {}",
                card.scratch_bytes()
            )));
        }
        let bytes = HeadPlanes::at(Room::default()).bytes;
        let mut kept = card.runner.allocate_device(bytes.kept)?;
        let planes = HeadPlanes::at(Room {
            kept: kept.va(),
            scratch: card.scratch() + (ONES * 4) as u64,
        });
        for (address, bytes) in planes.constants(&layer) {
            kept.write((address - kept.va()) as usize, &bytes)?;
        }
        let places = readout_places(seats);
        let count = head_rings(seats);
        let readouts = card.runner.allocate((places * READOUT_BYTES) as u64)?;
        let peer = cards[..last].first().map(|card| card.runner.context());
        Ok(Self {
            layer,
            vocabulary,
            planes,
            kept,
            rings: card
                .runner
                .allocate_device((count * RING_BYTES + READ_BEHIND) as u64)?,
            count,
            landed: card.runner.allocate(LANDED_BYTES as u64)?,
            readouts: Joint::of(readouts, peer)?,
            free: Arc::new(Mutex::new(Free::all(places))),
            scripts: (0..HEAD_SCRIPTS).map(|_| None).collect(),
            clock: 0,
            _weights: weights,
        })
    }

    fn keep(&mut self, address: u64, bytes: &[u8]) -> io::Result<()> {
        self.kept.write((address - self.kept.va()) as usize, bytes)
    }

    /// Places for the readouts of up to `rows` rows, fewer where only `spare` others would be left.
    fn places(&self, rows: usize, spare: usize) -> Option<Readouts> {
        let mut free = held(&self.free);
        let rows = rows.min(free.count().saturating_sub(spare));
        let run = free.take(rows)?;
        drop(free);
        let base = self.readouts.buffer.va();
        let place = |at| {
            let free = Arc::clone(&self.free);
            Readout(Arc::new(Place { at, base, free }))
        };
        Some(Readouts(run.map(place).collect()))
    }

    /// Writes rows the host has to their places.
    pub(super) fn write(&mut self, left: LeftRows, rows: &[f32]) -> io::Result<()> {
        if rows.len() != left.rows * STREAM_WORDS {
            return Err(refused(
                "readouts of another number of rows than their places",
            ));
        }
        let offset = self.readouts.offset(left.to)?;
        self.readouts.buffer.write_f32(offset, rows)
    }

    /// The packets of a pass, which are built where no place has them.
    fn scripted(&mut self, form: HeadForm, embedding: &EmbeddingRows) -> io::Result<&[Dispatch]> {
        self.clock += 1;
        let known = self
            .scripts
            .iter()
            .position(|own| own.as_ref().is_some_and(|own| own.form == form));
        let slot = match known {
            Some(slot) => slot,
            None => {
                let ages = self.scripts.iter().enumerate();
                let oldest = ages.min_by_key(|(_, own)| own.as_ref().map_or(0, |own| own.used));
                let slot = oldest.map_or(0, |(slot, _)| slot);
                self.scripts[slot] = None;
                let landed = self.landed.va();
                let WrittenPass { script, records } = HeadBench {
                    head: &self.layer,
                    planes: &self.planes,
                    embedding,
                    vocabulary: &self.vocabulary,
                    page: landed + page(form.turn) as u64,
                    before: landed + page(form.turn.saturating_sub(1)) as u64,
                    fault: landed + faults(form.turn) as u64,
                    slot,
                    form,
                }
                .script()?;
                for (address, bytes) in records {
                    self.keep(address, &bytes)?;
                }
                self.scripts[slot] = Some(KeptPass {
                    form,
                    plan: script.plan,
                    used: 0,
                });
                slot
            }
        };
        let own = self.scripts[slot].as_mut();
        let own = own.ok_or_else(|| refused("a pass of the head without its packets"))?;
        own.used = self.clock;
        Ok(&own.plan)
    }

    /// Writes what the packets of a pass read of its rows.
    fn ready(&mut self, turn: usize, rows: &[PassRow]) -> io::Result<()> {
        let own = self.planes.turns[turn];
        let mut entries = Vec::with_capacity(rows.len() * super::head::HEAD_ENTRY_BYTES);
        for row in rows {
            let ring = self.rings.va() + (row.ring * RING_BYTES) as u64;
            entries.extend(head_entry(
                row.before,
                ring,
                row.place % NANO_CHOSEN_POSITIONS,
            )?);
        }
        let words = |word: &dyn Fn(&PassRow) -> u32| {
            let words = rows.iter().flat_map(|row| word(row).to_le_bytes());
            words.collect::<Vec<_>>()
        };
        self.keep(own.entries, &entries)?;
        let counts = words(&|row| (row.place + 1).min(NANO_CHOSEN_POSITIONS) as u32);
        self.keep(own.counts, &counts)?;
        self.keep(own.ids, &words(&|row| row.token.unwrap_or(0)))?;
        let sources = words(&|row| row.token.err().map_or(CHAIN_SOURCE_NONE, |at| at as u32));
        self.keep(own.sources, &sources)
    }

    /// Refuses runs a draft does not take, or orders them by falling number of tokens they want.
    fn ordered(&self, runs: &[HeadRun<'_>]) -> io::Result<Vec<usize>> {
        let rows = runs.iter().map(|run| run.rows.len()).sum::<usize>();
        let odd = |(at, run): (usize, &HeadRun<'_>)| {
            run.rows.is_empty()
                || run.wants > TURNS
                || run.ring >= self.count
                || run.rows.iter().any(|row| row.0 as usize >= NANO.vocabulary)
                || runs[..at].iter().any(|before| before.ring == run.ring)
        };
        let mut order = (0..runs.len()).collect::<Vec<_>>();
        order.sort_by_key(|&run| Reverse(runs[run].wants));
        if !(1..=MOST_READ).contains(&rows)
            || runs.iter().enumerate().any(odd)
            || order
                .get(MOST_ANSWERED)
                .is_some_and(|&run| runs[run].wants > 0)
        {
            return Err(refused(
                "a draft of no or too many rows, or of a ring twice",
            ));
        }
        Ok(order)
    }

    /// The tokens behind the last row of each run, for runs that [`Self::ordered`] took. The host reads the picks of a pass
    /// before the next one goes out, so a seat whose draft has ended costs no further row.
    fn draft(
        &mut self,
        (card, lane): (&mut PairCard, usize),
        embedding: &EmbeddingRows,
        runs: &[HeadRun<'_>],
        order: &[usize],
    ) -> io::Result<Vec<HeadTokens>> {
        let mut answers = vec![HeadTokens::to_the_length(Vec::new(), 0); runs.len()];
        let mut chances = vec![DraftChance::default(); runs.len()];
        let (mut rows, mut answered) = first_pass(runs, order, &self.planes);
        let mut asking = order.to_vec();
        asking.retain(|&run| runs[run].wants > 0);
        for turn in 0..TURNS {
            let seen = rows[..answered].iter().map(|row| row.place + 1).max();
            let form = HeadForm {
                turn,
                rows: rows.len(),
                answered,
                seen: counted(seen.unwrap_or(1)),
            };
            self.ready(turn, &rows)?;
            self.landed.write(faults(turn), &vec![0; rows.len() * 4])?;
            let plan = self.scripted(form, embedding)?;
            let ticket = card.runner.submit_chained(plan, lane)?;
            finished(&mut card.runner, &ticket, plan, Some(lane))?;
            let mut on = Vec::with_capacity(asking.len());
            for (row, &run) in asking.iter().enumerate() {
                let picked = page(turn) + PICK_RECORDS_OFFSET + row * 16;
                let token = self.landed.read_u32_volatile(picked)?;
                let fault = self.landed.read_u32_volatile(faults(turn) + row * 4)?;
                let answer = &mut answers[run];
                if fault != 0 || token == GreedyPickRepr::NONE_TOKEN {
                    answer.no_number = true;
                    continue;
                }
                if token as usize >= NANO.vocabulary {
                    return Err(refused("the head picks a token outside the vocabulary"));
                }
                let share = f32::from_bits(self.landed.read_u32_volatile(picked + 12)?);
                let step = runs[run].ends.then(|| chances[run].takes(share));
                if step.is_none_or(|step| step.verified) {
                    answer.tokens.push(token);
                }
                if turn + 1 < runs[run].wants && step.is_none_or(|step| step.goes_on) {
                    on.push((run, row));
                }
            }
            if on.is_empty() {
                break;
            }
            rows = next_pass(runs, &on, turn + 1, &self.planes);
            answered = rows.len();
            asking = on.into_iter().map(|(run, _)| run).collect();
        }
        Ok(answers)
    }
}

impl NemochonkTarget {
    /// Puts the model's own prediction head beside the target, whose image lies at `image` on the last card.
    ///
    /// # Errors
    ///
    /// A second head, no room for the rows of a verify, a type no program reads, by its name, or a card's refusal. The target
    /// goes on without a head.
    pub(crate) fn attach_head(&mut self, head: &NanoMtpHead, image: u64) -> io::Result<()> {
        if self.head.is_some() || self.under_way() > 0 {
            return Err(refused("a second prediction head, or one beside a step"));
        }
        if self.embedding.program.is_none() {
            return Err(refused(
                "no program of the card reads the embeddings a head needs",
            ));
        }
        if !self.may_try() {
            return Err(refused(
                "a prediction head without room for the rows of a verify",
            ));
        }
        let (seats, _) = self.shape();
        let cards = self.grid.cards_mut();
        let opened = if let [first, last] = cards {
            first.share_weights(last.runner.context())
        } else {
            Ok(())
        };
        let opened =
            opened.and_then(|()| HeadRoom::open(cards, (head, image), &self.readout, seats));
        self.head = Some(opened?);
        Ok(())
    }

    /// Gives back what [`Self::attach_head`] took. Nobody names a readout any more.
    pub(crate) fn detach_head(&mut self) {
        self.settle();
        self.head = None;
        // Behind a refusal the memory stays lent, and the next seat that is short meets it.
        let _ = self.take_back();
    }

    /// Whether the target has its prediction head.
    pub(crate) fn has_head(&self) -> bool {
        self.head.is_some()
    }

    /// Places for the readouts of up to `rows` rows behind each other, fewer where only `spare` others would be left.
    pub(crate) fn readouts(&self, rows: usize, spare: usize) -> Option<Readouts> {
        self.head.as_ref()?.places(rows, spare)
    }

    /// How sure the head was of the first row's pick in each pass of the last draft that ran `passes`, as bits.
    #[cfg(test)]
    pub(super) fn shares(&self, passes: usize) -> io::Result<Vec<u32>> {
        let room = self.head.as_ref();
        let room = room.ok_or_else(|| refused("a draft without a head"))?;
        let share = |turn| {
            room.landed
                .read_u32_volatile(page(turn) + PICK_RECORDS_OFFSET + 12)
        };
        (0..passes).map(share).collect()
    }

    /// The tokens the head proposes behind the last row of each run, in the order of `runs`: fewer than it wants where the head is
    /// unsure, or where a row holds a value that is no number. The rows are read into the rings of their seats, also of a run
    /// that wants none.
    ///
    /// # Errors
    ///
    /// No head, or runs it does not take: refused with no effect. A card's failure ends the target.
    pub(crate) fn draft(&mut self, runs: &[HeadRun<'_>]) -> io::Result<Vec<HeadTokens>> {
        if self.failed {
            return Err(refused("the target failed and has to be loaded again"));
        }
        let room = self
            .head
            .as_mut()
            .ok_or_else(|| refused("a draft without a head"))?;
        let order = room.ordered(runs)?;
        self.failed = true;
        let cards = self.grid.cards_mut();
        let lane = self.steps.lane(cards)?;
        let card = cards
            .last_mut()
            .ok_or_else(|| refused("a draft on no card"))?;
        let drafts = room.draft((card, lane), &self.embedding, runs, &order)?;
        self.failed = false;
        Ok(drafts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_go_out_in_runs_and_come_back_whole() {
        let mut free = Free::all(10);
        let runs = [3, 4, 9].map(|most| free.take(most).unwrap());
        assert_eq!((runs.clone(), free.count()), ([0..3, 3..7, 7..10], 0));
        assert!(free.take(1).is_none());
        let [first, second, third] = runs;
        free.give(third);
        free.give(first);
        assert_eq!(free.0, [0..3, 7..10]);
        // The first run that is long enough, and a longest one where none is.
        assert_eq!(free.take(4), Some(7..10));
        assert_eq!(free.take(2), Some(0..2));
        free.give(0..2);
        free.give(7..10);
        free.give(second);
        assert_eq!(free.0, Free::all(10).0);
        assert!(free.take(0).is_none());
    }

    #[test]
    fn the_last_rows_of_a_pass_are_cut_with_its_parts() {
        let left = LeftRows {
            to: 1 << 20,
            rows: 5,
        };
        let at = |row: usize, rows: usize| LeftRows {
            to: (1 << 20) + (row * READOUT_BYTES) as u64,
            rows,
        };
        // Of ten tokens the last five, in parts that end before them, hold some and begin among them.
        assert_eq!(left.within(0..5, 10), None);
        assert_eq!(left.within(3..7, 10), Some((2, at(0, 2))));
        assert_eq!(left.within(7..10, 10), Some((0, at(2, 3))));
        assert_eq!(left.within(0..10, 10), Some((5, at(0, 5))));
    }

    #[test]
    fn a_pass_counts_places_by_powers_of_two() {
        assert_eq!(
            [1, 64, 65, 300, 2047, 2048].map(counted),
            [64, 64, 128, 512, 2048, 2048]
        );
    }

    /// The answered rows stand in front by falling number of tokens, and a pass goes on from the rows of the seats that are left.
    #[test]
    fn a_draft_goes_on_from_the_rows_of_the_seats_that_are_left() {
        let planes = HeadPlanes::at(Room::default());
        let run = |ring: usize, rows: usize, wants: usize| HeadRun {
            ring,
            taken: 10 * ring,
            rows: (0..rows)
                .map(|at| ((100 * ring + at) as u32, None))
                .collect(),
            wants,
            ends: true,
        };
        let told = |rows: &[PassRow]| {
            let rows = rows.iter().map(|row| (row.ring, row.place, row.token));
            rows.collect::<Vec<_>>()
        };
        let runs = [run(1, 3, 1), run(2, 1, 0), run(3, 2, 3)];
        let (first, answered) = first_pass(&runs, &[2, 0, 1], &planes);
        let known = vec![
            (3, 31, Ok(301)),
            (1, 12, Ok(102)),
            (3, 30, Ok(300)),
            (1, 10, Ok(100)),
            (1, 11, Ok(101)),
            (2, 20, Ok(200)),
        ];
        assert_eq!((told(&first), answered), (known, 2));
        // The seat of the first row has ended, so that of the second one goes on from there in the first place.
        let second = next_pass(&runs, &[(0, 1)], 1, &planes);
        assert_eq!(told(&second), [(1, 13, Err(1))]);
        assert_eq!(second[0].before, planes.answer(1));
        let third = next_pass(&runs, &[(2, 0)], 2, &planes);
        assert_eq!(told(&third), [(3, 33, Err(0))]);
        // Rows that are read alone still end in a pass that answers one.
        let (alone, answered) = first_pass(&[run(4, 2, 0)], &[0], &planes);
        assert_eq!((alone.len(), answered), (2, 1));
    }
}
