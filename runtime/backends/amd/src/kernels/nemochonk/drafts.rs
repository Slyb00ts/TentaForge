// =============================================================================
// File: drafts.rs
// Description: The room of NemoChonk Nano's own prediction head on the last card of a target: the output matrix it picks its tokens by, the readouts the target's rows leave for it, the rows it stores of prompts and of seats that write, and the drafts of several seats together.
// Example: target.attach_head(&head, image)?; let left = target.readouts(1, 0); let tokens = target.draft(&[HeadRun { seat, rows, wants: 3, ends: true }])?;
// =============================================================================

//! **The whole head runs on the last card**, so a draft waits for nobody. That card has the head's image, a copy of the first
//! card's rows of the output matrix and the matrix's coarse copy ([`super::coarse`]). Only the embeddings of its tokens are
//! read from the first card.
//!
//! **A draft is a submission a token.** A pass reads the tokens and the rows the one before it left on the card. The host reads
//! only the picks, and sends the next pass for the seats that go on.
//!
//! **A prompt's rows** are stored block by block, right behind the block's last layer: the normed rows it leaves on both cards
//! are the rows before its tokens. The store runs in one submission and answers nothing.
//!
//! **A readout** is the target's normed hidden row of a position. It lies in host memory, where either card writes it and the
//! last one reads it. Rows of one pass of a seat have places behind each other, and a place is another's once nobody names it.

use super::coarse::{COPY_BYTES, Vocabulary, picked_from};
use super::head::{
    BEHIND, BEHIND_ROWS, DOT_PLACES, HEAD_SCRIPTS, HeadBehind, HeadBench, HeadForm, HeadLayer,
    HeadPlanes, MOST_ANSWERED, MOST_READ, PASSES, READS, TURNS, WrittenPass,
};
use super::host::StoredRowDecoder;
use super::plan::{ONES, ProductMatrix, copied_quads};
use super::price::mapped_bytes;
use super::round::{StepAsk, StepToken};
use super::rows::READ_BEHIND;
use super::script::{Joint, Room, Script, finished};
use super::seats::{BLOCK_POSITIONS, HeadHomes, SeatRoom};
use super::sparse::NANO_CHOSEN_POSITIONS;
use super::target::{EmbeddingRows, NemochonkTarget, PairCard, StepAsked};
use super::{NANO, PAIR_CARDS, STREAM_WORDS, WINDOW, refused};
use crate::discovery::R9700_GFX_TARGET_VERSION;
use crate::kernels::program::Dispatch;
use crate::kernels::qwen::{DispatchRunner, SIDE_LANE, SubmittedPlan};
use crate::kernels::schedule::{CHAIN_ROWS, CHAIN_SOURCE_NONE};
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
use tenta_tensor_parallel::partition::slice_positions;

/// The most tokens of a draft, and the most rows and drafts of one call.
pub(crate) const DRAFTS: usize = TURNS;
pub(crate) const HEAD_ROWS: usize = MOST_READ;
pub(crate) const HEAD_SEATS: usize = MOST_ANSWERED;
/// The most rows of a check that a draft behind it reads: the card finds its tokens in one page of picks, those of the rows it
/// answers a second time.
pub(crate) const ROWS_AHEAD: usize = CHAIN_ROWS - MOST_ANSWERED;

/// The chance a draft begins with where `writers` seats write on `card`.
fn chance_among(card: &PairCard, writers: usize) -> DraftChance {
    let target = match card.runner.context().gfx_target_version() {
        R9700_GFX_TARGET_VERSION => "gfx1201",
        _ => "gfx1200",
    };
    DraftChance::among(target, writers)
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
/// The pages of the picks: one for each pass of a draft, and one for the draft that is made behind a check.
const PAGES: usize = TURNS + 1;
/// The bytes the passes leave the host: the pages, and a word a row that is not zero behind a value that is no number.
const LANDED_BYTES: usize = PAGES * SELECTION_PAGE_BYTES + PASSES * MOST_READ * 4;

/// Where the picks of a pass lie. One that answers nothing leaves none.
const fn page(pass: usize) -> usize {
    let page = match pass {
        BEHIND => TURNS,
        0..TURNS => pass,
        _ => 0,
    };
    page * SELECTION_PAGE_BYTES
}

const fn faults(pass: usize) -> usize {
    PAGES * SELECTION_PAGE_BYTES + pass * MOST_READ * 4
}

/// The bytes of the readouts of `seats` seats, and behind them the words of the picks of a check, which the first card leaves
/// for the head.
const fn readout_bytes(seats: usize) -> u64 {
    (readout_places(seats) * READOUT_BYTES + CHAIN_ROWS * 4) as u64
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
    pub(super) fn address(&self) -> u64 {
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

/// A row the head reads: its position, its token, and the readout of the position before it, none before the first.
pub(crate) type HeadInput<'a> = (usize, u32, Option<&'a Readout>);

/// What a draft reads of a seat.
pub(crate) struct HeadRun<'a> {
    pub(crate) seat: usize,
    /// In ascending order of their positions, the seat's next one last where it wants tokens.
    pub(crate) rows: Vec<HeadInput<'a>>,
    /// The tokens it wants behind the last of them.
    pub(crate) wants: usize,
    /// The draft ends where the head is unsure ([`DraftChance`]), and not only at that length.
    pub(crate) ends: bool,
}

impl HeadRun<'_> {
    /// The position behind the last row.
    fn end(&self) -> usize {
        self.rows.last().map_or(0, |row| row.0 + 1)
    }
}

/// A row of one pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PassRow {
    pub(super) seat: usize,
    pub(super) position: usize,
    /// Its token, or the row of the pass before whose pick it is.
    pub(super) token: Result<u32, usize>,
    /// Where the row before it lies. Zero before the first position of a seat, and where nobody knows it.
    pub(super) before: u64,
}

/// **A run of a check behind which the head drafts before anybody has read it.**
pub(super) struct RunAhead {
    seat: usize,
    /// The place of its first row's pick.
    pick: usize,
    /// The position of its first row, and the token of each.
    position: usize,
    tokens: Vec<u32>,
    /// Where each row leaves its readout.
    readouts: Vec<u64>,
}

impl RunAhead {
    /// The run of a seat at `position`, whose first pick is the `pick`th of its round. None where a row of it says less than the
    /// head reads.
    pub(super) fn of(run: &[StepAsked], position: usize, pick: usize) -> Option<Self> {
        let mut own = Self {
            seat: run.first()?.seat,
            pick,
            position,
            tokens: Vec::with_capacity(run.len()),
            readouts: Vec::with_capacity(run.len()),
        };
        for row in run {
            let (StepToken::Given(token), Some(left)) = (row.token, row.left) else {
                return None;
            };
            if matches!(row.ask, StepAsk::Row) {
                return None;
            }
            own.tokens.push(token);
            own.readouts.push(left.row(0));
        }
        Some(own).filter(|own| own.tokens.len() <= BEHIND_ROWS)
    }
}

/// The rows of the pass behind the `runs` of a check, and what the card finds the answered ones by, which stand in front: a row a
/// run, that of its last position until the card has put the one the target keeps in its place. The others are the rows behind
/// each row of the runs, whose tokens the check picks.
fn pass_behind(runs: &[RunAhead]) -> (Vec<PassRow>, Vec<HeadBehind<'_>>) {
    let mut rows = Vec::new();
    let mut found = Vec::with_capacity(runs.len());
    for run in runs {
        found.push(HeadBehind {
            pick: run.pick,
            position: run.position,
            tokens: &run.tokens,
            stored: runs.len() + rows.len(),
        });
        rows.extend(
            run.readouts
                .iter()
                .enumerate()
                .map(|(at, &before)| PassRow {
                    seat: run.seat,
                    position: run.position + 1 + at,
                    token: Err(run.pick + at),
                    before,
                }),
        );
    }
    let last = found.iter().zip(runs);
    let last = last.map(|(found, run)| rows[found.stored - runs.len() + run.tokens.len() - 1]);
    (last.chain(rows.iter().copied()).collect(), found)
}

/// The pass behind a check while it is on its way.
struct Ahead {
    ticket: SubmittedPlan,
    /// The place of its script.
    slot: usize,
    seats: Vec<usize>,
    chance: DraftChance,
}

/// The rows of a draft's first pass, and how many of them answer: the first ones. `order` are the runs by falling number of
/// wanted tokens. Where nobody asks, the pass only stores.
fn first_pass(runs: &[HeadRun<'_>], order: &[usize]) -> (Vec<PassRow>, usize) {
    let answered = order.iter().filter(|&&run| runs[run].wants > 0).count();
    let row = |run: usize, at: usize| {
        let HeadRun { seat, ref rows, .. } = runs[run];
        let (position, token, before) = rows[at];
        PassRow {
            seat,
            position,
            token: Ok(token),
            before: before.map_or(0, Readout::address),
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
        seat: runs[run].seat,
        position: runs[run].end() + turn - 1,
        token: Err(at),
        before: planes.answer(at),
    };
    on.iter().map(row).collect()
}

/// The positions in either run of the blocks that a row which sees `visible` positions reads.
pub(super) fn halves(visible: usize) -> [usize; PAIR_CARDS] {
    [0, 1].map(|run| slice_positions(visible, run, PAIR_CARDS))
}

/// The positions an answered row sees. Its scores read no further, whatever the others of the pass see: a seat's list names
/// blocks behind its own ones that may have no memory any more.
pub(super) fn sight(answered: &[PassRow], row: usize) -> usize {
    answered.get(row).map_or(0, |row| row.position + 1)
}

/// What the packets of a pass follow from.
pub(super) fn form_of(pass: usize, rows: &[PassRow], answered: usize) -> HeadForm {
    let seen = rows[..answered].iter().map(|row| row.position + 1).max();
    let seen = seen.unwrap_or(1);
    let chosen = seen > NANO_CHOSEN_POSITIONS;
    // Its packets are the same up to the next power of two.
    let longest = halves(seen)[0].next_power_of_two().max(DOT_PLACES);
    HeadForm {
        pass,
        rows: rows.len(),
        answered,
        longest: if chosen {
            NANO_CHOSEN_POSITIONS
        } else {
            longest
        },
        chosen,
    }
}

/// The packets of a kind of pass, and when they last ran.
struct KeptPass {
    form: HeadForm,
    script: Script,
    used: u64,
}

/// The head on its card, ready to draft.
pub(super) struct HeadRoom {
    layer: HeadLayer,
    vocabulary: Vocabulary,
    planes: HeadPlanes,
    kept: MemoryBuffer,
    landed: MemoryBuffer,
    readouts: Joint,
    /// Where the picks of a check lie behind them.
    picked: u64,
    free: Arc<Mutex<Free>>,
    /// By the number of their records' place.
    scripts: Vec<Option<KeptPass>>,
    /// The pass behind the last check, and what it came to once somebody has waited for it, by seat.
    ahead: Option<Ahead>,
    told: Vec<(usize, HeadTokens)>,
    /// The seats of the target's last step or verify, each of which waits for a further row of the next one.
    writers: usize,
    clock: u64,
    /// The output matrix's copied rows and its coarse copy.
    _weights: Vec<MemoryBuffer>,
}

/// What the head's room takes of the last card beside its image and of the host, for `copied` bytes of the output matrix's
/// rows that lie on another card, and the scratch its passes need for seats of `window` positions. What it keeps of the seats'
/// positions lies in their blocks.
pub(super) fn head_bytes(
    (seats, window): (usize, usize),
    copied: u64,
) -> io::Result<([u64; 2], u64)> {
    let Room { kept, scratch } = HeadPlanes::at(Room::default(), window).bytes;
    let lane = DispatchRunner::chain_lane_allocations(DispatchRunner::kernarg_kind());
    let own = [kept, copied, (COPY_BYTES + READ_BEHIND) as u64];
    let own = [own.as_slice(), &lane].concat();
    let host = [readout_bytes(seats), LANDED_BYTES as u64];
    let mapped = |parts: &[u64]| {
        parts.iter().try_fold(0, |sum, &part| {
            Ok::<_, io::Error>(sum + mapped_bytes(part)?)
        })
    };
    Ok(([mapped(&own)?, mapped(&host)?], scratch + (ONES * 4) as u64))
}

/// The bytes of a copied row of the output matrix in [`head_room`].
pub(super) const COPIED_ROW_BYTES: usize = STREAM_WORDS / 32 * 34;

/// What a head takes of the last card beside its image, and of the host, for a target of two cards that nobody has loaded
/// yet: what it copies of the first card's half of the output matrix is priced as `Q8_0`, the widest type its coarse pick
/// reads.
pub(crate) fn head_room(seats: usize) -> io::Result<[u64; 2]> {
    let copied = copied_rows(NANO.vocabulary / 2) * COPIED_ROW_BYTES;
    Ok(head_bytes((seats, WINDOW), (copied + READ_BEHIND) as u64)?.0)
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
    // Before the copies are allocated, whose rows a type the pick does not read would make wider than [`head_room`] says.
    picked_from(code)?;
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
    /// The head whose image lies at `image` on the last of `cards`, for seats and their window.
    fn open(
        cards: &mut [PairCard],
        (head, image): (&NanoMtpHead, u64),
        readout: &[ProductMatrix],
        (seats, window): (usize, usize),
    ) -> io::Result<Self> {
        let last = cards.len().checked_sub(1);
        let last = last.ok_or_else(|| refused("a head on no card"))?;
        let layer = HeadLayer::of(head, image, last)?;
        let (weights, vocabulary) = vocabulary(cards, readout)?;
        cards[last].runner.open_side_lane()?;
        let card = &cards[last];
        let (_, scratch) = head_bytes((seats, window), 0)?;
        if scratch > card.scratch_bytes() {
            return Err(refused(&format!(
                "a head whose passes need {scratch} bytes of a scratch of {}",
                card.scratch_bytes()
            )));
        }
        let bytes = HeadPlanes::at(Room::default(), window).bytes;
        let mut kept = card.runner.allocate_device(bytes.kept)?;
        let room = Room {
            kept: kept.va(),
            scratch: card.scratch() + (ONES * 4) as u64,
        };
        let planes = HeadPlanes::at(room, window);
        for (address, bytes) in planes.constants(&layer) {
            kept.write((address - kept.va()) as usize, &bytes)?;
        }
        let places = readout_places(seats);
        let readouts = card.runner.allocate(readout_bytes(seats))?;
        let peer = cards[..last].first().map(|card| card.runner.context());
        Ok(Self {
            layer,
            vocabulary,
            planes,
            kept,
            landed: card.runner.allocate(LANDED_BYTES as u64)?,
            readouts: Joint::of(readouts, peer)?,
            picked: (places * READOUT_BYTES) as u64,
            free: Arc::new(Mutex::new(Free::all(places))),
            scripts: (0..HEAD_SCRIPTS).map(|_| None).collect(),
            ahead: None,
            writers: 0,
            told: Vec::new(),
            clock: 0,
            _weights: weights,
        })
    }

    fn keep(&mut self, address: u64, bytes: &[u8]) -> io::Result<()> {
        self.kept.write((address - self.kept.va()) as usize, bytes)
    }

    /// Where the first card leaves the words of a check's picks.
    pub(super) fn picked(&self) -> u64 {
        self.readouts.buffer.va() + self.picked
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

    /// Has every pass built again when it is asked for.
    #[cfg(test)]
    pub(super) fn forget_scripts(&mut self) {
        self.scripts.fill_with(|| None);
    }

    /// The packets of a pass, which are built where no place has them.
    fn scripted(
        &mut self,
        form: HeadForm,
        homes: HeadHomes,
        embedding: &EmbeddingRows,
    ) -> io::Result<usize> {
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
                let before = match form.pass {
                    BEHIND => self.picked(),
                    pass => landed + page(pass.saturating_sub(1)) as u64,
                };
                let WrittenPass { script, records } = HeadBench {
                    head: &self.layer,
                    planes: &self.planes,
                    embedding,
                    vocabulary: &self.vocabulary,
                    homes,
                    page: landed + page(form.pass) as u64,
                    before,
                    fault: landed + faults(form.pass) as u64,
                    slot,
                    form,
                }
                .script()?;
                for (address, bytes) in records {
                    self.keep(address, &bytes)?;
                }
                self.scripts[slot] = Some(KeptPass {
                    form,
                    script,
                    used: 0,
                });
                slot
            }
        };
        let own = self.scripts[slot].as_mut();
        let own = own.ok_or_else(|| refused("a pass of the head without its packets"))?;
        own.used = self.clock;
        Ok(slot)
    }

    /// The packets that [`Self::scripted`] has put in a place.
    fn script(&mut self, slot: usize) -> io::Result<&mut Script> {
        let own = self.scripts.get_mut(slot).and_then(Option::as_mut);
        let own = own.ok_or_else(|| refused("a pass of the head without its packets"))?;
        Ok(&mut own.script)
    }

    /// Writes what the packets of a pass read of its rows, `answered` of which attend.
    fn ready(
        &mut self,
        pass: usize,
        seats: &SeatRoom,
        rows: &[PassRow],
        answered: usize,
    ) -> io::Result<()> {
        let own = self.planes.turns[pass];
        let none = self.planes.none;
        let entry = |row: &PassRow| {
            let before = if row.before == 0 { none } else { row.before };
            seats.view_entry(before, row.seat, row.position)
        };
        let entries = rows.iter().map(entry).collect::<io::Result<Vec<_>>>()?;
        self.keep(own.entries, entries.as_flattened())?;
        let words = |rows: &[PassRow], word: &dyn Fn(&PassRow) -> u32| {
            let words = rows.iter().flat_map(|row| word(row).to_le_bytes());
            words.collect::<Vec<_>>()
        };
        if answered > 0 {
            let asking = &rows[..answered];
            self.keep(own.visible, &words(asking, &|row| row.position as u32 + 1))?;
            for (run, to) in own.counts.into_iter().enumerate() {
                let counts = words(asking, &|row| halves(row.position + 1)[run] as u32);
                self.keep(to, &counts)?;
            }
            let sources = words(rows, &|row| {
                row.token.err().map_or(CHAIN_SOURCE_NONE, |at| at as u32)
            });
            self.keep(own.sources, &sources)?;
        }
        self.keep(own.ids, &words(rows, &|row| row.token.unwrap_or(0)))?;
        self.landed.write(faults(pass), &vec![0; rows.len() * 4])
    }

    /// Refuses runs a draft does not take, or orders them by falling number of tokens they want.
    fn ordered(&self, seats: &SeatRoom, runs: &[HeadRun<'_>]) -> io::Result<Vec<usize>> {
        let rows = runs.iter().map(|run| run.rows.len()).sum::<usize>();
        let odd = |(at, run): (usize, &HeadRun<'_>)| {
            run.rows.is_empty()
                || run.wants > TURNS
                || run.seat >= seats.shape().seats
                || run.end() + run.wants.saturating_sub(1) > seats.held(run.seat) * BLOCK_POSITIONS
                || run.rows.iter().any(|row| row.1 as usize >= NANO.vocabulary)
                || run.rows.windows(2).any(|two| two[0].0 >= two[1].0)
                || runs[..at].iter().any(|before| before.seat == run.seat)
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
                "a draft of no or too many rows, of a seat twice, or past its blocks",
            ));
        }
        Ok(order)
    }

    /// Stores rows of seats whose rows before them lie where the last card reaches them, a prompt's block of them at the most,
    /// each seat's in ascending order of their positions. `carried` is a row that the next call names as
    /// [`Self::carried`].
    fn store(
        &mut self,
        card: &mut PairCard,
        embedding: &EmbeddingRows,
        seats: &mut SeatRoom,
        rows: &[PassRow],
        carried: Option<u64>,
    ) -> io::Result<()> {
        if rows.len() > READS * MOST_READ {
            return Err(refused("more rows of a prompt than a block has"));
        }
        let homes = seats
            .view()
            .ok_or_else(|| refused("a head without its rows"))?;
        for row in rows {
            seats.sees(row.seat, row.position)?;
        }
        let mut plan = Vec::new();
        for (pass, rows) in (TURNS..).zip(rows.chunks(MOST_READ)) {
            self.ready(pass, seats, rows, 0)?;
            let slot = self.scripted(form_of(pass, rows, 0), homes, embedding)?;
            plan.extend_from_slice(&self.script(slot)?.plan);
        }
        if let Some(from) = carried {
            let mut copy = copied_quads(self.planes.carried, from, STREAM_WORDS / 4)?;
            copy.barrier = true;
            plan.push(copy);
        }
        if plan.is_empty() {
            return Ok(());
        }
        let ticket = card.runner.submit_deferred(&plan)?;
        finished(&mut card.runner, &ticket, &plan, None)
    }

    /// Where the row lies that the last [`Self::store`] has kept.
    fn carried(&self) -> u64 {
        self.planes.carried
    }

    /// What a pass picked behind an answered row, and how sure it is of it. None behind a value that is no number.
    fn pick(&self, pass: usize, row: usize) -> io::Result<Option<(u32, f32)>> {
        let picked = page(pass) + PICK_RECORDS_OFFSET + row * 16;
        let token = self.landed.read_u32_volatile(picked)?;
        let fault = self.landed.read_u32_volatile(faults(pass) + row * 4)?;
        if fault != 0 || token == GreedyPickRepr::NONE_TOKEN {
            return Ok(None);
        }
        if token as usize >= NANO.vocabulary {
            return Err(refused("the head picks a token outside the vocabulary"));
        }
        let share = f32::from_bits(self.landed.read_u32_volatile(picked + 12)?);
        Ok(Some((token, share)))
    }

    /// Sends the pass behind the `runs` of a check that is on its way, whose picks and readouts are there once `signal` is
    /// lowered.
    fn goes_ahead(
        &mut self,
        card: &mut PairCard,
        embedding: &EmbeddingRows,
        seats: &mut SeatRoom,
        runs: &[RunAhead],
        signal: u64,
    ) -> io::Result<()> {
        let homes = seats
            .view()
            .ok_or_else(|| refused("a head without its rows"))?;
        let (rows, found) = pass_behind(runs);
        let answered = runs.len();
        if answered > MOST_ANSWERED || rows.len() > answered + ROWS_AHEAD {
            return Err(refused("a draft behind too many rows of a check"));
        }
        for row in &rows[answered..] {
            seats.sees(row.seat, row.position)?;
        }
        self.told.clear();
        self.ready(BEHIND, seats, &rows, answered)?;
        let words = found.iter().flat_map(HeadBehind::words);
        let words = words.flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        self.keep(self.planes.behind, &words)?;
        let slot = self.scripted(form_of(BEHIND, &rows, answered), homes, embedding)?;
        let script = self.script(slot)?;
        script.set(|row| sight(&rows[..answered], row))?;
        card.runner.gate_next(signal);
        let sent = card.runner.submit_chained(&script.plan, SIDE_LANE);
        if sent.is_err() {
            card.runner.unlink();
        }
        self.ahead = Some(Ahead {
            ticket: sent?,
            slot,
            seats: runs.iter().map(|run| run.seat).collect(),
            chance: chance_among(card, self.writers.max(runs.len())),
        });
        Ok(())
    }

    /// Waits for the pass behind the last check, where one is on its way, and keeps what it came to.
    fn rests(&mut self, card: &mut PairCard) -> io::Result<()> {
        let Some(Ahead {
            ticket,
            slot,
            seats,
            chance,
        }) = self.ahead.take()
        else {
            return Ok(());
        };
        let plan = &self.script(slot)?.plan;
        finished(&mut card.runner, &ticket, plan, Some(SIDE_LANE))?;
        for (row, seat) in seats.into_iter().enumerate() {
            let picked = self.pick(BEHIND, row)?;
            let sure = picked.filter(|&(_, share)| { chance }.takes(share).verified);
            let tokens = sure.map(|(token, _)| token).into_iter().collect();
            let no_number = picked.is_none();
            self.told.push((seat, HeadTokens { tokens, no_number }));
        }
        Ok(())
    }

    /// The tokens behind the last row of each run, for runs that [`Self::ordered`] took. The host reads the picks of a pass
    /// before the next one goes out, so a seat whose draft has ended costs no further row.
    fn draft(
        &mut self,
        (card, lane): (&mut PairCard, usize),
        embedding: &EmbeddingRows,
        seats: &mut SeatRoom,
        runs: &[HeadRun<'_>],
        order: &[usize],
    ) -> io::Result<Vec<HeadTokens>> {
        let homes = seats
            .view()
            .ok_or_else(|| refused("a head without its rows"))?;
        let mut answers = vec![HeadTokens::to_the_length(Vec::new(), 0); runs.len()];
        for run in runs {
            for row in &run.rows {
                seats.sees(run.seat, row.0)?;
            }
        }
        let (mut rows, mut answered) = first_pass(runs, order);
        let mut asking = order.to_vec();
        asking.retain(|&run| runs[run].wants > 0);
        let mut chances = vec![chance_among(card, self.writers.max(asking.len())); runs.len()];
        for turn in 0..TURNS {
            self.ready(turn, seats, &rows, answered)?;
            let slot = self.scripted(form_of(turn, &rows, answered), homes, embedding)?;
            let script = self.script(slot)?;
            script.set(|row| sight(&rows[..answered], row))?;
            let plan = &script.plan;
            let ticket = card.runner.submit_chained(plan, lane)?;
            finished(&mut card.runner, &ticket, plan, Some(lane))?;
            let mut on = Vec::with_capacity(asking.len());
            for (row, &run) in asking.iter().enumerate() {
                let answer = &mut answers[run];
                let Some((token, share)) = self.pick(turn, row)? else {
                    answer.no_number = true;
                    continue;
                };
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
        let shape = self.shape();
        if !self.seats.open_view()? {
            return Err(refused(
                "a prediction head without room for its rows of what the seats hold",
            ));
        }
        let cards = self.grid.cards_mut();
        let opened = if let [first, last] = cards {
            first.share_weights(last.runner.context())
        } else {
            Ok(())
        };
        let opened =
            opened.and_then(|()| HeadRoom::open(cards, (head, image), &self.readout, shape));
        if opened.is_err() {
            self.seats.close_view();
        }
        self.head = Some(opened?);
        Ok(())
    }

    /// Gives back what [`Self::attach_head`] took. Nobody names a readout any more.
    pub(crate) fn detach_head(&mut self) {
        self.settle();
        self.head = None;
        self.seats.close_view();
        // Behind a refusal the memory stays lent, and the next seat that is short meets it.
        let _ = self.narrows();
    }

    /// Whether the target has its prediction head.
    pub(crate) fn has_head(&self) -> bool {
        self.head.is_some()
    }

    /// Places for the readouts of up to `rows` rows behind each other, fewer where only `spare` others would be left.
    pub(crate) fn readouts(&self, rows: usize, spare: usize) -> Option<Readouts> {
        self.head.as_ref()?.places(rows, spare)
    }

    /// Sends the head's pass behind the runs of the check that has just gone out, where there are any.
    pub(super) fn goes_ahead(&mut self, runs: &[RunAhead]) -> io::Result<()> {
        let (Some(room), Some(card)) = (self.head.as_mut(), self.grid.cards_mut().last_mut())
        else {
            return Ok(());
        };
        if runs.is_empty() {
            return Ok(());
        }
        let signal = self.steps.told();
        room.goes_ahead(card, &self.embedding, &mut self.seats, runs, signal)
    }

    /// So many seats write in the step or verify that begins.
    pub(super) fn written_by(&mut self, seats: usize) {
        if let Some(room) = self.head.as_mut() {
            room.writers = seats;
        }
    }

    /// Waits for that pass: whoever uses the scratch of the last card next, or writes what a pass of the head reads, comes
    /// behind it.
    pub(super) fn rest(&mut self) {
        if let (Some(room), Some(card)) = (self.head.as_mut(), self.grid.cards_mut().last_mut()) {
            self.failed |= room.rests(card).is_err();
        }
    }

    /// What the head proposes behind the runs of the last [`Self::verify`] that named their seats, by seat: a token, or none
    /// where it was unsure. It is answered once.
    ///
    /// # Errors
    ///
    /// A card's failure, which ends the target.
    pub(crate) fn drafted_ahead(&mut self) -> io::Result<Vec<(usize, HeadTokens)>> {
        self.rest();
        if self.failed {
            return Err(refused("the target failed and has to be loaded again"));
        }
        let told = self
            .head
            .as_mut()
            .map(|room| std::mem::take(&mut room.told));
        Ok(told.unwrap_or_default())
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

    /// The picks of the first `rows` rows of a draft's first pass, or of the last one behind a check, and how sure the head was
    /// of each, as bits.
    #[cfg(test)]
    pub(super) fn head_picks(&self, ahead: bool, rows: usize) -> io::Result<Vec<[u32; 2]>> {
        let room = self.head.as_ref();
        let room = room.ok_or_else(|| refused("a draft without a head"))?;
        let first = page(if ahead { BEHIND } else { 0 }) + PICK_RECORDS_OFFSET;
        let word = |at: usize| room.landed.read_u32_volatile(first + at);
        (0..rows)
            .map(|row| Ok([word(row * 16)?, word(row * 16 + 12)?]))
            .collect()
    }

    /// The tokens the head proposes behind the last row of each run, in the order of `runs`: fewer than it wants where the head is
    /// unsure, or where a row holds a value that is no number. The rows are stored at their positions, also of a run that wants
    /// none.
    ///
    /// # Errors
    ///
    /// No head, runs it does not take, or positions past the blocks of their seat: refused with no effect. A card's failure ends the target.
    pub(crate) fn draft(&mut self, runs: &[HeadRun<'_>]) -> io::Result<Vec<HeadTokens>> {
        self.rest();
        if self.failed {
            return Err(refused("the target failed and has to be loaded again"));
        }
        let room = self
            .head
            .as_mut()
            .ok_or_else(|| refused("a draft without a head"))?;
        let order = room.ordered(&self.seats, runs)?;
        self.failed = true;
        let cards = self.grid.cards_mut();
        let lane = self.steps.lane(cards)?;
        let card = cards
            .last_mut()
            .ok_or_else(|| refused("a draft on no card"))?;
        let own = (card, lane);
        let drafts = room.draft(own, &self.embedding, &mut self.seats, runs, &order)?;
        self.failed = false;
        Ok(drafts)
    }

    /// Has the head store the rows of a prompt's block that has ended. Each has the address of the row before it, where
    /// somebody knows it, and `carried` is the last row of the block. The cards are idle.
    pub(super) fn head_stores(&mut self, rows: &[PassRow], carried: Option<u64>) -> io::Result<()> {
        let (Some(room), Some(card)) = (self.head.as_mut(), self.grid.cards_mut().last_mut())
        else {
            return Ok(());
        };
        room.store(card, &self.embedding, &mut self.seats, rows, carried)
    }

    /// Copies the row of a readout to the one place of `left`.
    pub(super) fn head_copies(&mut self, left: LeftRows, row: &Readout) -> io::Result<()> {
        let plan = [left.copied(row.address())?];
        let Some(card) = self.grid.cards_mut().last_mut() else {
            return Ok(());
        };
        let ticket = card.runner.submit_deferred(&plan)?;
        finished(&mut card.runner, &ticket, &plan, None)
    }

    /// Where the head has kept the last row of the block before.
    pub(super) fn carried(&self) -> u64 {
        self.head.as_ref().map_or(0, HeadRoom::carried)
    }

    /// Has the head store `tokens` of a seat from the position `first` on, whose rows the host has: `hidden`, a row a token.
    /// `before` stands in front of the first, and the answer in front of the next one.
    pub(super) fn head_stores_given(
        &mut self,
        (seat, first): (usize, usize),
        tokens: &[u32],
        hidden: &[f32],
        mut before: Option<Readout>,
    ) -> io::Result<Option<Readout>> {
        let mut at = 0;
        while at < tokens.len() {
            let head = self
                .head
                .as_mut()
                .ok_or_else(|| refused("rows of no head"))?;
            let places = head.places((tokens.len() - at).min(MOST_READ), 0);
            let Some(places) = places else {
                return Ok(None);
            };
            let count = places.rows();
            head.write(
                places.left(),
                &hidden[at * STREAM_WORDS..][..count * STREAM_WORDS],
            )?;
            let places = places.each();
            let befores = [before.as_ref()].into_iter().chain(places.iter().map(Some));
            let rows = tokens[at..at + count].iter().zip(befores).enumerate();
            let rows = rows.filter(|(row, _)| !self.is_placed(seat, first + at + row));
            let rows = rows.map(|(row, (&token, before))| PassRow {
                seat,
                position: first + at + row,
                token: Ok(token),
                before: before.map_or(0, Readout::address),
            });
            let rows = rows.collect::<Vec<_>>();
            self.head_stores(&rows, None)?;
            before = places.last().cloned();
            at += count;
        }
        Ok(before)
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
    fn a_pass_attends_in_powers_of_two_and_past_the_list_to_a_choice() {
        let form = |position: usize| {
            let row = PassRow {
                seat: 0,
                position,
                token: Ok(0),
                before: 0,
            };
            let form = form_of(0, &[row], 1);
            (form.longest, form.chosen)
        };
        assert_eq!(
            [0, 127, 128, 160, 2047, 2048].map(form),
            [
                (64, false),
                (64, false),
                (128, false),
                (128, false),
                (1024, false),
                (2048, true)
            ]
        );
    }

    #[test]
    fn a_row_sees_its_own_positions_beside_longer_ones() {
        let row = |position: usize| PassRow {
            seat: position,
            position,
            token: Ok(0),
            before: 0,
        };
        let rows = [5000, 40, 2100].map(row);
        let sights = [0, 1, 2].map(|at| sight(&rows[..2], at));
        assert_eq!(sights, [5001, 41, 0]);
    }

    /// The answered rows stand in front by falling number of tokens, and a pass goes on from the rows of the seats that are left.
    #[test]
    fn a_draft_goes_on_from_the_rows_of_the_seats_that_are_left() {
        let planes = HeadPlanes::at(Room::default(), WINDOW);
        let run = |seat: usize, rows: usize, wants: usize| HeadRun {
            seat,
            rows: (0..rows)
                .map(|at| (10 * seat + at, (100 * seat + at) as u32, None))
                .collect(),
            wants,
            ends: true,
        };
        let told = |rows: &[PassRow]| {
            let rows = rows.iter().map(|row| (row.seat, row.position, row.token));
            rows.collect::<Vec<_>>()
        };
        let runs = [run(1, 3, 1), run(2, 1, 0), run(3, 2, 3)];
        let (first, answered) = first_pass(&runs, &[2, 0, 1]);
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
        // Rows that are read alone are only stored.
        let (alone, answered) = first_pass(&[run(4, 2, 0)], &[0]);
        assert_eq!((alone.len(), answered), (2, 0));
    }
}
