// =============================================================================
// File: nano_session.rs
// Description: The layers of one Nano stage on its card, run by passes over the rows of any of its seats.
// Example: session.step_pass(&[SeatRows { seat, tokens: &[token] }], Answers::Scores)?; let picks = session.greedy()?;
// =============================================================================

use super::super::{
    NanoArenas, NanoScope, branches, error,
    products::{NanoTurn, PromptShape, ROWS_WORK},
    spanned, tables, turned_down,
};
use super::{
    Answers, MODEL, NanoOperators, RowToken, UNSURE_ROWS, context::SparseContext,
    residual::ResidualSource,
};
use crate::driver::{Card, DeviceBuffer, DeviceView};
#[path = "nano_head.rs"]
mod head;
#[path = "nano_recorded.rs"]
mod recorded;
#[path = "nano_stops.rs"]
mod stops;
#[path = "nano_wide.rs"]
mod wide;
use crate::engine::EngineError;
use crate::nano_attention::{self, AnswerRoom, AttentionShape, POSITIONS, RowOrder, SeatRun};
use crate::nano_seats::{NanoSeatPlaces, NanoSeats, SeatMaps, fixed_bytes};
use crate::row_staging::Uploads;
pub(in crate::nano_arena) use head::HEAD_TOKENS;
pub(crate) use head::HeadPick;
pub use head::{HEAD_ROWS, nano_head_bytes, nano_head_ends_drafts};
pub(super) use head::{NanoHeadRow, NanoHeadRun, PromptRead, READOUTS, one_stream};
use recorded::RowPart;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use tenta_execution_artifact::ExecutionManifest;
pub(super) use wide::{Leaves, slices};

fn invalid() -> EngineError {
    EngineError::from("invalid Nano target step")
}

/// Consecutive rows of one seat in a pass, which stand at its next positions.
#[derive(Clone, Copy, Debug)]
pub struct SeatRows<'a> {
    pub seat: usize,
    pub tokens: &'a [RowToken],
}

/// The rows of a pass over `runs`.
pub(super) fn rows_of(runs: &[SeatRows<'_>]) -> usize {
    runs.iter().map(|run| run.tokens.len()).sum()
}

/// Where a seat stands, and where it stood when its passes began to walk a copy of its record.
#[derive(Clone, Copy, Default)]
struct Standing {
    position: usize,
    kept: Option<usize>,
}

/// The parts of the passes of each row count.
type Passes = [Option<Vec<RowPart>>; PromptShape::ROWS.rows];

/// The kept rows of a seat in a pass whose rows could be taken back.
#[derive(Clone, Copy, Debug)]
pub(super) struct KeptRows {
    pub(super) seat: usize,
    /// The seat's first row in the pass, and how many from there are kept. None where all of them go.
    pub(super) first: usize,
    pub(super) kept: usize,
    /// Where the seat stands behind them.
    pub(super) position: usize,
}

/// A state that a prompt pass keeps: that of its `run`th run behind the first `rows` of its rows, in this copy of a record.
#[derive(Clone, Copy, Debug)]
pub(super) struct StateKept {
    pub(super) run: usize,
    pub(super) rows: usize,
    pub(super) copy: usize,
}

/// Bytes of a region of staged uploads for each slice of a pass: what a pass of the most rows names, and the blocks that its
/// seats gained.
pub(super) const REGION: usize = 256 << 10;

/// What a pass leaves on its card until the next one is queued.
pub(super) struct PassEnd {
    /// The greedy record of each scored row, as the words of `GreedyPickRepr`, and the scores, the suppressed tokens at
    /// negative infinity. Only a stage with the head has them, behind a pass that was asked for them.
    pub(super) picks: Option<DeviceBuffer>,
    pub(super) scores: Option<DeviceBuffer>,
    /// A word for each row of the pass. One that is not zero names a row that met a value which is no number, and its seat
    /// has no answer until it starts again.
    pub(super) faults: DeviceBuffer,
}

/// The seats of a stage and its layers. A pass takes rows of any seats and is queued without a wait for the card, but for a
/// prompt's, whose experts the host picks. Invalid seats, tokens and positions fail before any submission, and an error
/// after it fails every seat. The session of a stage of a span starts from the streams that the stage before left and
/// leaves its own.
pub struct NanoSession {
    ops: NanoOperators,
    /// The parts of a decode row alone, and of a pass of each row count, recorded when the first such pass comes: those of
    /// rows that stay, and those of rows that may be taken back.
    parts: Vec<RowPart>,
    passes: [Passes; 2],
    seats: NanoSeats,
    /// The maps behind the seats' memory, until the driver's side takes them.
    maps: SeatMaps,
    standing: Vec<Standing>,
    sparse: SparseContext,
    uploads: Uploads,
    /// The rows of the last pass, those of them whose scores stand, and whether these lie where several rows' do.
    rows: usize,
    scored: usize,
    several: bool,
    /// The rows have their records alone.
    unscored: bool,
    stops: stops::Stops,
    wide: wide::Wide,
    /// The model's prediction head, on the last stage alone and where a drafter is attached.
    head: Mutex<Option<Box<head::NanoPredictionHead>>>,
    /// The copies of the readouts that the next decode pass leaves for the head.
    leaves: Vec<[u64; 2]>,
    /// Positions of a seat at the most.
    capacity: usize,
    failed: bool,
}

/// What the attention of a target cut as `prompt` is asked by the seats of a stage.
fn attention(places: &NanoSeatPlaces, prompt: PromptShape) -> AttentionShape {
    AttentionShape {
        seats: places.seats,
        window: places.window * POSITIONS,
        rows: prompt.rows.max(PromptShape::ROWS.rows),
        slices: prompt.slices,
        lanes: prompt.lanes,
        most: usize::MAX,
        units: prompt.codes.is_some(),
        collect: prompt.slices > 1,
    }
}

impl NanoSession {
    /// Remaining payload allowances after the seats' work. Call only with the authenticated target manifest. Arena, code,
    /// non-sparse transient host copies, allocator metadata and what the seats take as they grow are priced separately by
    /// the caller.
    pub(in crate::nano_arena) fn workspace(
        scope: NanoScope<'_>,
        (device, mut host): (&[u64], u64),
        places: &NanoSeatPlaces,
        prompt: PromptShape,
    ) -> Result<(Vec<u64>, u64), EngineError> {
        use super::{Lookup, debit, gain, picks, pinned, readable, recurrence, short};

        let part = scope.part;
        let &[mut left] = device else {
            return Err("the experts of a Nano target are not shared over cards here".into());
        };
        if !places.admits() || places.window * POSITIONS > MODEL.context {
            return Err(invalid());
        }
        host = host
            .checked_sub(pinned(prompt, part.last()).sum())
            .ok_or("Nano host budget exhausted")?;
        for t in scope.tensors {
            if !scope.holds(t.span, t.offset) {
                continue;
            }
            let shape = t.nano_row_geometry().map_err(error)?;
            readable(&t.name, &shape)?;
            if gain(shape.rows, &t.name) {
                let bytes = shape
                    .rows
                    .checked_mul(shape.columns)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(invalid)?;
                host = host
                    .checked_sub(bytes)
                    .ok_or("Nano vector budget exhausted")?;
            }
        }
        let mut copies = 0;
        let mut spans = 0;
        for t in scope.tensors {
            if scope.copies == Default::default() || !scope.holds(t.span, t.offset) {
                continue;
            }
            let shape = t.nano_row_geometry().map_err(error)?;
            if part.screens(scope.copies) && short::shortens(&t.name, &shape) {
                for bytes in short::WORK {
                    debit(&mut left, bytes)?;
                }
            }
            let room = super::super::products::turned_room(t.length as usize);
            if scope.copies.turned && turned_down(&t.name, &shape) {
                copies += room;
            }
            if scope.copies.spans && spanned(&t.name, &shape) {
                spans += room;
            }
        }
        debit(&mut left, copies)?;
        debit(&mut left, spans)?;
        tables::debit(&tables::encodings(scope, 0)?, &mut left)?;
        let ring = super::super::routed::rings(scope, prompt)?;
        debit(&mut left, super::super::routed::work(prompt, ring))?;
        debit(&mut left, recurrence::WORK)?;
        if part.first() {
            debit(&mut left, Lookup::work(prompt.rows))?;
        }
        // The vocabulary projection has the widest combined input and
        // output of all groups in this profile. The groups of a stage
        // without it fill the same granule.
        debit(&mut left, 4 * (MODEL.hidden + MODEL.vocabulary))?;
        debit(&mut left, super::super::products::block_work(prompt))?;
        debit(&mut left, ROWS_WORK)?;
        if part.last() {
            debit(&mut left, picks::WORK)?;
        }
        debit(&mut left, nano_attention::work(attention(places, prompt)))?;
        debit(&mut left, recorded::WORK)?;
        let seats = fixed_bytes(&part.layers, places)?;
        let left = left
            .checked_sub(seats)
            .ok_or("Nano seat budget exhausted")?;
        Ok((vec![left], host))
    }

    pub(in crate::nano_arena) fn bind(
        weights: Arc<NanoArenas>,
        m: &ExecutionManifest,
        (device, host): (&[u64], u64),
        places: NanoSeatPlaces,
    ) -> Result<(Self, Vec<u64>, u64), EngineError> {
        if weights.buffers.len() != 1
            || device.len() != 1
            || m.content_address().map_err(error)? != weights.address
        {
            return Err(invalid());
        }
        let prompt = weights.prompt();
        let expected = Self::workspace(weights.scope(&m.tensors), (device, host), &places, prompt)?;
        let card = Arc::clone(weights.buffers[0].card());
        let layers = weights.layers();
        let pinned = super::pinned(prompt, weights.part.last());
        let (mut ops, mut left, host) = NanoOperators::bind(weights, &m.tensors, device, host)?;
        let host = host
            .checked_sub(pinned.sum())
            .ok_or("Nano host budget exhausted")?;
        let shape = attention(&places, prompt);
        let sparse = SparseContext::bind(&ops, shape, &mut left[0])?;
        super::debit(&mut left[0], recorded::WORK)?;
        let taken = fixed_bytes(&layers, &places)?;
        left[0] = left[0]
            .checked_sub(taken)
            .ok_or("Nano seat budget exhausted")?;
        if expected != (left.clone(), host) {
            return Err("Nano workspace does not match the bound allocations".into());
        }
        let (seats, maps) = NanoSeats::open(&card, &layers, places)?;
        let parts = RowPart::all(&mut ops, &sparse, &layers, NanoTurn::Row)?;
        ops.products
            .raise_into(sparse.faults(ops.weights.prompt().rows)?);
        ops.experts.raise_into(sparse.faults(1)?);
        Ok((
            Self {
                ops,
                parts,
                passes: [const { [const { None }; PromptShape::ROWS.rows] }; 2],
                standing: vec![Standing::default(); places.seats],
                capacity: shape.window,
                seats,
                maps,
                sparse,
                uploads: Uploads::new(&card, REGION * prompt.slices)?,
                rows: 0,
                scored: 0,
                several: false,
                unscored: false,
                stops: stops::Stops::default(),
                wide: wide::Wide::default(),
                head: Mutex::new(None),
                leaves: Vec::new(),
                failed: false,
            },
            left,
            host,
        ))
    }

    /// Fail every seat for good and wait for the card.
    pub(super) fn fence(&mut self) {
        self.failed = true;
        let _ = self.settle();
    }

    /// Wait for everything that the card has of this stage.
    pub(super) fn settle(&mut self) -> Result<(), EngineError> {
        // the card is waited for whatever the first two answer: memory is freed behind this
        let kept = self.ops.settle_kept();
        let joined = self.ops.join_kept();
        self.card().synchronize()?;
        kept.and(joined)
    }

    /// The first position of the seat that no pass has run.
    #[must_use]
    pub fn position(&self, seat: usize) -> usize {
        self.standing.get(seat).map_or(0, |seat| seat.position)
    }

    /// The room that the rows of a pass share.
    pub(super) const fn room(&self) -> AnswerRoom {
        self.sparse.room()
    }

    /// The most rows of a prompt that run as one block.
    #[must_use]
    pub fn block_rows(&self) -> usize {
        self.ops.weights.prompt().rows
    }

    /// The tokens that no later pick answers.
    pub fn suppress(&mut self, tokens: &[u32]) -> Result<(), EngineError> {
        let picks = self.ops.picks.as_mut();
        picks
            .ok_or("this Nano stage has no head")?
            .suppress(tokens)?;
        self.hush_head(tokens)
    }
}

/// The memory of the seats.
impl NanoSession {
    pub(crate) fn seats(&self) -> &NanoSeats {
        &self.seats
    }

    /// The maps behind the seats' memory, for the one who gives them memory from now on.
    pub(super) fn take_maps(&mut self) -> SeatMaps {
        std::mem::take(&mut self.maps)
    }

    /// Give the seat the record `page`, zeroed where another seat has `used` it. The zeros are queued behind every pass that
    /// the card has, so a record may go from one seat to another while a pass of the first still reads it.
    pub(crate) fn hold(&mut self, seat: usize, page: usize, used: bool) -> Result<(), EngineError> {
        if self.failed {
            return Err(invalid());
        }
        *self.standing.get_mut(seat).ok_or_else(invalid)? = Standing::default();
        self.guarded(|session| session.seats.hold(seat, page, used))
    }

    /// Give the record of the seat back, and with it where it stands. No pass of the seat may be queued behind this.
    pub fn give_back(&mut self, seat: usize) {
        if self.ops.join_kept().is_err() {
            self.fence();
        }
        self.leave_pass(seat);
        self.seats.give_back(seat);
        if let Some(standing) = self.standing.get_mut(seat) {
            *standing = Standing::default();
        }
    }

    /// Name the cache blocks of the seat, in the order of its positions. A pass needs every block up to its last row.
    pub fn place_seat(&mut self, seat: usize, blocks: &[u32]) -> Result<(), EngineError> {
        self.sparse.place_seat(seat, blocks, &mut self.uploads)?;
        match self.head.get_mut().map_err(error)? {
            Some(head) => head.place_seat(seat, blocks),
            None => Ok(()),
        }
    }

    /// Start the seat again at position zero.
    pub fn reset(&mut self, seat: usize) -> Result<(), EngineError> {
        if self.failed || !self.seats.holds(seat) {
            return Err(invalid());
        }
        self.leave_pass(seat);
        self.standing[seat] = Standing::default();
        self.guarded(|session| session.seats.clear(seat))
    }

    /// The seat's state behind its last pass that stays.
    pub(super) fn state(&mut self, seat: usize) -> Result<DeviceView<'_>, EngineError> {
        self.ops.join_kept()?;
        self.seats.state(seat)
    }

    /// Let the seat stand at `position`, on the state that is written into this next.
    pub(super) fn state_at(
        &mut self,
        seat: usize,
        position: usize,
    ) -> Result<DeviceView<'_>, EngineError> {
        self.leave_pass(seat);
        self.seats.give_shadow(seat);
        *self.standing.get_mut(seat).ok_or_else(invalid)? = Standing {
            position,
            kept: None,
        };
        self.state(seat)
    }

    /// Let the next passes of the seat walk its record in `copy`, which [`Self::adopt`] makes its own and
    /// [`Self::give_shadow`] forgets.
    ///
    /// # Errors
    /// A copy that another seat walks, or a seat that walks one.
    pub fn shadow(&mut self, seat: usize, copy: usize) -> Result<(), EngineError> {
        self.guarded(|session| session.seats.shadow(seat, copy))?;
        let standing = self.standing.get_mut(seat).ok_or_else(invalid)?;
        standing.kept = Some(standing.position);
        Ok(())
    }

    /// The state that a pass kept in `copy`.
    pub(super) fn kept(&self, copy: usize) -> Result<DeviceView<'_>, EngineError> {
        self.seats.kept(copy)
    }

    /// Let the seat stand on the walked copy, behind its last pass.
    pub fn adopt(&mut self, seat: usize) -> Result<(), EngineError> {
        self.standing.get_mut(seat).ok_or_else(invalid)?.kept = None;
        self.guarded(|session| session.seats.adopt(seat))
    }

    /// Forget the walked copy. The seat stands again where it did before.
    pub fn give_shadow(&mut self, seat: usize) {
        self.leave_pass(seat);
        self.seats.give_shadow(seat);
        if let Some(standing) = self.standing.get_mut(seat)
            && let Some(kept) = standing.kept.take()
        {
            standing.position = kept;
        }
    }

    /// Run what a failure ends every seat of, behind the rows that seats keep.
    fn guarded<T>(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<T, EngineError>,
    ) -> Result<T, EngineError> {
        self.beside_kept(|session| {
            session.ops.join_kept()?;
            run(session)
        })
    }

    /// [`Self::guarded`] for the prediction head, which has no state of a seat to wait for.
    fn beside_kept<T>(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<T, EngineError>,
    ) -> Result<T, EngineError> {
        run(self).inspect_err(|_| self.fence())
    }
}

/// The answers of the last pass.
impl NanoSession {
    /// What the last pass leaves on the card, which stands until the next one is queued.
    pub(super) fn pass_end(&self) -> Result<PassEnd, EngineError> {
        if self.failed || self.rows == 0 {
            return Err("no Nano pass that ended".into());
        }
        let answers = match self.scored {
            0 => None,
            rows => Some(self.ops.picks()?.answers(self.several, rows)?),
        };
        let [picks, scores] = match answers {
            Some([picks, scores]) => [Some(picks), (!self.unscored).then_some(scores)],
            None => [None, None],
        };
        let faults = self.sparse.faults(self.rows)?;
        Ok(PassEnd {
            picks,
            scores,
            faults,
        })
    }
}

/// The passes.
impl NanoSession {
    pub(super) fn card(&self) -> &Arc<Card> {
        self.ops.weights.buffers[0].card()
    }

    pub(super) fn layers(&self) -> Range<usize> {
        self.ops.weights.layers()
    }

    /// The streams of a pass, which the next one overwrites, row after row.
    pub(super) fn streams(&self, pass: NanoTurn) -> Result<DeviceBuffer, EngineError> {
        self.ops.pass_streams(pass)
    }

    /// The bytes of them.
    pub(super) fn stream_bytes(&self, pass: NanoTurn) -> usize {
        self.ops.stream_bytes(pass)
    }

    /// Whether every seat of a pass stands where it may take these rows next, without any effect.
    #[must_use]
    pub fn accepts(&self, runs: &[SeatRows<'_>]) -> bool {
        let run = |run: &SeatRows<'_>| {
            let Some(seat) = self.standing.get(run.seat) else {
                return false;
            };
            let end = seat.position + run.tokens.len();
            !run.tokens.is_empty()
                && end <= self.capacity
                && self.seats.holds(run.seat)
                && self.sparse.placed(run.seat) >= end
                && run.tokens.iter().all(|token| token.admits())
        };
        let apart = |(i, run): (usize, &SeatRows<'_>)| {
            runs[..i].iter().all(|before| before.seat != run.seat)
        };
        !self.failed
            && !runs.is_empty()
            && runs.iter().all(run)
            && runs.iter().enumerate().all(apart)
    }

    /// How a decode pass over so many rows runs. A row alone has a road of its own, for the same bits.
    pub(super) const fn decode_pass(rows: usize) -> NanoTurn {
        match rows {
            1 => NanoTurn::Row,
            _ => NanoTurn::Rows(rows),
        }
    }

    /// Queue one pass of decode rows, of which [`Self::pass_end`] has the `answers`. A row has the bits of a pass of its own,
    /// whatever the others are.
    ///
    /// # Errors
    /// Rows that [`Self::accepts`] refuses, or more than a pass takes, before any effect. A later failure fails every seat.
    pub(super) fn step_pass(
        &mut self,
        runs: &[SeatRows<'_>],
        answers: Answers,
    ) -> Result<(), EngineError> {
        let rows = rows_of(runs);
        if !(1..=PromptShape::ROWS.rows).contains(&rows) || !self.accepts(runs) {
            return Err(invalid());
        }
        self.run(runs, |session| {
            session.decode(runs, Self::decode_pass(rows), answers, false)
        })
    }

    /// The most rows of a pass whose records alone have a shorter road than their scores.
    pub(super) fn short_rows(&self) -> usize {
        self.ops.short_rows()
    }

    /// The scores of the last pass, which left its records alone.
    pub(super) fn score_late(&mut self, rows: usize) -> Result<(), EngineError> {
        if !self.unscored || self.scored != rows || (!self.several && rows != 1) {
            return Err(invalid());
        }
        self.guarded(|session| {
            if session.several {
                session.ops.score_rows_late(NanoTurn::Rows(rows))?;
            } else {
                session.ops.score_row_late()?;
            }
            session.unscored = false;
            Ok(())
        })
    }

    /// Make the room for rows that may be taken back, which [`Self::try_pass`] needs, or give it back.
    pub(super) fn tries(&mut self, on: bool) -> Result<(), EngineError> {
        self.guarded(|session| {
            if on {
                return session.ops.open_unsure();
            }
            session.card().synchronize()?;
            session.passes[1] = [const { None }; PromptShape::ROWS.rows];
            session.ops.close_unsure();
            Ok(())
        })
    }

    /// [`Self::step_pass`] for rows that may be taken back. The states of the seats stay as they are until
    /// [`Self::keep_rows`] names the rows that are kept, and until then no other pass may have rows of these seats. The
    /// inputs of the pass lie from row `at` of the room on, where nobody else's may.
    ///
    /// # Errors
    /// As [`Self::step_pass`].
    pub(super) fn try_pass(
        &mut self,
        runs: &[SeatRows<'_>],
        at: usize,
        answers: Answers,
    ) -> Result<(), EngineError> {
        let rows = rows_of(runs);
        let fits = (1..=PromptShape::ROWS.rows).contains(&rows) && at + rows <= UNSURE_ROWS;
        if !fits || !self.accepts(runs) {
            return Err(invalid());
        }
        self.run(runs, |session| {
            session.ops.unsure_from(at, &mut session.uploads)?;
            session.decode(runs, NanoTurn::Rows(rows), answers, true)
        })
    }

    /// Let the seats of a pass of `rows` rows whose inputs lie from row `at` on stand behind the rows that they keep.
    pub(super) fn keep_rows(
        &mut self,
        (at, rows): (usize, usize),
        kept: &[KeptRows],
    ) -> Result<(), EngineError> {
        self.guarded(|session| {
            let some = kept.iter().filter(|run| run.kept > 0);
            let runs = some.map(|run| Ok((session.seats.record(run.seat)?, [run.first, run.kept])));
            let runs = runs.collect::<Result<Vec<_>, EngineError>>()?;
            if !runs.is_empty() {
                session.uploads.begin()?;
                session
                    .ops
                    .keep_rows((at, rows), &runs, &mut session.uploads)?;
            }
            for run in kept {
                let standing = session.standing.get_mut(run.seat).ok_or_else(invalid)?;
                standing.position = run.position;
            }
            Ok(())
        })
    }

    /// Queue a pass and let its seats stand behind it.
    fn run(
        &mut self,
        runs: &[SeatRows<'_>],
        pass: impl FnOnce(&mut Self) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.guarded(|session| {
            session.open(runs, RowOrder::Tiles, &[])?;
            pass(session)
        })?;
        for run in runs {
            self.standing[run.seat].position += run.tokens.len();
        }
        Ok(())
    }

    /// Tell the card which seats the next pass has and where they stand, and lower the words that the last one may have
    /// raised. The default stream lowers them: it waits for the stream that copies them to the host, and that of the uploads
    /// does not. The pass keeps the states of `inside` before the last rows of their runs.
    fn open(
        &mut self,
        runs: &[SeatRows<'_>],
        order: RowOrder,
        inside: &[StateKept],
    ) -> Result<(), EngineError> {
        let seats = runs.iter().map(|run| SeatRun {
            seat: run.seat,
            first: self.standing[run.seat].position,
            rows: run.tokens.len(),
        });
        let place = self.ops.products.lone_place();
        let inside: Vec<_> = inside.iter().map(|kept| (0, *kept)).collect();
        self.open_slices((&[seats.collect()], &inside), order, place)
    }

    /// [`Self::open`] for a pass whose rows go through a layer slice by slice, the first with its streams at `place`. Each kept
    /// state names its slice.
    fn open_slices(
        &mut self,
        (slices, inside): (&[Vec<SeatRun>], &[(usize, StateKept)]),
        order: RowOrder,
        place: usize,
    ) -> Result<(), EngineError> {
        self.scored = 0;
        self.uploads.begin()?;
        self.sparse.faults(self.rows.max(1))?.fill(0)?;
        self.rows = slices.iter().flatten().map(|run| run.rows).sum();
        let blocks = self.seats.places().blocks;
        self.sparse.open(slices, order, blocks, &mut self.uploads)?;
        self.put_leaves()?;
        for (slice, runs) in slices.iter().enumerate() {
            let records = runs
                .iter()
                .map(|run| Ok((self.seats.record(run.seat)?, run.rows)));
            let records = records.collect::<Result<Vec<_>, EngineError>>()?;
            let own = inside.iter().filter(|(at, _)| *at == slice);
            let cuts: Vec<_> = own.map(|(_, kept)| (kept.run, kept.rows)).collect();
            self.ops
                .seat_runs(slice, &records, &cuts, &mut self.uploads)?;
        }
        self.on_slice(0, place)
    }

    /// Let the next operators take the rows of a slice of the open pass, whose streams lie at `place` of the prompt's block.
    fn on_slice(&mut self, slice: usize, place: usize) -> Result<(), EngineError> {
        let rows = self.sparse.on_slice(slice)?;
        let raised = self.sparse.faults_of(rows)?;
        self.ops.products.on_slice(place, raised)?;
        self.ops.on_runs(slice);
        Ok(())
    }

    fn decode(
        &mut self,
        runs: &[SeatRows<'_>],
        pass: NanoTurn,
        answers: Answers,
        unsure: bool,
    ) -> Result<(), EngineError> {
        self.ops.set_unsure(unsure)?;
        let parts = match pass {
            NanoTurn::Rows(rows) => {
                let known = &mut self.passes[usize::from(unsure)][rows - 1];
                if known.is_none() {
                    let layers = self.ops.weights.layers();
                    *known = Some(RowPart::all(&mut self.ops, &self.sparse, &layers, pass)?);
                }
                known.as_ref().ok_or_else(invalid)?
            }
            _ => &self.parts,
        };
        let tokens: Vec<_> = runs.iter().flat_map(|run| run.tokens).copied().collect();
        self.ops.open(&tokens, pass, &mut self.uploads)?;
        for part in parts {
            part.run(&mut self.ops, &self.sparse)?;
            if let Some(id) = part.attention {
                let cache = self.seats.planes(id)?;
                self.sparse.attend(&mut self.ops, id, &cache, pass)?;
            }
        }
        self.ops.set_unsure(false)?;
        let stand = self.ops.close(pass, answers)?;
        if stand != Answers::Nothing {
            self.scored = tokens.len();
            self.several = pass != NanoTurn::Row;
            self.unscored = stand == Answers::Records;
        }
        Ok(())
    }

    /// Consume consecutive tokens of a seat's prompt. Only the last one leaves scores, when requested.
    ///
    /// # Errors
    /// Rows that [`Self::accepts`] refuses, before any effect. A later failure fails every seat.
    pub fn prompt_block(&mut self, rows: SeatRows<'_>, scores: bool) -> Result<(), EngineError> {
        if !self.accepts(&[rows]) {
            return Err(invalid());
        }
        let start = self.position(rows.seat);
        let end = start + rows.tokens.len();
        // Rows may select disjoint experts. A cached seat runs those that its
        // slots cannot hold together in turns, so no slot count cuts a block.
        let width = self.block_rows();
        let cuts = tenta_schedule::nemochonk::prompt_cuts(start..end, width).ok_or_else(invalid)?;
        for cut in cuts.flat_map(super::context::split_selection) {
            let tokens = &rows.tokens[cut.start - start..cut.end - start];
            let scored: &[usize] = if scores && cut.end == end { &[0] } else { &[] };
            if !self.walk_pass(&[SeatRows { tokens, ..rows }], (scored, &[]), None)? {
                return Err("a prompt pass without a budget stopped before its end".into());
            }
        }
        Ok(())
    }

    /// How the rows of one cut run. A row alone takes the decode road, unless the prompt has arithmetic of its own.
    pub(super) fn prompt_turn(&self, tokens: usize) -> NanoTurn {
        if tokens == 1 && !self.ops.weights.prompt().has_own_products() {
            NanoTurn::Row
        } else {
            NanoTurn::Block(tokens)
        }
    }

    /// How the rows of such a cut attend: a block whose products read codes has an order of its own. One that rounds its rows keeps
    /// the exact plan's.
    pub(super) fn prompt_order(&self, pass: NanoTurn) -> RowOrder {
        match (pass, self.ops.weights.prompt().codes) {
            (NanoTurn::Block(_), Some(_)) => RowOrder::Units,
            _ => RowOrder::Tiles,
        }
    }

    /// Queue one operator of the open prompt pass: a layer's mixer, or the feed-forward behind it. The mixer leaves its part
    /// of the states that are kept inside the pass, each of a seat and in a copy.
    fn prompt_operator(
        &mut self,
        own: ResidualSource,
        rows: usize,
        inside: &[(usize, usize)],
    ) -> Result<(), EngineError> {
        let (id, feeds) = own;
        if feeds {
            let feed = |ops: &mut NanoOperators| ops.queue_feed_forward_rows(id, rows);
            return self.ops.advance(own, feed);
        }
        let pass = NanoTurn::Block(rows);
        let (sparse, branch) = branches(id).ok_or_else(invalid)?;
        self.ops.advance(own, |ops| {
            if branch == 2 {
                ops.queue_router_rows(id, rows)?;
            }
            if sparse {
                self.sparse.attend(ops, id, &self.seats.planes(id)?, pass)?;
                ops.output(id, pass)
            } else {
                let seats = &self.seats;
                let keep = |&(seat, copy): &(usize, usize)| seats.keep(seat, copy, Some(id));
                ops.queue_recurrent_rows(id, pass, || inside.iter().try_for_each(keep))
            }
        })
    }

    /// End the open prompt pass behind its last layer.
    fn close_slice(&mut self, runs: &[SeatRows<'_>], scored: &[usize]) -> Result<(), EngineError> {
        let ends = runs.iter().scan(0, |end, run| {
            *end += run.tokens.len();
            Some(*end - 1)
        });
        let ends: Vec<_> = ends.collect();
        let ends: Vec<_> = scored.iter().map(|&run| ends[run]).collect();
        self.ops.close_rows(&ends)?;
        if self.ops.weights.part.last() {
            self.scored = ends.len();
            self.several = ends.len() > 1;
            self.unscored = false;
        }
        Ok(())
    }
}
