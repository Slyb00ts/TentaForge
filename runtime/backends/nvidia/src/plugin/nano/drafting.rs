// =============================================================================
// File: nano/drafting.rs
// Description: The seats of a Nano span that draft with the model's own prediction head: which rows of a pass leave their
//              readouts for it, what the seats have not told it yet, and the tokens it proposes behind a seat's last.
// Example: engine.leaves(seat, position, 1, false); engine.sees_round(&rows, &picks); let drafts = engine.drafts(seat, last, 3, &held)?;
// =============================================================================

//! What the host keeps of a seat for the head, and which seats a draft carries, is the shared crate's
//! ([`tenta_pool_runtime::head_drafts`]). A readout is a place on the last card here, and it stays there.
//!
//! A seat keeps readouts while it has one of the head's rings, which it takes with the first row of its prompt and gives back
//! with its request, or when the host's gate lets it go.

use super::{CudaNanoEngine, EngineError, MixedRun, rows_named, rows_of};
use crate::nano_arena::{HEAD_ROWS, HeadInput, Readout, RowToken, SpanRow, SpanRun, SpanToken};
use std::collections::BTreeMap;
use tenta_device::plugin::repr::GreedyPickRepr;
use tenta_pool_runtime::head_drafts::{
    HeadAsk, HeadDraft, HeadPart, HeadRow, HeadSeat, HeadToken, READ_ROWS, drafted_beside,
};

/// **The most tokens of a draft on a card of `target`**. A verify's rows are the row a round begins with and these. A lone
/// client of one GB10 (sm_121a) or of a span of RTX 3090s (sm_86) drafts up to five, which their served cells measured
/// (`evidence/TF-P02-142/nano-head-depth-20261225.md`, `nano-head-certainty-20261225.md` beside it); every other target drafts
/// three.
pub(super) const fn drafts_on(target: Option<(u32, u32)>) -> usize {
    match target {
        Some((8, 6) | (12, 1)) => 5,
        _ => 3,
    }
}
/// The places that the rows of a prompt leave free, for the rows of decode rounds and verifies.
const SPARE: usize = 256;
/// The rounds that may be on the cards at once.
const FLIGHTS: usize = 2;

/// Rows whose pass has not ended, or has not been kept, with the places that their readouts are written to.
struct Noted {
    seat: usize,
    first: usize,
    /// None is a picture's row.
    tokens: Vec<Option<SpanToken>>,
    /// Those of the last rows.
    places: Vec<Readout>,
    /// The record of the pass that says what the target picked behind the last of them.
    pick: Option<usize>,
}

/// What an engine keeps for the head.
#[derive(Default)]
pub(super) struct NanoDrafting {
    seats: Vec<HeadSeat<Readout>>,
    /// The places that the next pass writes to, by seat, until its rows are noted.
    taken: BTreeMap<usize, Vec<Readout>>,
    /// The chunks of the prompt call that is open.
    call: Vec<Noted>,
    /// The rounds on the cards, and the one submitted last.
    flights: [Vec<Noted>; FLIGHTS],
    last: usize,
    /// The first position of each run that waits for its commit.
    unsure: BTreeMap<usize, usize>,
}

fn pick_of(record: [u32; 4]) -> Option<u32> {
    let [token, candidates, value, reserved] = record;
    let record = GreedyPickRepr {
        token,
        candidates,
        value,
        reserved,
    };
    record.chosen()
}

impl NanoDrafting {
    pub(super) fn new(seats: usize) -> Self {
        Self {
            seats: (0..seats).map(|_| HeadSeat::default()).collect(),
            ..Self::default()
        }
    }

    /// The rows of a round, where the head reads their seats.
    fn round(&mut self, rows: &[SpanRow]) -> Vec<Noted> {
        let noted = |(index, row): (usize, &SpanRow)| {
            Some(Noted {
                seat: row.seat,
                first: row.position,
                tokens: vec![Some(row.token)],
                places: self.taken.remove(&row.seat)?,
                pick: Some(index),
            })
        };
        rows.iter().enumerate().filter_map(noted).collect()
    }

    /// The seat holds the rows of a pass that ended with these records.
    fn saw(&mut self, rows: Noted, records: &[[u32; 4]]) {
        let pick = rows.pick.and_then(|own| pick_of(*records.get(own)?));
        let count = rows.tokens.len();
        let from = count - rows.places.len();
        let seat = &mut self.seats[rows.seat];
        let own = rows.tokens.into_iter().zip(rows.first..).skip(from);
        for ((token, position), readout) in own.zip(rows.places) {
            let token = match token {
                Some(SpanToken::Id(token)) => token,
                // the round before was given up, and nobody knows its picks
                Some(SpanToken::Picked(_)) => return seat.clear(),
                None => {
                    seat.saw_image(position, readout);
                    continue;
                }
            };
            let pick = pick.filter(|_| position + 1 == rows.first + count);
            seat.saw(position, token, readout, pick);
        }
    }

    /// Nothing of the seat is known any more.
    fn forget(&mut self, seat: usize) {
        self.taken.remove(&seat);
        self.unsure.remove(&seat);
        self.call.retain(|rows| rows.seat != seat);
        for flight in &mut self.flights {
            flight.retain(|rows| rows.seat != seat);
        }
        if let Some(seat) = self.seats.get_mut(seat) {
            seat.clear();
        }
    }
}

impl CudaNanoEngine {
    /// Whether the head reads the rows of the seat.
    fn feeds(&self, seat: usize) -> bool {
        let own = self.drafting.borrow();
        self.span.has_ring(seat) && own.seats.get(seat).is_some_and(|seat| !seat.is_let_go())
    }

    /// The seat's next pass runs these rows: let the last of them leave their readouts, as many as the head reads.
    pub(super) fn leaves(&mut self, seat: usize, first: usize, rows: usize, prompt: bool) {
        if self.span.has_head() {
            let own = self.drafting.get_mut();
            if first == 0 {
                own.forget(seat);
            }
            // a request may begin behind a cached prefix, and one that found every ring taken has the next that comes back:
            // the head has read none of the seat's rows then, so it reads no row that the ring held for another
            if !own.seats[seat].is_let_go()
                && !self.span.has_ring(seat)
                && self.span.take_ring(seat)
            {
                own.forget(seat);
            }
        }
        if !self.feeds(seat) {
            return;
        }
        let own = self.drafting.get_mut();
        let wanted = own.seats[seat].reads(prompt, &(first..first + rows), READ_ROWS);
        let mut places = self.span.readouts(wanted, if prompt { SPARE } else { 0 });
        if places.is_empty() && prompt {
            // the head can go on from one readout
            places = self.span.readouts(1, 0);
        }
        if places.is_empty() || !prompt && places.len() < rows {
            return own.forget(seat);
        }
        own.taken.insert(seat, places.clone());
        self.span.leave(seat, places);
    }

    /// A round of these rows has ended.
    pub(super) fn sees_round(&mut self, rows: &[SpanRow]) {
        let own = self.drafting.get_mut();
        for rows in own.round(rows) {
            own.saw(rows, &self.picks);
        }
    }

    /// The round went to the cards from `slot`.
    pub(super) fn sees_flight(&mut self, rows: &[SpanRow], slot: usize) {
        let own = self.drafting.get_mut();
        own.flights[slot] = own.round(rows);
        own.last = slot;
    }

    /// The round of `slot` has ended with these picks, which the round behind it may read.
    pub(super) fn sees_landing(&self, slot: usize, picks: &[[u32; 4]]) {
        let mut own = self.drafting.borrow_mut();
        for rows in std::mem::take(&mut own.flights[slot]) {
            own.saw(rows, picks);
        }
        if own.last == slot {
            return;
        }
        let last = own.last;
        let behind = own.flights[last].iter_mut();
        for token in behind.flat_map(|rows| &mut rows.tokens).flatten() {
            if let SpanToken::Picked(row) = token
                && let Some(pick) = picks.get(*row as usize).and_then(|own| pick_of(*own))
            {
                *token = SpanToken::Id(pick);
            }
        }
    }

    /// A prompt call of these chunks opens, whose passes answer the picks behind those that `scored` names.
    pub(super) fn opens_call(&mut self, chunks: &[MixedRun<'_>], scored: &[usize]) {
        self.drafting.get_mut().call.clear();
        let named = rows_named(&self.placed, rows_of(chunks)).map(|row| match row {
            RowToken::Id(token) => Some(SpanToken::Id(token)),
            RowToken::Word(_) | RowToken::Placed(_) => None,
        });
        let mut named = named.collect::<Vec<_>>().into_iter();
        for (index, chunk) in chunks.iter().enumerate() {
            let tokens = named.by_ref().take(chunk.tokens.len()).collect();
            let (seat, first) = (chunk.slot as usize, chunk.first as usize);
            self.leaves(seat, first, chunk.tokens.len(), true);
            let own = self.drafting.get_mut();
            if let Some(places) = own.taken.remove(&seat) {
                own.call.push(Noted {
                    seat,
                    first,
                    tokens,
                    places,
                    pick: scored.iter().position(|own| *own == index),
                });
            }
        }
    }

    /// The prompt call has ended.
    pub(super) fn sees_call(&mut self) {
        let own = self.drafting.get_mut();
        for rows in std::mem::take(&mut own.call) {
            own.saw(rows, &self.picks);
        }
    }

    /// A verify of these runs has ended, and its picks are here.
    pub(super) fn sees_runs(&mut self, runs: &[SpanRun<'_>]) {
        let own = self.drafting.get_mut();
        let mut picks = self.picks.iter();
        for &SpanRun {
            seat,
            position,
            tokens,
        } in runs
        {
            let picks: Vec<_> = picks.by_ref().take(tokens.len()).collect();
            let places = own.taken.remove(&seat).unwrap_or_default();
            for ((token, readout), pick) in tokens.iter().zip(places).zip(picks) {
                own.seats[seat].verified(*token, readout, pick_of(*pick));
            }
            own.unsure.insert(seat, position);
        }
    }

    /// The seats keep as many rows of their runs as each names.
    pub(super) fn sees_commit(&mut self, keeps: &[(usize, usize)]) {
        let own = self.drafting.get_mut();
        for &(seat, kept) in keeps {
            if let Some(first) = own.unsure.remove(&seat) {
                own.seats[seat].commit(first, kept);
            }
        }
    }

    pub(super) fn forgets_seat(&mut self, seat: usize) {
        self.drafting.get_mut().forget(seat);
    }

    /// The seat's request has ended, or the next begins: it may draft again.
    pub(super) fn begins_drafting(&mut self, seat: usize) {
        self.forgets_seat(seat);
        if let Some(seat) = self.drafting.get_mut().seats.get_mut(seat) {
            seat.begin();
        }
    }

    /// The host's gate let the request go: the head reads nothing more of it, and the ring is another seat's.
    pub(super) fn lets_go(&mut self, seat: usize) {
        self.forgets_seat(seat);
        if let Some(seat) = self.drafting.get_mut().seats.get_mut(seat) {
            seat.let_go();
        }
        self.span.give_ring(seat);
    }

    /// Whether the head can draft behind the last of the `held` positions of the seat.
    pub(super) fn drafts_behind(&self, seat: usize, held: usize) -> bool {
        let own = self.drafting.borrow();
        let can = |own: &HeadSeat<Readout>| own.can_draft(held);
        self.span.has_ring(seat)
            && !own.unsure.contains_key(&seat)
            && own.seats.get(seat).is_some_and(can)
    }

    /// The most tokens of a draft on this span's cards.
    pub(super) fn most_drafts(&self) -> usize {
        drafts_on(self.span.card(0).map(|card| card.info().compute_capability))
    }

    /// **Up to `depth` tokens that the head proposes for the seat behind `token`**, and in the same passes for the other seats
    /// that have been drafting and whose next token their last pass picked, which are answered when those seats ask. `held` are
    /// the positions of every seat.
    ///
    /// # Errors
    /// The failure of the last stage.
    pub(super) fn drafts(
        &mut self,
        seat: usize,
        token: u32,
        depth: usize,
        held: &[usize],
    ) -> Result<Vec<u32>, EngineError> {
        let most = self.most_drafts();
        let depth = depth.min(most);
        let Some(&position) = held.get(seat) else {
            return Err("a draft of no seat".into());
        };
        if depth == 0 || !self.drafts_behind(seat, position) {
            return Ok(Vec::new());
        }
        if let Some(kept) = self.drafting.get_mut().seats[seat].asks(position, token, depth) {
            return Ok(kept);
        }
        loop {
            let own = &mut self.drafting.get_mut().seats[seat];
            let Some(rows) = own.owes(most, HEAD_ROWS) else {
                break;
            };
            let count = rows.len();
            let part = HeadPart {
                seat,
                rows,
                wants: 0,
            };
            self.head_pass(&[part])?;
            self.drafting.get_mut().seats[seat].has_read(count);
        }
        let able: Vec<_> = held
            .iter()
            .enumerate()
            .map(|(seat, &held)| self.drafts_behind(seat, held).then_some(held))
            .collect();
        let mut asks = vec![HeadAsk {
            seat,
            position,
            token,
            depth,
        }];
        // the seats leave the engine while their draft runs, and are back before anything else asks for them
        let mut seats = std::mem::take(&mut self.drafting.get_mut().seats);
        asks.extend(drafted_beside(&mut seats, seat, &able, HEAD_ROWS));
        let drafted = self.run_drafts(&mut seats, asks);
        self.drafting.get_mut().seats = seats;
        drafted
    }

    fn run_drafts(
        &mut self,
        seats: &mut [HeadSeat<Readout>],
        asks: Vec<HeadAsk>,
    ) -> Result<Vec<u32>, EngineError> {
        let begun = HeadDraft::begin(seats, asks);
        let (mut draft, mut parts) = begun.ok_or("a draft behind a row that left no readout")?;
        while !parts.is_empty() {
            let taken = parts
                .iter()
                .map(|part| seats[part.seat].written())
                .collect();
            match self.head_answers(&parts, taken) {
                Ok(answers) => parts = draft.next(seats, answers),
                Err(error) => {
                    draft.failed(seats);
                    return Err(error);
                }
            }
        }
        Ok(draft.end(seats))
    }

    fn head_pass(&mut self, parts: &[HeadPart<Readout>]) -> Result<(), EngineError> {
        let own = self.drafting.borrow();
        let taken = parts.iter().map(|part| own.seats[part.seat].written());
        let taken = taken.collect();
        drop(own);
        self.head_answers(parts, taken).map(|_| ())
    }

    /// One pass of the head over the rows of some seats, behind the `taken` rows of each that its ring has. Answers the best
    /// token behind the last row of each, with that row's readout, where the parts ask.
    fn head_answers<'a>(
        &mut self,
        parts: &'a [HeadPart<Readout>],
        taken: Vec<usize>,
    ) -> Result<Vec<Option<HeadToken<Readout>>>, EngineError> {
        let mut runs = Vec::with_capacity(parts.len());
        for (part, taken) in parts.iter().zip(taken) {
            let row = |row: &'a HeadRow<Readout>| (row.token, row.before.as_ref());
            let rows: Vec<HeadInput<'a>> = part.rows.iter().map(row).collect();
            runs.push((part.seat, taken, rows));
        }
        let asks = parts.iter().any(|part| part.wants > 0);
        let answers = self.span.run_head(&runs, asks)?;
        let answers = answers.into_iter().map(|(pick, readout)| {
            pick_of(pick.record).map(|token| HeadToken {
                token,
                readout,
                share: pick.share,
            })
        });
        Ok(answers.collect())
    }
}
