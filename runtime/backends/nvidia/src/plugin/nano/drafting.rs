// =============================================================================
// File: nano/drafting.rs
// Description: The seats of a Nano span that draft with the model's own prediction head: which rows of a pass leave their
//              readouts for it, what the seats have not told it yet, and the tokens it proposes behind a seat's last.
// Example: engine.leaves(seat, position, 1, false); engine.sees_round(&rows, &picks); let drafts = engine.drafts(seat, last, 3, &held)?;
// =============================================================================

//! What the host keeps of a seat for the head, and which seats a draft carries, is the shared crate's
//! ([`tenta_pool_runtime::head_drafts`]). A readout is a place on the last card here, and it stays there.
//!
//! **On one card and on a span by layers the head has a row for every position of a seat**, in the seat's own blocks. It reads a
//! prompt as the target's passes end, so of a prompt chunk only the last readout stays here. The rows of decode rounds wait
//! until the seat drafts. Positions that it has not read, those of a request that was let go among them, are made zeros before
//! a row comes behind them or a page takes the seat away: the block may still hold the rows of another request.
//!
//! On a tensor group a seat keeps readouts while it has one of the head's rings, which it takes with the first row of its prompt
//! and gives back with its request, or when the host's gate lets it go.

use super::{CudaNanoEngine, EngineError, MixedRun, rows_named, rows_of};
use crate::nano_arena::{HEAD_ROWS, HeadInput, Readout, RowToken, SpanRow, SpanRun, SpanToken};
use std::collections::BTreeMap;
use tenta_device::plugin::repr::{GreedyPickRepr, SampledPickRepr, SamplingParamsRepr};
use tenta_pool_runtime::head_drafts::{
    CatchingUp, HeadAsk, HeadDraft, HeadPart, HeadRow, HeadSeat, HeadToken, READ_ROWS,
    drafted_beside, make_room,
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

/// **How many seats a draft may carry with so many `free` places**: a pass leaves a readout for each while the ones that it
/// reads still have theirs. The rows that the seats have not told the head take the places in a crowd, and a draft that finds
/// none left is an empty one: a pass without a place would end the server for everybody.
const fn asks_within(free: usize) -> usize {
    free / 2
}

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

/// A prompt chunk that the head reads with its passes.
struct Chunk {
    seat: usize,
    /// The position behind its last row, and the place of that row's readout, where one was free.
    end: usize,
    last: Option<Readout>,
    /// The record of the call that says what the target picked behind that row.
    pick: Option<usize>,
}

/// What an engine keeps for the head.
#[derive(Default)]
pub(super) struct NanoDrafting {
    seats: Vec<HeadSeat<Readout>>,
    /// The positions of each seat that have a row of the head or zeros, where it has one for each.
    headed: Vec<usize>,
    /// What the head may still read of new prompts before the target's next pass.
    catching_up: CatchingUp,
    /// The places that the next pass writes to, by seat, until its rows are noted.
    taken: BTreeMap<usize, Vec<Readout>>,
    /// The chunks of the prompt call that is open.
    call: Vec<Noted>,
    /// Those of a call that the head reads with its passes.
    chunks: Vec<Chunk>,
    /// The rounds on the cards, and the one submitted last.
    flights: [Vec<Noted>; FLIGHTS],
    last: usize,
    /// The first position of each run that waits for its commit.
    unsure: BTreeMap<usize, usize>,
    /// The seat of each kept row of the last pass that ended, and which row of the seat's run it is.
    kept: BTreeMap<usize, (usize, usize)>,
}

/// The token that a sampled record drew.
fn drawn_of(record: [u32; 4]) -> Option<u32> {
    Some(record[0]).filter(|token| *token != SampledPickRepr::NONE_TOKEN)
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
            headed: vec![0; seats],
            ..Self::default()
        }
    }

    /// A round of the model has ended, or went to the cards.
    fn counts_round(&mut self) {
        self.seats.iter_mut().for_each(HeadSeat::round_ended);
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
        self.kept
            .extend(rows.pick.map(|kept| (kept, (rows.seat, 0))));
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

    /// A verify of these runs has ended with these records.
    fn saw_runs(&mut self, runs: &[SpanRun<'_>], records: &[[u32; 4]]) {
        self.counts_round();
        self.kept.clear();
        let mut row = 0;
        for run in runs {
            let places = self.taken.remove(&run.seat).unwrap_or_default();
            for (at, (token, readout)) in run.tokens.iter().zip(places).enumerate() {
                let pick = records.get(row + at).copied().and_then(pick_of);
                self.seats[run.seat].verified(*token, readout, pick);
                self.kept.insert(row + at, (run.seat, at));
            }
            row += run.tokens.len();
            self.unsure.insert(run.seat, run.position);
        }
    }

    /// The host drew from kept rows of the last pass, and its seats go on from the draws.
    fn drew(&mut self, draws: impl Iterator<Item = (usize, Option<u32>)>) {
        for (kept, pick) in draws {
            if let Some(&(seat, row)) = self.kept.get(&kept) {
                self.seats[seat].drew(row, pick);
            }
        }
    }

    /// Nothing of the seat is known any more.
    fn forget(&mut self, seat: usize) {
        self.kept.retain(|_, own| own.0 != seat);
        self.taken.remove(&seat);
        self.unsure.remove(&seat);
        self.call.retain(|rows| rows.seat != seat);
        self.chunks.retain(|chunk| chunk.seat != seat);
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
            if first == 0 {
                self.starts_at(seat, 0);
            }
            let own = self.drafting.get_mut();
            // a request may begin behind a cached prefix, and one that found every ring taken has the next that comes back:
            // the head has read none of the seat's rows then, so it reads no row that the ring held for another
            self.span.joins_head(seat, &mut own.seats[seat]);
        }
        if !self.feeds(seat) {
            return;
        }
        let own = self.drafting.get_mut();
        own.catching_up = CatchingUp::default();
        if prompt {
            own.seats[seat].runs_prompt();
        }
        let wanted = own.seats[seat].reads(prompt, &(first..first + rows), READ_ROWS);
        let spare = if prompt { SPARE } else { 0 };
        while self.span.free_readouts() < wanted + spare && make_room(&mut own.seats) {}
        let mut places = self.span.readouts(wanted, spare);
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
        own.counts_round();
        own.kept.clear();
        for rows in own.round(rows) {
            own.saw(rows, &self.picks);
        }
    }

    /// The round went to the cards from `slot`.
    pub(super) fn sees_flight(&mut self, rows: &[SpanRow], slot: usize) {
        let own = self.drafting.get_mut();
        own.counts_round();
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
    ///
    /// # Errors
    /// The failure of the last stage.
    pub(super) fn opens_call(
        &mut self,
        chunks: &[MixedRun<'_>],
        scored: &[usize],
    ) -> Result<(), EngineError> {
        let own = self.drafting.get_mut();
        own.call.clear();
        own.chunks.clear();
        if self.span.heads_every_row() {
            return self.reads_call(chunks, scored);
        }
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
        Ok(())
    }

    /// The head reads every row of the chunks of a call that opens.
    fn reads_call(&mut self, chunks: &[MixedRun<'_>], scored: &[usize]) -> Result<(), EngineError> {
        if !self.span.has_head() {
            return Ok(());
        }
        self.drafting.get_mut().catching_up = CatchingUp::default();
        for (index, chunk) in chunks.iter().enumerate() {
            let (seat, first) = (chunk.slot as usize, chunk.first as usize);
            if first == 0 {
                self.starts_at(seat, 0);
            }
            self.fills_head(seat, first)?;
            let last = self.span.readouts(1, 0).pop();
            let own = self.drafting.get_mut();
            let before = own.seats[seat].readout_before(first).cloned();
            self.span.reads_next(seat, before);
            self.span.leave(seat, last.iter().cloned().collect());
            own.chunks.push(Chunk {
                seat,
                end: first + chunk.tokens.len(),
                last,
                pick: scored.iter().position(|own| *own == index),
            });
        }
        Ok(())
    }

    /// Make zeros of the positions in front of `to` that the head has not read, where it has a row for each.
    ///
    /// # Errors
    /// The failure of the last stage.
    pub(super) fn fills_head(&self, seat: usize, to: usize) -> Result<(), EngineError> {
        if !self.span.has_head() || !self.span.heads_every_row() {
            return Ok(());
        }
        let mut own = self.drafting.borrow_mut();
        let headed = own.headed.get_mut(seat).ok_or("a draft of no seat")?;
        if *headed < to {
            self.span.clear_head(seat, *headed..to)?;
            *headed = to;
        }
        Ok(())
    }

    /// The seat stands at `position` on rows that its blocks have, those of the head among them, and nothing else of it is
    /// known.
    pub(super) fn starts_at(&mut self, seat: usize, position: usize) {
        let own = self.drafting.get_mut();
        own.forget(seat);
        if let Some(headed) = own.headed.get_mut(seat) {
            *headed = position;
        }
    }

    /// The prompt call has ended.
    pub(super) fn sees_call(&mut self) {
        let own = self.drafting.get_mut();
        own.kept.clear();
        for rows in std::mem::take(&mut own.call) {
            own.saw(rows, &self.picks);
        }
        for chunk in std::mem::take(&mut own.chunks) {
            let (seat, end) = (chunk.seat, chunk.end);
            own.kept.extend(chunk.pick.map(|kept| (kept, (seat, 0))));
            own.headed[seat] = end;
            own.seats[seat].stored(end, chunk.last);
            let pick = chunk.pick.and_then(|own| pick_of(*self.picks.get(own)?));
            own.seats[seat].drew(0, pick);
        }
    }

    /// A verify of these runs has ended, and its picks are here.
    pub(super) fn sees_runs(&mut self, runs: &[SpanRun<'_>]) {
        self.drafting.get_mut().saw_runs(runs, &self.picks);
    }

    /// The host drew these records from these kept rows of the last pass.
    pub(super) fn sees_draws(&mut self, rows: &[(u32, SamplingParamsRepr)], records: &[[u32; 4]]) {
        let draws = rows.iter().zip(records);
        let draws = draws.map(|(&(kept, _), record)| (kept as usize, drawn_of(*record)));
        self.drafting.get_mut().drew(draws);
    }

    /// The draft that waits for the seat behind `token`, made beside another seat's. It is taken: the next ask runs one.
    #[cfg(test)]
    pub(crate) fn waits_beside(
        &mut self,
        seat: usize,
        position: usize,
        token: u32,
        depth: usize,
    ) -> Option<Vec<u32>> {
        self.drafting.get_mut().seats[seat].asks(position, token, depth)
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

    /// The seat's prompt ends at `end`, so the rows before its last [`READ_ROWS`] leave no readout.
    pub(super) fn notes_prompt_end(&mut self, seat: usize, end: Option<usize>) {
        if let Some(seat) = self.drafting.get_mut().seats.get_mut(seat) {
            seat.note_prompt_end(end);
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

    /// The positions behind the first `held` of the seat that have their blocks: a row of the head needs one, as a row of the
    /// check does.
    fn placed_behind(&self, seat: usize, held: usize) -> usize {
        self.span.placed(seat).saturating_sub(held)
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
        let depth = depth.min(self.placed_behind(seat, position));
        if depth == 0 || !self.drafts_behind(seat, position) {
            return Ok(Vec::new());
        }
        if let Some(kept) = self.drafting.get_mut().seats[seat].asks(position, token, depth) {
            return Ok(kept);
        }
        // rows from before the draft, which passes of their own read, as many as [`CatchingUp`] has for a round
        while self.drafting.get_mut().catching_up.takes(HEAD_ROWS)
            && let Some(rows) = self.drafting.get_mut().seats[seat].owes(most, HEAD_ROWS)
        {
            let count = rows.len();
            let part = HeadPart {
                seat,
                rows,
                wants: 0,
            };
            self.head_pass(&[part])?;
            let own = self.drafting.get_mut();
            own.seats[seat].has_read(count);
            own.catching_up.took(count);
        }
        if self.drafting.get_mut().seats[seat].is_behind(most) {
            return Ok(Vec::new());
        }
        let able: Vec<_> = held
            .iter()
            .enumerate()
            .map(|(seat, &held)| {
                let able = self.placed_behind(seat, held) >= most;
                (able && self.drafts_behind(seat, held)).then_some(held)
            })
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
        asks.truncate(asks_within(self.span.free_readouts()));
        let drafted = if asks.is_empty() {
            Ok(Vec::new())
        } else {
            self.run_drafts(&mut seats, asks)
        };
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

    /// One pass of the head over the rows of some seats, each at its position, or on a tensor group behind the `taken` rows of
    /// each that its ring has. Answers the best token behind the last row of each, with that row's readout, where the parts ask.
    fn head_answers<'a>(
        &mut self,
        parts: &'a [HeadPart<Readout>],
        taken: Vec<usize>,
    ) -> Result<Vec<Option<HeadToken<Readout>>>, EngineError> {
        let mut runs = Vec::with_capacity(parts.len());
        for (part, taken) in parts.iter().zip(taken) {
            let row = |row: &'a HeadRow<Readout>| (row.token, row.before.as_ref());
            let rows: Vec<HeadInput<'a>> = part.rows.iter().map(row).collect();
            let at = if self.span.heads_every_row() {
                let first = part.rows.first().ok_or("a pass of no Nano head row")?;
                self.fills_head(part.seat, first.position)?;
                // the rows of a draft behind the first are no rows of the seat
                let end = first.position + part.rows.len();
                let end = end.min(self.span.position(part.seat) + 1);
                let headed = &mut self.drafting.get_mut().headed[part.seat];
                *headed = end.max(*headed);
                first.position
            } else {
                taken
            };
            runs.push((part.seat, at, rows));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nano_arena::Drafts;

    /// **A draft that has no place for its readouts carries fewer seats, and none at last.** Every number of free places
    /// is tried with the drafts of the shared crate, which keep a pass's readouts until the next one has read them.
    ///
    /// **Mutation caught:** `asks_within` answering `free`, or a draft that is not cut at all: the second pass of a draft of
    /// as many seats as there are places has none, which ended the server.
    #[test]
    fn a_draft_is_cut_to_the_places_that_are_free() {
        const SEATS: usize = 8;
        for free in 0..3 * SEATS {
            let places = Drafts::new(1, free + SEATS, SEATS);
            let mut seats: Vec<_> = (0..SEATS).map(|_| HeadSeat::default()).collect();
            for seat in &mut seats {
                let own = places.readouts(1, 0).pop();
                seat.saw(0, 5, own.expect("a place a seat"), None);
            }
            assert_eq!(places.free(), free);
            let ask = |seat| HeadAsk {
                seat,
                position: 1,
                token: 6,
                depth: 5,
            };
            let mut asks: Vec<_> = (0..SEATS).map(ask).collect();
            asks.truncate(asks_within(places.free()));
            assert_eq!(asks.len(), SEATS.min(free / 2));
            let Some((mut draft, mut parts)) =
                HeadDraft::begin(&mut seats, asks).filter(|(_, parts)| !parts.is_empty())
            else {
                continue;
            };
            while !parts.is_empty() {
                let left = places.readouts(parts.len(), 0);
                assert_eq!(left.len(), parts.len(), "{free} free places");
                let answers = left.into_iter().map(|readout| {
                    Some(HeadToken {
                        token: 7,
                        readout,
                        share: None,
                    })
                });
                parts = draft.next(&mut seats, answers.collect());
            }
            assert_eq!(draft.end(&mut seats).len(), 5);
        }
    }

    /// Beside another seat's draft a sampled seat is drafted for behind the token that was drawn, not behind the greedy pick.
    #[test]
    fn a_draw_names_the_token_that_its_seat_goes_on_from() {
        const POSITIONS: usize = 3;
        let greedy = |token: u32| [token, 1, 1.0f32.to_bits(), 0];
        let drawn = |token: u32| drawn_of([token, 1, 0, 0]);
        let mut own = NanoDrafting::new(3);
        let mut held = [POSITIONS; 3];
        let beside = |own: &mut NanoDrafting, held: &[usize; 3]| {
            let held: Vec<_> = held.iter().copied().map(Some).collect();
            let asks = drafted_beside(&mut own.seats, 0, &held, HEAD_ROWS);
            asks.iter()
                .map(|ask| (ask.seat, ask.token))
                .collect::<Vec<_>>()
        };
        for seat in 0..3 {
            own.seats[seat].saw(POSITIONS - 1, 5, Readout::nowhere(), None);
            own.seats[seat].asks(0, 5, 3);
            own.taken.insert(seat, vec![Readout::nowhere()]);
        }
        // a round of seat 2, then seat 1, of which seat 1 draws
        let rows = [2, 1].map(|seat| SpanRow {
            seat,
            position: POSITIONS,
            token: SpanToken::Id(6),
        });
        for noted in own.round(&rows) {
            own.saw(noted, &[greedy(70), greedy(80)]);
        }
        held[1..].fill(POSITIONS + 1);
        own.drew([(1, drawn(81))].into_iter());
        assert_eq!(beside(&mut own, &held), [(1, 81), (2, 70)]);

        // a verify of both, whose seats keep one row and two
        for seat in [1, 2] {
            own.seats[seat].asks(0, 5, 3);
            own.taken.insert(seat, vec![Readout::nowhere(); 3]);
        }
        let run = |seat| SpanRun {
            seat,
            position: POSITIONS + 1,
            tokens: &[7, 8, 9],
        };
        let records: Vec<_> = (90..96).map(greedy).collect();
        own.saw_runs(&[run(1), run(2)], &records);
        own.drew((0..6).map(|kept| (kept, drawn(60 + kept as u32))));
        for (seat, kept) in [(1, 1), (2, 2)] {
            own.seats[seat].commit(POSITIONS + 1, kept);
            held[seat] += kept;
        }
        assert_eq!(beside(&mut own, &held), [(1, 60), (2, 64)]);
        assert_eq!(drawn(SampledPickRepr::NONE_TOKEN), None);
    }
}
