// =============================================================================
// File: nano/drafting.rs
// Description: The seats of a Nano pair that draft with the model's own prediction head: which rows leave their readouts for it, what they have not told it yet, the verifies of its drafts, and the tokens it proposes.
// Example: let drafts = pair.draft(seat, last, 3)?; pair.verify(&[(seat, position, &tokens)], &mut answers)?; pair.commit(&[(seat, 2)])?;
// =============================================================================

//! **The head stores a prompt's rows as the target runs it**, so a prompt leaves the readout of its last row alone, which
//! stands before the seat's next token. What the seat writes behind it is read with its next draft.
//!
//! What the host keeps of a seat for the head, and which seats a draft carries, is the shared crate's
//! ([`tenta_pool_runtime::head_drafts`]). A readout is a place in host memory here, which both cards reach. It is another
//! row's once nobody names it, so rows that were refused give theirs back by being forgotten.
//!
//! **Where every seat asks for one token, the next draft is made behind the verify that is on the cards**
//! ([`NanoResidentPair::ahead_of`]): the head goes on from the rows the target keeps while the host still answers the clients.
//!
//! A pair without a head keeps nothing: no seat leaves a readout, and a verify is as many steps.

use super::{NanoChunk, NanoResidentPair, lost, put};
use crate::kernels::nemochonk::{
    BLOCK_POSITIONS, DRAFTS, FEW_ROWS, HEAD_ROWS, HEAD_SEATS, HeadRun, LeftRows, MOST_STEP_SEATS,
    NANO, NemochonkTarget, ROWS_AHEAD, Readout, Readouts, StepAnswer, StepAsk, StepAsked,
    StepToken, UNSURE_ROWS,
};
use crate::kernels::qwen::JudgedProposal;
use crate::kernels::schedule::RowAnswer;
use crate::memory::MemoryBuffer;
use crate::plugin::error::{AmdPluginRefusal, AmdPluginResult};
use crate::submit::NativeContext;
use std::collections::{BTreeMap, VecDeque};
use std::io;
use std::time::{Duration, Instant};
use tenta_device::plugin::repr::SampledPickRepr;
use tenta_execution_artifact::NanoMtpHead;
use tenta_pool_runtime::head_drafts::{
    CatchingUp, DraftedBehind, HeadAsk, HeadDraft, HeadPart, HeadSeat, HeadTokens, RideBehind,
    drafted_beside, rides_behind,
};

/// The rows of a seat in a pass that has not ended.
struct Noted {
    seat: usize,
    first: usize,
    tokens: Vec<StepToken>,
    /// Where the last of them leave their readouts, or none.
    places: Option<Readouts>,
}

impl Noted {
    fn left(&self) -> Option<LeftRows> {
        self.places.as_ref().map(Readouts::left)
    }
}

/// What a chunk of a prompt reads beside its first token, and where its last row goes.
#[derive(Default)]
pub(super) struct ChunkPlaces {
    pub(super) left: Option<LeftRows>,
    pub(super) before: Option<Readout>,
}

/// What the pair keeps for the head.
#[derive(Default)]
pub(super) struct Drafting {
    /// Empty without a head.
    seats: Vec<HeadSeat<Readout>>,
    /// The chunks of the prompt call that is open, or that stopped behind a layer.
    call: Vec<Noted>,
    /// The steps queued and not completed.
    flights: VecDeque<Vec<Noted>>,
    /// The first position of each run that waits for its commit.
    unsure: BTreeMap<usize, usize>,
    /// Whether the last verify had more rows than there is room for. Nobody drafts then before the seats have stepped, or the same
    /// verify would come again.
    full: bool,
    /// The drafts made behind the last verify, each with the tokens of the rows it read, until the host asks for the next ones.
    ahead: Vec<(RideBehind, Vec<u32>)>,
    /// Tests: how many of them answered.
    #[cfg(test)]
    pub(super) answered_ahead: usize,
    /// The rows the head has read in passes of their own since the seats' last pass.
    catching_up: CatchingUp,
}

/// How many of `depth` tokens each of `seats` seats may draft where `rows` rows have room to wait for their commit: the last
/// token of every seat has a row too.
pub(super) const fn depth_beside(rows: usize, seats: usize, depth: usize) -> usize {
    let most = match rows.checked_div(seats) {
        Some(own) => own.saturating_sub(1),
        None => 0,
    };
    if depth < most { depth } else { most }
}

const _: () = assert!(
    depth_beside(FEW_ROWS, 2, DRAFTS) == DRAFTS
        && depth_beside(FEW_ROWS, 4, DRAFTS) == 3
        && depth_beside(UNSURE_ROWS, MOST_STEP_SEATS, DRAFTS) == 3
);

/// The token the target picked behind a row, where the row's answer says it.
fn pick_of(answer: &StepAnswer) -> Option<u32> {
    match answer {
        StepAnswer::Greedy(pick) => pick.chosen(),
        StepAnswer::Sampled(pick) => {
            Some(pick.token).filter(|&token| token != SampledPickRepr::NONE_TOKEN)
        }
        StepAnswer::Judged(pick) => Some(pick.token),
        StepAnswer::Row(_) | StepAnswer::NoNumber => None,
    }
}

/// The tokens of the rows the head reads behind a run whose rows had `tokens` and picked `picks`: those that the target keeps,
/// and its own last pick. None where a row met no number.
fn rows_ahead(tokens: &[StepToken], picks: &[Option<u32>]) -> Option<Vec<u32>> {
    let proposed = tokens.iter().skip(1).zip(picks);
    let same = |(token, pick): &(&StepToken, &Option<u32>)| matches!((token, pick), (StepToken::Given(token), Some(pick)) if token == pick);
    let kept = 1 + proposed.take_while(same).count();
    picks.iter().take(kept).copied().collect()
}

/// A refusal of a step's tokens, as the verify and commit words name it.
fn of_verify(refusal: AmdPluginRefusal) -> AmdPluginRefusal {
    match refusal {
        AmdPluginRefusal::StepRefused(why) => AmdPluginRefusal::VerifyRefused(why),
        refusal => refusal,
    }
}

impl Drafting {
    /// The next rows of a seat, and the places where the last of them leave what the head reads.
    fn noted(
        &mut self,
        target: &NemochonkTarget,
        (seat, first): (usize, usize),
        tokens: Vec<StepToken>,
        prompt: bool,
    ) -> Noted {
        let rows = tokens.len();
        self.catching_up = CatchingUp::default();
        let places = self.seats.get_mut(seat).and_then(|own| {
            if own.is_let_go() {
                return None;
            }
            // The head reads a prompt's rows on the cards.
            let wanted = if prompt { 1 } else { rows };
            let places = target.readouts(wanted, 0);
            let places = places.filter(|places| places.rows() == wanted);
            if places.is_none() {
                own.clear();
            }
            places
        });
        Noted {
            seat,
            first,
            tokens,
            places,
        }
    }

    /// The seat holds the rows of a pass that has ended, and `pick` stands behind the last of them.
    fn saw(&mut self, rows: Noted, pick: Option<u32>) {
        let (Some(own), Some(places)) = (self.seats.get_mut(rows.seat), rows.places) else {
            return;
        };
        let end = rows.first + rows.tokens.len();
        let from = rows.tokens.len() - places.rows();
        let read = rows.tokens.into_iter().zip(rows.first..).skip(from);
        for ((token, position), readout) in read.zip(places.each()) {
            let StepToken::Given(token) = token else {
                // The row before it met a value that is no number.
                return own.clear();
            };
            own.saw(
                position,
                token,
                readout,
                pick.filter(|_| position + 1 == end),
            );
        }
    }

    /// Nothing of the seat is known any more.
    pub(super) fn forget(&mut self, seat: usize) {
        self.unsure.remove(&seat);
        self.ahead.retain(|(ride, _)| ride.seat != seat);
        self.call.retain(|rows| rows.seat != seat);
        for rows in self.flights.iter_mut().flatten() {
            if rows.seat == seat {
                rows.places = None;
            }
        }
        if let Some(own) = self.seats.get_mut(seat) {
            own.clear();
        }
    }

    /// The seat's request has ended: the next one may draft again.
    pub(super) fn begin(&mut self, seat: usize) {
        self.forget(seat);
        if let Some(own) = self.seats.get_mut(seat) {
            own.begin();
        }
    }

    /// The places of the rows of a step, each a seat's next one.
    pub(super) fn step(&mut self, target: &NemochonkTarget, rows: &mut [StepAsked]) -> PlacedStep {
        self.full = false;
        let noted = rows.iter_mut().map(|row| {
            let at = (row.seat, target.position(row.seat));
            let noted = self.noted(target, at, vec![row.token], false);
            row.left = noted.left();
            noted
        });
        PlacedStep(noted.collect())
    }

    /// The step has ended with these answers.
    pub(super) fn stepped(&mut self, PlacedStep(rows): PlacedStep, answers: &[StepAnswer]) {
        for (rows, answer) in rows.into_iter().zip(answers) {
            self.saw(rows, pick_of(answer));
        }
    }

    /// The step is queued behind the others.
    pub(super) fn queued(&mut self, PlacedStep(rows): PlacedStep) {
        self.flights.push_back(rows);
    }

    /// The oldest queued step has ended with these answers, whose picks the one behind it may have gone on from.
    pub(super) fn landed(&mut self, answers: &[StepAnswer]) {
        let Some(rows) = self.flights.pop_front() else {
            return;
        };
        self.stepped(PlacedStep(rows), answers);
        for token in self
            .flights
            .front_mut()
            .into_iter()
            .flatten()
            .flat_map(|rows| &mut rows.tokens)
        {
            if let StepToken::Picked(row) = *token
                && let Some(pick) = answers.get(row).and_then(pick_of)
            {
                *token = StepToken::Given(pick);
            }
        }
    }

    /// The places of a prompt call's chunks: those it had where it is the call that stopped.
    pub(super) fn opens_call(
        &mut self,
        target: &NemochonkTarget,
        chunks: &[NanoChunk<'_>],
    ) -> Vec<ChunkPlaces> {
        if self.seats.is_empty() {
            return chunks.iter().map(|_| ChunkPlaces::default()).collect();
        }
        let same = |(held, chunk): (&Noted, &NanoChunk<'_>)| {
            let given = chunk.tokens.iter().map(|&token| StepToken::Given(token));
            (held.seat, held.first as u64) == (chunk.seat, chunk.first)
                && held.tokens.iter().copied().eq(given)
        };
        if self.call.len() != chunks.len() || !self.call.iter().zip(chunks).all(same) {
            self.call.clear();
            for chunk in chunks {
                let tokens = chunk.tokens.iter().map(|&token| StepToken::Given(token));
                let noted = self.noted(
                    target,
                    (chunk.seat, chunk.first as usize),
                    tokens.collect(),
                    true,
                );
                self.call.push(noted);
            }
        }
        let places = self.call.iter().map(|rows| ChunkPlaces {
            left: rows.left(),
            before: { self.seats.get(rows.seat) }
                .and_then(|own| own.readout_before(rows.first))
                .cloned(),
        });
        places.collect()
    }

    /// The prompt call has ended. The host picks behind it.
    pub(super) fn ends_call(&mut self) {
        for rows in std::mem::take(&mut self.call) {
            let Some(own) = self.seats.get_mut(rows.seat) else {
                continue;
            };
            let last = rows.places.and_then(|places| places.each().pop());
            own.stored(rows.first + rows.tokens.len(), last);
        }
    }

    /// The prompt call will not go on, if the seat is one of its.
    pub(super) fn drop_call(&mut self, seat: usize) {
        if self.call.iter().any(|rows| rows.seat == seat) {
            self.call.clear();
        }
    }
}

/// The rows of a step with their places. Dropped, it gives them back.
pub(super) struct PlacedStep(Vec<Noted>);

/// The tokens one seat verifies behind its first positions.
pub(crate) type NanoRun<'a> = (usize, u64, &'a [u32]);

impl NanoResidentPair {
    /// The card a head's image has to lie on.
    pub(crate) fn drafting_card(&self) -> u32 {
        self.held.cards.last().map_or(0, NativeContext::gpu_id)
    }

    /// Refuses a head while a step is under way, a verify waits or a seat is away, whose pages have no rows for it, and one the
    /// pair has no room for.
    pub(crate) fn admit_head(&self) -> AmdPluginResult<()> {
        let away = self.parked_seats().0 > 0;
        if away || self.target.under_way() > 0 || !self.drafting.unsure.is_empty() {
            return Err(AmdPluginRefusal::DrafterSeatsHeld);
        }
        if !self.target.may_try() {
            return Err(AmdPluginRefusal::VerifyRefused(
                "NemoChonk Nano drafts where its plan names verify lanes, its steps read codes and both cards have room for \
                 a verify's rows"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// Puts the model's prediction head beside the target. The pair keeps its image, which lies on the last card.
    ///
    /// # Errors
    ///
    /// As [`NemochonkTarget::attach_head`], beside the image. The pair goes on without a head.
    pub(crate) fn attach_head(
        &mut self,
        head: &NanoMtpHead,
        image: MemoryBuffer,
    ) -> Result<(), (io::Error, MemoryBuffer)> {
        if let Err(error) = self.target.attach_head(head, image.va()) {
            return Err((error, image));
        }
        self.image = Some(image);
        let (seats, _) = self.target.shape();
        self.drafting = Drafting {
            seats: (0..seats).map(|_| HeadSeat::default()).collect(),
            ..Drafting::default()
        };
        Ok(())
    }

    /// Takes the head away and answers its image. No step is under way and no verify waits for its commit.
    pub(crate) fn detach_head(&mut self) -> Option<MemoryBuffer> {
        self.drafting = Drafting::default();
        self.target.detach_head();
        self.image.take()
    }

    /// Whether the pair drafts.
    pub(crate) fn has_head(&self) -> bool {
        self.target.has_head()
    }

    /// The host's gate let the seat's request go: its rows leave nothing for the head until the next request.
    pub(crate) fn let_go_drafting(&mut self, seat: usize) {
        self.drafting.forget(seat);
        if let Some(own) = self.drafting.seats.get_mut(seat) {
            own.let_go();
        }
    }

    /// Has the head read all of a seat that leaves the cards at `positions`. The answer is the readout of its last row, where the
    /// seat drafts.
    pub(super) fn leaves(&mut self, seat: usize, positions: usize) -> io::Result<Option<Readout>> {
        self.store_owed(seat)
            .map_err(|refusal| io::Error::other(refusal.to_string()))?;
        let own = self.drafting.seats.get(seat);
        Ok(own.and_then(|own| own.readout_before(positions)).cloned())
    }

    /// A seat is back at `positions`, with the head's rows of them and the `readout` that [`Self::leaves`] answered.
    pub(super) fn comes_back(&mut self, seat: usize, positions: usize, readout: Option<Readout>) {
        self.drafting.begin(seat);
        if let Some(own) = self.drafting.seats.get_mut(seat) {
            own.stored(positions, readout);
        }
    }

    /// The seat's request has ended: the next one may draft again.
    pub(crate) fn begin_drafting(&mut self, seat: usize) {
        self.drafting.begin(seat);
    }

    /// Runs tokens that seats may not keep, and answers every row as asked. No seat moves before [`Self::commit`].
    ///
    /// # Errors
    ///
    /// A run its seat cannot take, or no room beside the runs that wait: refused with no effect. A card's failure ends the
    /// engine.
    pub(crate) fn verify(
        &mut self,
        runs: &[NanoRun<'_>],
        answers: &mut [RowAnswer<'_>],
    ) -> AmdPluginResult<Duration> {
        let counts = runs
            .iter()
            .map(|(_, _, tokens)| tokens.len())
            .collect::<Vec<_>>();
        if counts.iter().sum::<usize>() != answers.len() {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a verify of another count of answers than rows",
            ));
        }
        for &(seat, first, tokens) in runs {
            self.admit(seat, first, tokens).map_err(of_verify)?;
            if first != self.position(seat) {
                return Err(AmdPluginRefusal::VerifyRefused(format!(
                    "seat {seat} holds {} positions and a verify must start there, not at {first}",
                    self.position(seat)
                )));
            }
        }
        if !self.target.may_try() {
            return Err(super::nano_refused("room for the rows of a verify"));
        }
        self.lend()?;
        let whole = answers
            .iter()
            .filter(|row| matches!(row, RowAnswer::Row(_)));
        let several = counts.iter().filter(|rows| **rows > 1).count();
        match self.target.tries_past(&counts, whole.count()) {
            Some(0) => {}
            _ if !self.drafting.unsure.is_empty() => {
                let why = "NemoChonk Nano: the rows of other verifies wait for their commits";
                return Err(AmdPluginRefusal::VerifyRoomHeld(why.to_owned()));
            }
            // Cut by that many runs it has room, and the caller offers it so. None fits where a draft had the memory and a seat
            // took it since.
            short => {
                let runs = short.map_or(several, |runs| runs.min(several));
                self.drafting.full = runs == several;
                let bytes = self.target.tries_owed();
                return Err(AmdPluginRefusal::VerifyRowsShort { runs, bytes });
            }
        }
        let began = Instant::now();
        let mut placed = Vec::with_capacity(runs.len());
        let mut rows = Vec::with_capacity(answers.len());
        let mut asks = answers.iter().map(|answer| match answer {
            RowAnswer::Row(_) => StepAsk::Row,
            RowAnswer::Pick(_) => StepAsk::Greedy,
            RowAnswer::Sampled(params, _) => StepAsk::Sampled(*params),
            // A row with no proposal the definition would judge is drawn plainly.
            RowAnswer::Speculative(params, proposal, _) => {
                let judge = proposal
                    .as_ref()
                    .and_then(|proposal| JudgedProposal::of(proposal, params, NANO.vocabulary));
                judge.map_or(StepAsk::Sampled(*params), |judge| {
                    StepAsk::Judged(*params, judge)
                })
            }
        });
        for &(seat, first, tokens) in runs {
            let given = tokens
                .iter()
                .map(|&token| StepToken::Given(token))
                .collect();
            let noted = self
                .drafting
                .noted(&self.target, (seat, first as usize), given, false);
            let asked = noted.tokens.iter().zip(asks.by_ref()).enumerate();
            rows.extend(asked.map(|(at, (&token, ask))| StepAsked {
                seat,
                token,
                ask,
                left: noted.left().map(|left| left.part(at..at + 1)),
            }));
            placed.push(noted);
        }
        let rides = self.ahead_of(runs, &placed);
        let ahead = rides.iter().map(|ride| ride.seat).collect::<Vec<_>>();
        let ran = self.target.verify(&rows, &ahead);
        let ran = ran.map_err(|error| of_verify(self.refusal(&error)))?;
        let mut picks = Vec::with_capacity(ran.len());
        for (into, answer) in answers.iter_mut().zip(ran) {
            picks.push(pick_of(&answer));
            put(into, answer)?;
        }
        let mut picks = picks.into_iter();
        for (rows, count) in placed.into_iter().zip(counts) {
            self.drafting.unsure.insert(rows.seat, rows.first);
            let picks = picks.by_ref().take(count).collect::<Vec<_>>();
            let ride = rides.iter().find(|ride| ride.seat == rows.seat);
            if let Some(&ride) = ride
                && let Some(read) = rows_ahead(&rows.tokens, &picks)
            {
                self.drafting.ahead.push((ride, read));
            }
            let (Some(own), Some(places)) = (self.drafting.seats.get_mut(rows.seat), rows.places)
            else {
                continue;
            };
            for ((token, readout), pick) in rows.tokens.into_iter().zip(places.each()).zip(picks) {
                if let StepToken::Given(token) = token {
                    own.verified(token, readout, pick);
                }
            }
        }
        Ok(began.elapsed())
    }

    /// The drafts to make behind the `runs` of a verify that is about to go out, a token each: those of the seats that ask for
    /// one, whose rows leave readouts and which have a block for the row the head reads behind the last of them.
    fn ahead_of(&mut self, runs: &[NanoRun<'_>], placed: &[Noted]) -> Vec<RideBehind> {
        self.drafting.ahead.clear();
        let mut own = Vec::with_capacity(runs.len());
        for (&(seat, first, tokens), noted) in runs.iter().zip(placed) {
            let behind = first as usize + tokens.len();
            if noted.places.is_some() && self.within_blocks(seat, behind, 1) == 1 {
                own.push((seat, first as usize, tokens));
            } else if let Some(head) = self.drafting.seats.get_mut(seat) {
                head.forget_behind();
            }
        }
        rides_behind(&mut self.drafting.seats, &own, ROWS_AHEAD, 1)
    }

    /// Tells the seats what the head drafted behind their last verify.
    fn told_ahead(&mut self) -> AmdPluginResult<()> {
        let rides = std::mem::take(&mut self.drafting.ahead);
        if rides.is_empty() {
            return Ok(());
        }
        let told = self.target.drafted_ahead();
        let mut told = told.map_err(|error| lost(&error))?;
        for (ride, rows) in rides {
            let own = told.iter().position(|(seat, _)| *seat == ride.seat);
            if let (Some(at), Some(head)) = (own, self.drafting.seats.get_mut(ride.seat)) {
                head.drafted_behind(DraftedBehind {
                    taken: ride.taken,
                    rows,
                    wants: ride.wants,
                    tokens: told.swap_remove(at).1,
                });
            }
        }
        Ok(())
    }

    /// Moves each seat behind the first rows of its verify, as many as are named.
    ///
    /// # Errors
    ///
    /// A seat without a verify, or more rows than its own: refused with no effect. A card's failure ends the engine.
    pub(crate) fn commit(&mut self, kept: &[(usize, usize)]) -> AmdPluginResult<()> {
        self.target
            .keep(kept)
            .map_err(|error| of_verify(self.refusal(&error)))?;
        for &(seat, rows) in kept {
            let first = self.drafting.unsure.remove(&seat);
            if let (Some(first), Some(own)) = (first, self.drafting.seats.get_mut(seat)) {
                own.commit(first, rows);
            }
        }
        Ok(())
    }

    /// Has the seats' budget lend the rows of a verify more memory than their own, where it is idle.
    fn lend(&mut self) -> AmdPluginResult<()> {
        let lent = self.target.lend();
        lent.map(drop).map_err(|error| self.refusal(&error))
    }

    /// How many of `depth` tokens a seat may draft, so that the rows of all seats that draft have room together.
    fn depth(&mut self, depth: usize) -> AmdPluginResult<usize> {
        if self.drafting.full {
            return Ok(0);
        }
        self.lend()?;
        let seats = self.drafting.seats.iter().enumerate();
        let drafting = seats.filter(|(seat, own)| {
            own.can_draft(self.target.position(*seat)) || self.drafting.unsure.contains_key(seat)
        });
        Ok(depth_beside(
            self.target.tries_rows(),
            drafting.count(),
            depth,
        ))
    }

    /// The position behind which the head can draft for a seat, or none.
    fn drafts_behind(&self, seat: usize) -> Option<usize> {
        let held = self.target.position(seat);
        let own = self.drafting.seats.get(seat)?;
        (own.can_draft(held) && !self.drafting.unsure.contains_key(&seat)).then_some(held)
    }

    /// Has the head read what it owes of a seat, before other rows come behind them or a handle holds them.
    pub(super) fn store_owed(&mut self, seat: usize) -> AmdPluginResult<()> {
        loop {
            let own = self.drafting.seats.get_mut(seat);
            let Some(rows) = own.and_then(|own| own.owes(0, HEAD_ROWS)) else {
                return Ok(());
            };
            let count = rows.len();
            let part = HeadPart {
                seat,
                rows,
                wants: 0,
            };
            if let Err(refusal) = self.head_tokens(&[part]) {
                self.drafting.seats[seat].clear();
                return Err(refusal);
            }
            self.drafting.seats[seat].has_read(count);
        }
    }

    /// The longest draft of a seat behind `position`: its rows lie in the blocks the seat has.
    fn within_blocks(&self, seat: usize, position: usize, depth: usize) -> usize {
        let room = self.target.held_blocks(seat) * BLOCK_POSITIONS;
        depth.min(room.saturating_sub(position))
    }

    /// Up to `depth` tokens that the head proposes for the seat behind `token`, and in the same call for the other seats that
    /// have been drafting and whose next token their last pass picked, which are answered when those seats ask. Nothing for a
    /// seat whose last rows the head cannot know.
    ///
    /// # Errors
    ///
    /// A card's failure, which ends the engine, or a draft the target does not take: the head then knows nothing of its seats.
    pub(crate) fn draft(
        &mut self,
        seat: usize,
        token: u32,
        depth: usize,
    ) -> AmdPluginResult<Vec<u32>> {
        let Some(position) = self.drafts_behind(seat) else {
            return Ok(Vec::new());
        };
        // Where the rows of a verify have no room, a round without drafts is the faster one.
        let depth = self.depth(depth.min(DRAFTS))?;
        let depth = self.within_blocks(seat, position, depth);
        if depth == 0 {
            return Ok(Vec::new());
        }
        self.told_ahead()?;
        if let Some(kept) = self.drafting.seats[seat].asks(position, token, depth) {
            return Ok(kept);
        }
        // Rows from before the draft, which passes of their own read, as many as [`CatchingUp`] has for a round.
        while self.drafting.catching_up.takes(HEAD_ROWS)
            && let Some(rows) = self.drafting.seats[seat].owes(DRAFTS, HEAD_ROWS)
        {
            let count = rows.len();
            let part = HeadPart {
                seat,
                rows,
                wants: 0,
            };
            if let Err(refusal) = self.head_tokens(&[part]) {
                self.drafting.seats[seat].clear();
                return Err(refusal);
            }
            self.drafting.seats[seat].has_read(count);
            self.drafting.catching_up.took(count);
        }
        if self.drafting.seats[seat].is_behind(DRAFTS) {
            return Ok(Vec::new());
        }
        let able = (0..self.drafting.seats.len()).map(|seat| self.drafts_behind(seat));
        let able = able.collect::<Vec<_>>();
        let mut asks = vec![HeadAsk {
            seat,
            position,
            token,
            depth,
        }];
        asks.extend(drafted_beside(
            &mut self.drafting.seats,
            seat,
            &able,
            HEAD_ROWS,
        ));
        for ask in &mut asks {
            ask.depth = self.within_blocks(ask.seat, ask.position, ask.depth);
        }
        asks.retain(|ask| ask.depth > 0);
        asks.truncate(HEAD_SEATS);
        let begun = HeadDraft::begin(&mut self.drafting.seats, asks);
        let Some((mut draft, parts)) = begun else {
            return Ok(Vec::new());
        };
        #[cfg(test)]
        let asked = parts.len();
        let parts = draft.answered_behind(&mut self.drafting.seats, parts);
        #[cfg(test)]
        {
            self.drafting.answered_ahead += asked - parts.len();
        }
        if parts.is_empty() {
            return Ok(draft.end(&mut self.drafting.seats));
        }
        match self.head_tokens(&parts) {
            Ok(answers) => {
                draft.told(&mut self.drafting.seats, answers);
                Ok(draft.end(&mut self.drafting.seats))
            }
            Err(refusal) => {
                draft.failed(&mut self.drafting.seats);
                Err(refusal)
            }
        }
    }

    /// The tokens behind the last row of each part, as many as it wants.
    fn head_tokens(&mut self, parts: &[HeadPart<Readout>]) -> AmdPluginResult<Vec<HeadTokens>> {
        let runs = parts.iter().map(|part| {
            let rows = part.rows.iter();
            let rows = rows.map(|row| (row.position, row.token, row.before.as_ref()));
            HeadRun {
                seat: part.seat,
                rows: rows.collect(),
                wants: part.wants,
                ends: true,
            }
        });
        let runs = runs.collect::<Vec<_>>();
        let drafted = self.target.draft(&runs);
        drafted.map_err(|error| {
            if self.target.failed() {
                lost(&error)
            } else {
                AmdPluginRefusal::DraftPassFailed(error.to_string())
            }
        })
    }
}
