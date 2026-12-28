// =============================================================================
// File: nano/joined.rs
// Description: The loan by which a long prompt that nobody decodes beside is written four blocks at a time: taken from the pool
//              when a run begins, given back when it ends or somebody else needs the room.
// Example: engine.takes_joined(seat, &positions, end)?; engine.set_prompt_run(true); engine.step_from(..)?;
// =============================================================================

//! **A run is the consecutive chunks of one prompt in one word** (ABI group 48). Where the pool can lend the buffers of
//! [`joined_buffers`] its blocks are walked side by side ([`super::on_device::JoinedRows`]), and the run stops at a layer's end once its
//! budget is spent (ABI 93). It stands in the loan alone, so passes of other seats run between two of its stretches. Its seat does
//! not move before the last one: until then a run given up has cost nothing but its time.
//!
//! The loan is a record of the pool's budget like a seat's state, taken behind every check of the call. A run drops no prefix, page
//! or seat to get it; where the pool is large beside it, a long prompt that opens asks the host for its oldest prefixes first, or a
//! cache once full would leave no prompt a loan again ([`gives_prefixes_for`]). A promise or a record that lacks the room gets the
//! loan back at once, for no stretch runs between two words; the prompt it was taken from starts those blocks again one at a time
//! and borrows no more.

use std::ops::Range;
use std::time::{Duration, Instant};

use tenta_schedule::nemochonk::SNAPSHOT_GRID;

use crate::device::{MetalBuffer, MetalDevice};
use crate::nano_price::{
    JOINED, PROMPT_ROWS, RECURRENT_BLOCKS, joined_buffers, joined_record_bytes,
};
use crate::platform::PassAnswers;
use crate::refusal::{AppleRefusal, AppleResult};
use crate::seats::RecordRoom;

use super::on_device::{JoinedRows, LAST, Stretch, streams_of};
use super::{
    Answers, Awaited, Call, CutPass, LentExtents, NanoEngine, Part, Passes, Standing, Way, cuts,
    is_short, take_record,
};

/// The least of a pool, in loans, whose cached prefixes give way to one: a sixteenth of what they may fill.
const LOANS_IN_A_POOL: u64 = 16;

/// The least the host promises behind a prompt: the prefill's padding, which is the grid of its snapshots (`promise_for`). A longer
/// answer adds at most a quantum, which counts as rows of the prompt here: it may lack so many of its second block.
const BEHIND_A_PROMPT: usize = SNAPSHOT_GRID as usize;

/// Whether a request of `positions`, of which its seat holds `held` of an attached prefix, has two whole blocks to write.
const fn writes_two_blocks(positions: usize, held: usize) -> bool {
    positions.saturating_sub(held) >= 2 * PROMPT_ROWS + BEHIND_A_PROMPT
}

/// Whether a pool of `reach` bytes gives cached prefixes back for a loan of `bytes`.
const fn gives_prefixes_for(reach: u64, bytes: u64) -> bool {
    reach >= bytes.saturating_mul(LOANS_IN_A_POOL)
}

/// What the last layer of a run is taken to last before one was timed.
pub(super) const CLOSING: Duration = Duration::from_millis(80);

/// **The buffers a run borrowed**, and the run where one stands in them.
pub(super) struct RunLoan {
    pub(super) seat: usize,
    /// Where the prompt ends that took it.
    end: usize,
    bytes: u64,
    state: Vec<[MetalBuffer; 2]>,
    room: Vec<MetalBuffer>,
    run: Option<CutPass>,
}

impl NanoEngine {
    /// The parts of a run of `rows` from `first` on, where so many are walked side by side.
    fn joined_parts(first: usize, rows: usize) -> Option<Vec<Part>> {
        let cuts = cuts(first, first + rows, PROMPT_ROWS).into_iter();
        let parts = cuts.map(|positions| Part { call: 0, positions });
        let parts = parts.collect::<Vec<_>>();
        (2..=JOINED).contains(&parts.len()).then_some(parts)
    }

    /// **Whether the rows at `positions` of `seat`'s prompt, which ends at `end`, are written side by side**, where the pool has the
    /// room. A pool with no account of its bytes lends none: nothing would charge it.
    fn joins(&self, seat: usize, positions: &Range<usize>, end: usize) -> bool {
        let Some(own) = self.seats.get(seat) else {
            return false;
        };
        let first = positions.start;
        let stands = own.standing == Standing::Whole || first == 0;
        let others = |loan: &RunLoan| loan.seat != seat && loan.run.is_some();
        self.prompts_on_units()
            && self.pool.account().is_some()
            && Self::joined_parts(first, positions.len()).is_some()
            && own.gave_back != Some(end)
            && stands
            && own.waiting.rows == 0
            && own.waiting.pending.is_none()
            && self.pool.held(seat) == first
            && !self.loan.as_ref().is_some_and(others)
    }

    /// **Such rows are taken as one call that may stop**, and nothing moves for the answer: the loan is taken behind the call's
    /// other checks, right before its first layer runs.
    ///
    /// # Errors
    ///
    /// A refusal where they are not, or the pool lacks the room: the host then writes them a block at a time by the word that a
    /// block is written with, where it stops beside a decoder and goes on from its layer.
    pub(crate) fn takes_joined(
        &self,
        seat: usize,
        positions: &Range<usize>,
        end: usize,
    ) -> AppleResult<()> {
        let bytes = joined_record_bytes(self.page);
        let lends = self.loan.is_some() || self.pool.record_room(bytes) == RecordRoom::Now;
        if lends && self.joins(seat, positions, end) {
            return Ok(());
        }
        Err(AppleRefusal::NotComputed(
            "these blocks side by side".to_owned(),
        ))
    }

    /// The loan for `seat`'s prompt that ends at `end`: the one that is out, or a new one.
    fn borrow(&mut self, device: &MetalDevice, seat: usize, end: usize) -> AppleResult<RunLoan> {
        if let Some(mut loan) = self.loan.take() {
            (loan.seat, loan.end) = (seat, end);
            return Ok(loan);
        }
        let bytes = joined_record_bytes(self.page);
        let mut made = take_record(&mut self.pool, device, bytes, &joined_buffers())?.into_iter();
        let state = made.by_ref().take(2 * RECURRENT_BLOCKS).collect::<Vec<_>>();
        let mut state = state.into_iter();
        let mut pairs = Vec::with_capacity(RECURRENT_BLOCKS);
        while let (Some(matrix), Some(history)) = (state.next(), state.next()) {
            pairs.push([matrix, history]);
        }
        Ok(RunLoan {
            seat,
            end,
            bytes,
            state: pairs,
            room: made.collect(),
            run: None,
        })
    }

    /// Whether `call` is written side by side ([`Self::joins`]).
    pub(super) fn is_joined(&self, call: &Call<'_>) -> bool {
        let end = call.prompt_end;
        self.run_asked
            && end.is_some_and(|end| self.joins(call.seat, &(call.first..call.end()), end))
    }

    /// The bytes a loan gives back.
    pub(super) fn loan_bytes(&self) -> u64 {
        self.loan.as_ref().map_or(0, |own| own.bytes)
    }

    /// **Whether a request of `positions` for `seat` finds no room for a loan where cached prefixes give way to one**: behind what
    /// it attached it has two blocks to write, none is out, and the prefixes alone hold twice the room, so no idle seat goes for it.
    pub(super) fn lacks_a_loan(&self, seat: usize, positions: usize) -> bool {
        let bytes = joined_record_bytes(self.page);
        let own = self.lacking(seat, positions) as u64 * self.extents.charged();
        self.loan.is_none()
            && self.prompts_on_units()
            && writes_two_blocks(positions, self.pool.held(seat))
            && self.prefix_bytes() >= 2 * bytes
            && self
                .pool
                .account()
                .is_some_and(|account| gives_prefixes_for(account.reach(), bytes))
            && self.account_room().is_some_and(|room| room < own + bytes)
    }

    /// **What cached prefixes hold that the host can give**: the extents no seat holds, and the pages but for one of each seat that
    /// stands on a prefix, whose handle stays.
    fn prefix_bytes(&self) -> u64 {
        let attached =
            (0..self.seats.len()).filter(|&seat| self.extents.shared_positions(seat) > 0);
        let theirs = attached.count() as u64 * self.snapshot_record_bytes().unwrap_or(0);
        self.extents.held_by_handles() as u64 * self.extents.charged()
            + self.handle_pages.saturating_sub(theirs)
    }

    /// The extents a loan's room is.
    pub(super) fn loan_extents(&self) -> usize {
        let extents = joined_record_bytes(self.page).div_ceil(self.extents.charged());
        usize::try_from(extents).unwrap_or(0)
    }

    /// Gives the loan back, and a run that stands in it up, and answers whether there was one.
    pub(super) fn end_loan(&mut self) -> AppleResult<bool> {
        let Some(loan) = self.loan.take() else {
            return Ok(false);
        };
        let bytes = loan.bytes;
        drop(loan);
        self.pool.release_record(bytes).map(|()| true)
    }

    /// **[`Self::end_loan`] for somebody who lacks the room.** The prompt it was taken from borrows no more.
    pub(super) fn call_the_loan_in(&mut self) -> AppleResult<bool> {
        let Some(own) = &self.loan else {
            return Ok(false);
        };
        let (seat, end, bytes) = (own.seat, own.end, own.bytes);
        let at = own.run.as_ref().map(|run| run.next);
        self.seats[seat].gave_back = Some(end);
        self.loans_called_in += 1;
        eprintln!(
            "tenta nano_loan called_in={} seat={seat} bytes={bytes} at_layer={}",
            self.loans_called_in,
            at.map_or_else(|| "none".to_owned(), |at| at.to_string())
        );
        self.end_loan()
    }

    /// **Runs the blocks of `call` side by side until `until`**, from where they stand.
    ///
    /// # Errors
    ///
    /// [`AppleRefusal::PromptPassCut`] where the run stopped at a layer's end, or was given up because a value was not finite or the
    /// room was gone: the seat then takes its blocks one at a time. A refusal of the device.
    pub(super) fn step_joined(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        call: &Call<'_>,
        until: Instant,
    ) -> AppleResult<PassAnswers> {
        let parts = Self::joined_parts(call.first, call.starts.tokens.len());
        let (Some(parts), Some(end)) = (parts, call.prompt_end) else {
            return Err(AppleRefusal::OutOfRange);
        };
        let stood = self.loan.as_ref().and_then(|loan| loan.run.as_ref());
        if !stood.is_some_and(|run| run.is_of(std::slice::from_ref(call))) {
            // its page goes before the loan: the room both need is the page's
            self.ready_kept(device, call)?;
            if self.seats[call.seat].gave_back == Some(end) {
                return Err(AppleRefusal::PromptPassCut);
            }
        }
        let mut loan = match self.borrow(device, call.seat, end) {
            Err(refusal) if is_short(&refusal) => {
                self.seats[call.seat].gave_back = Some(end);
                return Err(AppleRefusal::PromptPassCut);
            }
            loan => loan?,
        };
        let ran = self.stretch_joined(device, arena, (call, &parts), &mut loan, until);
        let goes_on = end > call.end();
        let stands = matches!(ran, Ok(Ran::Stands));
        self.loan = Some(loan);
        if !stands && (!goes_on || !matches!(ran, Ok(Ran::Through(_)))) {
            self.end_loan()?;
        }
        match ran? {
            Ran::Through(answers) => Ok(answers),
            Ran::Stands => Err(AppleRefusal::PromptPassCut),
            Ran::GivenUp => {
                self.seats[call.seat].gave_back = Some(end);
                Err(AppleRefusal::PromptPassCut)
            }
        }
    }

    fn stretch_joined(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        (call, parts): (&Call<'_>, &[Part]),
        loan: &mut RunLoan,
        until: Instant,
    ) -> AppleResult<Ran> {
        let calls = std::slice::from_ref(call);
        let mut run = match loan.run.take().filter(|run| run.is_of(calls)) {
            Some(run) => run,
            None => match self.begin_joined(device, arena, call, parts, loan) {
                Ok(Some(run)) => run,
                Ok(None) => return Ok(Ran::GivenUp),
                Err(refusal) if is_short(&refusal) => return Ok(Ran::GivenUp),
                Err(refusal) => return Err(refusal),
            },
        };
        let began = run.next;
        if run.next < LAST {
            let spans = run.laid.iter().filter_map(|own| own.span);
            let spans = spans.collect::<Vec<_>>();
            let mut lent = LentExtents::default();
            let places = self.extents.lend(call.seat, &mut lent);
            let kept = self.seats[call.seat].kept.as_mut();
            let kept = kept.filter(|own| !own.written && call.prompt_end.is_some());
            let keeps = kept.and_then(|own| {
                let inside =
                    |part: &Part| part.positions.start < own.at && own.at <= part.positions.end;
                let part = parts.iter().position(inside)?;
                Some((part, own.at - parts[part].positions.start, &mut own.page))
            });
            let held = JoinedRows {
                spans: &spans,
                state: &mut loan.state,
                loan: &mut loan.room,
                extents: (&places, &mut lent.buffers),
                keeps,
            };
            let stretch = Stretch {
                from: run.next,
                until: Some(until),
            };
            let ran = match &mut self.passes {
                Passes::OnDevice(own) => {
                    own.run_joined(device, (&self.parts, arena), held, stretch)
                }
                Passes::Exact(_) => Err(AppleRefusal::OutOfRange),
            };
            self.extents.take_back(lent);
            let ran = ran?;
            if ran.lost {
                return Ok(Ran::GivenUp);
            }
            run.seconds += ran.seconds;
            run.next = ran.next;
        }
        // the last layer answers, so it runs for every block or not at all
        let fits = Instant::now() + self.closing <= until;
        if run.next < LAST || !(fits || began == LAST) {
            loan.run = Some(run);
            return Ok(Ran::Stands);
        }
        self.close_joined(device, arena, (call, parts), loan, run)
    }

    /// The rows of every block into its streams, and the seat's state into the loan's copy. `None` for a seat with no number.
    fn begin_joined(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        call: &Call<'_>,
        parts: &[Part],
        loan: &mut RunLoan,
    ) -> AppleResult<Option<CutPass>> {
        if !call.starts.whole() {
            return Err(AppleRefusal::OutOfRange);
        }
        let own = |cut: &CutPass| cut.calls.iter().any(|own| own.seat == call.seat);
        self.cut = self.cut.take().filter(|cut| !own(cut));
        self.admit_run(device, call.seat, call.first, call.starts.tokens)?;
        let mut laid = Vec::with_capacity(parts.len());
        for (at, part) in parts.iter().enumerate() {
            let calls = std::slice::from_ref(call);
            let part = std::slice::from_ref(part);
            let own = self.beside_streams(&mut loan.room[streams_of(at)], |engine| {
                engine.lay(arena, calls, part)
            })?;
            if own.iter().any(|own| own.span.is_none()) {
                return Ok(None);
            }
            laid.extend(own);
        }
        let state = self.seats[call.seat].state.as_flattened();
        for (to, from) in loan.state.as_flattened_mut().iter_mut().zip(state) {
            if call.first == 0 {
                to.as_bytes_mut().fill(0);
            } else {
                to.as_bytes_mut().copy_from_slice(from.as_bytes());
            }
        }
        Ok(Some(CutPass {
            calls: vec![Awaited::of(call)],
            laid,
            next: 0,
            seconds: 0.,
        }))
    }

    /// The last layer of every block, one behind another, and what the rows answer. The seat takes the state they wrote.
    fn close_joined(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        (call, parts): (&Call<'_>, &[Part]),
        loan: &mut RunLoan,
        mut run: CutPass,
    ) -> AppleResult<Ran> {
        let began = Instant::now();
        let calls = std::slice::from_ref(call);
        let mut answers = Answers::of(calls);
        if call.first == 0 {
            self.seats[call.seat].forget();
        }
        // a refusal from here on leaves what the head keeps of the seat's rows behind them
        self.seats[call.seat].standing = Standing::Broken;
        let stretch = Stretch {
            from: LAST,
            until: None,
        };
        let mut standing = Standing::Whole;
        for (at, part) in parts.iter().enumerate() {
            let part = std::slice::from_ref(part);
            let laid = &mut run.laid[at..=at];
            if standing == Standing::NoNumber {
                laid[0].span = None;
            }
            std::mem::swap(&mut self.walked[0], &mut loan.state);
            let ran = self.beside_streams(&mut loan.room[streams_of(at)], |engine| {
                engine.walk(device, arena, calls, part, laid, Way::Copied(stretch))
            });
            std::mem::swap(&mut self.walked[0], &mut loan.state);
            run.seconds += ran?.0;
            self.seats[call.seat].standing = standing;
            self.answer(calls, part, laid, &mut answers)?;
            standing = self.seats[call.seat].standing;
        }
        let own = &mut self.seats[call.seat];
        own.written = true;
        for (to, from) in { own.state.as_flattened_mut().iter_mut() }.zip(loan.state.as_flattened())
        {
            to.as_bytes_mut().copy_from_slice(from.as_bytes());
        }
        self.commit(call, run.seconds)?;
        self.closing = began.elapsed();
        Ok(Ran::Through(answers.in_order()))
    }

    /// `body` with the streams of an ordinary prompt pass in `streams`, which leaves those of a cut one alone.
    fn beside_streams<R>(
        &mut self,
        streams: &mut MetalBuffer,
        body: impl FnOnce(&mut Self) -> AppleResult<R>,
    ) -> AppleResult<R> {
        self.swap_streams(streams);
        let ran = body(self);
        self.swap_streams(streams);
        ran
    }

    fn swap_streams(&mut self, streams: &mut MetalBuffer) {
        if let Passes::OnDevice(own) = &mut self.passes {
            own.swap_streams(streams);
        }
    }

    /// Tests: how often a promise called the loan in, and whether one is out.
    #[cfg(test)]
    pub(crate) fn loans(&self) -> (u64, bool) {
        (self.loans_called_in, self.loan.is_some())
    }

    /// Tests: somebody holds all the room the pool has left, and how much that is.
    #[cfg(test)]
    pub(crate) fn hold_all_room(&mut self) -> u64 {
        let room = self.pool.account().map_or(0, |account| {
            let own = account.reach().saturating_sub(account.own_mapped());
            account.free().min(own) / account.granule() * account.granule()
        });
        let held = self.pool.hold_record(room);
        held.map_or(0, |()| room)
    }

    /// Tests: they give it back.
    #[cfg(test)]
    pub(crate) fn give_room_back(&mut self, bytes: u64) -> AppleResult<()> {
        self.pool.release_record(bytes)
    }

    /// Tests: `seat` takes its drafting record.
    #[cfg(test)]
    pub(crate) fn drafts_now(&mut self, device: &MetalDevice, seat: usize) -> AppleResult<()> {
        self.own_drafting(device, seat)
    }

    /// Tests: the pool has no account of its bytes from here on.
    #[cfg(test)]
    pub(crate) fn leave_the_account(&mut self) {
        self.pool.leave_budget();
    }

    /// Tests: a promise lacks the room now.
    #[cfg(test)]
    pub(crate) fn call_in_for_a_test(&mut self) -> bool {
        self.call_the_loan_in().is_ok_and(|own| own)
    }
}

/// How a stretch of a run ended.
enum Ran {
    Through(PassAnswers),
    /// It stands at a layer's end.
    Stands,
    /// Its blocks go one at a time.
    GivenUp,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Cached prefixes give way to a loan from sixteen of them on**, and not a byte below.
    ///
    /// **Mutation:** a pool of any size gives them: a small one loses a quarter of its prefixes to one prompt.
    #[test]
    fn a_pool_of_sixteen_loans_gives_prefixes_for_one() {
        let loan = joined_record_bytes(16_384);
        assert!(gives_prefixes_for(16 * loan, loan));
        assert!(!gives_prefixes_for(16 * loan - 1, loan));
    }

    /// **What is left to write behind an attached prefix decides**, not the length of the prompt.
    ///
    /// **Mutation:** count the prompt whole: the next turn of a long chat sends prefixes away for a run it never makes.
    #[test]
    fn a_long_chats_short_turn_asks_for_no_loan() {
        let prompt = 30_000 + BEHIND_A_PROMPT;
        assert!(writes_two_blocks(prompt, 0));
        assert!(!writes_two_blocks(prompt, 29_000));
        assert!(writes_two_blocks(prompt, 30_000 - 2 * PROMPT_ROWS));
        assert!(!writes_two_blocks(prompt, 30_001 - 2 * PROMPT_ROWS));
    }
}
