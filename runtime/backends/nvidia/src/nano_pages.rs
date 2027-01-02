// =============================================================================
// File: nano_pages.rs
// Description: The recurrent state of a Nano seat between the cards of its span and host memory: a snapshot of where the
//              seat stands or of a row that its prompt passed, and a seat that goes on from one.
// Example: let copy = span.read_page(seat, &page)?; span.start_at(other, 4096)?; span.write_page(other, &page)?;
// =============================================================================

//! **A page** is the seat's record on every stage as it lies there, one behind another in the order of the layers, so each
//! card moves its part in one copy. A record has the matrices of its layers first and their histories behind them: a target
//! that is cut into other stages has another page, and only the one that wrote a page reads it. The keys, the values and the
//! index rows of the seat are no part of it: they lie in cache blocks, which seats share.
//!
//! **Nobody waits.** Each stage copies its part on its own thread behind the seat's passes there, so the driver's thread
//! stands for no card. What it holds of the copy is a [`PageCopy`]. A prompt pass whose scores nobody asked for may still wait
//! on a later stage between the rounds of the decode rows: the part of that stage is copied as the pass ends, and no round
//! gets longer for it.
//!
//! **A state inside a prompt.** A recurrence cannot go back to a row, and the snapshot that the next question of a chat goes
//! on from ends before the last rows of this one's prompt. So the pass that has the row leaves the state behind it in a copy
//! of the record, layer by layer, and runs on ([`NanoSpan::keeps_at`]). It is asked for once the prompt has its first token.
//!
//! **A seat that lost its numbers.** The word of a row that its products do not take comes to the host behind the pass, and where a
//! prompt rounds its rows the state behind such a row may still be made of numbers. So the seats of such a target prove
//! themselves before their state leaves ([`NanoSpan::stands_whole`]): the passes that the seat waits for end, their words are read, and
//! a seat with a raised one has no state for anybody, neither behind its last row nor inside its prompt. Nothing of it is queued.

use super::{Chunk, NanoSession, NanoSpan, Seat, Stage, StageCard, invalid};
use crate::driver::{DeviceView, Event, PinnedBuffer};
use crate::engine::EngineError;
use crate::engine::pages::PageTake;
use crate::nano_cards::NANO_ROAD_REFUSED;
use crate::nano_seats::record_bytes;
use crate::span_queue::StageQueues;
use std::cell::RefCell;
use std::ops::Range;
use std::sync::{Arc, Weak, mpsc};
use std::time::Duration;

/// A page on its way out of the cards or into them.
pub(crate) struct PageCopy {
    /// The end of each stage's part, once the stage has queued it.
    due: mpsc::Receiver<Event>,
    queued: RefCell<Vec<Event>>,
    stages: Weak<StageQueues<Stage>>,
    parts: usize,
}

/// The part of a page that a stage copies once a prompt pass has ended there.
pub(super) struct DuePart {
    behind: usize,
    part: OutPart,
}

/// A state that a page is read from.
#[derive(Clone, Copy)]
enum Source {
    /// That of a seat behind its last pass.
    Seat(usize),
    /// What a pass kept in this copy of a record.
    Copy(usize),
}

/// A state on a stage, and where in the page it goes.
struct OutPart {
    from: Source,
    page: Arc<PinnedBuffer>,
    at: usize,
    tell: mpsc::Sender<Event>,
}

impl PageCopy {
    /// A copy whose parts are all queued, by the end of each.
    pub(crate) fn queued(ends: Vec<Event>) -> Self {
        let (_, due) = mpsc::channel();
        Self {
            due,
            parts: ends.len(),
            queued: RefCell::new(ends),
            stages: Weak::new(),
        }
    }

    /// Wait until every card is through with its part.
    ///
    /// # Errors
    /// The failure of a stage or a card. The page may be written for as long as the span lives then.
    pub fn wait(&self) -> Result<(), EngineError> {
        let mut queued = self.queued.borrow_mut();
        queued.extend(self.due.try_iter());
        if queued.len() < self.parts {
            let stages = self
                .stages
                .upgrade()
                .ok_or("a Nano span ended before a page of it")?;
            stages.ask(|stage| stage.end_parts(|_| true))?;
            queued.extend(self.due.try_iter());
        }
        if queued.len() < self.parts {
            return Err("a stage of a Nano span told no end of its part of a page".into());
        }
        Ok(queued.iter().try_for_each(Event::synchronize)?)
    }

    /// Whether they are, without a wait.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        let mut queued = self.queued.borrow_mut();
        queued.extend(self.due.try_iter());
        let ended = |part: &Event| part.wait_within(Duration::ZERO).is_ok_and(|ended| ended);
        queued.len() == self.parts && queued.iter().all(ended)
    }
}

/// A state in a copy of a record.
#[derive(Clone, Copy)]
struct StateAt {
    seat: usize,
    /// The positions before it.
    at: usize,
    /// The prompt passes, counted over the life of the span, that end before it stands.
    behind: usize,
}

/// **The copies of a record**, the same on every stage, which the driver's thread hands out. The chunks of a call that may
/// stop walk one each, and those that are left hold the states that prompts keep. Such a state stands until its seat begins
/// another prompt or ends, or until a later call needs the copy: the oldest goes first, and whoever asks for it then misses
/// it. A copy goes from hand to hand in the order of the passes, so no stage has to be asked.
#[derive(Default)]
pub(super) struct Copies {
    states: Vec<Option<StateAt>>,
    /// The positions before the state that the prompt of each seat keeps.
    asked: Vec<Option<usize>>,
    /// Whether a seat proves itself before a state of it leaves.
    proves: bool,
}

/// What a chunk of a call has of them.
#[derive(Default)]
pub(super) struct ChunkCopies {
    /// The one that its passes walk.
    pub(super) walks: Option<usize>,
    /// The one that keeps a state, the chunk's rows before it, and the number of the pass that has the last of these.
    keeps: Option<(usize, usize, usize)>,
}

impl ChunkCopies {
    /// The copies that no other call may have while this one stands.
    pub(super) fn all(&self) -> impl Iterator<Item = usize> + use<> {
        let keeps = self.keeps.map(|(copy, _, _)| copy);
        self.walks.into_iter().chain(keeps)
    }

    /// The passes that are left have other numbers, `last` the last of them.
    pub(super) fn ends_in(&mut self, last: usize) {
        if let Some((_, _, pass)) = &mut self.keeps {
            *pass = last;
        }
    }

    /// The rows before the kept state and its copy, where the state lies behind one of `rows`, which are pass `number`'s.
    pub(super) fn keeps_in(
        &mut self,
        rows: &Range<usize>,
        number: usize,
    ) -> Option<(usize, usize)> {
        let (copy, before, pass) = self.keeps.as_mut()?;
        rows.contains(&(*before - 1)).then(|| {
            *pass = number;
            (*before - rows.start, *copy)
        })
    }
}

impl Copies {
    pub(super) fn new(copies: usize, seats: usize) -> Self {
        Self {
            states: vec![None; copies],
            asked: vec![None; seats],
            proves: false,
        }
    }

    pub(super) const fn count(&self) -> usize {
        self.states.len()
    }

    fn ask(&mut self, seat: usize, at: Option<usize>) {
        if let Some(asked) = self.asked.get_mut(seat)
            && std::mem::replace(asked, at) != at
        {
            self.forget(seat);
        }
    }

    /// The seat ends, or starts again.
    pub(super) fn forget(&mut self, seat: usize) {
        for state in &mut self.states {
            state.take_if(|state| state.seat == seat);
        }
    }

    fn kept(&self, seat: usize, at: usize) -> Option<(Source, usize)> {
        let own = |state: &Option<StateAt>| state.is_some_and(|s| (s.seat, s.at) == (seat, at));
        let copy = self.states.iter().position(own)?;
        Some((Source::Copy(copy), self.states[copy]?.behind))
    }

    /// A copy that is none of `taken`: a free one, or else that of the oldest state.
    fn take(&mut self, taken: &mut Vec<usize>) -> Option<usize> {
        let left = (0..self.states.len()).filter(|copy| !taken.contains(copy));
        let copy = left.min_by_key(|&copy| self.states[copy].map(|state| state.behind))?;
        self.states[copy] = None;
        taken.push(copy);
        Some(copy)
    }

    /// Give the chunks of a call that opens what they need: all of them a copy to walk, if the call `walks`, and then those
    /// that pass the place of their prompt's state one for it, as long as there is any. None of them is one of `taken`.
    pub(super) fn hand_out(&mut self, chunks: &mut [Chunk], walks: bool, mut taken: Vec<usize>) {
        if walks {
            for chunk in chunks.iter_mut() {
                chunk.copies.walks = self.take(&mut taken);
            }
        }
        for chunk in chunks {
            let at = self.asked.get(chunk.life.seat).copied().flatten();
            let before = at.and_then(|at| at.checked_sub(chunk.start));
            let before = before.filter(|before| (1..=chunk.tokens.len()).contains(before));
            let copy = before.and_then(|_| self.take(&mut taken));
            chunk.copies.keeps = copy.zip(before).map(|(copy, before)| (copy, before, 0));
        }
    }

    /// The seat of the chunk stands behind it, and so the state that it kept is one of the seat's.
    pub(super) fn commit(&mut self, chunk: &Chunk) {
        if let Some((copy, before, pass)) = chunk.copies.keeps {
            self.states[copy] = Some(StateAt {
                seat: chunk.life.seat,
                at: chunk.start + before,
                behind: pass + 1,
            });
        }
    }
}

/// Where the part of a stage of `layers` lies in a page.
pub(super) fn part(layers: &Range<usize>) -> Result<Range<usize>, EngineError> {
    let before = match layers.start {
        0 => 0,
        start => record_bytes(&(0..start))?,
    };
    Ok(before..before + record_bytes(layers)?)
}

impl StageCard {
    /// Mark the end of what was queued of a page here.
    fn tell(&self, tell: &mpsc::Sender<Event>) -> Result<(), EngineError> {
        let end = self.session.card().create_event()?;
        end.record(Some(&self.link))?;
        // nobody listens where the page was given up
        let _ = tell.send(end);
        Ok(())
    }

    fn copy_out(&mut self, part: &OutPart) -> Result<(), EngineError> {
        let state = state_of(&mut self.session, part.from)?;
        state.read_async(&part.page, part.at, &self.link)?;
        self.tell(&part.tell)
    }

    /// Queue the parts that waited for prompt pass `number`, which has ended here.
    pub(super) fn parts_behind(&mut self, number: usize) -> Result<(), EngineError> {
        for due in self
            .due
            .extract_if(.., |due| due.behind == number)
            .collect::<Vec<_>>()
        {
            self.copy_out(&due.part)?;
        }
        Ok(())
    }
}

fn state_of(session: &mut NanoSession, from: Source) -> Result<DeviceView<'_>, EngineError> {
    match from {
        Source::Seat(seat) => session.state(seat),
        Source::Copy(copy) => session.kept(copy),
    }
}

impl Stage {
    /// The prompt pass that a seat which ends `behind` so many still waits for here.
    pub(super) fn waits_for(&mut self, behind: usize) -> Option<usize> {
        behind
            .checked_sub(1)
            .filter(|&last| self.passes.pass(last).is_some())
    }

    /// End the prompt passes that a part which is `wanted` now waits for.
    fn end_parts(
        &mut self,
        wanted: impl Fn(&Arc<PinnedBuffer>) -> bool,
    ) -> Result<(), EngineError> {
        if self.card.due.iter().any(|due| wanted(&due.part.page)) {
            self.walk(None)?;
        }
        Ok(())
    }
}

impl NanoSpan {
    /// The bytes of a page.
    #[must_use]
    pub fn page_bytes(&self) -> usize {
        self.memory().records().page_bytes() as usize
    }

    /// Let every seat prove itself before a state of it leaves, because the words of its rows alone say that it lost its numbers.
    pub(in crate::nano_arena) fn prove_states(&mut self) {
        self.copies.proves = true;
    }

    /// Whether the state of the seat may leave the cards. A target whose states carry a value that is no number to whoever goes on
    /// from them asks nothing. Any other waits here for the passes of the seat and for their words.
    ///
    /// # Errors
    /// A seat that the span does not have, or the failure of a stage.
    pub(crate) fn stands_whole(&self, seat: usize) -> Result<bool, EngineError> {
        if !self.copies.proves {
            return Ok(true);
        }
        let life = self.life(seat)?;
        let behind = self.seats()?.get(seat).ok_or_else(invalid)?.behind;
        self.queues.ask(move |stage: &mut Stage| {
            if stage.waits_for(behind).is_some() {
                stage.walk(None)?;
            }
            Ok(stage.card.link.synchronize()?)
        })?;
        let shared = self.shared()?;
        for faults in &shared.faults {
            faults.settle(&shared.known)?;
        }
        Ok(!self.is_sick(life)?)
    }

    /// [`Self::place_of_page`] of a seat whose state may leave.
    ///
    /// # Errors
    /// As it, or a seat that lost its numbers, before any copy is queued.
    pub(super) fn admit_page(&self, seat: usize, bytes: usize) -> Result<Seat, EngineError> {
        let known = self.place_of_page(seat, bytes)?;
        if self.stands_whole(seat)? {
            return Ok(known);
        }
        Err(EngineError(format!(
            "{NANO_ROAD_REFUSED} state of seat {seat}: a value of one of its rows left the domain of the prompt's products"
        )))
    }

    /// The seat, which has to hold a record, and the page of so many `bytes`.
    fn place_of_page(&self, seat: usize, bytes: usize) -> Result<Seat, EngineError> {
        let known = *self.seats()?.get(seat).ok_or_else(invalid)?;
        let holds = self.memory().records().page(seat).is_some();
        if !holds || bytes != self.page_bytes() {
            return Err("a page of another size, or of a Nano seat without a record".into());
        }
        Ok(known)
    }

    /// Queue `copy` on every stage. It gets the place of the stage's part and has to tell where the part ends on the card.
    fn queue_page(
        &self,
        copy: impl Fn(&mut Stage, usize, &mpsc::Sender<Event>) -> Result<(), EngineError>
        + Clone
        + Send
        + 'static,
    ) -> Result<PageCopy, EngineError> {
        let (tell, due) = mpsc::channel();
        let parts = self.queues.push_all(move |stage: &mut Stage| {
            let part = part(&stage.card.session.layers())?;
            copy(stage, part.start, &tell)
        })?;
        Ok(PageCopy {
            due,
            queued: RefCell::default(),
            stages: Arc::downgrade(&self.queues),
            parts: parts.len(),
        })
    }

    /// Queue the copy of the seat's state into `page`: the state behind its last committed row, whatever comes after this.
    ///
    /// # Errors
    /// A page of another size or a seat without a record, before any effect, or the failure of a stage.
    pub(crate) fn read_page(
        &self,
        seat: usize,
        page: &Arc<PinnedBuffer>,
    ) -> Result<PageCopy, EngineError> {
        let behind = self.admit_page(seat, page.len())?.behind;
        self.queue_out((Source::Seat(seat), behind), page)
    }

    /// Queue the copy of a state behind so many prompt passes into `page`.
    fn queue_out(
        &self,
        (from, behind): (Source, usize),
        page: &Arc<PinnedBuffer>,
    ) -> Result<PageCopy, EngineError> {
        let page = Arc::clone(page);
        self.queue_page(move |stage, at, tell| {
            let part = OutPart {
                from,
                page: Arc::clone(&page),
                at,
                tell: tell.clone(),
            };
            match stage.waits_for(behind) {
                Some(behind) => stage.card.due.push(DuePart { behind, part }),
                None => stage.card.copy_out(&part)?,
            }
            Ok(())
        })
    }

    /// End what the seat was and let it stand at `position`, on the state that the next page brings.
    ///
    /// # Errors
    /// A position past the window, no record for the seat, or the failure of a stage.
    pub(crate) fn start_at(
        &mut self,
        seat: usize,
        position: usize,
    ) -> Result<PageTake, EngineError> {
        if position > self.window {
            return Err(invalid());
        }
        self.start_again(seat)?;
        let taken = self.take(seat)?;
        if matches!(taken, PageTake::Taken(_)) {
            self.seats()?[seat].position = position;
        }
        Ok(taken)
    }

    /// Queue the copy of `page` into the seat, which stands where [`Self::start_at`] put it. What is queued behind this goes
    /// on from there.
    ///
    /// # Errors
    /// As [`Self::read_page`].
    pub(crate) fn write_page(
        &self,
        seat: usize,
        page: &Arc<PinnedBuffer>,
    ) -> Result<PageCopy, EngineError> {
        let position = self.place_of_page(seat, page.len())?.position;
        let page = Arc::clone(page);
        self.queue_page(move |stage, at, tell| {
            // the page may still wait for the state that it brings here
            stage.end_parts(|due| Arc::ptr_eq(due, &page))?;
            let state = stage.card.session.state_at(seat, position)?;
            state.write_async(&page, at, &stage.card.link)?;
            stage.card.tell(tell)
        })
    }

    /// The page that [`Self::read_page`] copies, waited for.
    ///
    /// # Errors
    /// As [`Self::read_page`].
    pub fn page(&self, seat: usize) -> Result<Vec<u8>, EngineError> {
        let behind = self.admit_page(seat, self.page_bytes())?.behind;
        self.read_out((Source::Seat(seat), behind))
    }

    fn read_out(&self, (from, behind): (Source, usize)) -> Result<Vec<u8>, EngineError> {
        let parts = self.queues.ask(move |stage: &mut Stage| {
            if stage.waits_for(behind).is_some() {
                stage.walk(None)?;
            }
            let mut bytes = vec![0; record_bytes(&stage.card.session.layers())?];
            state_of(&mut stage.card.session, from)?.read(&mut bytes)?;
            Ok(bytes)
        })?;
        Ok(parts.concat())
    }

    /// Let the prompt that the seat reads next, or goes on with, keep the state behind its first `at` positions, once one of
    /// its calls has passed them. Another place than before is another prompt's.
    pub fn keeps_at(&mut self, seat: usize, at: Option<usize>) {
        self.copies.ask(seat, at);
    }

    /// Whether the state behind the first `at` positions of the seat is kept, and may leave ([`Self::stands_whole`]).
    #[must_use]
    pub fn has_kept(&self, seat: usize, at: usize) -> bool {
        // the failure of a stage is the next call's to tell
        self.copies.kept(seat, at).is_some() && self.stands_whole(seat).unwrap_or(false)
    }

    fn kept(&self, seat: usize, at: usize) -> Result<(Source, usize), EngineError> {
        let kept = self.copies.kept(seat, at);
        Ok(kept.ok_or("a state that no Nano prompt kept")?)
    }

    /// Queue the copy of the state behind the first `at` positions of the seat into `page`.
    ///
    /// # Errors
    /// A state that is not kept or a page of another size, before any effect, or the failure of a stage.
    pub(crate) fn read_kept_page(
        &self,
        (seat, at): (usize, usize),
        page: &Arc<PinnedBuffer>,
    ) -> Result<PageCopy, EngineError> {
        self.admit_page(seat, page.len())?;
        self.queue_out(self.kept(seat, at)?, page)
    }

    /// The page that [`Self::read_kept_page`] copies, waited for.
    ///
    /// # Errors
    /// As [`Self::read_kept_page`].
    pub fn kept_page(&self, seat: usize, at: usize) -> Result<Vec<u8>, EngineError> {
        self.admit_page(seat, self.page_bytes())?;
        self.read_out(self.kept(seat, at)?)
    }

    /// Write `page` as [`Self::write_page`] does, and wait for it.
    ///
    /// # Errors
    /// As [`Self::read_page`].
    pub fn put_page(&self, seat: usize, page: &[u8]) -> Result<(), EngineError> {
        let position = self.place_of_page(seat, page.len())?.position;
        let page: Arc<[u8]> = page.into();
        self.queues.ask(move |stage: &mut Stage| {
            let part = part(&stage.card.session.layers())?;
            let state = stage.card.session.state_at(seat, position)?;
            Ok(state.write(&page[part])?)
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nano_arena::operators::RowToken;

    /// The chunks of a call: the seat of each, its first position and its rows.
    fn call(chunks: &[(usize, usize, usize)]) -> Vec<Chunk> {
        let chunk = |&(seat, start, rows): &(usize, usize, usize)| Chunk {
            life: super::super::Life { seat, number: 0 },
            start,
            tokens: vec![RowToken::Id(1); rows].into(),
            scores: false,
            left: Vec::new(),
            read: None,
            passes: [0; 2],
            copies: ChunkCopies::default(),
        };
        chunks.iter().map(chunk).collect()
    }

    /// Open a call whose rows all run in pass `number`, and commit it.
    fn run(copies: &mut Copies, chunks: &[(usize, usize, usize)], walks: bool, number: usize) {
        let mut chunks = call(chunks);
        copies.hand_out(&mut chunks, walks, Vec::new());
        let mut held = Vec::new();
        for chunk in &mut chunks {
            assert_eq!(chunk.copies.walks.is_some(), walks);
            held.extend(chunk.copies.walks);
            let rows = 0..chunk.tokens.len();
            held.extend(chunk.copies.keeps_in(&rows, number).map(|(_, copy)| copy));
        }
        let count = held.len();
        held.sort_unstable();
        held.dedup();
        assert_eq!(held.len(), count, "a copy in two hands");
        chunks.iter().for_each(|chunk| copies.commit(chunk));
    }

    /// A state is kept where its row is one of the call's, the last one too. It stands until its seat ends or has another
    /// prompt, or until the copy is needed: the oldest goes first, and the chunks that walk come before the states.
    #[test]
    fn the_oldest_state_makes_room() {
        let mut copies = Copies::new(4, 8);
        let ask = |copies: &mut Copies, at: usize| (0..8).for_each(|s| copies.ask(s, Some(at)));
        ask(&mut copies, 64);
        run(&mut copies, &[(0, 0, 63), (1, 0, 64), (2, 0, 65)], false, 0);
        assert_eq!(
            [0, 1, 2].map(|s| copies.kept(s, 64).is_some()),
            [false, true, true]
        );
        run(&mut copies, &[(0, 63, 9), (1, 64, 9)], true, 1);
        // two walked, and the state of the first went where the older of the two stood
        assert!(copies.kept(0, 64).is_some_and(|(_, behind)| behind == 2));
        let stands = |copies: &Copies| (0..8).filter(|&s| copies.kept(s, 64).is_some()).count();
        assert_eq!(stands(&copies), 2);
        assert!(copies.kept(0, 32).is_none());
        // the same question again leaves the state, and another one ends it
        copies.ask(0, Some(64));
        assert!(copies.kept(0, 64).is_some());
        copies.ask(0, Some(96));
        assert!(copies.kept(0, 64).is_none());
        ask(&mut copies, 64);
        run(
            &mut copies,
            &[(3, 0, 70), (4, 0, 70), (5, 0, 70), (6, 0, 70)],
            true,
            2,
        );
        assert_eq!(stands(&copies), 0, "every copy was walked");
        run(&mut copies, &[(3, 0, 70), (4, 0, 70), (5, 0, 70)], false, 3);
        run(&mut copies, &[(6, 0, 70), (7, 0, 70)], false, 4);
        assert_eq!(stands(&copies), 4);
        copies.forget(7);
        assert_eq!(stands(&copies), 3);
    }

    /// The pass that has the last row before the state keeps it.
    #[test]
    fn one_pass_of_a_chunk_keeps_the_state() {
        let mut copies = Copies::new(2, 1);
        copies.ask(0, Some(96));
        let mut chunks = call(&[(0, 32, 128)]);
        copies.hand_out(&mut chunks, false, Vec::new());
        let own = &mut chunks[0].copies;
        let passes = [0..63, 63..64, 64..128].into_iter().zip(5..);
        let kept: Vec<_> = passes.map(|(rows, n)| own.keeps_in(&rows, n)).collect();
        assert_eq!(kept, [None, Some((1, 0)), None]);
        copies.commit(&chunks[0]);
        assert!(copies.kept(0, 96).is_some_and(|(_, behind)| behind == 7));
    }

    /// What a call that is held has stays its own, and a call that finds no other copy goes without.
    #[test]
    fn a_held_calls_copies_are_in_no_other_hand() {
        let mut copies = Copies::new(3, 2);
        (0..2).for_each(|seat| copies.ask(seat, Some(64)));
        let mut chunks = call(&[(0, 0, 70)]);
        copies.hand_out(&mut chunks, true, vec![0, 2]);
        let own = &chunks[0].copies;
        assert_eq!((own.walks, own.keeps), (Some(1), None));
        copies.hand_out(&mut chunks, false, vec![0, 2]);
        let own = &chunks[0].copies;
        assert_eq!((own.walks.is_some(), own.keeps), (true, Some((1, 64, 0))));
    }
}
