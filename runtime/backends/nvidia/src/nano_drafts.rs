// =============================================================================
// File: nano_drafts.rs
// Description: The model's prediction head beside a Nano target: the readouts that the target's rows leave for it on the last
//              card, the prompts that it reads, and its passes behind the rounds of the last stage.
// Example: span.leave(seat, span.readouts(1)); span.submit(&rows, &[], 0)?; let picks = span.run_head(&[(seat, 0, &rows)], true)?;
// =============================================================================

//! A readout stays on the last card, and the host names it by its place. The place is another row's once nobody names it. The
//! passes that write and that read it are queued on that card in their order, and a pass that has still to write one names it
//! until then, so no row meets the readout of another.

#[path = "nano_drafts/runs.rs"]
mod runs;

use self::runs::FreeRuns;
use super::{EngineError, MODEL, NanoSpan, Stage, held, invalid};
use crate::nano_arena::operators::session::{HeadPick, NanoHeadRow, NanoHeadRun, READOUTS};
use crate::nano_arena::{NanoArenas, head_tensors};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use tenta_execution_artifact::NanoMtpHead;
use tenta_pool_runtime::head_drafts::{HeadRings, HeadSeat};

/// Bytes of a readout.
pub(crate) const READOUT: u64 = 4 * MODEL.hidden as u64;

struct Place {
    at: u64,
    number: u32,
    free: Arc<Mutex<FreeRuns>>,
}

impl Drop for Place {
    fn drop(&mut self) {
        held(&self.free).give(self.number);
    }
}

/// The target's readout of one row, or the head's own.
#[derive(Clone)]
pub struct Readout(Arc<Place>);

impl Readout {
    /// A place on no card.
    #[cfg(test)]
    pub(crate) fn nowhere() -> Self {
        Self(Arc::new(Place {
            at: 0,
            number: 0,
            free: Arc::default(),
        }))
    }

    pub(crate) fn at(&self) -> u64 {
        self.0.at
    }
}

/// The rows of a pass whose readouts stay, each with its place.
pub(crate) type LeftReadouts = Vec<(usize, Readout)>;

pub(super) fn places(left: &LeftReadouts) -> Vec<(usize, u64)> {
    left.iter().map(|(row, own)| (*row, own.at())).collect()
}

/// A row that the head reads: a token, and the readout of the position before it.
pub type HeadInput<'a> = (u32, Option<&'a Readout>);

/// What the cards have for the head beside its weights.
#[derive(Default)]
pub(crate) struct Drafts {
    /// Where the readouts lie, zero without a head, and the places that nobody names.
    base: u64,
    free: Arc<Mutex<FreeRuns>>,
    /// The rings of the seats that draft on a tensor group. A span has none: its head's rows lie in the blocks of the seats.
    rings: HeadRings,
    /// The places that the last rows of a seat's next run leave their readouts at.
    leaves: BTreeMap<usize, Vec<Readout>>,
    /// The seats whose next prompt chunk the head reads, with the readout of the position before it.
    pub(super) reads: BTreeMap<usize, Option<Readout>>,
}

impl Drafts {
    /// So many places for readouts from `base` on, and rings.
    pub(crate) fn new(base: u64, readouts: usize, rings: usize) -> Self {
        Self {
            base,
            free: Arc::new(Mutex::new(FreeRuns::new(readouts))),
            rings: HeadRings::new(rings),
            leaves: BTreeMap::new(),
            reads: BTreeMap::new(),
        }
    }

    /// Places for up to `rows` readouts, fewer where only `spare` others would be left. They ascend with the rows, so that
    /// neighbouring rows lie together and leave in one copy.
    pub(crate) fn readouts(&self, rows: usize, spare: usize) -> Vec<Readout> {
        let numbers = {
            let mut free = held(&self.free);
            let rows = rows.min(free.len().saturating_sub(spare));
            free.take(rows)
        };
        let place = |number: u32| Place {
            at: self.base + u64::from(number) * READOUT,
            number,
            free: Arc::clone(&self.free),
        };
        let numbers = numbers.into_iter().map(place);
        numbers.map(|place| Readout(Arc::new(place))).collect()
    }

    /// The places that nobody names.
    pub(crate) fn free(&self) -> usize {
        held(&self.free).len()
    }

    /// Let the last rows of the seat's next round, call or prompt chunk leave their readouts at `places`.
    pub(crate) fn leave(&mut self, seat: usize, places: Vec<Readout>) {
        if !places.is_empty() {
            self.leaves.insert(seat, places);
        }
    }

    /// The seat's ring.
    pub(crate) fn ring(&self, seat: usize) -> Option<usize> {
        self.rings.of(seat)
    }

    pub(crate) fn give_ring(&mut self, seat: usize) {
        self.rings.give(seat);
    }

    pub(crate) fn joins(&mut self, seat: usize, own: &mut HeadSeat<Readout>) -> bool {
        self.rings.joins(seat, own)
    }

    /// The places for a seat's next run of `rows` rows, with the rows that they are of.
    pub(crate) fn left(&mut self, seat: usize, rows: usize) -> LeftReadouts {
        let places = self.leaves.remove(&seat).unwrap_or_default();
        let first = rows.saturating_sub(places.len());
        (first..rows).zip(places).collect()
    }
}

impl NanoSpan {
    /// Let the last stage hold the model's prediction head, whose image the host has checked.
    ///
    /// # Errors
    /// A second head, an image that is not of the head, no room on the card, or the failure of a stage.
    pub(crate) fn attach_head(
        &mut self,
        head: &NanoMtpHead,
        image: &[u8],
    ) -> Result<(), EngineError> {
        if self.has_head() {
            return Err("a second prediction head".into());
        }
        let turns = self.ask(|session| Ok(session.turns()))?;
        let card = self.cards.last().ok_or_else(invalid)?;
        let turns = turns.last().copied().flatten();
        let weights = Arc::new(NanoArenas::of_head(card, head, image, turns)?);
        let tensors = head_tensors(head)?;
        let tokens = self.ask(|session| session.head_tokens())?;
        let tokens = tokens.into_iter().flatten().next().ok_or_else(invalid)?;
        let attach = move |stage: &mut Stage| {
            let session = &mut stage.card.session;
            session.attach_head(weights, &tensors, tokens)
        };
        let base = self.on_last(attach)?;
        self.drafts = Drafts::new(base, READOUTS, 0);
        Ok(())
    }

    /// Give the head's memory back.
    ///
    /// # Errors
    /// The failure of a stage.
    pub(crate) fn detach_head(&mut self) -> Result<(), EngineError> {
        self.drafts = Drafts::default();
        self.on_last(|stage| stage.card.session.detach_head())
    }

    #[must_use]
    pub(crate) fn has_head(&self) -> bool {
        self.drafts.base != 0
    }

    /// A head job may reuse the readouts that a deferred calculation needs.
    fn on_last<T: Send + 'static>(
        &self,
        job: impl FnOnce(&mut Stage) -> Result<T, EngineError> + Send + 'static,
    ) -> Result<T, EngineError> {
        self.late.leave();
        self.queue_last(job)
    }

    /// What `job` answers behind the last stage's work. The caller either
    /// invalidated the deferred scores or is computing them under their lock.
    pub(super) fn queue_last<T: Send + 'static>(
        &self,
        job: impl FnOnce(&mut Stage) -> Result<T, EngineError> + Send + 'static,
    ) -> Result<T, EngineError> {
        let last = self.queues.len().checked_sub(1).ok_or_else(invalid)?;
        let answer = Arc::new(Mutex::new(None));
        let to = Arc::clone(&answer);
        let job = self.queues.push(last, move |stage: &mut Stage| {
            *held(&to) = Some(job(stage)?);
            Ok(())
        })?;
        self.queues.wait(&[job])?;
        let answer = held(&answer).take();
        answer.ok_or_else(invalid)
    }

    /// Places for up to `rows` readouts, fewer where only `spare` others would be left.
    pub(crate) fn readouts(&self, rows: usize, spare: usize) -> Vec<Readout> {
        self.drafts.readouts(rows, spare)
    }

    /// The places for readouts that nobody names.
    pub(crate) fn free_readouts(&self) -> usize {
        self.drafts.free()
    }

    /// Let the last rows of the seat's next round, call or prompt chunk leave their readouts at `places`.
    pub(crate) fn leave(&mut self, seat: usize, places: Vec<Readout>) {
        self.drafts.leave(seat, places);
    }

    /// Let the head read the seat's next prompt chunk as its passes end. `before` is the readout of the position in front of it,
    /// where somebody knows it.
    pub(crate) fn reads_next(&mut self, seat: usize, before: Option<Readout>) {
        self.drafts.reads.insert(seat, before);
    }

    /// Queue zeros over the head's rows of some positions of the seat, which no prompt pass on its way has.
    ///
    /// # Errors
    /// The failure of the last stage.
    pub(crate) fn clear_head(
        &self,
        seat: usize,
        positions: Range<usize>,
    ) -> Result<(), EngineError> {
        self.on_last(move |stage| stage.card.session.clear_head(seat, positions))
    }

    /// Run the head over rows of some seats, each from its position on. With `answers` it says what it picks behind the last row
    /// of each, and where its own readout of that row is.
    ///
    /// # Errors
    /// No place for a readout, before any work. A later failure ends the span.
    pub(crate) fn run_head(
        &mut self,
        parts: &[(usize, usize, Vec<HeadInput<'_>>)],
        answers: bool,
    ) -> Result<Vec<(HeadPick, Readout)>, EngineError> {
        let seats: Vec<_> = parts.iter().map(|part| part.0).collect();
        // the readouts of a prompt's last rows may still be on their way
        self.end_prompts(&seats)?;
        let mut runs = Vec::with_capacity(parts.len());
        for (seat, first, rows) in parts {
            let row = |&(token, before): &HeadInput<'_>| NanoHeadRow {
                token,
                before: before.map_or(0, Readout::at),
            };
            runs.push(NanoHeadRun {
                seat: *seat,
                first: *first,
                rows: rows.iter().map(row).collect(),
            });
        }
        let places = self.readouts(if answers { parts.len() } else { 0 }, 0);
        if answers && places.len() != parts.len() {
            return Err("no place for a readout".into());
        }
        let to: Vec<_> = places.iter().map(Readout::at).collect();
        let picks = self.on_last(move |stage| stage.card.session.run_head(&runs, &to))?;
        Ok(picks.into_iter().zip(places).collect())
    }

    /// Write a readout that no row left.
    #[cfg(test)]
    pub(crate) fn write_readout(&self, own: &Readout, bytes: Vec<u8>) -> Result<(), EngineError> {
        let at = own.at() - self.drafts.base;
        self.on_last(move |stage| {
            stage
                .card
                .session
                .readout(at)?
                .write(&bytes)
                .map_err(Into::into)
        })
    }

    #[cfg(test)]
    pub(crate) fn read_readout(&self, own: &Readout) -> Result<Vec<u8>, EngineError> {
        let at = own.at() - self.drafts.base;
        self.on_last(move |stage| {
            let mut bytes = vec![0; READOUT as usize];
            stage.card.session.readout(at)?.read(&mut bytes)?;
            Ok(bytes)
        })
    }
}
