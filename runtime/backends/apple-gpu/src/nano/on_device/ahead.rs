// =============================================================================
// File: nano/on_device/ahead.rs
// Description: The draft of a NemoChonk Nano seat that drafts alone, made in the call of the verify before it: which of the
//              verify's rows the head reads is the device's to say, from its own picks.
// Example: let riding = Riding::lend(&mut ahead, room, records); riding.encode(&mut batch, target)?;
// =============================================================================

//! A round is a verify, the target's picks behind it, and a draft behind the last row they keep. The picks lie on the device
//! before the host sees them, so the draft waits for nobody: an earlier dispatch of the same command buffer reads them, and
//! lays the words the head's kernels read their rows' places from.
//!
//! **The head reads a row for every row of the verify**: the token the target picked behind it beside the readout it left. The
//! last row kept asks, and lies first. The rows behind it are no rows of the text, and join no extent.
//!
//! **What the host commits may be another text**, and then this draft is none: the engine compares the rows before it answers
//! one ([`DraftedBehind`]).

use tenta_pool_runtime::head_drafts::DraftedBehind;

use crate::device::{MetalBatch, MetalBuffer};
use crate::error::MetalError;
use crate::nano_price::{
    AHEAD_BYTES, DRAFT_PASSES, HEAD_BLOCK, LIMIT, MODEL_WIDTH, STEP_ROWS, WAITING_ROWS, WAVE, wide,
};
use crate::refusal::{AppleRefusal, AppleResult};

use super::super::pass::sites;
use super::super::turns::{PassSpan, WAVES};
use super::drafts::{JOINED, NanoHead, READ_SITE, SeatSpans, draft, without_number};
use super::picks::{PickSlots, Proposed, drafted};
use super::{Kernels, Parts, encode};

/// **Where the words lie in their buffer**, by byte. First the order of a draft whose rows the host joined, a word a row, which
/// is every row in its own place; then of the rows behind a verify their tokens, as the head's picks answer them, the verify's
/// row whose readout each has, and what that row reported.
pub(super) const CHOSEN: usize = 128;
pub(super) const ORDER: usize = 192;
const STATUS: usize = 224;
/// Then the words of the rows' places in their extent, [`EACH`] bytes apart: the first pass's row by row, and from the
/// [`LATER`]th on a later pass's one.
const PLACES: usize = 256;
const LATER: usize = 8;
/// And the words of the row that asks, a pass each: those of its attention, and those of the last step of its index's picks.
const TURNS: usize = 3840;
const PICKS: usize = 5376;
/// What the offset of an argument in the constant space keeps.
const EACH: usize = 256;

/// And the tokens of rows the host tells ([`super::picks::Proposed::Told`]), as the head's picks answer them.
pub(super) const TOLD: usize = 6912;

/// The words of the kernel's `NanoAhead` before the verify's tokens, and the most of those.
const RUN_WORDS: usize = 3;
const RUN_TOKENS: usize = 8;

/// The byte of the words that say where row `at` of pass `step` of a draft joins its extent.
pub(super) const fn place(step: usize, at: usize) -> usize {
    PLACES + EACH * if step == 0 { at } else { LATER + step }
}

/// The byte of the words of the row that asks in pass `step`, and of the last step that picks what it attends to.
pub(super) const fn asks(step: usize) -> usize {
    TURNS + EACH * step
}

pub(super) const fn picks(step: usize) -> usize {
    PICKS + EACH * step
}

/// **A draft asked for beside the verify it goes on from**: the position behind that of the verify's first row, the rows the head will
/// have read once that one is the seat's, the verify's own tokens, and how many the seat wants next. All it may read and propose lies
/// in one extent ([`Self::fits`]).
pub(in crate::nano) struct AheadDraft<'a> {
    pub(in crate::nano) head: &'a mut NanoHead,
    pub(in crate::nano) first: usize,
    pub(in crate::nano) taken: usize,
    pub(in crate::nano) tokens: &'a [u32],
    pub(in crate::nano) wants: usize,
}

/// The draft as its dispatches see it, its buffers in the pass's set.
pub(super) struct Riding {
    seat: SeatSpans,
    /// Where its own buffers begin, and the slot of the target's picks.
    room: usize,
    slots: PickSlots,
    records: usize,
    run: Vec<u8>,
    rows: usize,
    wants: usize,
    taken: usize,
}

impl AheadDraft<'_> {
    /// Whether the `rows` rows from position `first` on and `wants` tokens behind them have room under `reach` in one extent, and few
    /// enough waves that one step merges the last picks of the row that asks, whose words the device lays.
    pub(in crate::nano) const fn fits(
        first: usize,
        rows: usize,
        wants: usize,
        reach: usize,
    ) -> bool {
        let end = first + rows + wants - 1;
        end <= reach && first / LIMIT == (end - 1) / LIMIT && end <= WAVES * WAVE * LIMIT
    }

    /// Whether a pass of one seat's `rows` rows, `asked` of them with logits, can be the verify of this draft, or the plain step
    /// behind one that ended empty.
    pub(super) fn stands_behind(&self, rows: usize, asked: usize) -> bool {
        (1..=WAITING_ROWS).contains(&rows)
            && rows == self.tokens.len()
            && rows == asked
            && (1..=DRAFT_PASSES).contains(&self.wants)
    }

    /// **Moves the draft's buffers behind the pass's others**, whose picks lie in slot `records`, and lays the words the host
    /// knows: every one but the positions. The seat's extents lie at `extents`.
    pub(super) fn lend(
        &mut self,
        room: &mut Vec<MetalBuffer>,
        records: usize,
        extents: &[usize],
    ) -> Riding {
        let (own, rows) = (room.len(), self.tokens.len());
        let slots = PickSlots::behind(room.len());
        PickSlots::clear(&mut self.head.room);
        let words = self.head.room[PickSlots::AHEAD].as_bytes_mut();
        let mut lay = |at: usize, own: &[u8]| words[at..at + own.len()].copy_from_slice(own);
        let seat = SeatSpans::behind((extents, slots.ahead), self.first, rows, self.wants);
        let later = (1..self.wants).filter_map(|step| seat.later(step));
        let later = later.collect::<Vec<_>>();
        for (step, own) in std::iter::once(&seat).chain(&later).enumerate() {
            for (at, span) in own.joins.iter().enumerate() {
                lay(place(step, at), &span.places(HEAD_BLOCK, READ_SITE));
            }
            if let Some(span) = &own.asks {
                lay(asks(step), &span.parts(HEAD_BLOCK, READ_SITE));
                let last = span.picking().pop().filter(|_| span.base >= LIMIT);
                if let Some((_, last)) = last {
                    lay(picks(step), &span.pick_words(&last, READ_SITE));
                }
            }
        }
        let mut run = [0; RUN_WORDS + RUN_TOKENS];
        run[..RUN_WORDS].copy_from_slice(&[rows as u32, self.wants as u32, self.first as u32]);
        run[RUN_WORDS..][..rows].copy_from_slice(self.tokens);
        room.append(&mut self.head.room);
        Riding {
            seat,
            room: own,
            slots,
            records,
            run: super::super::words(run),
            rows,
            wants: self.wants,
            taken: self.taken,
        }
    }

    /// **Takes the buffers back**, and answers what the pass that `ended` left: the first site of every row of the verify that
    /// was not finite, and the draft. The verify's readouts lie where every pass leaves them.
    pub(super) fn take_back(
        self,
        room: &mut Vec<MetalBuffer>,
        riding: &Riding,
        ended: bool,
        own: &mut Vec<Option<u32>>,
    ) -> AppleResult<Option<DraftedBehind>> {
        self.head.room = room.split_off(riding.room);
        if !ended {
            return Ok(None);
        }
        let kept = &self.head.room;
        let bytes = riding.rows * MODEL_WIDTH * 4;
        let aside = &kept[PickSlots::ASIDE].as_bytes()[..bytes];
        room[wide::INPUT_HALF].as_bytes_mut()[..bytes].copy_from_slice(aside);
        let laid = kept[PickSlots::AHEAD].as_bytes();
        let of_the_verify = sites(&laid[STATUS..][..riding.rows * 4]);
        let of_the_head = std::mem::replace(own, of_the_verify);
        let words = |at: usize| laid[at..][..riding.rows * 4].as_chunks::<4>().0.iter();
        // the row that asks is the last one the target kept, and those before it lie behind it in their order
        let last = words(ORDER).map(|word| u32::from_le_bytes(*word) as usize);
        let last = last.take(1).find(|&last| last < riding.rows);
        let last = last.ok_or(AppleRefusal::OutOfRange)?;
        let order = (1..=last).chain([0]);
        let clean = order.clone().all(|row| of_the_head.get(row) == Some(&None));
        let chosen = laid[CHOSEN..].as_chunks::<8>().0;
        let rows = order.filter_map(|row| Some(!(u64::from_le_bytes(*chosen.get(row)?) as u32)));
        Ok(Some(DraftedBehind {
            taken: riding.taken,
            rows: rows.collect(),
            wants: riding.wants,
            tokens: if clean {
                drafted(kept, 0, riding.wants)
            } else {
                without_number()
            },
        }))
    }
}

impl Riding {
    /// Encodes the draft behind the picks of its verify.
    pub(super) fn encode<'s>(
        &self,
        batch: &mut MetalBatch<'s>,
        target: (&'s Kernels, &'s Parts, &'s MetalBuffer),
        head: &'s NanoHead,
    ) -> Result<(), MetalError> {
        let (picks, own) = (&head.picks, self.slots);
        encode(batch, picks.lay(own, self.records, self.run.clone()))?;
        let from = (&target.1.tiles, target.2);
        let mut step = picks.next(from, own, (Proposed::Verify, self.rows), JOINED);
        step.extend(picks.aside(own, self.rows));
        encode(batch, step)?;
        draft(
            batch,
            target,
            head,
            own,
            (std::slice::from_ref(&self.seat), self.rows),
        )
    }
}

const _: () = {
    assert!(WAITING_ROWS <= LATER && WAITING_ROWS <= RUN_TOKENS && DRAFT_PASSES < LATER);
    assert!(CHOSEN + WAITING_ROWS * 8 <= ORDER && ORDER + WAITING_ROWS * 4 <= STATUS);
    assert!(STATUS + WAITING_ROWS * 4 <= PLACES);
    assert!(place(DRAFT_PASSES, 0) + EACH <= TURNS && asks(DRAFT_PASSES) + EACH <= PICKS);
    assert!(picks(DRAFT_PASSES) + EACH <= TOLD && EACH.is_multiple_of(256));
    assert!(TOLD + STEP_ROWS * 8 <= AHEAD_BYTES);
    // the kernel's own words
    assert!(LIMIT == 2048 && place(0, 0) == 256 && place(1, 0) == 256 + 256 * 9);
    assert!(TURNS == 3840 && PICKS == 5376);
};

/// The rows of a verify's own span, as the words of its draft are laid by.
#[cfg(test)]
pub(super) fn laid_places(laid: &[u8], rows: usize, wants: usize) -> [Vec<u32>; 3] {
    let word = |at: usize| u32::from_le_bytes(*laid[at..].first_chunk::<4>().expect("a word"));
    let first = (0..rows).map(|at| word(place(0, at)));
    let later = (1..wants).map(|step| word(place(step, 0)));
    [
        first.chain(later).collect(),
        (0..wants).map(|step| word(asks(step))).collect(),
        (0..wants).map(|step| word(picks(step))).collect(),
    ]
}

/// A span of one row of a seat.
pub(super) const fn one_row(first: usize, base: usize) -> PassSpan {
    PassSpan {
        kind: super::RowKind::Decode,
        first,
        base,
        rows: 1,
    }
}
