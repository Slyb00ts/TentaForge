// =============================================================================
// File: nano/drafting.rs
// Description: The seats of a NemoChonk Nano engine that draft with the model's own prediction head: what each keeps for it, what
//              the head has not seen yet, and the tokens it proposes behind a seat's last.
// Example: let tokens = engine.draft(device, arena, seat, last_token, 3)?;
// =============================================================================

//! What the host keeps of a seat for the head, and which seats a draft carries, is the shared crate's
//! ([`tenta_pool_runtime::head_drafts`]); a readout is a row copied to the host here. **A draft is one command buffer**: the
//! device chooses each token and lays the next row of it, so the host waits once.
//!
//! What a seat keeps on the device is one record of the pool's: the head's rows ([`RING_BYTES`]) and the room a verify's rows
//! wait in. It is taken with the first draft and goes back with the request, or when the host's gate lets the seat go. **A pool
//! short of it serves the seat without drafts.**

use tenta_execution_artifact::NanoMtpHead;
use tenta_pool_runtime::head_drafts::{
    DraftsWithHead, HeadAsk, HeadDraft, HeadPart, HeadRow, HeadSeat, HeadTokens, READ_ROWS,
    drafted_beside,
};
use tenta_schedule::nemochonk::{Alone, hand_out};

use crate::device::{MetalBuffer, MetalDevice};
use crate::nano_price::{
    DRAFT_PASSES, MODEL_WIDTH, RING_BYTES, STEP_ROWS, VOCABULARY, WAITING_BYTES,
    drafting_record_bytes,
};
use crate::refusal::{AppleRefusal, AppleResult};

use super::on_device::{HeadRows, HeadTarget, KEPT_ROWS, NanoHead, placed};
use super::{
    Answers, Call, Laid, NanoEngine, Part, Passes, Seat, Standing, Workers, floats, is_short,
    take_record,
};

/// The most rows of a pass the caller's own thread joins, some 40 us each: workers called for less are waited for longer.
const JOINED_ALONE: usize = 8;
/// The rows whose readouts each of `seats` seats may leave in one pass, beside those whose logits are asked for.
pub(super) const fn share(seats: usize) -> usize {
    let own = (KEPT_ROWS - STEP_ROWS) / if seats == 0 { 1 } else { seats };
    if own < READ_ROWS { own } else { READ_ROWS }
}

/// **What a seat keeps for the prediction head.**
#[derive(Default)]
pub(super) struct Drafting {
    /// One buffer of [`RING_BYTES`], a part of the seat's drafting record, or none.
    ring: Vec<MetalBuffer>,
    pub(super) head: HeadSeat<Vec<f32>>,
}

impl DraftsWithHead<Vec<f32>> for Seat {
    fn head_seat(&mut self) -> &mut HeadSeat<Vec<f32>> {
        &mut self.drafting.head
    }
}

impl Seat {
    /// A pass over its unsure rows failed.
    pub(super) fn forget_rows(&mut self) {
        self.waiting.forget();
        self.drafting.head.clear();
    }

    /// Whether the head can draft behind the last of its `held` positions.
    fn can_draft(&self, held: usize) -> bool {
        self.waiting.pending.is_none()
            && self.standing == Standing::Whole
            && self.drafting.head.can_draft(held)
    }
}

impl NanoEngine {
    /// **Attaches the model's prediction head**, whose image begins at `base` in `arena`.
    ///
    /// # Errors
    ///
    /// The exact plan, whose recurrence takes no row back; a head that is attached; or a tensor of the image, by name.
    pub(crate) fn attach_head(
        &mut self,
        (device, arena): (&MetalDevice, &MetalBuffer),
        head: &NanoMtpHead,
        image: (
            &std::sync::Arc<
                tenta_pool_runtime::weights::StreamArena<crate::platform::PlatformBuffer>,
            >,
            usize,
        ),
    ) -> AppleResult<()> {
        if !self.prompts_on_units() {
            return Err(AppleRefusal::NotComputed(
                "NemoChonk Nano drafts under the matrix units' plan alone".to_owned(),
            ));
        }
        if self.head.is_some() {
            return Err(AppleRefusal::NotComputed(
                "a second prediction head on one model".to_owned(),
            ));
        }
        self.head = Some(NanoHead::compile(
            device,
            head,
            image,
            &HeadTarget {
                arena,
                output: self.parts.plan.output,
                embedding: self.embedding.place(),
                suppressed: &self.suppressed,
            },
            self.decodes_over_codes(),
        )?);
        Ok(())
    }

    /// Takes the head away, and what the seats kept for it.
    pub(crate) fn detach_head(&mut self) -> AppleResult<()> {
        self.head = None;
        (0..self.seats.len()).try_for_each(|seat| {
            self.seats[seat].drafting.head.clear();
            self.drop_drafting(seat)
        })
    }

    pub(crate) const fn has_head(&self) -> bool {
        self.head.is_some()
    }

    /// The most tokens a draft proposes.
    pub(crate) const fn draft_limit(&self) -> usize {
        DRAFT_PASSES
    }

    /// Where the prompt of the seat's next prompt rows ends.
    pub(crate) fn note_prompt_end(&mut self, seat: usize, prompt_end: Option<usize>) {
        if let Some(own) = self.seats.get_mut(seat) {
            own.drafting.head.note_prompt_end(prompt_end);
        }
    }

    /// **The host's gate let the seat's request go**: the head reads nothing more of it, and its record goes back, with the
    /// next pass where rows still wait in it.
    pub(crate) fn let_go_drafting(&mut self, seat: usize) -> AppleResult<()> {
        let Some(own) = self.seats.get_mut(seat).filter(|_| self.head.is_some()) else {
            return Ok(());
        };
        own.drafting.head.let_go();
        self.drop_drafting(seat)
    }

    pub(crate) fn drafting_let_go(&self, seat: usize) -> bool {
        let own = self.seats.get(seat);
        own.is_some_and(|own| own.drafting.head.is_let_go())
    }

    /// A pass has stored the rows of `seat`: one the gate let go gives its record back.
    pub(super) fn settle_let_go(&mut self, seat: usize) -> AppleResult<()> {
        if self.seats[seat].drafting.head.is_let_go() {
            self.drop_drafting(seat)?;
        }
        Ok(())
    }

    /// Gives `seat` its drafting record, where it holds none: the room its unsure rows wait in, and the head's rows.
    pub(super) fn own_drafting(&mut self, device: &MetalDevice, seat: usize) -> AppleResult<()> {
        if !self.seats[seat].waiting.room.is_empty() {
            return Ok(());
        }
        let bytes = drafting_record_bytes(self.page);
        let sizes = [WAITING_BYTES, RING_BYTES];
        let mut made = take_record(&mut self.pool, device, bytes, &sizes)?;
        let own = &mut self.seats[seat];
        own.drafting.ring = made.split_off(1);
        own.waiting.room = made;
        Ok(())
    }

    /// Gives that record back, but for a seat whose rows wait in it.
    pub(super) fn drop_drafting(&mut self, seat: usize) -> AppleResult<()> {
        let own = &mut self.seats[seat];
        if own.waiting.rows > 0 || own.waiting.pending.is_some() || own.waiting.room.is_empty() {
            return Ok(());
        }
        own.waiting.room.clear();
        own.drafting.ring.clear();
        own.drafting.head.clear();
        self.pool.release_record(drafting_record_bytes(self.page))
    }

    /// **Keeps what a pass that ended left of its drafting seats' rows**: a verify's until its commit, any other's as the
    /// seat's own.
    pub(super) fn note_readouts(
        &mut self,
        calls: &[Call<'_>],
        parts: &[Part],
        laid: &[Laid],
        answers: &Answers,
    ) {
        const ROW: usize = MODEL_WIDTH * 4;
        let (Some(_), Passes::OnDevice(passes)) = (&self.head, &self.passes) else {
            return;
        };
        let readouts = passes.readouts();
        for (part, own) in parts.iter().zip(laid) {
            let call = &calls[part.call];
            let seat = &mut self.seats[call.seat];
            let verified = seat.waiting.pending.is_some();
            let head = &mut seat.drafting.head;
            if head.is_let_go() {
                continue;
            }
            if own.span.is_none() || (own.lost.is_some() && !verified) {
                head.clear();
                continue;
            }
            let rows = own.readouts.clone().into_iter().flatten();
            let first = part.positions.end - rows.clone().count();
            for (at, position) in rows.zip(first..) {
                let row = position - call.first;
                let pick = call.heads().contains(&position).then(|| {
                    let own = &answers.rows[answers.row(part.call, position)].1;
                    let greedy = own.picks.first().map(|own| own.token);
                    greedy.or(own.samples.first().map(|own| own.token))
                });
                // a row with no number picks no token
                let pick = pick.flatten().filter(|&own| (own as usize) < VOCABULARY);
                let readout = floats(&readouts[at * ROW..][..ROW]);
                let token = call.starts.tokens[row];
                if verified {
                    head.verified(token, readout, pick);
                } else if call.starts.is_image(row) {
                    head.saw_image(position, readout);
                } else {
                    head.saw(position, token, readout, pick);
                }
            }
        }
    }

    /// Whether the head can draft behind the last position of `seat`.
    pub(crate) fn can_draft(&self, seat: usize) -> bool {
        let own = self.seats.get(seat).filter(|_| self.head.is_some());
        own.is_some_and(|own| own.can_draft(self.pool.held(seat)))
    }

    /// **Up to `depth` tokens the head proposes for `seat` behind `token`**, and in the same passes for every other seat that has
    /// been drafting and whose next token its last pass chose, as many as it last asked for, which are answered when that seat
    /// asks: fewer than it asks for then, never more. None where the pool has no room for the seat's record.
    ///
    /// # Errors
    ///
    /// A refusal of the device: the seats it drafted for begin the head again.
    pub(crate) fn draft(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        seat: usize,
        token: u32,
        depth: usize,
    ) -> AppleResult<Vec<u32>> {
        let depth = depth.min(DRAFT_PASSES);
        if depth == 0 || !self.can_draft(seat) || token as usize >= VOCABULARY {
            return Ok(Vec::new());
        }
        let position = self.pool.held(seat);
        let head = &mut self.seats[seat].drafting.head;
        if let Some(kept) = head.asks(position, token, depth) {
            return Ok(kept);
        }
        match self.own_drafting(device, seat) {
            Err(refusal) if is_short(&refusal) => return Ok(Vec::new()),
            made => made?,
        }
        while let Some(rows) = self.seats[seat].drafting.head.owes(DRAFT_PASSES, STEP_ROWS) {
            let count = rows.len();
            self.pass(
                device,
                arena,
                &[HeadPart {
                    seat,
                    rows,
                    wants: 0,
                }],
            )?;
            self.seats[seat].drafting.head.has_read(count);
        }
        let mut asks = vec![HeadAsk {
            seat,
            position,
            token,
            depth,
        }];
        let able = self.seats.iter().enumerate().map(|(seat, own)| {
            let held = self.pool.held(seat);
            (!own.waiting.room.is_empty() && own.can_draft(held)).then_some(held)
        });
        let able = able.collect::<Vec<_>>();
        asks.extend(drafted_beside(&mut self.seats, seat, &able, STEP_ROWS));
        let begun = HeadDraft::begin(&mut self.seats, asks);
        let (mut draft, parts) = begun.ok_or(AppleRefusal::OutOfRange)?;
        match self.pass(device, arena, &parts) {
            Ok(answers) => {
                let answers = answers.into_iter().zip(&parts);
                let answers = answers.map(|(own, part)| HeadTokens::to_the_length(own, part.wants));
                draft.told(&mut self.seats, answers.collect());
                Ok(draft.end(&mut self.seats))
            }
            Err(refusal) => {
                draft.failed(&mut self.seats);
                Err(refusal)
            }
        }
    }

    /// Tests: whether `seat` holds a drafting record.
    #[cfg(test)]
    pub(crate) fn holds_drafting(&self, seat: usize) -> bool {
        !self.seats[seat].waiting.room.is_empty()
    }

    /// Tests: the `most` tokens the head proposes behind `rows` of a seat that holds nothing, each a token and the readout of the
    /// position before it, and the readout of the last of them.
    #[cfg(test)]
    pub(crate) fn head_behind(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        seat: usize,
        rows: Vec<(u32, Vec<f32>)>,
        most: usize,
    ) -> AppleResult<(Vec<u32>, Vec<f32>)> {
        self.own_drafting(device, seat)?;
        self.seats[seat].drafting.head.clear();
        let rows = rows.into_iter().map(|(token, before)| HeadRow {
            token,
            before: Some(before),
        });
        let part = HeadPart {
            seat,
            rows: rows.collect(),
            wants: most,
        };
        let answers = self.pass(device, arena, &[part])?;
        let tokens = answers.into_iter().next().ok_or(AppleRefusal::OutOfRange)?;
        let Passes::OnDevice(passes) = &self.passes else {
            return Err(AppleRefusal::OutOfRange);
        };
        let readout = floats(&passes.readouts()[..MODEL_WIDTH * 4]);
        self.seats[seat].drafting.head.clear();
        self.drop_drafting(seat)?;
        Ok((tokens, readout))
    }

    /// **The head over some rows of each seat**, which join its ring behind what it has read, and over the tokens it proposes
    /// behind them. Answers for each seat the tokens it wants, fewer where one of its rows has no number.
    fn pass(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        parts: &[HeadPart<Vec<f32>>],
    ) -> AppleResult<Vec<Vec<u32>>> {
        const ROW: usize = 2 * MODEL_WIDTH * 4;
        let (Some(head), Passes::OnDevice(passes)) = (&mut self.head, &mut self.passes) else {
            return Err(AppleRefusal::OutOfRange);
        };
        let places = parts.iter().map(|own| (own.rows.len(), own.wants));
        let places = placed(&places.collect::<Vec<_>>());
        let count = parts.iter().map(|own| own.rows.len()).sum::<usize>();
        let joined = passes.joined().get_mut(..count * ROW);
        let slots = joined.ok_or(AppleRefusal::OutOfRange)?;
        let slots = slots.as_chunks_mut::<ROW>().0.iter_mut();
        let mut own = vec![None; count];
        let every = parts.iter().map(|own| own.rows.iter()).zip(places);
        for (row, at) in every.flat_map(|(rows, at)| rows.zip(at)) {
            own[at] = Some(row);
        }
        let (embedding, weights) = (&self.embedding, arena.as_bytes());
        let every = own.into_iter().flatten().zip(slots);
        // before a seat's first row there is no readout; a row that is no number is found by the pass
        let none = vec![0.; MODEL_WIDTH];
        let join = |_, (row, slot): (&HeadRow<Vec<f32>>, &mut [u8; ROW])| {
            let token = embedding.row(weights, row.token)?;
            let mut out = vec![f32::NAN; 2 * MODEL_WIDTH];
            let before = row.before.as_ref().unwrap_or(&none);
            if head.join(&token, before, &mut out).is_none() {
                out.fill(f32::NAN);
            }
            for (bytes, value) in slot.as_chunks_mut::<4>().0.iter_mut().zip(out) {
                *bytes = value.to_le_bytes();
            }
            Some(())
        };
        let joined = if count > JOINED_ALONE {
            hand_out(&Workers, every, join)
        } else {
            hand_out(&Alone, every, join)
        };
        joined.ok_or(AppleRefusal::OutOfRange)?;
        let mut seats = self.seats.iter_mut().map(Some).collect::<Vec<_>>();
        let mut held = Vec::with_capacity(parts.len());
        for part in parts {
            let own = seats.get_mut(part.seat).and_then(Option::take);
            let own = &mut own.ok_or(AppleRefusal::OutOfRange)?.drafting;
            held.push(HeadRows {
                taken: own.head.written(),
                ring: &mut own.ring,
                rows: part.rows.len(),
                wants: part.wants,
            });
        }
        let ran = passes.run_head(device, (&self.parts, arena), head, &mut held);
        match ran {
            Ok((_, answers)) => Ok(answers.into_iter().map(Option::unwrap_or_default).collect()),
            Err(refusal) => {
                for part in parts {
                    self.seats[part.seat].drafting.head.clear();
                }
                Err(refusal)
            }
        }
    }
}
