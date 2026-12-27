// =============================================================================
// File: nano/drafting.rs
// Description: The seats of a NemoChonk Nano engine that draft with the model's own prediction head: what each keeps for it, what
//              the head has not seen yet, and the tokens it proposes behind a seat's last.
// Example: let tokens = engine.draft(device, arena, seat, last_token, 3)?;
// =============================================================================

//! What the host keeps of a seat for the head, and which seats a draft carries, is the shared crate's
//! ([`tenta_pool_runtime::head_drafts`]); a readout is a row copied to the host here. **A draft is one command buffer**: the
//! device chooses each token and lays the next row of it, so the host waits once. The draft ends where the head is unsure, and may
//! be empty.
//!
//! **A seat alone in its pass has its next draft made behind its verify, in the same call**
//! ([`super::on_device::AheadDraft`]), or behind its plain step where the last draft was empty: the device knows its own picks
//! first. When the seat asks, that draft answers, if it is the one asked for; otherwise one runs. A seat with such a draft asks for
//! nobody beside it: a request that ended leaves its seat warm, record and all, and a pass for that one would be a call of its own.
//!
//! What a seat keeps on the device is one record of the pool's: the head's rows ([`RING_BYTES`]) and the room a verify's rows
//! wait in. It is taken with the promise a request begins with, or with its first draft where no seat had drafted before, and goes
//! back with the request, or when the host's gate lets the seat go. **A pool short of it serves the seat without drafts.**

use tenta_execution_artifact::NanoMtpHead;
use tenta_pool_runtime::head_drafts::{
    CatchingUp, DraftsWithHead, HeadAsk, HeadDraft, HeadPart, HeadSeat, HeadTokens, READ_ROWS,
    RideBehind, drafted_beside, rides_behind,
};

use crate::device::{MetalBuffer, MetalDevice};
use crate::nano_price::{
    DRAFT_PASSES, MODEL_WIDTH, RING_BYTES, STEP_ROWS, VOCABULARY, WAITING_BYTES, WAITING_ROWS,
    drafting_record_bytes, extent_record_bytes,
};
use crate::refusal::{AppleRefusal, AppleResult};

use super::on_device::{AheadDraft, HeadRows, HeadTarget, KEPT_ROWS, NanoHead, in_rows, placed};
use super::ring::Covered;
use super::{
    Answers, Call, Laid, NanoEngine, Part, Passes, Seat, Standing, floats, is_short, take_record,
};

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
    /// What the rows of its last pass lie over there, until the seat keeps them.
    covered: Covered,
    pub(super) head: HeadSeat<Vec<f32>>,
    /// Tests: how often a draft made behind the seat's verify answered.
    #[cfg(test)]
    answered_behind: usize,
}

impl Drafting {
    /// **The draft to make behind `call`, the whole verify of its seat or its one row**, where the seat asks for drafts and the head
    /// has read all before it.
    pub(super) fn ahead<'a>(
        &'a mut self,
        head: &'a mut NanoHead,
        call: &Call<'a>,
    ) -> Option<AheadDraft<'a>> {
        let tokens = call.starts.tokens;
        let picked = call.picks.len() == tokens.len() && in_rows(call.picks);
        if !picked || !(1..=WAITING_ROWS).contains(&tokens.len()) || self.ring.len() != 1 {
            return None;
        }
        let head_seats = std::slice::from_mut(&mut self.head);
        let runs = [(0, call.first, tokens)];
        let rides = rides_behind(head_seats, &runs, WAITING_ROWS, DRAFT_PASSES);
        let &RideBehind { taken, wants, .. } = rides.first()?;
        self.goes_on(taken, tokens.len(), wants);
        Some(AheadDraft {
            head,
            ring: &mut self.ring,
            taken,
            tokens,
            wants,
        })
    }

    /// A request begins: the head has read nothing of it, and gives nothing of the last one back.
    pub(super) fn begin(&mut self) {
        self.head.begin();
        self.covered = Covered::default();
    }

    /// The head goes on behind `taken` rows of the seat with `rows` more, and with `wants` tokens behind those.
    fn goes_on(&mut self, taken: usize, rows: usize, wants: usize) {
        if let [ring] = &mut self.ring[..] {
            let rows = rows + wants.saturating_sub(1);
            self.covered.goes_on(ring.as_bytes_mut(), taken, rows);
        }
    }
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
            own.prompt_end = prompt_end;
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

    /// Whether `seat` holds no such record though requests verify drafts here, or a head proposes them.
    pub(super) fn lacks_drafting(&self, seat: usize) -> bool {
        (self.verifies || self.head.is_some()) && self.seats[seat].waiting.room.is_empty()
    }

    /// **Takes it for a request that begins**, whose drafts count again though the seat's last was let go, and answers whether the
    /// seat lacks none.
    pub(super) fn takes_drafting(
        &mut self,
        device: &MetalDevice,
        seat: usize,
    ) -> AppleResult<bool> {
        let head = &mut self.seats[seat].drafting.head;
        if head.is_let_go() {
            head.begin();
        }
        if !self.lacks_drafting(seat) {
            return Ok(true);
        }
        match self.own_drafting(device, seat) {
            Err(refusal) if is_short(&refusal) => Ok(false),
            made => made.map(|()| true),
        }
    }

    /// The extents its room is.
    pub(super) const fn drafting_extents(&self) -> usize {
        drafting_record_bytes(self.page).div_ceil(extent_record_bytes(self.page)) as usize
    }

    /// Gives back the record of a seat whose rows it holds none of and whose head has read nothing, and answers whether there was one:
    /// a request without drafts is served, one without extents waits.
    pub(super) fn drop_an_unread_drafting(&mut self) -> AppleResult<bool> {
        let unread = |own: &Seat| {
            let waiting = &own.waiting;
            let idle = waiting.rows == 0 && waiting.pending.is_none();
            !waiting.room.is_empty() && idle && own.drafting.head.written() == 0
        };
        let Some(seat) = self.seats.iter().position(unread) else {
            return Ok(false);
        };
        self.drop_drafting(seat).map(|()| true)
    }

    /// Gives that record back, but for a seat whose rows wait in it.
    pub(super) fn drop_drafting(&mut self, seat: usize) -> AppleResult<()> {
        let own = &mut self.seats[seat];
        if own.waiting.rows > 0 || own.waiting.pending.is_some() || own.waiting.room.is_empty() {
            return Ok(());
        }
        own.waiting.room.clear();
        own.drafting.ring.clear();
        own.drafting.covered = Covered::default();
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
        self.catching_up = CatchingUp::default();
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
                    let drawn = greedy.or(own.samples.first().map(|own| own.token));
                    drawn.or(own.judged.first().map(|own| own.token))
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
    /// asks: fewer than it asks for then, never more. None where the head is unsure of the first, or the pool has no room for the
    /// seat's record.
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
        // Rows from before the draft, which passes of their own read, as many as [`CatchingUp`] has for a round.
        while self.catching_up.takes(STEP_ROWS)
            && let Some(rows) = self.seats[seat].drafting.head.owes(DRAFT_PASSES, STEP_ROWS)
        {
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
            self.catching_up.took(count);
        }
        if self.seats[seat].drafting.head.is_behind(DRAFT_PASSES) {
            return Ok(Vec::new());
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
        let parts = draft.answered_behind(&mut self.seats, parts);
        if parts.is_empty() {
            #[cfg(test)]
            {
                self.seats[seat].drafting.answered_behind += 1;
            }
            return Ok(draft.end(&mut self.seats));
        }
        match self.pass(device, arena, &parts) {
            Ok(answers) => {
                draft.told(&mut self.seats, answers);
                Ok(draft.end(&mut self.seats))
            }
            Err(refusal) => {
                draft.failed(&mut self.seats);
                Err(refusal)
            }
        }
    }

    /// Tests: how many drafts of `seat` the device had made behind a verify when they were asked for; `keep` false drops the
    /// one that waits, so the next draft runs when it is asked for.
    #[cfg(test)]
    pub(crate) fn drafts_behind(&mut self, seat: usize, keep: bool) -> usize {
        let own = &mut self.seats[seat].drafting;
        if !keep {
            own.head.forget_behind();
        }
        own.answered_behind
    }

    /// Tests: the head has read `rows` rows of nothing before those it owes `seat`, so its ring is full that much sooner.
    #[cfg(test)]
    pub(crate) fn read_nothing(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        rows: usize,
    ) -> AppleResult<()> {
        self.own_drafting(device, seat)?;
        let own = &mut self.seats[seat].drafting;
        own.ring[0].as_bytes_mut().fill(0);
        own.head.has_read(rows);
        Ok(())
    }

    /// Tests: whether `seat` holds a drafting record.
    #[cfg(test)]
    pub(crate) fn holds_drafting(&self, seat: usize) -> bool {
        !self.seats[seat].waiting.room.is_empty()
    }

    /// Tests: the `most` tokens the head proposes behind `rows` in each of the first `seats` seats, which hold nothing, all of one
    /// pass, however unsure it is, each a token and the readout of the position before it, and the readout of the last of them.
    #[cfg(test)]
    pub(crate) fn heads_behind(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        seats: usize,
        rows: &[(u32, Vec<f32>)],
        most: usize,
    ) -> AppleResult<Vec<(Vec<u32>, Vec<f32>)>> {
        for seat in 0..seats {
            self.own_drafting(device, seat)?;
            self.seats[seat].drafting.head.clear();
        }
        let parts = (0..seats).map(|seat| {
            let rows = rows.iter().cloned();
            let rows = rows.map(|(token, before)| tenta_pool_runtime::head_drafts::HeadRow {
                position: 0,
                token,
                before: Some(before),
            });
            HeadPart {
                seat,
                rows: rows.collect(),
                wants: most,
            }
        });
        let parts = parts.collect::<Vec<_>>();
        let head = self.head.as_mut().ok_or(AppleRefusal::OutOfRange)?;
        let least = head.ends_under(0.);
        let answers = self.pass(device, arena, &parts);
        let (Some(head), Passes::OnDevice(passes)) = (&mut self.head, &self.passes) else {
            return Err(AppleRefusal::OutOfRange);
        };
        head.ends_under(least);
        answers?;
        // equal seats lie in a pass's first rows in their own order
        let answers = (0..seats).map(|seat| {
            let readout = &passes.readouts()[seat * MODEL_WIDTH * 4..][..MODEL_WIDTH * 4];
            (head.last_draft(seat, most), floats(readout))
        });
        let answers = answers.collect();
        for seat in 0..seats {
            self.seats[seat].drafting.head.clear();
            self.drop_drafting(seat)?;
        }
        Ok(answers)
    }

    /// **The head over some rows of each seat**, which join its ring behind what it has read, and over the tokens it proposes
    /// behind them. Answers for each seat the tokens it wants, fewer where the head was unsure or one of its rows has no number.
    fn pass(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        parts: &[HeadPart<Vec<f32>>],
    ) -> AppleResult<Vec<HeadTokens>> {
        let (Some(head), Passes::OnDevice(passes)) = (&mut self.head, &mut self.passes) else {
            return Err(AppleRefusal::OutOfRange);
        };
        let places = parts.iter().map(|own| (own.rows.len(), own.wants));
        let places = placed(&places.collect::<Vec<_>>());
        let rows = parts.iter().flat_map(|own| &own.rows);
        let rows = rows.zip(places.iter().flatten());
        let rows = rows.map(|(row, &at)| (at, row.token, row.before.as_deref()));
        passes.tell(head, rows)?;
        let mut seats = self.seats.iter_mut().map(Some).collect::<Vec<_>>();
        let mut held = Vec::with_capacity(parts.len());
        for part in parts {
            let own = seats.get_mut(part.seat).and_then(Option::take);
            let own = &mut own.ok_or(AppleRefusal::OutOfRange)?.drafting;
            let taken = own.head.written();
            own.goes_on(taken, part.rows.len(), part.wants);
            held.push(HeadRows {
                taken,
                ring: &mut own.ring,
                rows: part.rows.len(),
                wants: part.wants,
            });
        }
        let ran = passes.run_head(device, (&self.parts, arena), head, &mut held);
        match ran {
            Ok((_, answers)) => Ok(answers),
            Err(refusal) => {
                for part in parts {
                    self.seats[part.seat].drafting.head.clear();
                }
                Err(refusal)
            }
        }
    }
}
