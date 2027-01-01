// =============================================================================
// File: nano/snapshots.rs
// Description: The prefix handles of a NemoChonk Nano engine (ABI groups 28 and 29): the extents a handle holds beside its seat's
//              own, the page of recurrent state a seat goes on from, and the one a prompt pass keeps as it reads on.
// Example: let page = engine.take_kept(0, positions); engine.attach_state(device, 1, positions, &blocks, page.as_bytes())?;
// =============================================================================

//! **A handle is the extents under its positions and a page**: the matrix and the convolution history of each recurrent block,
//! in block order, as the rows of those positions left them. The page is charged as a record of the pool's budget; the extents
//! are shared ([`super::extents`]), so a second seat behind the same beginning copies the page and, once it writes, one extent.
//!
//! A handle ends on a multiple of [`tenta_schedule::nemochonk::SNAPSHOT_GRID`] positions: where its seat stands, or at the one position inside a prompt
//! that the shared [`kept_snapshot`] names. The pass that reads over that position runs the recurrence of the seat's rows in
//! two parts there and copies the state between them ([`Kept`]); its products take all the rows at once, as ever. A seat that
//! attached a handle goes on from its end. The page such a pass writes is one set aside at the seat's promise, where the host can
//! still give an idle prefix back for it: inside a pass a full pool has none to give. Every bit is a cold seat's, for a row's bits do not say where a prompt was cut. The
//! extents hold the prediction head's rows too, so behind a handle it goes on from them; the first row there
//! is read beside zeros, for a handle keeps no readout of the one before it.

use tenta_schedule::nemochonk::kept_snapshot;

use crate::device::{MetalBuffer, MetalDevice};
use crate::nano_price::{CUT_SEATS, HISTORY_BYTES, MATRIX_BYTES, RECURRENT_BLOCKS, extents};
use crate::refusal::{AppleRefusal, AppleResult};

use super::{Call, EXTENT_BLOCKS, NanoEngine, Standing, is_short, take_record};

/// The pages set aside for the prompts to come: one for each seat whose prompt a cut call reads.
const SET_ASIDE: usize = CUT_SEATS;

/// **The state of a seat at the one position of its prompt the host may ask for**, there until the host takes it, the seat gets
/// another prompt or is given back.
pub(super) struct Kept {
    pub(super) at: usize,
    /// Whether the pass that writes it has ended.
    pub(super) written: bool,
    /// One buffer of a page, or none while a pass borrows it.
    pub(super) page: Vec<MetalBuffer>,
}

impl NanoEngine {
    // ---- the state kept inside a pass ------------------------------------------------------------

    /// Whether prompt passes keep a state: where the units run them and the host's store is on. Without either what they kept
    /// goes.
    pub(crate) fn keep_snapshots(&mut self, on: bool) -> AppleResult<()> {
        self.keeps = on && self.prompts_on_units();
        if self.keeps {
            return Ok(());
        }
        (0..self.seats.len()).try_for_each(|seat| self.drop_kept(seat))?;
        while self.drop_a_page()? {}
        Ok(())
    }

    /// Whether a snapshot may stand inside a pass.
    pub(crate) const fn snapshots_in_pass(&self) -> bool {
        self.prompts_on_units()
    }

    /// The bytes of the pages kept and set aside, each a record the pool gets back once no idle prefix has room to give.
    pub(super) fn page_bytes_held(&self) -> u64 {
        let kept = self.seats.iter().filter(|own| own.kept.is_some()).count();
        let page = self.pool.budget().map_or(0, |own| own.granule());
        (kept + self.aside.len()) as u64
            * crate::seats::paged(Self::snapshot_page_bytes(), page.max(1))
    }

    /// The page `seat` keeps goes to those set aside, or back to the pool.
    pub(super) fn drop_kept(&mut self, seat: usize) -> AppleResult<()> {
        let Some(kept) = self.seats[seat].kept.take() else {
            return Ok(());
        };
        if kept.page.is_empty() {
            // the pass that borrowed it did not give it back
            let bytes = self.snapshot_record_bytes().unwrap_or(0);
            return self.pool.release_record(bytes);
        }
        self.aside.extend(kept.page);
        while self.aside.len() > if self.keeps { SET_ASIDE } else { 0 } {
            self.drop_a_page()?;
        }
        Ok(())
    }

    /// Gives back one page set aside or that nobody took, and answers whether there was one. A pass that has not ended keeps its
    /// own.
    pub(super) fn drop_a_page(&mut self) -> AppleResult<bool> {
        if self.aside.pop().is_none() {
            let whole = |own: &Kept| own.written;
            let mut seats = self.seats.iter();
            let seat = seats.position(|own| own.kept.as_ref().is_some_and(whole));
            let Some(_) = seat.and_then(|seat| self.seats[seat].kept.take()) else {
                return Ok(false);
            };
        }
        let bytes = self.snapshot_record_bytes().unwrap_or(0);
        self.pool.release_record(bytes).map(|()| true)
    }

    /// **Sets pages aside for the prompts to come**, as many as there is room for, and answers whether that is all of them.
    pub(super) fn set_aside(&mut self, device: &MetalDevice) -> AppleResult<bool> {
        let bytes = self.snapshot_record_bytes().unwrap_or(0);
        while !self.all_aside() {
            let sizes = [Self::snapshot_page_bytes()];
            match take_record(&mut self.pool, device, bytes, &sizes) {
                Err(refusal) if is_short(&refusal) => return Ok(false),
                made => self.aside.extend(made?),
            }
        }
        Ok(true)
    }

    /// Whether the next prompts have all their pages, or keep none.
    pub(super) const fn all_aside(&self) -> bool {
        !self.keeps || self.aside.len() >= SET_ASIDE
    }

    /// The extents a page's room is, or none without a budget.
    pub(super) fn page_extents(&self) -> usize {
        let page = self.snapshot_record_bytes().unwrap_or(0);
        usize::try_from(page.div_ceil(self.extents.charged())).unwrap_or(0)
    }

    /// What the pages count as free room: nothing while the host has an idle prefix to give first.
    pub(super) fn pages_to_give(&self) -> u64 {
        if self.extents.held_by_handles() > 0 {
            return 0;
        }
        self.page_bytes_held()
    }

    /// **Whether a shortage is the host's to end before a page set aside goes**: a prefix handle holds extents no seat does, and
    /// since the last such answer to `seat` one was given back. A host that has none to give asks again and gets the pages.
    pub(super) fn asks_for_a_prefix(&mut self, seat: usize) -> bool {
        let beside = (seat, self.extents.held_by_handles());
        let asks = beside.1 > 0 && self.asked_beside != Some(beside);
        self.asked_beside = asks.then_some(beside);
        asks
    }

    /// **Readies the page of a prompt's rows**, where the position to keep lies among them or is their end. One kept of another
    /// prompt goes; one that lies before these rows of the same prompt stays. With no page set aside and no room for one none is
    /// kept.
    pub(super) fn ready_kept(&mut self, device: &MetalDevice, call: &Call<'_>) -> AppleResult<()> {
        let Some(end) = call.prompt_end.filter(|_| self.keeps) else {
            return Ok(());
        };
        let point = kept_snapshot(end as u64).and_then(|at| usize::try_from(at).ok());
        let here = |at: &usize| call.first < *at && *at <= call.end();
        let Some(at) = point.filter(here) else {
            let own = self.seats[call.seat].kept.as_ref();
            let same = call.first > 0 && own.is_none_or(|own| Some(own.at) == point);
            return if same {
                Ok(())
            } else {
                self.drop_kept(call.seat)
            };
        };
        let page = match self.seats[call.seat].kept.take() {
            Some(own) => own.page,
            None => {
                if self.aside.is_empty() {
                    self.set_aside(device)?;
                }
                if self.aside.is_empty() && self.call_the_loan_in()? {
                    self.set_aside(device)?;
                }
                match self.aside.pop() {
                    Some(own) => vec![own],
                    None => return Ok(()),
                }
            }
        };
        self.seats[call.seat].kept = Some(Kept {
            at,
            written: false,
            page,
        });
        Ok(())
    }

    /// The rows of `call` have run: a page they wrote is whole, where every one of them had numbers.
    pub(super) fn kept_by(&mut self, call: &Call<'_>) {
        let own = &mut self.seats[call.seat];
        let whole = own.standing == Standing::Whole;
        if let Some(kept) = &mut own.kept
            && call.first < kept.at
            && kept.at <= call.end()
        {
            kept.written = whole;
        }
    }

    /// **Hands the state of `seat` at `positions` over**, a page charged as [`Self::snapshot_record_bytes`] says, or none where
    /// no pass kept it.
    pub(crate) fn take_kept(&mut self, seat: usize, positions: usize) -> Option<MetalBuffer> {
        let own = self.seats.get_mut(seat)?;
        let kept = own.kept.take_if(|own| own.written && own.at == positions)?;
        let page = kept.page.into_iter().next()?;
        self.handle_pages += self.snapshot_record_bytes().unwrap_or(0);
        Some(page)
    }

    // ---- a handle --------------------------------------------------------------------------------

    /// The bytes of one page.
    pub(crate) const fn snapshot_page_bytes() -> usize {
        RECURRENT_BLOCKS * (MATRIX_BYTES + HISTORY_BYTES)
    }

    /// What a page is charged under the pool's budget, or none without one.
    pub(crate) fn snapshot_record_bytes(&self) -> Option<u64> {
        let granule = self.pool.budget()?.granule();
        Some(crate::seats::paged(Self::snapshot_page_bytes(), granule))
    }

    /// Charges a page of `bytes`, or refuses it with nothing taken.
    pub(crate) fn hold_snapshot_record(
        &mut self,
        device: &MetalDevice,
        bytes: u64,
    ) -> AppleResult<()> {
        self.take_from_the_loan(device, bytes, &[]).map(drop)?;
        self.handle_pages += bytes;
        Ok(())
    }

    pub(crate) fn release_snapshot_record(&mut self, bytes: u64) -> AppleResult<()> {
        self.handle_pages = self.handle_pages.saturating_sub(bytes);
        self.pool.release_record(bytes)
    }

    /// Whether a prompt cut on the grid answers the uncut prompt's bits, and one may begin wherever its seat stands: on the
    /// matrix units, whose every row the cut tests hold to that.
    pub(crate) const fn standing_cut_exact(&self) -> bool {
        self.prompts_on_units()
    }

    /// Whether there is a state of `seat` at `positions`: a pass kept it, or the seat stands there, and no row waits apart.
    /// Every row of the seat had numbers.
    pub(crate) fn gives_snapshot(&self, seat: usize, positions: usize) -> bool {
        self.seats.get(seat).is_some_and(|own| {
            let kept = own.kept.as_ref();
            let stands = self.pool.held(seat) == positions
                && !own.state.is_empty()
                && own.waiting.rows == 0
                && own.waiting.pending.is_none();
            own.standing == Standing::Whole
                && (stands || kept.is_some_and(|own| own.written && own.at == positions))
        })
    }

    /// The page of `seat` where it stands.
    pub(crate) fn snapshot_state(&self, seat: usize) -> AppleResult<Vec<u8>> {
        self.pool.admit(seat)?;
        if !self.gives_snapshot(seat, self.pool.held(seat)) {
            return Err(AppleRefusal::NotComputed(
                "a snapshot of a NemoChonk Nano seat whose state is not its rows'".to_owned(),
            ));
        }
        let mut page = Vec::with_capacity(Self::snapshot_page_bytes());
        let state = self.seats[seat].state.as_flattened().iter();
        state.for_each(|own| page.extend_from_slice(own.as_bytes()));
        Ok(page)
    }

    /// **Another holder of the extents under the first `positions` of `seat`**, which goes on in them.
    pub(crate) fn share(&mut self, seat: usize, positions: usize) -> AppleResult<Vec<u32>> {
        self.pool.admit(seat)?;
        if positions == 0 || positions > self.pool.held(seat) {
            return Err(AppleRefusal::NotComputed(
                "a handle of more positions than its NemoChonk Nano seat holds".to_owned(),
            ));
        }
        self.show(seat, positions);
        self.extents.share(seat, positions)
    }

    /// **The empty `seat` stands at `positions`**, on the extents `shared` and with the state of `page`.
    pub(crate) fn attach_state(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        positions: usize,
        shared: &[u32],
        page: &[u8],
    ) -> AppleResult<()> {
        self.pool.admit(seat)?;
        if page.len() != Self::snapshot_page_bytes()
            || shared.len() != extents(positions)
            || positions > self.window
            || self.pool.held(seat) != 0
        {
            return Err(AppleRefusal::NotComputed(
                "a handle that is not the beginning of this empty seat".to_owned(),
            ));
        }
        self.give_up(seat)?;
        self.drop_kept(seat)?;
        self.own_state(device, seat)?;
        // those it was promised hold nothing
        self.keep(seat, 0)?;
        self.extents.adopt(seat, positions, shared)?;
        if let Some(own) = &mut self.mixer {
            own.mixer.clear(seat);
        }
        let own = &mut self.seats[seat];
        own.forget();
        own.drafting.viewed = positions;
        own.written = true;
        let mut rest = page;
        for buffer in own.state.as_flattened_mut() {
            let (part, behind) = rest.split_at(MetalBuffer::as_bytes(buffer).len());
            buffer.as_bytes_mut().copy_from_slice(part);
            rest = behind;
        }
        self.pool.set_held(seat, positions);
        Ok(())
    }

    /// Gives a handle's extents back, and answers how many blocks of sixteen positions nobody holds any more.
    pub(crate) fn unshare(&mut self, shared: &[u32]) -> AppleResult<usize> {
        let given = self.extents.unshare(&mut self.pool, shared)?;
        self.settle_extents();
        Ok(given * EXTENT_BLOCKS)
    }

    /// How many such blocks a handle of `shared` and the `seat` each hold alone, the room of the handle's page of `charged` bytes
    /// among its own: a page is as large as three extents, so a short prompt's handle is mostly its page.
    pub(crate) fn prefix_holding(
        &self,
        shared: &[u32],
        charged: u64,
        seat: usize,
    ) -> (usize, usize) {
        let [handle, seat] = self.extents.held_alone(shared, seat);
        let page = usize::try_from(charged / self.extents.charged()).unwrap_or(0);
        ((handle + page) * EXTENT_BLOCKS, seat * EXTENT_BLOCKS)
    }

    /// Tests: the extents seats and handles hold, and the pages kept that nobody took.
    #[cfg(test)]
    pub(crate) fn extents_and_pages(&self) -> [usize; 2] {
        let kept = self.seats.iter().filter(|own| own.kept.is_some());
        [self.extents.in_use(), kept.count()]
    }

    /// Tests: the pages set aside.
    #[cfg(test)]
    pub(crate) const fn pages_aside(&self) -> usize {
        self.aside.len()
    }
}
