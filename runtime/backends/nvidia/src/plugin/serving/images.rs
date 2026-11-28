// =============================================================================
// File: images.rs
// Description: Image input on a served text model (ADR-0065, ADR-0013 attach_tower amendment): the attachment of a
//              tower's rows, the planning of every pass that touches an image seat, the commit of the seat's consumed count
//              and runs, and the seat words that give them back.
// Example: served.attach_images(Some(link))?; served.stepped(&rows, false, |engine| engine.step(&rows, 1))?;
// =============================================================================

use super::{ServedModel, StepEngine, engine_failed};
use crate::engine::{EngineError, StepRow};
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use crate::plugin::image_runs::{ImageLink, SeatImages, plan_pass, publish_consumed};

/// The image state of a text model with a tower attached.
pub(crate) struct ImageSeats {
    link: ImageLink,
    hidden: usize,
    seats: Vec<SeatImages>,
}

impl<E: StepEngine> ServedModel<E> {
    /// **Attaches (or, with `None`, detaches) a tower's rows.** Refused while any seat holds positions, and for an engine that
    /// takes no image rows.
    pub(crate) fn attach_images(
        &mut self,
        link: Option<ImageLink>,
        hidden: usize,
    ) -> NvidiaResult<()> {
        self.ensure_no_positions()?;
        match link {
            None => {
                self.images = None;
                Ok(())
            }
            Some(link) => {
                if !self.engine.supports_images() {
                    return Err(NvidiaRefusal::NotComputed(
                        "text-without-images: this model takes no image rows".to_owned(),
                    ));
                }
                self.engine.prepare_images().map_err(|error| {
                    NvidiaRefusal::NotComputed(format!("text-without-images: {}", error.0))
                })?;
                let seats = vec![SeatImages::default(); self.seats.seats()];
                self.images = Some(ImageSeats {
                    link,
                    hidden,
                    seats,
                });
                Ok(())
            }
        }
    }

    /// **Refuses `attach-busy` (`INVALID` by name) while any seat holds positions**: a pairing, a repeat of it and a detach
    /// are answered only on empty seats (the conformance check `tower_attachment_check`).
    pub(crate) fn ensure_no_positions(&self) -> NvidiaResult<()> {
        if (0..self.seats.seats()).any(|seat| self.seats.held(seat) != 0) {
            return Err(NvidiaRefusal::InvalidCall(
                "attach-busy: a text seat holds positions",
            ));
        }
        Ok(())
    }

    /// **Marks this tower as paired** (`Some`: the consumed counts of the text model's seats) **or unpaired** (`None`).
    /// Refused while any seat holds rows.
    pub(crate) fn set_consumed_view(
        &mut self,
        view: Option<std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>>>,
    ) -> NvidiaResult<()> {
        if view.is_some() && (0..self.seats.seats()).any(|seat| self.engine.region_rows(seat) > 0) {
            return Err(NvidiaRefusal::InvalidCall(
                "attach-busy: a tower seat holds a region",
            ));
        }
        self.tower_consumed = view;
        Ok(())
    }

    /// Forgets the rows the text seat paired with tower seat `seat` consumed (the region they were read from is gone).
    pub(crate) fn forget_tower_consumed(&self, seat: usize) {
        if let Some(count) = self
            .tower_consumed
            .as_ref()
            .and_then(|counts| counts.get(seat))
        {
            count.store(0, std::sync::atomic::Ordering::Release);
        }
    }

    /// Whether the text seat paired with tower seat `seat` has consumed rows of it.
    pub(crate) fn tower_seat_consumed(&self, seat: usize) -> bool {
        self.tower_consumed.as_ref().is_some_and(|counts| {
            counts
                .get(seat)
                .is_some_and(|c| c.load(std::sync::atomic::Ordering::Acquire) > 0)
        })
    }

    /// Whether any named seat holds an image run, or any token is an image pad: a pass the one-pass mixed road must not take.
    pub(crate) fn touches_images<'a>(
        &self,
        seats: impl Iterator<Item = usize>,
        mut tokens: impl Iterator<Item = &'a u32>,
    ) -> bool {
        let Some(images) = &self.images else {
            return false;
        };
        let mut held = seats.into_iter();
        held.any(|seat| {
            images
                .seats
                .get(seat)
                .is_some_and(|s| !s.rope.is_plain() || s.consumed > 0)
        }) || tokens.any(|token| *token == images.link.pad)
    }

    /// **Runs one engine pass of `rows`** with the positions and image rows the attached tower implies, committing each
    /// seat's runs and consumed count when the pass has run; a model with no tower runs `body` as it was. The room the
    /// drafter's rings of the pass's seats want is made first, on the host's room road ([`Self::make_ring_room`]).
    pub(crate) fn stepped<T>(
        &mut self,
        rows: &[StepRow],
        decode: bool,
        body: impl FnOnce(&mut E) -> Result<T, EngineError>,
    ) -> NvidiaResult<T> {
        self.make_ring_room(rows.iter().map(|row| row.slot as usize))?;
        let Some(images) = &self.images else {
            return body(&mut self.engine).map_err(engine_failed("engine-step"));
        };
        let plan = plan_pass(
            &images.link,
            &images.seats,
            rows,
            images.hidden,
            decode,
            true,
        )?;
        self.engine
            .set_pass_images(plan.pass)
            .map_err(engine_failed("engine-set-pass-images"))?;
        let stepped = body(&mut self.engine);
        // a pass that did not reach its rows leaves nothing handed over
        let cleared = self.engine.set_pass_images(None);
        let value = stepped.map_err(engine_failed("engine-step"))?;
        cleared.map_err(engine_failed("engine-set-pass-images"))?;
        if let Some(images) = &mut self.images {
            for (seat, state) in plan.after {
                publish_consumed(&images.link, seat, state.consumed);
                if let Some(held) = images.seats.get_mut(seat) {
                    *held = state;
                }
            }
        }
        Ok(value)
    }

    /// **Refuses, before anything is touched, a call whose passes the rules would refuse.** `passes` are the rows of the
    /// call's passes in order, `from_zero` the seats whose run starts again at zero (their state is the empty one).
    /// Nothing is fetched and nothing committed; a model with no tower checks nothing.
    pub(crate) fn precheck_images(
        &self,
        passes: &[&[StepRow]],
        from_zero: &[usize],
        decode: bool,
    ) -> NvidiaResult<()> {
        let Some(images) = &self.images else {
            return Ok(());
        };
        let mut held = images.seats.clone();
        for seat in from_zero {
            if let Some(state) = held.get_mut(*seat) {
                *state = SeatImages::default();
            }
        }
        for rows in passes {
            let plan = plan_pass(&images.link, &held, rows, images.hidden, decode, false)?;
            for (seat, state) in plan.after {
                if let Some(slot) = held.get_mut(seat) {
                    *slot = state;
                }
            }
        }
        Ok(())
    }

    /// Forgets what `seat` took of its tower seat: its runs, its consumed count and the tower seat's hold.
    pub(crate) fn reset_images(&mut self, seat: usize) {
        if let Some(images) = &mut self.images {
            if let Some(held) = images.seats.get_mut(seat) {
                *held = SeatImages::default();
            }
            publish_consumed(&images.link, seat, 0);
        }
    }

    /// Whether `seat` holds image rows or an image run, which no prefix is published from or attached to and no seat is
    /// parked with.
    pub(crate) fn seat_has_images(&self, seat: usize) -> bool {
        self.images.as_ref().is_some_and(|images| {
            images
                .link
                .source
                .windows(seat)
                .is_ok_and(|w| !w.is_empty())
                || images
                    .seats
                    .get(seat)
                    .is_some_and(|s| !s.rope.is_plain() || s.consumed > 0)
        })
    }
}
