// =============================================================================
// File: concurrent/tower_windows.rs
// Description: The driver's turn of a vision tower: a seated request's pictures are the first part of its prompt, one window
//              (or one segment of it, cut at a block's end) a round boundary, so decode rounds run between them
//              (ADR-0013 amendment of 2026-12-23 on a tower pass cut).
// Example: if let Some(turn) = self.window_turn(runtime)? { /* the boundary's prompt slice is taken */ }
// =============================================================================

use super::{ConcurrentServing, GapClock, Seat, Turn, slice_now, unix_ms};
use crate::error::{ServingRefusal, ServingResult};
use crate::ports::FlowRuntime;
use std::time::{Duration, Instant};
use tenta_executor::slot::RequestSlotId;

impl<R: FlowRuntime> Seat<R> {
    /// Whether a picture of this seat's prompt is still to be read by the tower: until it is, none of the prompt is
    /// written.
    pub(super) fn waits_for_a_picture(&self) -> bool {
        self.flight.picture().is_some()
    }
}

impl<R: FlowRuntime> ConcurrentServing<R> {
    /// **The seat whose picture takes this boundary**, `None` where a prompt's chunk does. Pictures and prompts stand in the
    /// slices' one order ([`Self::slice_order`]), so a short prompt goes before a picture and a seat passed over too often
    /// goes first. **The window the tower stopped in goes before any other window**, whichever seat's picture the order
    /// names: another window would give up what it has run. A prompt call cut at a layer's end goes on first.
    ///
    /// **A seat takes the room of all its pictures in the tower's pool at its first window**
    /// ([`FlowRuntime::images_have_room`]). While other seats' pictures hold that room the seat is passed over, and what
    /// the order names behind it goes on: a picture that has its room, or a prompt, whose end gives rows back. The room
    /// that comes back is offered in this same order, so a seat passed over too often is the only one that asks. Beside
    /// the seat, the refusal of pictures that never fit.
    fn window_choice(&self, runtime: &R) -> Option<(usize, Option<ServingRefusal>)> {
        if !self.seated.iter().any(Seat::waits_for_a_picture) || self.held_call().is_some() {
            return None;
        }
        let order = self.slice_order(|_| true);
        let stopped = order.iter().copied().find(|&index| {
            self.stopped_window.is_some()
                && self.seated.get(index).is_some_and(|seat| {
                    seat.waits_for_a_picture() && Some(seat.flight.request()) == self.stopped_window
                })
        });
        for index in order {
            let seat = self.seated.get(index)?;
            if !seat.waits_for_a_picture() {
                return None;
            }
            if let Some(stopped) = stopped {
                return Some((stopped, None));
            }
            match runtime.images_have_room(seat.flight.slot()) {
                Ok(true) => return Some((index, None)),
                Ok(false) => {}
                Err(refusal) => return Some((index, Some(refusal))),
            }
        }
        None
    }

    /// **One picture's window at this boundary, or the next segment of it** (ABI 91); `None` where no picture is due and the
    /// boundary is a prompt slice's. While decoders wait, the window carries what the gap leaves, as a packed call does
    /// ([`tenta_schedule::planner::GapShare`]), after a decode round where the gap is spent; with none waiting,
    /// [`tenta_schedule::planner::LONE_WINDOW_BUDGET_MS`], so that a request which arrives meanwhile is seated. A window
    /// the tower stopped in goes on at the seat's next turn. A refused window ends its request alone.
    ///
    /// Its time is no prompt chunk's: it prices none, and the prompt's rate is taken from the first chunk on. The first
    /// token's time runs from the seating, the tower included.
    pub(super) fn window_turn(&mut self, runtime: &R) -> ServingResult<Option<Option<Turn>>> {
        let choice = self.window_choice(runtime);
        for seat in &mut self.seated {
            seat.tower_wait = seat.waits_for_a_picture() && runtime.images_wait(seat.flight.slot());
        }
        let Some((chosen, refused)) = choice else {
            return Ok(None);
        };
        let began = slice_now(runtime);
        let gap = self.decoders_gap(began);
        let chosen_request = self.seated.get(chosen).map(|seat| seat.flight.request());
        let begins = chosen_request != self.stopped_window;
        let yields = |gap: GapClock| {
            gap.yields_a_round(began, Duration::ZERO) || (begins && gap.yields_a_beginning(began))
        };
        if !self.gap_yielded && gap.is_some_and(yields) {
            self.gap_yielded = true;
            return Ok(Some(None));
        }
        self.gap_yielded = false;
        let budget = gap.map_or(tenta_schedule::planner::LONE_WINDOW_BUDGET_MS, |gap| {
            gap.prompt_budget(began, Duration::ZERO)
        });
        let Some(seat) = self.seated.get_mut(chosen) else {
            return Ok(None);
        };
        let (request, slot) = (seat.flight.request(), seat.flight.slot());
        let Some(image) = seat.flight.picture() else {
            return Ok(None);
        };
        let ran = refused.map_or_else(|| runtime.encode_window(slot, image, budget), Err);
        let took = slice_now(runtime).saturating_duration_since(began);
        if gap.is_some() {
            self.gap_written = self.gap_written.saturating_add(took);
        }
        if self.packed_call_lines {
            eprintln!(
                "tenta tower_window end_unix_ms={} took_us={} slot={} patches={}x{} beside={} budget_ms={budget} answer={}",
                unix_ms(),
                took.as_micros(),
                slot.get(),
                image.grid_w,
                image.grid_h,
                gap.is_some(),
                match &ran {
                    Ok(false) => "cut",
                    Ok(true) => "whole",
                    Err(_) => "refused",
                },
            );
        }
        self.stopped_window = matches!(ran, Ok(false)).then_some(request);
        match ran {
            Ok(over) => {
                if over {
                    seat.flight.picture_written();
                }
                seat.step_busy = None;
                seat.progressed = Instant::now();
                self.count_passed_over_slots(&[slot]);
            }
            Err(refusal) => {
                self.count_passed_over_slots(&[slot]);
                if self.refused_or_waits(chosen, request, refusal, runtime)? {
                    return Ok(Some(Some(Turn::Failed { request, slot })));
                }
            }
        }
        Ok(Some(Some(Turn::Prefilled { request, slot })))
    }

    /// **Whether any seated prompt is still being written**, its pictures the first part of it. One whose pictures wait for
    /// room in the tower's pool is not: only the prompts that hold the room can give it.
    pub(super) fn a_prompt_is_being_written(&self) -> bool {
        let read = |seat: &Seat<R>| seat.waits_for_a_picture() && !seat.tower_wait;
        self.prefill_choice().is_some() || self.seated.iter().any(read)
    }

    /// **Whether anyone waits behind a prompt chunk run of `slot`'s seat**: another seat, or a request queued for one. A
    /// seat whose pictures wait for room in the tower's pool does not: it waits for that prompt's end, run or not.
    pub(super) fn others_beside(&self, slot: RequestSlotId) -> bool {
        let waits = |seat: &Seat<R>| seat.flight.slot() != slot && !seat.tower_wait;
        self.queued > 0 || self.seated.iter().any(waits)
    }
}
