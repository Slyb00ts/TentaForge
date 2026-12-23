// =============================================================================
// File: tower_words.rs
// Description: ABI 38 group 36 on Metal (ADR-0013 amendment of 2026-11-01, ADR-0065): `attach_tower` pairs a Qwen 3.8 hybrid text model or NemoChonk Nano with its vision tower model, and a prompt call's image pads take the rows the tower left in the same slot.
// Example: backend.attach_tower(&text_seat, &tower_seat)?; let call = backend.image_call(model, 0, &tokens, 0)?;
// =============================================================================

//! **The rules are shared** (`tenta_schedule::image_rows`): which pads take which rows, the runs a
//! call opens and the refusals by name (`speech-rows-mismatch`, `speech-rows-unconsumed`) are
//! decided here before any seat moves. The rows themselves are copied out of the tower seat's
//! region (one memory) so the text engine, which borrows nothing of the tower, substitutes them
//! after its embedding gather.

use super::{AppleBackend, AppleRefusal, AppleResult};
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::SeatContextRepr;
use tenta_schedule::image_rows::{CallPlan, ImageCursor, admit_step, plan_call};

/// A refusal of the pairing, named as the amendment names it (`INVALID`, no effect).
fn refused(name: &str, why: &str) -> AppleRefusal {
    AppleRefusal::NotComputed(format!("{name}: {why}"))
}

impl AppleBackend {
    /// **`stage_side_rows`** (ABI 78 group 50): a workspace word, its rows kept by the model's Metal Stream program for
    /// the next step word; a model whose step reads none, or rows of another shape, is refused with nothing kept.
    pub fn stage_side_rows(
        &mut self,
        seat: &SeatContextRepr,
        rows: tenta_device::plugin::repr::StepSideRows,
    ) -> AppleResult<()> {
        if seat.slot != 0 {
            return Err(AppleRefusal::MalformedStepPayload(
                "stage_side_rows names the workspace, slot zero",
            ));
        }
        let model = self.admit_seat(seat, GroupFunction::StageSideRows)?;
        self.engine_of_mut(model)?.stage_side_rows(rows)
    }

    /// **`attach_tower`** (ABI 38 group 36): slot `s` of the text model the first context
    /// names takes image rows from slot `s` of the vision tower the second names; a second context
    /// whose model is null detaches. Both name slot zero. Refused by name, with no effect, in the
    /// amendment's order: `tower-not-a-tower`, `text-without-images`, `tower-mismatch`,
    /// `tower-seats`, `attach-busy`; the same pairing again on empty seats is answered.
    pub fn attach_tower(
        &mut self,
        text: &SeatContextRepr,
        tower: &SeatContextRepr,
    ) -> AppleResult<()> {
        if text.slot != 0 || tower.slot != 0 {
            return Err(AppleRefusal::MalformedStepPayload(
                "attach_tower names slot zero of both workspaces",
            ));
        }
        let model = self.admit_seat(text, GroupFunction::AttachTower)?;
        if tower.model.0.raw == 0 {
            let engine = self.engine_of(model)?;
            let consumed = (0..engine.seat_count()).any(|seat| {
                engine.image_cursor(seat).consumed > 0
                    && engine
                        .seat_figures(seat)
                        .is_ok_and(|figures| figures.held_positions > 0)
            });
            if consumed {
                return Err(refused(
                    "attach-busy",
                    "a text seat holds positions that took image rows",
                ));
            }
            if let Some(lent) = self.tower_links.remove(&model) {
                self.finish_model_release(lent);
            }
            return Ok(());
        }
        if tower.security != text.security {
            return Err(AppleRefusal::MalformedStepPayload(
                "attach_tower names two security envelopes",
            ));
        }
        let tower_model = self.admit_seat(tower, GroupFunction::AttachTower)?;
        if tower_model == model {
            return Err(AppleRefusal::MalformedStepPayload(
                "attach_tower names one model as both the text model and the tower",
            ));
        }
        let text_engine = self.engine_of(model)?;
        let tower_engine = self.engine_of(tower_model)?;
        let Some((row_width, tower_seats)) = tower_engine.tower_facts() else {
            return Err(refused(
                "tower-not-a-tower",
                "the second model is not a vision tower",
            ));
        };
        let Some((hidden, _)) = text_engine.image_side() else {
            return Err(refused(
                "text-without-images",
                "the first model is neither NemoChonk Nano nor a qwen35-hybrid whose vocabulary holds the image \
                 placeholder",
            ));
        };
        if row_width != hidden {
            return Err(refused(
                "tower-mismatch",
                &format!(
                    "the tower's rows are {row_width} values wide and the text model's hidden \
                     width is {hidden}"
                ),
            ));
        }
        let text_seats = text_engine.seat_count();
        if tower_seats < text_seats {
            return Err(refused(
                "tower-seats",
                &format!("the tower holds {tower_seats} seats and the text model {text_seats}"),
            ));
        }
        let busy = (0..text_seats).any(|seat| {
            text_engine
                .seat_figures(seat)
                .is_ok_and(|figures| figures.held_positions > 0)
        }) || tower_engine.tower_busy()
            || self
                .tower_links
                .iter()
                .any(|(other, lent)| *other != model && *lent == tower_model);
        if busy {
            return Err(refused(
                "attach-busy",
                "a text seat holds positions, a tower seat holds a region, or the tower is \
                 attached to another text model",
            ));
        }
        if self.tower_links.get(&model) == Some(&tower_model) {
            return Ok(());
        }
        if let Some(previous) = self.tower_links.insert(model, tower_model) {
            self.finish_model_release(previous);
        }
        Ok(())
    }

    /// **The image plan of a prompt call of `tokens` from position `first` on seat `index` of
    /// `model`**, with the half rows its pads take, or `None` for a model with no tower attached.
    /// Refused `speech-rows-mismatch` by name when the pads do not form the runs the tower seat's
    /// windows expect; nothing is changed by a refusal.
    pub(super) fn image_call(
        &self,
        model: u64,
        index: usize,
        tokens: &[u32],
        first: usize,
    ) -> AppleResult<Option<(CallPlan, Vec<u8>)>> {
        let Some(tower) = self.tower_links.get(&model) else {
            return Ok(None);
        };
        let text = self.engine_of(model)?;
        let (_, pad) = text
            .image_side()
            .ok_or(AppleRefusal::NoEngine("the model takes no image rows"))?;
        let held = if first == 0 {
            ImageCursor::default()
        } else {
            text.image_cursor(index)
        };
        let tower_engine = self.engine_of(*tower)?;
        let (_, windows) = tower_engine
            .tower_windows(index)
            .ok_or(AppleRefusal::NoEngine("the paired model is not a tower"))?;
        let plan = plan_call(tokens, pad, first, held, &windows)
            .map_err(|refusal| AppleRefusal::NotComputed(refusal.to_string()))?;
        let rows = match plan.segments.first() {
            Some(first_segment) => tower_engine
                .tower_row_bytes(index, first_segment.row, plan.rows())
                .ok_or(AppleRefusal::OutOfRange)?,
            None => Vec::new(),
        };
        Ok(Some((plan, rows)))
    }

    /// **A step word (decode, batched, verify) on seat `index`** is refused
    /// `speech-rows-unconsumed` while its tower seat holds rows its prompt did not take.
    pub(super) fn admit_image_step(&self, model: u64, index: usize) -> AppleResult<()> {
        let Some(tower) = self.tower_links.get(&model) else {
            return Ok(());
        };
        let rows = self
            .engine_of(*tower)?
            .tower_windows(index)
            .map_or(0, |(rows, _)| rows);
        admit_step(self.engine_of(model)?.image_cursor(index), rows)
            .map_err(|refusal| AppleRefusal::NotComputed(refusal.to_string()))
    }
}
