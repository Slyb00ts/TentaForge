// =============================================================================
// File: stream/serve.rs
// Description: The serving step logic's engine calls (`plugin::StepEngine`) on the `Stream` engine: the step and prompt
//              words over its pass, the logits and the picks of each seat's last row, the seats' recurrent pages as
//              snapshot pages (every GDN layer's state and window, the n-gram history, the seat's previous ids), the
//              seats' pages taken and given back. There is no key/value image or spill (the pool is fixed on the
//              card), no verification (the MTP drafter is F4) and no DFlash drafter.
// Example: let served = ServedModel::new(NvidiaResidentEngine::Stream(Box::new(engine)), &shape, &limits)?;
// =============================================================================

use super::step::RoutedStreamPass;
use super::{HISTORY_BYTES, NvidiaStreamEngine, SeatHistory};
use crate::engine::{EngineError, SpeculativeRun, StepRow, fail};
use crate::plugin::StepEngine;
use tenta_execution_artifact::DFlashShape;

/// The refusal of a word the stream engine has no part for yet.
fn stream_refuses(what: &str) -> EngineError {
    EngineError(format!("{what} is not built for the stream engine"))
}

/// **A seat's host history as its snapshot page ends**: its previous ids, the latest first, `u32::MAX` for none.
pub(crate) fn history_bytes(history: &SeatHistory) -> Vec<u8> {
    history
        .ngram
        .previous()
        .iter()
        .flat_map(|previous| previous.unwrap_or(u32::MAX).to_le_bytes())
        .collect()
}

/// **The history [`history_bytes`] wrote**: the ids fed oldest first, so each stands where it stood.
pub(crate) fn history_of(bytes: &[u8]) -> SeatHistory {
    let mut history = SeatHistory::default();
    for word in bytes.as_chunks::<4>().0.iter().rev() {
        let id = u32::from_le_bytes(*word);
        if id != u32::MAX {
            history.ngram.advance(id);
        }
    }
    history
}

impl NvidiaStreamEngine {
    /// **Seat `slot`'s snapshot page**: its card page's parts in [`Self::page_parts`]' order, then its previous ids
    /// (`u32::MAX` for none). A seat that holds no page answers zeros for the card's part.
    fn snapshot(&self, slot: usize) -> Result<Vec<u8>, EngineError> {
        if slot >= self.limits.seats {
            return Err(EngineError(format!("seat {slot} is outside the engine's")));
        }
        self.stream.synchronize().map_err(fail)?;
        let page = self
            .seat_pages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)[slot];
        let mut out = Vec::with_capacity(self.snapshot_bytes() as usize);
        for (buffer, bytes) in self.page_parts() {
            let at = out.len();
            out.resize(at + bytes, 0);
            if let Some(page) = page {
                buffer
                    .view(page as usize * bytes, bytes)
                    .and_then(|view| view.read(&mut out[at..]))
                    .map_err(fail)?;
            }
        }
        let history = self
            .histories
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)[slot];
        out.extend_from_slice(&history_bytes(&history));
        debug_assert_eq!(out.len() as u64, self.snapshot_bytes());
        Ok(out)
    }

    /// **Seat `slot` restored from `page`** ([`Self::snapshot`]'s bytes), its page taken where it holds none.
    fn restore(&self, slot: usize, page: &[u8]) -> Result<(), EngineError> {
        if page.len() as u64 != self.snapshot_bytes() {
            return Err(EngineError(format!(
                "a snapshot page of {} bytes; the stream engine's are {}",
                page.len(),
                self.snapshot_bytes()
            )));
        }
        let (card, ids) = page.split_at(page.len() - HISTORY_BYTES);
        let history = history_of(ids);
        let held = self.page_for(slot)?;
        self.stream.synchronize().map_err(fail)?;
        let mut at = 0;
        for (buffer, bytes) in self.page_parts() {
            buffer
                .view(held as usize * bytes, bytes)
                .and_then(|view| view.write(&card[at..at + bytes]))
                .map_err(fail)?;
            at += bytes;
        }
        self.histories
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)[slot] = history;
        Ok(())
    }
}

impl StepEngine for NvidiaStreamEngine {
    /// The seat's block-table row, kept on the host and written with each pass's rows.
    fn set_table_row(&mut self, slot: usize, row: &[u32]) -> Result<(), EngineError> {
        let width = self.limits.max_blocks;
        if slot >= self.limits.seats || row.len() > width {
            return Err(EngineError(format!(
                "a table row of {} blocks for seat {slot}; the engine holds {} seats of {width}",
                row.len(),
                self.limits.seats
            )));
        }
        let at = slot * width;
        self.tables[at..at + row.len()].copy_from_slice(row);
        self.tables[at + row.len()..at + width].fill(0);
        Ok(())
    }

    /// The seat's page zeroed and its history emptied: a step from position zero starts a new sequence.
    fn reset_slot(&self, slot: usize) -> Result<(), EngineError> {
        self.stream.synchronize().map_err(fail)?;
        self.reset(slot)
    }

    /// The seat's page zeroed and given back.
    fn release_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.stream.synchronize().map_err(fail)?;
        self.release(slot)
    }

    fn acquire_state(&self, slot: usize) -> Result<(), EngineError> {
        self.page_for(slot).map(|_| ())
    }

    fn state_pages_missing(&self, seats: &[usize]) -> usize {
        self.pages_missing(seats)
    }

    fn state_pages_free(&self) -> usize {
        self.free_pages()
    }

    fn step(&mut self, rows: &[StepRow], per_seat: usize) -> Result<(), EngineError> {
        self.pass(
            rows,
            per_seat,
            RoutedStreamPass {
                prompt: false,
                head: true,
            },
        )
    }

    /// A prompt word runs the prompt delta rule, one row a seat included; a headless chunk computes no logits.
    fn step_prompt(
        &mut self,
        rows: &[StepRow],
        per_seat: usize,
        headless: bool,
    ) -> Result<(), EngineError> {
        self.pass(
            rows,
            per_seat,
            RoutedStreamPass {
                prompt: true,
                head: !headless,
            },
        )
    }

    fn step_headless(&mut self, rows: &[StepRow], per_seat: usize) -> Result<(), EngineError> {
        self.pass(
            rows,
            per_seat,
            RoutedStreamPass {
                prompt: per_seat > 1,
                head: false,
            },
        )
    }

    fn admit_group_origin(&self, firsts: &[u32]) -> Result<(), EngineError> {
        let group = tenta_schedule::DELTA_GROUP_TOKENS as u32;
        match firsts.iter().find(|first| !first.is_multiple_of(group)) {
            None => Ok(()),
            Some(first) => Err(EngineError(format!(
                "group-origin: a prompt run of a recurrent model starts at position {first}, not a multiple of \
                 {group}"
            ))),
        }
    }

    fn logits(&self, row: usize) -> Result<Vec<f32>, EngineError> {
        self.logits_of(row)
    }

    fn greedy_picks(&mut self, rows: usize) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        self.greedy(rows).map(Some)
    }

    fn sampled_picks(
        &mut self,
        picks: &[(u32, tenta_device::plugin::repr::SamplingParamsRepr)],
    ) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        self.sampled(picks).map(Some)
    }

    fn snapshot_page_bytes(&self) -> u64 {
        self.snapshot_bytes()
    }

    fn snapshot_slot(&self, slot: usize) -> Result<Vec<u8>, EngineError> {
        self.snapshot(slot)
    }

    fn snapshot_slot_window(
        &self,
        slot: usize,
        offset: usize,
        window: &mut [u8],
    ) -> Result<(), EngineError> {
        let page = self.snapshot(slot)?;
        let part = offset
            .checked_add(window.len())
            .and_then(|end| page.get(offset..end))
            .ok_or_else(|| EngineError("a window past the snapshot page".into()))?;
        window.copy_from_slice(part);
        Ok(())
    }

    fn restore_slot(&self, slot: usize, page: &[u8]) -> Result<(), EngineError> {
        self.restore(slot, page)
    }

    /// None: the engine answers `defers_steps` false, so every step runs at its enqueue and none stays on the card.
    fn card_steps(&self) -> Option<&crate::driver::CardSteps> {
        None
    }

    fn kv_image_bytes(&self, _blocks: usize) -> u64 {
        0
    }

    fn export_blocks(
        &self,
        _blocks: &[u32],
        _start: usize,
        _window: &mut [u8],
    ) -> Result<(), EngineError> {
        Err(stream_refuses("a key/value export"))
    }

    fn spill_blocks(&mut self, _moves: &[(u32, u32)]) -> Result<(), EngineError> {
        Err(stream_refuses("a key/value spill"))
    }

    fn enable_verify(&mut self, _lanes: usize) -> Result<(), EngineError> {
        Err(stream_refuses("verification (the MTP drafter's road, F4)"))
    }

    fn verify_step(&mut self, _runs: &[SpeculativeRun]) -> Result<(), EngineError> {
        Err(stream_refuses("verification (the MTP drafter's road, F4)"))
    }

    fn commit_verified(&mut self, _commits: &[(u32, usize)]) -> Result<(), EngineError> {
        Err(stream_refuses("verification (the MTP drafter's road, F4)"))
    }

    fn cancel_verify(&mut self, _slot: u32) {}

    fn attach_dflash(&mut self, _shape: &DFlashShape, _image: &[u8]) -> Result<(), EngineError> {
        Err(stream_refuses("the DFlash drafter"))
    }

    fn detach_dflash(&mut self) {}

    fn dflash_can_draft(&self, _slot: usize, _positions: usize) -> bool {
        false
    }

    fn dflash_block(&self) -> usize {
        0
    }

    fn dflash_start_at(&mut self, _slot: usize, _position: usize) {}

    fn dflash_draft(
        &mut self,
        _seat: u32,
        _anchor: u32,
        _want: usize,
        _held: &[usize],
    ) -> Result<Vec<u32>, EngineError> {
        Err(stream_refuses("the DFlash drafter"))
    }
}
