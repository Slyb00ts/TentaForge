// =============================================================================
// File: held/tails.rs
// Description: The pass scratch's growable step-buffer tails (the coordinator's design of 2026-12-08, ADR-0067 note of
//              2026-12-08): a step buffer whose bytes grow with a pass's rows is reserved in address space at the widest
//              offered word and mapped at the floor word at the build (counted as a step buffer); the rows past the floor
//              are mapped from the one budget `P` while a seat seated wider writes its prompt and unmapped when none does.
// Example: let mut tails = StepTails::new(256, 1_024); let x = tails.zeros(card, floor_bytes, widest_bytes)?;
// =============================================================================

use std::sync::Arc;

use super::{GRANULE, HeldKind, counted};
use crate::driver::{Card, DeviceBuffer, GrowableBuffer};

/// **Which step buffers have a tail**: the one rule the build ([`StepTails::zeros`]) and the working set's price
/// ([`held_at_the_floor`]) read, an engine's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TailRule {
    /// A buffer of at least a granule at the floor (a buffer of its own allocation, so its tail is whole granules of its
    /// own): the dense engines', whose floor is a word of hundreds of rows.
    FloorGranule,
    /// A buffer of at least two granules at the widest word, its floor mapped in whole granules of its own: the Stream
    /// engine's, whose floor of 128 rows leaves many buffers under a granule that a 2,048-row pass makes sixteen times
    /// wider (kept whole at the widest they would be a permanent part of almost 200 MB).
    WideGranules,
}

/// **Whether a step buffer of `floor` bytes at `rows.0` rows and `widest` bytes at `rows.1` rows has a tail** under
/// `rule`: the floor narrower than the widest word, the buffer's bytes a whole count a row and the same count at both, and
/// as large as the rule asks.
#[must_use]
pub(crate) const fn grows(
    floor: u64,
    widest: u64,
    (floor_rows, widest_rows): (usize, usize),
    rule: TailRule,
) -> bool {
    let large = match rule {
        TailRule::FloorGranule => floor >= GRANULE,
        TailRule::WideGranules => widest >= 2 * GRANULE,
    };
    floor_rows > 0
        && floor_rows < widest_rows
        && large
        && floor.is_multiple_of(floor_rows as u64)
        && widest == floor / floor_rows as u64 * widest_rows as u64
}

/// **The bytes each step buffer holds at the build** where `floor` and `widest` are its sizes at the two words' rows: a
/// buffer with a tail ([`grows`]) its floor's, every other its widest's. What the working set prices as the pass
/// scratch (each then an allocation by `held_allocations`' rule).
#[must_use]
pub(crate) fn held_at_the_floor(
    floor: &[u64],
    widest: &[u64],
    rows: (usize, usize),
    rule: TailRule,
) -> Vec<u64> {
    floor
        .iter()
        .zip(widest)
        .map(|(&low, &high)| match (grows(low, high, rows, rule), rule) {
            (false, _) => high,
            (true, TailRule::FloorGranule) => low,
            // its floor mapped in whole granules, an allocation of its own
            (true, TailRule::WideGranules) => low.next_multiple_of(GRANULE),
        })
        .collect()
}

/// One step buffer's tail: its reservation (the widest word's bytes) and its bytes a row.
struct Tail {
    buffer: GrowableBuffer,
    per_row: u64,
}

impl Tail {
    /// The end of the tail's mapped bytes at a pass of `rows` rows, in whole granules, at most the reservation.
    fn end(&self, rows: usize) -> usize {
        let granule = self.buffer.granule() as u64;
        usize::try_from((self.per_row * rows as u64).next_multiple_of(granule))
            .unwrap_or(usize::MAX)
            .min(self.buffer.reserved())
    }
}

/// **An engine's growable step buffers**: each reserved at the widest word, mapped at the floor at the build, and mapped
/// past it to the rows a wider pass takes ([`Self::map_to`]); a pass is never wider than [`Self::mapped_rows`].
pub(crate) struct StepTails {
    rule: TailRule,
    floor_rows: usize,
    widest_rows: usize,
    mapped_rows: usize,
    tails: Vec<Tail>,
}

impl StepTails {
    /// The tails of a build whose permanent scratch holds `floor_rows` rows and whose widest pass `widest_rows`; with
    /// `floor_rows` at or past the widest no buffer grows and every buffer is a plain step buffer.
    #[must_use]
    pub(crate) const fn new(floor_rows: usize, widest_rows: usize) -> Self {
        Self::under(TailRule::FloorGranule, floor_rows, widest_rows)
    }

    /// [`Self::new`] under `rule`.
    #[must_use]
    pub(crate) const fn under(rule: TailRule, floor_rows: usize, widest_rows: usize) -> Self {
        Self {
            rule,
            floor_rows,
            widest_rows,
            mapped_rows: if floor_rows < widest_rows {
                floor_rows
            } else {
                widest_rows
            },
            tails: Vec::new(),
        }
    }

    /// The rows the permanent scratch holds.
    #[must_use]
    pub(crate) const fn floor_rows(&self) -> usize {
        self.floor_rows
    }

    /// The rows one pass may carry now: the floor's, or the word the tails are mapped to.
    #[must_use]
    pub(crate) const fn mapped_rows(&self) -> usize {
        self.mapped_rows
    }

    /// Whether any buffer grows.
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.tails.is_empty()
    }

    /// **A zeroed step buffer of `widest` bytes at the widest word, `floor` at the floor**: with a tail ([`grows`]) a
    /// reservation of the widest bytes with the floor's mapped (counted as a step buffer at the floor's bytes), else a
    /// plain step buffer of the widest bytes ([`super::step_zeros`]).
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn zeros(
        &mut self,
        card: &Arc<Card>,
        floor: u64,
        widest: u64,
    ) -> super::super::R<DeviceBuffer> {
        let widest_bytes = usize::try_from(widest).map_err(super::super::fail)?;
        if !grows(
            floor,
            widest,
            (self.floor_rows, self.widest_rows),
            self.rule,
        ) {
            return super::step_zeros(card, widest_bytes);
        }
        // one extent the whole reservation, so a tail's map is one run and its unmap gives it back whole
        let buffer = card
            .reserve_growable(widest_bytes, widest_bytes)
            .map_err(super::super::fail)?;
        let mut tail = Tail {
            buffer,
            per_row: floor / self.floor_rows as u64,
        };
        // the floor's rows in whole granules (a floor of a granule or more is whole granules already)
        let floor_bytes = tail.end(self.floor_rows);
        let _ = counted(card, HeldKind::Steps, floor_bytes, |card| {
            card.reserve_growable(super::SMALL_RESERVATION, GRANULE as usize)
        })?;
        tail.buffer
            .map(0, floor_bytes)
            .map_err(super::super::fail)?;
        let view = tail.buffer.buffer();
        self.tails.push(tail);
        Ok(view)
    }

    /// **The bytes the tails take past the floor at a pass of `rows` rows** (at most the widest).
    #[must_use]
    pub(crate) fn bytes_at(&self, rows: usize) -> u64 {
        let rows = rows.clamp(self.floor_rows, self.widest_rows);
        self.tails
            .iter()
            .map(|tail| (tail.end(rows) - tail.end(self.floor_rows)) as u64)
            .sum()
    }

    /// The bytes mapped past the floor now.
    #[must_use]
    pub(crate) fn mapped_past_the_floor(&self) -> u64 {
        self.bytes_at(self.mapped_rows)
    }

    /// **Charges every later map of the tails to `account`** (the workspace's account of the card's ledger, `P`): the
    /// floor's bytes stay the step buffers' own count.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn attach_account(
        &mut self,
        account: &Arc<tenta_cache::device_ledger::Account>,
    ) -> super::super::R<()> {
        if self.mapped_rows > self.floor_rows {
            return Err(super::super::EngineError(
                "the pass scratch's tails are charged before any map past the floor".into(),
            ));
        }
        for tail in &mut self.tails {
            // (the floor's bytes are counted among the step buffers: only the maps past it are `P`'s)
            tail.buffer.charge_later_maps(Arc::clone(account));
        }
        Ok(())
    }

    /// **Zeroes every tail's rows past the floor that are mapped** (a spare taken again: a pass reads a row past its own
    /// only as a tile's padding, and reads it as a fresh map leaves it).
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn zero_past_the_floor(&self) -> super::super::R<()> {
        for tail in &self.tails {
            let (from, to) = (tail.end(self.floor_rows), tail.end(self.mapped_rows));
            if to > from {
                tail.buffer
                    .buffer()
                    .alias(from, to - from)
                    .and_then(|view| view.fill(0))
                    .map_err(super::super::fail)?;
            }
        }
        Ok(())
    }

    /// **Maps every tail to a pass of `rows` rows** (at most the widest), all or nothing: `false` with nothing mapped where
    /// the budget or the card cannot back it now, the tails standing as they were. A narrower `rows` maps nothing.
    ///
    /// # Errors
    /// A driver refusal that is not for room.
    pub(crate) fn map_to(&mut self, rows: usize) -> super::super::R<bool> {
        let rows = rows.min(self.widest_rows);
        if rows <= self.mapped_rows {
            return Ok(true);
        }
        let before = self.mapped_rows;
        for index in 0..self.tails.len() {
            let tail = &mut self.tails[index];
            let (from, to) = (tail.end(before), tail.end(rows));
            if let Err(refused) = tail.buffer.map(from, to - from) {
                let room = refused.is_budget_short()
                    || refused.name == crate::driver::ROOM_PRECHECK_SHORT
                    || refused.code == crate::driver::ffi::CUDA_ERROR_OUT_OF_MEMORY;
                for tail in &mut self.tails[..=index] {
                    let (from, to) = (tail.end(before), tail.end(rows));
                    tail.buffer
                        .unmap(from, to - from)
                        .map_err(super::super::fail)?;
                }
                return if room {
                    Ok(false)
                } else {
                    Err(super::super::fail(refused))
                };
            }
        }
        self.mapped_rows = rows;
        Ok(true)
    }

    /// **Unmaps every tail back to the floor** (each unmap waits for the card's work first), answering the bytes given
    /// back.
    ///
    /// # Errors
    /// A driver refusal of the unmap's wait.
    pub(crate) fn unmap_to_the_floor(&mut self) -> super::super::R<u64> {
        let mut freed = 0;
        for tail in &mut self.tails {
            let (from, to) = (tail.end(self.floor_rows), tail.end(self.mapped_rows));
            freed += tail
                .buffer
                .unmap(from, to - from)
                .map_err(super::super::fail)? as u64;
        }
        self.mapped_rows = self.floor_rows;
        Ok(freed)
    }
}

impl Drop for StepTails {
    /// The tails' maps past the floor go back to `P` and the charge ends, so the floor's bytes, counted among the step
    /// buffers, are never given back through `P`'s account when the reservations drop.
    fn drop(&mut self) {
        if let Err(refused) = self.unmap_to_the_floor() {
            eprintln!(
                "tenta-backend-nvidia pass_scratch_unmap=refused at=drop refusal={refused:?}"
            );
        }
        for tail in &mut self.tails {
            tail.buffer.detach_account();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A buffer grows only where its bytes are a whole count a row at both words and a granule at the floor**: the
    /// logits of the 31B (262,144 `f32` a row) and its hidden rows grow; a buffer under a granule at the floor, one whose
    /// bytes do not follow its rows (the attention workspace), and a pool of one word do not. Priced at the floor where it
    /// grows, at the widest elsewhere.
    ///
    /// **Mutation caught:** a small buffer given a tail (its floor shares the small reservation), or a fixed buffer priced
    /// at the floor.
    #[test]
    fn a_step_buffer_grows_only_where_its_bytes_follow_its_rows() {
        let rows = (256, 1_024);
        let logits = 262_144 * 4;
        let hidden = 5_376 * 4;
        let floor = [logits * 256, hidden * 256, 16 * 256, 9 << 20];
        let widest = [logits * 1_024, hidden * 1_024, 16 * 1_024, 9 << 20];
        let held = held_at_the_floor(&floor, &widest, rows, TailRule::FloorGranule);
        assert_eq!(held, [logits * 256, hidden * 256, 16 * 1_024, 9 << 20]);
        assert!(!grows(
            logits * 256,
            logits * 1_024,
            (1_024, 1_024),
            TailRule::FloorGranule
        ));
        assert!(
            !grows(16 * 256, 16 * 1_024, rows, TailRule::FloorGranule),
            "under a granule at the floor"
        );
    }

    /// **Under the Stream engine's rule a buffer grows where it reaches two granules at the widest word**, its floor priced
    /// in whole granules: a hidden row of 2,048 `f32` (1 MiB at 128 rows, 16 MiB at 2,048) grows and is priced at one
    /// granule; a buffer under two granules at the widest stays whole.
    ///
    /// **Mutation caught:** the floor rule kept for the Stream engine (its 1 MiB floors kept whole at 16 MiB), or a grown
    /// floor priced at its bytes rather than its granule.
    #[test]
    fn under_the_wide_rule_a_buffer_grows_where_the_widest_reaches_two_granules() {
        let rows = (128, 2_048);
        let hidden = 2_048 * 4;
        let floor = [hidden * 128, 128 * 128, 9 << 20];
        let widest = [hidden * 2_048, 128 * 2_048, 9 << 20];
        let held = held_at_the_floor(&floor, &widest, rows, TailRule::WideGranules);
        assert_eq!(held, [GRANULE, 128 * 2_048, 9 << 20]);
        assert!(grows(
            hidden * 128,
            hidden * 2_048,
            rows,
            TailRule::WideGranules
        ));
        assert!(!grows(
            hidden * 128,
            hidden * 2_048,
            rows,
            TailRule::FloorGranule
        ));
    }
}
