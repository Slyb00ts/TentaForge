// =============================================================================
// File: ledger.rs
// Description: The two-slot handoff rule of a disk tier (ADR-0040): a slot is never rewritten before the
//              submission that read it has been seen to complete.
// Example: if ledger.claim(unit)? { /* read the unit in */ }
// =============================================================================

use std::io;

use crate::stage::refused;

/// The slots a window stages into (ADR-0040's `W`). A backend answers `streaming_window_bytes`
/// for this count and refuses any other.
pub const STAGING_SLOTS: usize = 2;

/// What one slot holds and which plan's ticket names it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Slot {
    holds: Option<usize>,
    ticket: Option<u64>,
}

/// **Which streamed unit each slot holds and which submission names it** — the handoff rule as a
/// value, with no card in it, so the rule is held by tests that need none.
///
/// Unit `u` stages into slot `u % STAGING_SLOTS`. A slot names the ticket of the plan being built
/// once a unit is staged into it for that plan; [`Self::claim`] refuses a named slot; a ticket is
/// released by [`Self::completed`] after [`Self::submitting`], or by [`Self::begin_pass`] when
/// the plan it belonged to was never handed to the queue.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SlotLedger {
    slots: [Slot; STAGING_SLOTS],
    /// The ticket of the plan being built.
    building: u64,
    /// The ticket handed to the queue and not yet seen complete.
    submitted: Option<u64>,
}

impl SlotLedger {
    /// The slot unit `unit` stages into.
    #[must_use]
    pub const fn slot(unit: usize) -> usize {
        unit % STAGING_SLOTS
    }

    /// What `unit`'s slot holds.
    fn entry(&self, unit: usize) -> Slot {
        self.slots
            .get(Self::slot(unit))
            .copied()
            .unwrap_or_default()
    }

    /// `unit`'s slot, to change; `slot` is always below [`STAGING_SLOTS`].
    fn entry_mut(&mut self, unit: usize) -> Option<&mut Slot> {
        self.slots.get_mut(Self::slot(unit))
    }

    /// **Whether a pass may begin**: `false` when a submission was handed to the queue and never
    /// seen complete; otherwise frees the slots of a plan that was built and never submitted, which
    /// no device read, and answers `true`.
    #[must_use]
    pub fn begin_pass(&mut self) -> bool {
        if self.submitted.is_some() {
            return false;
        }
        for slot in &mut self.slots {
            if slot.ticket == Some(self.building) {
                *slot = Slot::default();
            }
        }
        true
    }

    /// Whether `unit`'s slot is named by the plan being built.
    #[must_use]
    pub fn needs_flush(&self, unit: usize) -> bool {
        self.entry(unit).ticket == Some(self.building)
    }

    /// **Takes `unit`'s slot for the plan being built**, answering whether its bytes have to be
    /// read in — or refuses a slot any ticket names. A slot that still holds `unit` from a
    /// completed submission holds verified bytes nothing has written since, and is not read again.
    ///
    /// # Errors
    ///
    /// [`crate::StreamingRefused`] when a ticket still names the slot.
    pub fn claim(&mut self, unit: usize) -> io::Result<bool> {
        let entry = self.entry(unit);
        if let Some(ticket) = entry.ticket {
            return Err(refused(format!(
                "staging slot {} is still named by the submission of ticket {ticket}, and \
                 streamed unit {unit} may not overwrite it before that submission is seen to \
                 complete",
                Self::slot(unit)
            )));
        }
        if entry.holds == Some(unit) {
            return Ok(false);
        }
        // Whatever the slot held is gone the moment a byte of the new unit lands in it.
        if let Some(slot) = self.entry_mut(unit) {
            slot.holds = None;
        }
        Ok(true)
    }

    /// `unit` is in its slot, verified, and named by the plan being built.
    pub fn staged(&mut self, unit: usize) {
        let building = self.building;
        if let Some(slot) = self.entry_mut(unit) {
            *slot = Slot {
                holds: Some(unit),
                ticket: Some(building),
            };
        }
    }

    /// The slot holding `unit` for the plan being built, or nothing.
    #[must_use]
    pub fn named(&self, unit: usize) -> Option<usize> {
        let entry = self.entry(unit);
        (entry.holds == Some(unit) && entry.ticket == Some(self.building))
            .then_some(Self::slot(unit))
    }

    /// The plan being built is handed to the queue.
    pub fn submitting(&mut self) {
        self.submitted = Some(self.building);
    }

    /// The submission handed to the queue is seen complete: its slots are free, and the next
    /// plan is built under a new ticket.
    pub fn completed(&mut self) {
        if self.submitted == Some(self.building) {
            for slot in &mut self.slots {
                if slot.ticket == Some(self.building) {
                    slot.ticket = None;
                }
            }
            self.submitted = None;
            self.building += 1;
        }
    }
}
