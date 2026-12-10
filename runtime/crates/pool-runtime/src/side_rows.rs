// =============================================================================
// File: side_rows.rs
// Description: The host's side rows of a step (ABI 78, group 50): each seat's n-gram token history as the host's own
//              record (where a seat stands, the ids before it), carried by its prefix and park handles, and the gather
//              that turns a step word's rows into the payload `stage_side_rows` hands the device, the rows read from the
//              model's file through the system's file cache. Backend-neutral: every backend that serves schedule class 5
//              reads the same payload (`tenta_device::plugin::repr::StepSideRows`).
// Example: let staged = side.stage(&keys)?; execution.stage_side_rows(&workspace, &staged.rows)?; side.commit(staged.histories);
// =============================================================================

//! **Who owns what** (ADR-0013 amendment of 2026-12-08 on step side rows). A routed-stream model (profile kind 14) adds
//! the n-gram table's rows of each fed token at one layer; which rows is a function of the token and the two ids before
//! it ([`tenta_ngram::NgramSeat`]). The host owns that history: a seat's record says the position it stands at and the
//! ids before it, a prefix handle or a parked prefix keeps the record of the seat it was taken from at its end, and the
//! card keeps only the layer's convolution history (the recurrent page). A seat cannot rewind: a step of a seat
//! continues where its record stands, or starts at position zero.
//!
//! **The overlap's seam.** [`NgramSideRows::plan`] is the hash alone (no I/O); [`NgramSideRows::read`] reads the planned
//! rows from the table. A host whose step words return before the device's work may read step N+1's rows while step N
//! is on the card: the next step's tokens are known once picked (a prompt chunk's up front), so `plan` and `read` of
//! N+1 run before N is collected, and [`NgramSideRows::commit`] advances the records once N+1's word answered. Today
//! [`NgramSideRows::stage`] runs the two back to back before each word.

use std::collections::BTreeMap;
use std::io;

use tenta_device::plugin::repr::{SideRowKey, StepSideRows};
use tenta_ngram::{NgramGather, NgramSeat, TableRows};

/// **Where a seat stands, for its n-gram hash**: the ids before position `next`, the latest first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SeatHistory {
    pub ngram: NgramSeat,
    pub next: u64,
}

impl SeatHistory {
    /// **The history of a seat that was fed `tokens` from position zero** (the record a seat holds after them): the
    /// derivation a handle whose record was not kept falls back to, from the tokens the host's prefix record names.
    #[must_use]
    pub fn of_tokens(tokens: &[u32]) -> Self {
        let mut ngram = NgramSeat::default();
        let keep = tokens.len().saturating_sub(tenta_ngram::MAX_ORDER - 1);
        for token in tokens.iter().skip(keep) {
            ngram.advance(*token);
        }
        Self {
            ngram,
            next: tokens.len() as u64,
        }
    }
}

/// **Why the host could not stage a step's side rows**, each naming what it found.
#[derive(Debug)]
pub enum SideRowRefusal {
    /// A row of a seat that does not stand at its position: the seat's record is at `held` (`None`: the host holds no
    /// record of it), and a seat cannot rewind.
    NotWhereTheSeatStands {
        slot: u32,
        position: u64,
        held: Option<u64>,
    },
    /// A token's row past the table.
    PastTheTable { row: u64, rows: u64 },
    /// The table's read failed.
    Read(io::Error),
    /// The payload the device crate refuses (its bounds).
    Payload(String),
}

impl std::fmt::Display for SideRowRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotWhereTheSeatStands {
                slot,
                position,
                held: Some(held),
            } => write!(
                formatter,
                "seat {slot} steps position {position} and its n-gram history stands at {held}: a seat of a routed-stream \
                 model cannot rewind"
            ),
            Self::NotWhereTheSeatStands {
                slot,
                position,
                held: None,
            } => write!(
                formatter,
                "seat {slot} steps position {position} and the host holds no n-gram history of it"
            ),
            Self::PastTheTable { row, rows } => {
                write!(formatter, "n-gram row {row} is past the table's {rows}")
            }
            Self::Read(error) => write!(formatter, "the n-gram table's read: {error}"),
            Self::Payload(why) => write!(formatter, "the side rows' payload: {why}"),
        }
    }
}

impl std::error::Error for SideRowRefusal {}

/// **The records a stage advanced**, committed once the step word that reads the stage answered.
#[derive(Debug, Default, PartialEq, Eq)]
#[must_use]
pub struct PendingHistories(Vec<(u32, SeatHistory)>);

/// **A step's planned side rows** (the overlap's first half): the table rows in key order and the records they advance.
#[derive(Debug)]
pub struct PlannedRows {
    keys: Vec<SideRowKey>,
    indices: Vec<u64>,
    histories: PendingHistories,
}

/// **A stage**: the payload `stage_side_rows` crosses with, and the records to commit when its step answers.
#[derive(Debug)]
pub struct StagedRows {
    pub rows: StepSideRows,
    pub histories: PendingHistories,
}

/// **A prompt chunk run's stage**: the payload of every chunk's rows, and the records at each chunk's end.
#[derive(Debug)]
pub struct StagedRun {
    pub rows: StepSideRows,
    cuts: Vec<PendingHistories>,
}

impl StagedRun {
    /// The records to commit where the run wrote its first `completed` chunks whole: none for zero.
    pub fn through(mut self, completed: usize) -> PendingHistories {
        match completed.checked_sub(1) {
            Some(last) if last < self.cuts.len() => self.cuts.swap_remove(last),
            _ => PendingHistories::default(),
        }
    }
}

/// **The host's n-gram side rows of one served model**: the gather (hash, row encoding and width), the table's reader,
/// each seat's record and each handle's.
pub struct NgramSideRows {
    gather: NgramGather,
    table: Box<dyn TableRows>,
    seats: BTreeMap<u32, SeatHistory>,
    handles: BTreeMap<u64, SeatHistory>,
}

impl std::fmt::Debug for NgramSideRows {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NgramSideRows")
            .field("gather", &self.gather)
            .field("seats", &self.seats)
            .field("handles", &self.handles)
            .finish_non_exhaustive()
    }
}

impl NgramSideRows {
    /// The side rows of `gather` read from `table` (`tenta_ngram::TableFile` over the model's file, opened once).
    #[must_use]
    pub fn new(gather: NgramGather, table: Box<dyn TableRows>) -> Self {
        Self {
            gather,
            table,
            seats: BTreeMap::new(),
            handles: BTreeMap::new(),
        }
    }

    /// Side rows a step row carries: the hash's heads.
    #[must_use]
    pub fn heads(&self) -> u32 {
        self.gather.hash().heads() as u32
    }

    /// Bytes of one side row: a table row in its encoding.
    #[must_use]
    pub fn row_bytes(&self) -> u32 {
        self.gather.row_bytes() as u32
    }

    /// The record of seat `slot`, `None` where it holds none.
    #[must_use]
    pub fn history(&self, slot: u32) -> Option<SeatHistory> {
        self.seats.get(&slot).copied()
    }

    /// The record handle `handle` keeps, `None` where it keeps none.
    #[must_use]
    pub fn handle_history(&self, handle: u64) -> Option<SeatHistory> {
        self.handles.get(&handle).copied()
    }

    /// **The table rows of `keys`** (a step word's rows, in its order) and the records they advance, the hash alone: a
    /// row at position zero starts its seat's history, any other continues the seat's record (an earlier row of the
    /// same word included) exactly where it stands.
    ///
    /// # Errors
    ///
    /// A row of a seat that does not stand at its position, or a row past the table.
    pub fn plan(&self, keys: &[SideRowKey]) -> Result<PlannedRows, SideRowRefusal> {
        self.plan_cut(keys, &[]).map(|(planned, _)| planned)
    }

    /// [`Self::plan`], with the records as they stand after each of `ends` keys too (ascending counts of `keys`: a
    /// prompt chunk run's chunk ends), in `ends`' order.
    fn plan_cut(
        &self,
        keys: &[SideRowKey],
        ends: &[usize],
    ) -> Result<(PlannedRows, Vec<PendingHistories>), SideRowRefusal> {
        let mut advanced: Vec<(u32, SeatHistory)> = Vec::new();
        let mut indices = Vec::with_capacity(keys.len() * self.gather.hash().heads());
        let mut cuts = Vec::with_capacity(ends.len());
        let mut next_end = ends.iter().peekable();
        while next_end.next_if(|end| **end == 0).is_some() {
            cuts.push(PendingHistories::default());
        }
        for (taken, key) in keys.iter().enumerate() {
            let at = advanced.iter_mut().find(|(slot, _)| *slot == key.slot);
            let held = at
                .as_ref()
                .map(|(_, history)| *history)
                .or_else(|| self.seats.get(&key.slot).copied());
            let mut history = if key.position == 0 {
                SeatHistory::default()
            } else {
                match held {
                    Some(history) if history.next == key.position => history,
                    _ => {
                        return Err(SideRowRefusal::NotWhereTheSeatStands {
                            slot: key.slot,
                            position: key.position,
                            held: held.map(|history| history.next),
                        });
                    }
                }
            };
            self.gather
                .rows_of(key.token, &mut history.ngram, &mut indices);
            history.next = key.position + 1;
            match at {
                Some((_, kept)) => *kept = history,
                None => advanced.push((key.slot, history)),
            }
            while next_end.next_if(|end| **end == taken + 1).is_some() {
                cuts.push(PendingHistories(advanced.clone()));
            }
        }
        let rows = self.gather.hash().table_rows();
        if let Some(row) = indices.iter().find(|row| **row >= rows) {
            return Err(SideRowRefusal::PastTheTable { row: *row, rows });
        }
        Ok((
            PlannedRows {
                keys: keys.to_vec(),
                indices,
                histories: PendingHistories(advanced),
            },
            cuts,
        ))
    }

    /// **The planned rows read from the table** (the overlap's second half): the payload and the records to commit.
    ///
    /// # Errors
    ///
    /// A failed read, or a payload past the word's bounds.
    pub fn read(&mut self, planned: PlannedRows) -> Result<StagedRows, SideRowRefusal> {
        let row_bytes = self.gather.row_bytes();
        let mut bytes = vec![0_u8; planned.indices.len() * row_bytes];
        self.table
            .read_rows(&planned.indices, row_bytes, &mut bytes)
            .map_err(SideRowRefusal::Read)?;
        let rows = StepSideRows::new(planned.keys, self.heads(), self.row_bytes(), bytes)
            .map_err(|refusal| SideRowRefusal::Payload(refusal.to_string()))?;
        Ok(StagedRows {
            rows,
            histories: planned.histories,
        })
    }

    /// **[`Self::plan`] then [`Self::read`]**: the payload of a step word's rows, before the word.
    ///
    /// # Errors
    ///
    /// What either refuses.
    pub fn stage(&mut self, keys: &[SideRowKey]) -> Result<StagedRows, SideRowRefusal> {
        let planned = self.plan(keys)?;
        self.read(planned)
    }

    /// **A prompt chunk run's side rows** (ABI 72 beside ABI 78): every chunk's keys staged as one payload, and the
    /// records as they stand at each chunk's end. A run that wrote `completed` chunks whole commits
    /// [`StagedRun::through`]`(completed)`, so the host's record stands where the seat stands; one that wrote none
    /// commits nothing.
    ///
    /// # Errors
    ///
    /// What [`Self::stage`] refuses over the run's keys.
    pub fn stage_run(&mut self, chunks: &[&[SideRowKey]]) -> Result<StagedRun, SideRowRefusal> {
        let keys: Vec<SideRowKey> = chunks
            .iter()
            .flat_map(|chunk| chunk.iter().copied())
            .collect();
        let ends: Vec<usize> = chunks
            .iter()
            .scan(0_usize, |end, chunk| {
                *end += chunk.len();
                Some(*end)
            })
            .collect();
        let (planned, cuts) = self.plan_cut(&keys, &ends)?;
        let staged = self.read(planned)?;
        Ok(StagedRun {
            rows: staged.rows,
            cuts,
        })
    }

    /// **The step that read a stage answered**: its seats' records advance.
    pub fn commit(&mut self, histories: PendingHistories) {
        for (slot, history) in histories.0 {
            self.seats.insert(slot, history);
        }
    }

    /// **Seat `slot` was released**: its record goes (a seat steps again from position zero).
    pub fn release(&mut self, slot: u32) {
        self.seats.remove(&slot);
    }

    /// **Seat `slot`'s state was kept under `handle` at `positions`** (a published prefix, a parked one): the handle
    /// keeps the seat's record where the seat stands there, and nothing where it does not (a handle behind the seat's
    /// end: a seat that cannot rewind publishes only at its end). Answers whether the handle keeps one.
    pub fn publish(&mut self, slot: u32, positions: u64, handle: u64) -> bool {
        match self.seats.get(&slot) {
            Some(history) if history.next == positions => {
                self.handles.insert(handle, *history);
                true
            }
            _ => {
                self.handles.remove(&handle);
                false
            }
        }
    }

    /// **Handle `handle` was attached to seat `slot` at `positions`** (a prefix hit, an unparked seat): the seat takes
    /// the handle's record where it stands there, and holds none otherwise (its next step past zero is then refused by
    /// name). Answers whether it took one.
    pub fn attach(&mut self, slot: u32, handle: u64, positions: u64) -> bool {
        match self.handles.get(&handle) {
            Some(history) if history.next == positions => {
                self.seats.insert(slot, *history);
                true
            }
            _ => {
                self.seats.remove(&slot);
                false
            }
        }
    }

    /// **Handle `handle` was attached to seat `slot` with its tokens known** (`tokens`, every id of the prefix from
    /// position zero): the record the tokens derive, for a handle whose own record was not kept.
    pub fn attach_tokens(&mut self, slot: u32, tokens: &[u32]) {
        self.seats.insert(slot, SeatHistory::of_tokens(tokens));
    }

    /// **Handle `handle` was given up**: its record goes.
    pub fn drop_handle(&mut self, handle: u64) {
        self.handles.remove(&handle);
    }
}

#[cfg(test)]
#[path = "side_rows_tests.rs"]
mod tests;

/// **Whether `rows` are exactly the side rows of `keys`** (ABI 79, group 50 `stage_side_rows_behind`): a row for every
/// key that takes one ([`crate::tickets::ChainedRounds::side_rows_behind`]) and no other row. The one rule every backend
/// admits a payload staged behind a chained call by.
#[must_use]
pub fn rows_are_the_keys(
    keys: &[Option<tenta_device::plugin::repr::SideRowKey>],
    rows: &tenta_device::plugin::repr::StepSideRows,
) -> bool {
    let wanted: Vec<_> = keys.iter().flatten().collect();
    wanted.len() == rows.keys().len() && wanted.iter().all(|key| rows.row_of(**key).is_some())
}
