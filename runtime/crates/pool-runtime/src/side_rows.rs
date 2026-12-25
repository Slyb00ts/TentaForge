// =============================================================================
// File: side_rows.rs
// Description: The host's side rows of a step (ABI 78, group 50): each seat's n-gram token history as the host's own
//              record (where a seat stands, the ids before it), carried by its prefix and park handles, and the gather
//              that turns a step word's rows into the payload `stage_side_rows` hands the device, the rows read from the
//              model's file through the system's file cache, a prompt's next word's rows read ahead on a thread while
//              the device runs the word before. Backend-neutral: every backend that serves schedule class 5 reads the
//              same payload (`tenta_device::plugin::repr::StepSideRows`).
// Example: let staged = side.stage(&keys)?; side.read_ahead(&next, &staged.histories); execution.stage_side_rows(&workspace, &staged.rows)?; side.commit(staged.histories);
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
//! N+1 run before N is collected, and [`NgramSideRows::commit`] advances the records once N+1's word answered.
//! [`NgramSideRows::stage`] runs the two back to back before a word.
//!
//! **A prompt's next word is read ahead** ([`NgramSideRows::read_ahead`]): its tokens are known before the word before it
//! runs, so its rows are planned over the records that word will commit and read on a thread while the device runs it.
//! The next [`NgramSideRows::read`] takes a row read ahead only where its key and its table rows are the ones it plans
//! now, and reads every other row itself: the payload is byte for byte the one a read before the word gives. The cost
//! it hides is the positional reads alone (Qwen4-35B-A3B's 32,768-token prompt: the hash 1 ms, the reads 1.4 to 1.5 s,
//! slower on more threads; `evidence/TF-P02-140/apple-stream-side-rows-overlap-20261210.md`).

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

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

/// The records of a stage that advanced none.
static NO_HISTORIES: PendingHistories = PendingHistories(Vec::new());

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
    /// The records as they stand at the run's end (the run written whole): what a read ahead of the chunks after it
    /// plans over ([`NgramSideRows::read_ahead`]).
    pub fn at_end(&self) -> &PendingHistories {
        self.cuts.last().unwrap_or(&NO_HISTORIES)
    }

    /// The records to commit where the run wrote its first `completed` chunks whole: none for zero.
    pub fn through(mut self, completed: usize) -> PendingHistories {
        match completed.checked_sub(1) {
            Some(last) if last < self.cuts.len() => self.cuts.swap_remove(last),
            _ => PendingHistories::default(),
        }
    }
}

/// **The most table rows a read ahead reads under one hold of the table** ([`NgramSideRows::read_ahead`]): it reads in
/// pieces of this many, letting the table go and asking whether it was stopped between two, so a read ahead nobody will
/// take holds the serving loop's own read back by one piece at most, never by the whole of it: under 6 ms of
/// Qwen4-35B-A3B's positional reads through the file cache (`evidence/TF-P02-140/apple-stream-side-rows-overlap-20261210.md`'s
/// rate), some tens of milliseconds where the rows come from a disk.
const AHEAD_PIECE_ROWS: usize = 2_048;

/// **The most table rows a pass of decoders reads** (128 rows of the 16 heads of Qwen4-35B-A3B): a longer one is a
/// prompt's ([`NgramSideRows::reading_prompts_from`]).
const STEP_ROWS: usize = 2_048;

/// **What brings a table from its disk into memory beside the reads of its rows** ([`NgramSideRows::keep_beside`]): the
/// serving host's table warm-up (`tenta_serving::side_rows::WarmUp`).
pub trait BringsTable: Send + Sync {
    /// Whether it is under way and brings in the whole table.
    fn under_way(&self) -> bool;

    /// Whether it brings `rows` in, different ones of `row_bytes` each in the table's order, sooner than the disk would
    /// one by one; never where they are in memory.
    fn sooner_than(&self, rows: &[u64], row_bytes: usize) -> bool;
}

/// **The stages [`NgramSideRows::stage`] keeps the rows of**: a cut prompt pass's and the decode round's between two of
/// its segments.
const RECENT_STAGES: usize = 2;

/// **Reads rows `indices` of `table` into `into`, `piece` rows under one hold**: between two pieces it lets the table go,
/// and ends where it was `stopped`.
fn read_pieces(
    table: &Mutex<Box<dyn TableRows>>,
    indices: &[u64],
    into: &mut [u8],
    (row_bytes, piece): (usize, usize),
    stopped: &AtomicBool,
) -> io::Result<()> {
    let piece = piece.max(1);
    for (rows, into) in indices
        .chunks(piece)
        .zip(into.chunks_mut(piece * row_bytes))
    {
        if stopped.load(Ordering::Relaxed) {
            return Err(io::Error::other("a read ahead nobody takes"));
        }
        hold(table).read_rows(rows, row_bytes, into)?;
    }
    Ok(())
}

/// **The table, its lock taken back from a reader that panicked holding it**: a read writes nothing of the reader that
/// a later read depends on, so the next read goes on (the panic is named where its thread is joined,
/// [`NgramSideRows::landed`]).
fn hold(table: &Mutex<Box<dyn TableRows>>) -> MutexGuard<'_, Box<dyn TableRows>> {
    table.lock().unwrap_or_else(PoisonError::into_inner)
}

/// **A read ahead in flight**: the rows planned (keys and table rows), the thread reading them, and the word that stops
/// it between two pieces.
struct ReadAhead {
    keys: Vec<SideRowKey>,
    indices: Vec<u64>,
    stop: Arc<AtomicBool>,
    /// Whether a prompt's chunk waits for it ([`NgramSideRows::lands_within`]): the steps between two of its offers read
    /// other rows and leave it.
    awaited: bool,
    reading: std::thread::JoinHandle<io::Result<Vec<u8>>>,
}

/// **A read ahead landed**: its rows by key, for [`NgramSideRows::read`] to take where they are the ones it plans.
struct Landed {
    keys: Vec<SideRowKey>,
    indices: Vec<u64>,
    bytes: Vec<u8>,
}

impl ReadAhead {
    /// **Stops the read and lets its thread go, unwaited**: it ends after the piece it is reading, and its rows are
    /// never taken.
    fn stop(self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Whether `planned` names any key this read ahead read: the only read that may take its rows.
    fn overlaps(&self, planned: &[SideRowKey]) -> bool {
        let keys: std::collections::HashSet<&SideRowKey> = self.keys.iter().collect();
        planned.iter().any(|key| keys.contains(key))
    }
}

/// **The host's n-gram side rows of one served model**: the gather (hash, row encoding and width), the table's reader,
/// each seat's record and each handle's, and the read ahead in flight.
pub struct NgramSideRows {
    /// **What lives exactly as long as these side rows** ([`Self::keep_beside`]): the serving host's table warm-up, whose
    /// thread is stopped and joined when it drops. First, so it drops before anything else of the side rows.
    beside: Option<Box<dyn BringsTable>>,
    gather: NgramGather,
    table: Arc<Mutex<Box<dyn TableRows>>>,
    /// The same table as the passes of more than [`STEP_ROWS`] rows read it, where they have a reader of their own.
    prompts: Option<Arc<Mutex<Box<dyn TableRows>>>>,
    ahead: Option<ReadAhead>,
    /// The rows a read ahead reads under one hold of the table ([`AHEAD_PIECE_ROWS`]).
    piece_rows: usize,
    /// The most rows of a pass that is no prompt's ([`STEP_ROWS`]).
    step_rows: usize,
    /// Whether a read ahead's thread was found panicked, named on stderr once.
    panic_named: bool,
    /// **The last [`RECENT_STAGES`] stages' rows** ([`Self::stage`]), the latest last: a stage of exactly the keys and
    /// table rows of one of them takes its bytes and reads nothing. A prompt pass cut by its layers (ABI 80) is offered
    /// again after every decode round, each offer staging the same rows; read from the file each time, they cost the
    /// Apple GPU's Qwen4-35B-A3B 21.4 ms a 512-row chunk on the serving loop, three times the segment they fed
    /// (`evidence/TF-P02-140/apple-qwen4-8k-concurrency-20261210.md`).
    recent: std::collections::VecDeque<Landed>,
    seats: BTreeMap<u32, SeatHistory>,
    handles: BTreeMap<u64, SeatHistory>,
    /// **Each verified seat's records after each row of its run** (group 22 beside ABI 78), until its commit keeps a
    /// prefix of them ([`Self::commit_kept`]).
    verifying: BTreeMap<u32, Vec<SeatHistory>>,
}

impl std::fmt::Debug for NgramSideRows {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NgramSideRows")
            .field("gather", &self.gather)
            .field("seats", &self.seats)
            .field("handles", &self.handles)
            .field(
                "reading_ahead",
                &self.ahead.as_ref().map(|ahead| ahead.keys.len()),
            )
            .field("verifying", &self.verifying)
            .finish_non_exhaustive()
    }
}

impl NgramSideRows {
    /// The side rows of `gather` read from `table` (`tenta_ngram::TableFile` over the model's file, opened once).
    #[must_use]
    pub fn new(gather: NgramGather, table: Box<dyn TableRows>) -> Self {
        Self {
            beside: None,
            gather,
            table: Arc::new(Mutex::new(table)),
            prompts: None,
            ahead: None,
            piece_rows: AHEAD_PIECE_ROWS,
            step_rows: STEP_ROWS,
            panic_named: false,
            recent: std::collections::VecDeque::with_capacity(RECENT_STAGES),
            seats: BTreeMap::new(),
            handles: BTreeMap::new(),
            verifying: BTreeMap::new(),
        }
    }

    /// **Reads the long passes, a prompt's, from `table`**, the same rows by a reader of its own, which no decoder's step
    /// waits for.
    #[must_use]
    pub fn reading_prompts_from(mut self, table: Box<dyn TableRows>) -> Self {
        self.prompts = Some(Arc::new(Mutex::new(table)));
        self
    }

    /// Whether the whole table is on its way into memory ([`Self::keep_beside`]).
    #[must_use]
    pub fn table_coming(&self) -> bool {
        { self.beside.as_ref() }.is_some_and(|warm_up| warm_up.under_way())
    }

    /// **Whether a prompt with `tokens` to write is written sooner by waiting for the whole table** than by reading its
    /// own rows from a disk: asked before it is seated, of its different rows, a repeated text's counted once. Never for a
    /// prompt no longer than a step's pass. (The first two tokens behind a cached beginning are hashed as a text's first:
    /// a few rows of thousands.)
    #[must_use]
    pub fn table_comes_first(&self, tokens: &[u32]) -> bool {
        let Some(warm_up) = self.beside.as_ref().filter(|warm_up| warm_up.under_way()) else {
            return false;
        };
        let heads = self.gather.hash().heads();
        if tokens.len().saturating_mul(heads) <= self.step_rows {
            return false;
        }
        let mut before = NgramSeat::default();
        let mut rows = Vec::with_capacity(tokens.len() * heads);
        for token in tokens {
            self.gather.rows_of(*token, &mut before, &mut rows);
        }
        rows.sort_unstable();
        rows.dedup();
        warm_up.sooner_than(&rows, self.gather.row_bytes())
    }

    /// The reader of a pass of `rows` table rows.
    fn reader_of(&self, rows: usize) -> &Arc<Mutex<Box<dyn TableRows>>> {
        let prompts = self.prompts.as_ref().filter(|_| rows > self.step_rows);
        prompts.unwrap_or(&self.table)
    }

    /// Whether the last pass of either reader read a disk; one that reads now may.
    fn reads_a_disk(&self) -> bool {
        { std::iter::once(&self.table).chain(&self.prompts) }.any(|table| match table.try_lock() {
            Ok(table) => table.reads_a_disk(),
            Err(_) => true,
        })
    }

    /// **Whether the rows of `keys` are here within `most`**, so that their stage waits for no disk; at once where the last
    /// passes came from the file cache. A read ahead that brings them in goes on where they are not, through the steps
    /// staged meanwhile, and the next question finds it. Keys the records refuse are here: their stage says why.
    pub fn lands_within(&mut self, keys: &[SideRowKey], most: Duration) -> bool {
        if keys.is_empty()
            || !self.reads_a_disk()
            || self.recent.iter().any(|seen| seen.keys == keys)
        {
            return true;
        }
        let brings = |ahead: &ReadAhead| ahead.keys.windows(keys.len()).any(|run| run == keys);
        if !self.ahead.as_ref().is_some_and(brings) {
            self.read_ahead(keys, &NO_HISTORIES);
        }
        let Some(ahead) = self.ahead.as_mut() else {
            return true;
        };
        ahead.awaited = true;
        let until = Instant::now() + most;
        while !ahead.reading.is_finished() {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            std::thread::sleep(left.min(Duration::from_millis(1)));
        }
        true
    }

    /// **Keeps `warm_up` as long as these side rows live**, dropped with them (before their table): the serving host's
    /// (`tenta_serving::side_rows::WarmUp`), so a model retired or refused at its bind stops its warm-up and joins its
    /// thread with the records that own it. A second call drops the first.
    pub fn keep_beside(&mut self, warm_up: Box<dyn BringsTable>) {
        self.beside = Some(warm_up);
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
        self.plan_cut(keys, &[], &NO_HISTORIES)
            .map(|(planned, _, _)| planned)
    }

    /// [`Self::plan`], with the records as they stand after each of `ends` keys too (ascending counts of `keys`: a
    /// prompt chunk run's chunk ends), in `ends`' order, and each key's seat's record after that key; each seat's record
    /// is read from `pending` before the committed ones (a read ahead plans over the records the word before it will
    /// commit).
    fn plan_cut(
        &self,
        keys: &[SideRowKey],
        ends: &[usize],
        pending: &PendingHistories,
    ) -> Result<(PlannedRows, Vec<PendingHistories>, Vec<SeatHistory>), SideRowRefusal> {
        let mut advanced: Vec<(u32, SeatHistory)> = Vec::new();
        let mut after = Vec::with_capacity(keys.len());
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
                .or_else(|| {
                    pending
                        .0
                        .iter()
                        .find(|(slot, _)| *slot == key.slot)
                        .map(|(_, history)| *history)
                })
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
            after.push(history);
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
            after,
        ))
    }

    /// **The planned rows read from the table** (the overlap's second half): the payload and the records to commit. A
    /// read ahead in flight that read any of the planned keys is waited for first, and each of its rows whose key and
    /// table rows are the planned ones is taken; every other planned row is read here, and the rest of the read ahead
    /// goes. A read ahead that read none of them is one nobody will take (its run refused, stopped, cancelled or
    /// preempted, another seat stepping): it is stopped unwaited, so the serving loop never waits out a read it does not
    /// use. One a prompt's chunk waits for ([`Self::lands_within`]) goes on.
    ///
    /// # Errors
    ///
    /// A failed read, or a payload past the word's bounds.
    pub fn read(&mut self, planned: PlannedRows) -> Result<StagedRows, SideRowRefusal> {
        let ahead = match self.ahead.take() {
            Some(ahead) if ahead.overlaps(&planned.keys) => Some(ahead),
            Some(awaited) if awaited.awaited => {
                self.ahead = Some(awaited);
                None
            }
            Some(stale) => {
                stale.stop();
                None
            }
            None => None,
        };
        let bytes = match ahead.and_then(|ahead| self.landed(ahead)) {
            Some(landed) => self.read_beside(&planned, landed)?,
            None => {
                let mut bytes = vec![0_u8; planned.indices.len() * self.gather.row_bytes()];
                self.read_table(&planned.indices, &mut bytes)?;
                bytes
            }
        };
        let rows = StepSideRows::new(planned.keys, self.heads(), self.row_bytes(), bytes)
            .map_err(|refusal| SideRowRefusal::Payload(refusal.to_string()))?;
        Ok(StagedRows {
            rows,
            histories: planned.histories,
        })
    }

    /// **Waits for a read ahead's rows**; `None` where it failed (every row is then read again, and that read names its
    /// error) or its thread panicked, which is named on stderr the first time.
    fn landed(&mut self, ahead: ReadAhead) -> Option<Landed> {
        let bytes = match ahead.reading.join() {
            Ok(read) => read.ok()?,
            Err(panic) => {
                if !self.panic_named {
                    self.panic_named = true;
                    let why = panic
                        .downcast_ref::<&str>()
                        .map(|why| (*why).to_owned())
                        .or_else(|| panic.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "no message".to_owned());
                    eprintln!(
                        "tenta side-rows: a read ahead of the n-gram table panicked ({why}); its rows are read again \
                         on the serving loop and the table's later reads go on"
                    );
                }
                return None;
            }
        };
        Some(Landed {
            keys: ahead.keys,
            indices: ahead.indices,
            bytes,
        })
    }

    /// Rows `indices` from the table, back to back into `into`.
    fn read_table(&self, indices: &[u64], into: &mut [u8]) -> Result<(), SideRowRefusal> {
        let table = self.reader_of(indices.len());
        // the file cache gives a pass at once
        let piece = if hold(table).reads_a_disk() {
            self.piece_rows
        } else {
            indices.len()
        };
        let pass = (self.gather.row_bytes(), piece);
        read_pieces(table, indices, into, pass, &AtomicBool::new(false))
            .map_err(SideRowRefusal::Read)
    }

    /// **`planned`'s payload beside a landed read ahead**: each key's rows taken from it where the key and its table
    /// rows are the planned ones (the whole of it where its keys and rows are exactly those), the others read here.
    fn read_beside(
        &self,
        planned: &PlannedRows,
        landed: Landed,
    ) -> Result<Vec<u8>, SideRowRefusal> {
        if landed.keys == planned.keys && landed.indices == planned.indices {
            return Ok(landed.bytes);
        }
        let heads = self.gather.hash().heads().max(1);
        let key_bytes = heads * self.gather.row_bytes();
        // each landed key's table rows and bytes, by its key
        let taken: HashMap<SideRowKey, (&[u64], &[u8])> = landed
            .keys
            .iter()
            .zip(
                landed
                    .indices
                    .chunks_exact(heads)
                    .zip(landed.bytes.chunks_exact(key_bytes)),
            )
            .map(|(key, rows)| (*key, rows))
            .collect();
        let mut bytes = vec![0_u8; planned.indices.len() * self.gather.row_bytes()];
        let mut missed: Vec<(&[u64], &mut [u8])> = Vec::new();
        for ((key, rows), into) in planned
            .keys
            .iter()
            .zip(planned.indices.chunks_exact(heads))
            .zip(bytes.chunks_exact_mut(key_bytes))
        {
            match taken.get(key) {
                Some((landed_rows, landed_bytes)) if *landed_rows == rows => {
                    into.copy_from_slice(landed_bytes);
                }
                _ => missed.push((rows, into)),
            }
        }
        if !missed.is_empty() {
            let indices: Vec<u64> = missed
                .iter()
                .flat_map(|(rows, _)| rows.iter().copied())
                .collect();
            let mut read = vec![0_u8; missed.len() * key_bytes];
            self.read_table(&indices, &mut read)?;
            for ((_, into), part) in missed.into_iter().zip(read.chunks_exact(key_bytes)) {
                into.copy_from_slice(part);
            }
        }
        Ok(bytes)
    }

    /// **Reads the rows of `keys` ahead, on a thread** (a prompt's next word, its tokens known before the word before it
    /// runs): planned over the records as `after` (the stage of the word before, not yet committed) leaves them, read
    /// while the caller runs that word, and taken by the next [`Self::read`] where they are the rows it plans. A read
    /// ahead in flight is stopped first, unwaited. Keys the records refuse, or a thread the system will not start, read
    /// nothing ahead: the next stage reads (and refuses) as it would have. The thread reads in pieces of
    /// [`AHEAD_PIECE_ROWS`] rows and lets the table go between two, so a stopped one ends after its piece.
    pub fn read_ahead(&mut self, keys: &[SideRowKey], after: &PendingHistories) {
        if let Some(earlier) = self.ahead.take() {
            earlier.stop();
        }
        if keys.is_empty() {
            return;
        }
        let Ok((planned, _, _)) = self.plan_cut(keys, &[], after) else {
            return;
        };
        let table = Arc::clone(self.reader_of(planned.indices.len()));
        let indices = planned.indices.clone();
        let row_bytes = self.gather.row_bytes();
        let pass = (row_bytes, self.piece_rows);
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let reading = std::thread::Builder::new()
            .name("side-rows-ahead".to_owned())
            .spawn(move || -> io::Result<Vec<u8>> {
                let mut bytes = vec![0_u8; indices.len() * row_bytes];
                read_pieces(&table, &indices, &mut bytes, pass, &stopped)?;
                Ok(bytes)
            });
        if let Ok(reading) = reading {
            self.ahead = Some(ReadAhead {
                keys: planned.keys,
                indices: planned.indices,
                stop,
                awaited: false,
                reading,
            });
        }
    }

    /// **[`Self::plan`] then [`Self::read`]**: the payload of a step word's rows, before the word.
    ///
    /// # Errors
    ///
    /// What either refuses.
    pub fn stage(&mut self, keys: &[SideRowKey]) -> Result<StagedRows, SideRowRefusal> {
        let planned = self.plan(keys)?;
        // the rows of a stage seen lately: byte for byte what the table answers, read from it once; a read ahead stays (a
        // cut chunk staged again is followed by the next chunk it is for), and one for keys no stage asks is stopped by
        // the next `read`
        if let Some(seen) = self
            .recent
            .iter()
            .position(|seen| seen.keys == planned.keys && seen.indices == planned.indices)
        {
            // the latest again: the stage taken stays kept across the round after it
            let landed = self
                .recent
                .remove(seen)
                .ok_or_else(|| SideRowRefusal::Payload("a recent stage went missing".to_owned()))?;
            let bytes = landed.bytes.clone();
            self.recent.push_back(landed);
            let rows = StepSideRows::new(planned.keys, self.heads(), self.row_bytes(), bytes)
                .map_err(|refusal| SideRowRefusal::Payload(refusal.to_string()))?;
            return Ok(StagedRows {
                rows,
                histories: planned.histories,
            });
        }
        let (keys, indices) = (planned.keys.clone(), planned.indices.clone());
        let staged = self.read(planned)?;
        if self.recent.len() == RECENT_STAGES {
            self.recent.pop_front();
        }
        self.recent.push_back(Landed {
            keys,
            indices,
            bytes: staged.rows.bytes().to_vec(),
        });
        Ok(staged)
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
        let (planned, cuts, _) = self.plan_cut(&keys, &ends, &NO_HISTORIES)?;
        let staged = self.read(planned)?;
        Ok(StagedRun {
            rows: staged.rows,
            cuts,
        })
    }

    /// **A verify word's side rows** (group 22 beside ABI 78): the payload of `keys` (each run's rows, a seat's
    /// consecutive positions from where its record stands), and each seat's records after each row of its run kept until
    /// its commit ([`Self::commit_kept`]); no record advances now. A later stage of a seat's verify replaces its kept
    /// records.
    ///
    /// # Errors
    ///
    /// What [`Self::stage`] refuses.
    pub fn stage_verify(&mut self, keys: &[SideRowKey]) -> Result<StepSideRows, SideRowRefusal> {
        let (planned, _, after) = self.plan_cut(keys, &[], &NO_HISTORIES)?;
        let staged = self.read(planned)?;
        let mut runs: BTreeMap<u32, Vec<SeatHistory>> = BTreeMap::new();
        for (key, history) in keys.iter().zip(after) {
            runs.entry(key.slot).or_default().push(history);
        }
        self.verifying.extend(runs);
        Ok(staged.rows)
    }

    /// **Seat `slot`'s verified run kept its first `kept` rows** (its commit answered): its record stands after them
    /// (where it stood for zero); the run's records go.
    pub fn commit_kept(&mut self, slot: u32, kept: usize) {
        if let Some(rows) = self.verifying.remove(&slot)
            && let Some(history) = kept.checked_sub(1).and_then(|last| rows.get(last))
        {
            self.seats.insert(slot, *history);
        }
    }

    /// **The step that read a stage answered**: its seats' records advance, and a verify run staged for one of them
    /// before it (a word answered `BUSY` or refused, whose seat then stepped plainly) is void: a later commit of it would
    /// move the record back.
    pub fn commit(&mut self, histories: PendingHistories) {
        for (slot, history) in histories.0 {
            self.verifying.remove(&slot);
            self.seats.insert(slot, history);
        }
    }

    /// **Seat `slot` was released**: its record goes (a seat steps again from position zero), and so does a read ahead
    /// of its rows, stopped unwaited (no later read can take rows planned over the record that went).
    pub fn release(&mut self, slot: u32) {
        self.seats.remove(&slot);
        if self
            .ahead
            .as_ref()
            .is_some_and(|ahead| ahead.keys.iter().any(|key| key.slot == slot))
            && let Some(stale) = self.ahead.take()
        {
            stale.stop();
        }
        self.verifying.remove(&slot);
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
