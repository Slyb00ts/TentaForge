// =============================================================================
// File: side_rows.rs
// Description: The host's side rows of a step (ABI 78, group 50): each seat's n-gram token history as the host's own
//              record (where a seat stands, the ids before it), carried by its prefix and park handles, and the gather
//              that turns a step word's rows into the payload `stage_side_rows` hands the device, the rows read from the
//              model's file through the system's file cache, a prompt's next word's rows read ahead on the model's
//              one reader thread while the device runs the word before, and a run nobody read ahead cut at a head whose
//              pass hides the reads of the rest. Backend-neutral: every backend that serves schedule class 5 reads the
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
//! slower on more threads; `evidence/TF-P02-140/apple-stream-side-rows-overlap-20261210.md`). Every read ahead of a model
//! runs on its one reader thread ([`Reader`]), started at the first and kept until the model goes: no thread a request.
//!
//! **A prompt's first run is cut at its head** ([`run_head`]) where the host reads slowly beside its passes: nothing read
//! its rows ahead, so the serial road read the whole run's rows before its word (342 to 346 ms of an 8,192-token prompt's
//! 2.31 s on the Apple GPU). The run's first word carries only a head of its chunks, whose rows are read before it, and
//! the rest of the run and the chunks after it are read ahead while the head runs; the next word takes them. Each chunk's payload is byte for byte the serial road's (the same keys, planned
//! over the same records), and a run's chunks are bit for bit their own calls (ABI 72), so the cut moves no bit.

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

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
/// take holds the serving loop's own read back by one piece at most (about 45 ms of Qwen4-35B-A3B's positional reads
/// through the file cache, `evidence/TF-P02-140/apple-stream-side-rows-overlap-20261210.md`'s rate), never by the
/// whole of it.
const AHEAD_PIECE_ROWS: usize = 16_384;

/// **The fewest keys a serving loop's read is timed over** ([`NgramSideRows::read_seconds_per_key`]): a shorter read is
/// mostly its call's fixed cost.
const MEASURED_READ_KEYS: usize = 256;

/// **The least read share a run is cut for** ([`run_head`]'s `read_per_pass`, a key's read over a token's pass): a cut
/// costs a narrower first pass and a word, about 20 ms on one R9700 (Qwen4-35B-A3B's 2K, 8K and 32K prompts 4 to 5 %
/// slower where every run was cut, `evidence/TF-P02-140/amd-qwen4-side-rows-head-cut-20261212.md`), whose reads are a
/// share of 0.01 to 0.02 there; the Apple GPU's are 0.17 (342 to 346 ms of an 8,192-token prompt beside a pass of about
/// 1.97 s). Below this share the run is read whole before its word, as it always was.
pub const LEAST_CUT_READ_PER_PASS: f64 = 0.05;

/// **The least share of a cut run's tokens its head carries** (one part in this many, [`run_head`]): a head shorter than
/// that would trade a narrow pass for a read the backend reads faster than it passes.
const HEAD_LEAST_PART: usize = 8;

/// **The chunks a prompt run's first word carries** (`tokens`, each chunk's token count, in order; `covered`, how many
/// leading chunks the read ahead in flight read; `read_per_pass`, a key's read time over a token's pass time, `None`
/// before both are measured): the whole run where any of it was read ahead (a later run of the prompt, whose read ahead
/// covers the chunks after it), it is shorter than three chunks, its share is unmeasured or under
/// [`LEAST_CUT_READ_PER_PASS`], or no head covers the rest; otherwise the fewest chunks, at least two (a run is two
/// chunks or more) and an eighth of the run's tokens, whose pass covers the reads of the chunks after them, read ahead
/// while it runs. The rest of the run is the next word's.
#[must_use]
pub fn run_head(tokens: &[usize], covered: usize, read_per_pass: Option<f64>) -> usize {
    let whole = tokens.len();
    let Some(share) = read_per_pass.filter(|share| *share >= LEAST_CUT_READ_PER_PASS) else {
        return whole;
    };
    if covered > 0 || whole < 3 {
        return whole;
    }
    let all: usize = tokens.iter().sum();
    let least = all.div_ceil(HEAD_LEAST_PART);
    let mut head_tokens = 0_usize;
    for (count, chunk) in tokens.iter().enumerate() {
        head_tokens += chunk;
        let head = count + 1;
        if head < 2 || head_tokens < least {
            continue;
        }
        let rest = all - head_tokens;
        if head_tokens as f64 >= share * rest as f64 {
            return head;
        }
    }
    whole
}

/// **The stages [`NgramSideRows::stage`] keeps the rows of**: a cut prompt pass's and the decode round's between two of
/// its segments.
const RECENT_STAGES: usize = 2;

/// **The table, its lock taken back from a reader that panicked holding it**: a read writes nothing of the reader that
/// a later read depends on, so the next read goes on (the panic is named where its thread is joined,
/// [`NgramSideRows::landed`]).
fn hold(table: &Mutex<Box<dyn TableRows>>) -> MutexGuard<'_, Box<dyn TableRows>> {
    table.lock().unwrap_or_else(PoisonError::into_inner)
}

/// **A read ahead in flight**: the rows planned (keys and table rows), the reader's answer to come, and the word that
/// stops it between two pieces.
struct ReadAhead {
    keys: Vec<SideRowKey>,
    indices: Vec<u64>,
    stop: Arc<AtomicBool>,
    reading: mpsc::Receiver<io::Result<Vec<u8>>>,
}

/// **One read the reader runs**: the table rows, the rows a hold of the table reads, the word that stops it, and where
/// its bytes go.
struct ReadJob {
    indices: Vec<u64>,
    piece: usize,
    stop: Arc<AtomicBool>,
    answer: mpsc::SyncSender<io::Result<Vec<u8>>>,
}

/// **A model's one reader thread** (`side-rows-ahead`): it runs the read aheads in the order they come, one at a time,
/// each in pieces of [`AHEAD_PIECE_ROWS`] rows with the table let go between two, and ends when the model's side rows go
/// (its queue closed). One read ahead is in flight at a time, so its queue holds that one and at most a stopped one that
/// ends after the piece it is reading.
struct Reader {
    jobs: mpsc::Sender<ReadJob>,
    thread: std::thread::JoinHandle<()>,
}

impl Reader {
    /// The reader of `table`, `None` where the system starts no thread.
    fn start(table: Arc<Mutex<Box<dyn TableRows>>>, row_bytes: usize) -> Option<Self> {
        let (jobs, queue) = mpsc::channel::<ReadJob>();
        let thread = std::thread::Builder::new()
            .name("side-rows-ahead".to_owned())
            .spawn(move || {
                while let Ok(job) = queue.recv() {
                    let read = Self::read(&table, row_bytes, &job);
                    // the read ahead went (stopped, or its model's stage went): nobody takes the bytes
                    let _ = job.answer.send(read);
                }
            })
            .ok()?;
        Some(Self { jobs, thread })
    }

    fn read(
        table: &Mutex<Box<dyn TableRows>>,
        row_bytes: usize,
        job: &ReadJob,
    ) -> io::Result<Vec<u8>> {
        let mut bytes = vec![0_u8; job.indices.len() * row_bytes];
        for (rows, into) in job
            .indices
            .chunks(job.piece)
            .zip(bytes.chunks_mut(job.piece * row_bytes))
        {
            if job.stop.load(Ordering::Relaxed) {
                return Err(io::Error::other("a read ahead nobody takes"));
            }
            hold(table).read_rows(rows, row_bytes, into)?;
        }
        Ok(bytes)
    }
}

/// **A read ahead landed**: its rows by key, for [`NgramSideRows::read`] to take where they are the ones it plans.
struct Landed {
    keys: Vec<SideRowKey>,
    indices: Vec<u64>,
    bytes: Vec<u8>,
}

impl ReadAhead {
    /// **Stops the read, unwaited**: the reader ends it after the piece it is reading, and its rows are never taken.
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
    gather: NgramGather,
    table: Arc<Mutex<Box<dyn TableRows>>>,
    ahead: Option<ReadAhead>,
    /// The reader thread, started at the first read ahead ([`Reader`]).
    reader: Option<Reader>,
    /// **Seconds a key's rows took the serving loop's last whole read** of at least [`MEASURED_READ_KEYS`] keys: what
    /// [`run_head`] weighs a run's reads by.
    read_seconds_per_key: Option<f64>,
    /// The rows a read ahead reads under one hold of the table ([`AHEAD_PIECE_ROWS`]).
    piece_rows: usize,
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
            gather,
            table: Arc::new(Mutex::new(table)),
            ahead: None,
            reader: None,
            read_seconds_per_key: None,
            piece_rows: AHEAD_PIECE_ROWS,
            panic_named: false,
            recent: std::collections::VecDeque::with_capacity(RECENT_STAGES),
            seats: BTreeMap::new(),
            handles: BTreeMap::new(),
            verifying: BTreeMap::new(),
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
    /// use.
    ///
    /// # Errors
    ///
    /// A failed read, or a payload past the word's bounds.
    pub fn read(&mut self, planned: PlannedRows) -> Result<StagedRows, SideRowRefusal> {
        let ahead = match self.ahead.take() {
            Some(ahead) if ahead.overlaps(&planned.keys) => Some(ahead),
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
                let started = std::time::Instant::now();
                self.read_table(&planned.indices, &mut bytes)?;
                if planned.keys.len() >= MEASURED_READ_KEYS {
                    self.read_seconds_per_key =
                        Some(started.elapsed().as_secs_f64() / planned.keys.len() as f64);
                }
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
    /// error) or the reader panicked, which is named on stderr the first time (the next read ahead starts another).
    fn landed(&mut self, ahead: ReadAhead) -> Option<Landed> {
        let bytes = match ahead.reading.recv() {
            Ok(read) => read.ok()?,
            Err(mpsc::RecvError) => {
                // the reader dropped the job unanswered: only its unwinding does
                self.reader_ended();
                return None;
            }
        };
        Some(Landed {
            keys: ahead.keys,
            indices: ahead.indices,
            bytes,
        })
    }

    /// **The reader thread ended** (it panicked: its queue never closes while the model's side rows stand): it is let go,
    /// and its panic is named on stderr the first time; the next read ahead starts another.
    fn reader_ended(&mut self) {
        let Some(reader) = self.reader.take() else {
            return;
        };
        let why = match reader.thread.join() {
            Err(panic) => panic
                .downcast_ref::<&str>()
                .map(|why| (*why).to_owned())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "no message".to_owned()),
            Ok(()) => "it ended".to_owned(),
        };
        if !self.panic_named {
            self.panic_named = true;
            eprintln!(
                "tenta side-rows: a read ahead of the n-gram table panicked ({why}); its rows are read again on the \
                 serving loop and the table's later reads go on"
            );
        }
    }

    /// Rows `indices` from the table, back to back into `into`.
    fn read_table(&self, indices: &[u64], into: &mut [u8]) -> Result<(), SideRowRefusal> {
        hold(&self.table)
            .read_rows(indices, self.gather.row_bytes(), into)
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
    /// ahead in flight is stopped first, unwaited. Keys the records refuse, or a reader the system will not start, read
    /// nothing ahead: the next stage reads (and refuses) as it would have. The model's one reader ([`Reader`]) reads in
    /// pieces of [`AHEAD_PIECE_ROWS`] rows and lets the table go between two, so a stopped read ends after its piece.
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
        // a reader that ended (it panicked) is named and started again
        if self
            .reader
            .as_ref()
            .is_some_and(|reader| reader.thread.is_finished())
        {
            self.reader_ended();
        }
        if self.reader.is_none() {
            self.reader = Reader::start(Arc::clone(&self.table), self.gather.row_bytes());
        }
        let Some(reader) = self.reader.as_ref() else {
            return;
        };
        let stop = Arc::new(AtomicBool::new(false));
        let (answer, reading) = mpsc::sync_channel(1);
        let job = ReadJob {
            indices: planned.indices.clone(),
            piece: self.piece_rows.max(1),
            stop: Arc::clone(&stop),
            answer,
        };
        if reader.jobs.send(job).is_ok() {
            self.ahead = Some(ReadAhead {
                keys: planned.keys,
                indices: planned.indices,
                stop,
                reading,
            });
        }
    }

    /// **Whether the read ahead in flight read every one of `keys`**: the chunks of a run whose rows were read ahead
    /// ([`run_head`]'s `covered`). Keys alone: the stage that takes them still holds each key's table rows to its plan.
    #[must_use]
    pub fn reads_ahead(&self, keys: &[SideRowKey]) -> bool {
        self.ahead.as_ref().is_some_and(|ahead| {
            let read: std::collections::HashSet<&SideRowKey> = ahead.keys.iter().collect();
            keys.iter().all(|key| read.contains(key))
        })
    }

    /// Seconds a key's rows took the serving loop's last whole read of at least [`MEASURED_READ_KEYS`] keys, `None`
    /// before one.
    #[must_use]
    pub fn read_seconds_per_key(&self) -> Option<f64> {
        self.read_seconds_per_key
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
