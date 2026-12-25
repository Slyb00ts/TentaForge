// =============================================================================
// File: side_rows.rs
// Description: The serving host's side rows of an admitted model (ABI 78, group 50): a `qwen4exp` document's n-gram
//              gather and its table read in place from the admitted bytes (`tenta_ngram::TableFile`: a llama.cpp file's
//              one tensor, or an MLX release's codes, scales and biases in its shards), built once where the device
//              declares `step-side-rows`; the records and the gather are `tenta_pool_runtime`'s.
// Example: let side = side_rows_of(&model, None)?; // None for a model whose step reads no side rows
// =============================================================================

use crate::error::{ServingRefusal, ServingResult};
use tenta_execution_artifact::StreamEncoding;
use tenta_ngram::{NgramGather, NgramHash, PositionalRead, TableFile, TableRows};
use tenta_pool_runtime::side_rows::{BringsTable, NgramSideRows};

/// Threads a step's table rows are read on (positional reads through the system's file cache).
pub const SIDE_ROW_READ_THREADS: usize = 4;

fn refusal(reason: impl Into<String>) -> ServingRefusal {
    ServingRefusal::ExecutorRefused {
        subject: "the step side rows",
        reason: reason.into(),
    }
}

/// **The side rows of `model`**, `None` for a model whose step reads none (every family but `qwen4exp`): its document's
/// ([`side_rows_of_document`]) over a reader of its own on the admitted bytes. The table's warm-up is sized from
/// `/proc/meminfo`'s `MemAvailable`, else from `host_available` (the binary's own reading where that file is absent: the
/// Mac, where the warm-up had never run and a new prompt's first rows came from untouched pages, 21 to 33 ms of an 8K
/// prompt's first token against 4.5 to 10 once the table was warm).
///
/// # Errors
///
/// What [`side_rows_of_document`] refuses, or a descriptor the system does not duplicate.
pub fn side_rows_of(
    model: &crate::model::AdmittedModel,
    host_available: Option<u64>,
) -> ServingResult<Option<NgramSideRows>> {
    if model.recognised().family != tenta_core_types::ModelFamily::Qwen4Exp {
        return Ok(None);
    }
    let descriptor = || {
        model
            .source()
            .admitted_bytes()
            .map_err(|error| refusal(format!("the admitted bytes' descriptor: {error}")))
    };
    let document = model.source().document();
    // one mapping of the admitted files, shared by the table's reads and its warm-up, so the pages the warm-up touches
    // are the ones the reads copy from
    let mapped = std::sync::Arc::new(MappedBytes::of(descriptor()?));
    let turn = std::sync::Arc::new(ReadingTurn::default());
    let (gather, parts, rows) = table_of(document)?;
    let reader = || {
        let mapped = std::sync::Arc::clone(&mapped);
        TableFile::in_parts(mapped, &parts, rows, SIDE_ROW_READ_THREADS)
    };
    let steps = StepsFirst {
        table: reader(),
        turn: std::sync::Arc::clone(&turn),
    };
    let prompts = StepsFirst {
        table: reader(),
        turn: std::sync::Arc::clone(&turn),
    };
    let mut side =
        NgramSideRows::new(gather, Box::new(steps)).reading_prompts_from(Box::new(prompts));
    // **only what the host holds beside the model's own bytes** (the weights are read through the system's file cache
    // and are never pushed out of it for the table): what `MemAvailable` leaves past the file's other bytes and a margin
    let table: u64 = parts.iter().map(|(_, bytes)| *bytes as u64 * rows).sum();
    let kept = model.source().file_len().saturating_sub(table);
    let available = warm_reading(
        crate::placement::SystemMemory::read().available(),
        host_available,
    );
    let limit = warm_budget(available, table, kept);
    eprintln!(
        "tenta side-rows warm={limit} table={table} kept={kept} mem_available={}",
        available.map_or_else(|| "unread".to_owned(), |bytes| bytes.to_string())
    );
    if limit > 0 {
        // **the warm-up lives exactly as long as the side rows** (the review of 015fb7128, its High): a model retired, or
        // refused at its bind, drops them, which stops the warm-up between two windows and joins its thread, so nothing
        // reads the model's mapping past its records. A thread the system will not start leaves the table cold: its rows
        // are read as they are asked for, nothing else.
        if let Some(warm) = WarmUp::start(mapped, (parts, rows), limit, turn) {
            side.keep_beside(Box::new(warm));
        }
    }
    Ok(Some(side))
}

/// **How many times as long as a step's read of a disk the warm-up has the disk behind it, and the longest it has.** A disk
/// gives the table in its order at ten times the rate and more of its scattered rows (a SATA disk behind USB: 320 against 8
/// to 24 MB/s), so decoders that read it at every step would keep themselves at its rate for minutes; four fifths of its
/// time bring the whole in soon.
const WARM_SHARE: (u32, std::time::Duration) = (4, std::time::Duration::from_millis(250));

/// The same from the moment a prompt waits for the table ([`BringsTable::sooner_than`]): the decoders go on, slower, a
/// token each within a second, and the prompt is written sooner.
const AWAITED_SHARE: (u32, std::time::Duration) = (10, std::time::Duration::from_millis(750));

/// **What a disk gives of a table in its order while it gives one scattered row**: 345 MB/s against 900 to 1,900 rows a
/// second on a SATA disk behind USB, whatever the batch. A prompt whose missing rows, at this much each, weigh more than what
/// is left of the table waits for it: a fixed measure, since the two times a server took for it came out nearly even.
const ORDERED_BYTES_A_ROW: u64 = 256 << 10;

/// The rows of a prompt read to see whether they lie on a disk at all.
const LOOKED_AT_ROWS: usize = 64;

/// The rows of `rows` a warm-up that has `read` bytes of a table (`parts`, each a row-zero offset and the bytes it takes a
/// row, one after the other over all `of` rows) has not brought in whole.
fn rows_missing(rows: &[u64], (parts, of): (&[(u64, usize)], u64), read: u64) -> Vec<u64> {
    let mut begins = 0;
    let mut whole = of;
    for (_, bytes) in parts {
        // the rows whose piece in this part is in
        let bytes = *bytes as u64;
        whole = whole.min(read.saturating_sub(begins).checked_div(bytes).unwrap_or(of));
        begins += bytes * of;
    }
    let past = rows.iter().filter(|row| **row >= whole);
    past.copied().collect()
}

/// Whether a warm-up with `left` bytes to read is through sooner than `missing` scattered rows come
/// ([`ORDERED_BYTES_A_ROW`]).
const fn table_is_nearer(left: u64, missing: usize) -> bool {
    left < (missing as u64).saturating_mul(ORDERED_BYTES_A_ROW)
}

/// **Whose turn it is to read the table**: a step's, whenever one reads, and its warm-up's in between, which is owed
/// [`WARM_SHARE`] times what a step's read took of a disk. Both read one disk where a start leaves the table out of the
/// file cache, and a step's few rows would lie behind megabytes of the warm-up's.
#[derive(Default)]
pub(crate) struct ReadingTurn {
    state: std::sync::Mutex<Turn>,
    changed: std::sync::Condvar,
}

#[derive(Default)]
struct Turn {
    /// The reads of steps under way.
    steps: usize,
    /// Until when the disk is the warm-up's.
    owed: Option<std::time::Instant>,
    /// A warm-up is under way.
    warming: bool,
    /// The bytes it has left, where it reads the whole table.
    left: Option<u64>,
    /// A prompt waits for it.
    awaited: bool,
    /// The warm-up is to end.
    stopped: bool,
}

impl ReadingTurn {
    fn turn(&self) -> std::sync::MutexGuard<'_, Turn> {
        let held = self.state.lock();
        held.unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn change(&self, with: impl FnOnce(&mut Turn)) {
        with(&mut self.turn());
        self.changed.notify_all();
    }

    /// A step's read begins, once the warm-up had its share.
    fn a_step_reads(&self) -> StepReads<'_> {
        let mut turn = self.turn();
        while turn.warming
            && let Some(left) = { turn.owed }
                .and_then(|owed| owed.checked_duration_since(std::time::Instant::now()))
                .filter(|left| !left.is_zero())
        {
            let woken = self.changed.wait_timeout(turn, left);
            turn = woken.unwrap_or_else(std::sync::PoisonError::into_inner).0;
        }
        turn.steps += 1;
        StepReads(self)
    }

    /// A few rows are read to see what one takes: no share is waited for, and the warm-up makes way as for a step.
    fn a_look(&self) -> StepReads<'_> {
        self.turn().steps += 1;
        StepReads(self)
    }

    /// The bytes a warm-up under way has left, where it reads the whole table.
    fn whole_table_left(&self) -> Option<u64> {
        let turn = self.turn();
        turn.left.filter(|_| turn.warming)
    }

    /// A step's read took `took` of a disk, or came from the file cache: what the warm-up is owed for it.
    fn a_step_read(&self, took: Option<std::time::Duration>) {
        self.change(|turn| {
            let (share, most) = if turn.awaited {
                AWAITED_SHARE
            } else {
                WARM_SHARE
            };
            turn.owed = took.map(|took| std::time::Instant::now() + (took * share).min(most));
        });
    }

    /// Waits while a step reads; whether the warm-up goes on.
    fn between_steps(&self) -> bool {
        let waits = |turn: &mut Turn| turn.steps > 0 && !turn.stopped;
        let turn = self.changed.wait_while(self.turn(), waits);
        !turn
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stopped
    }
}

/// A table whose reads its warm-up makes way for.
struct StepsFirst<T> {
    table: T,
    turn: std::sync::Arc<ReadingTurn>,
}

/// One read of a step under way, over at its drop.
struct StepReads<'turn>(&'turn ReadingTurn);

impl Drop for StepReads<'_> {
    fn drop(&mut self) {
        self.0.change(|turn| turn.steps -= 1);
    }
}

impl<T: TableRows> TableRows for StepsFirst<T> {
    fn read_rows(
        &mut self,
        indices: &[u64],
        row_bytes: usize,
        into: &mut [u8],
    ) -> std::io::Result<()> {
        let reads = self.turn.a_step_reads();
        let began = std::time::Instant::now();
        let read = self.table.read_rows(indices, row_bytes, into);
        let took = { self.table.reads_a_disk() }.then(|| began.elapsed());
        drop(reads);
        self.turn.a_step_read(took);
        read
    }

    fn reads_a_disk(&self) -> bool {
        self.table.reads_a_disk()
    }
}

/// **A table warm-up in flight** ([`warm_spans`] on a thread of its own), owned by the side rows it warms
/// (`NgramSideRows::keep_beside`): dropped, it stops the thread, which asks before every window, and joins it, so the
/// warm-up never outlives the model's records nor reads its mapping past them.
pub struct WarmUp {
    /// The bytes it warms, and the table they hold: its parts and its rows.
    bytes: std::sync::Arc<dyn PositionalRead + Send + Sync>,
    table: (Vec<(u64, usize)>, u64),
    turn: std::sync::Arc<ReadingTurn>,
    thread: Option<std::thread::JoinHandle<u64>>,
}

impl WarmUp {
    /// Starts warming the table of `bytes` (its parts, each a row-zero offset and the bytes it takes a row, and its rows),
    /// at most `limit` bytes, between the steps' reads `turn` names; `None` where the system starts no thread.
    #[must_use]
    pub(crate) fn start(
        bytes: std::sync::Arc<dyn PositionalRead + Send + Sync>,
        table: (Vec<(u64, usize)>, u64),
        limit: u64,
        turn: std::sync::Arc<ReadingTurn>,
    ) -> Option<Self> {
        let (parts, rows) = &table;
        let spans: Vec<(u64, u64)> = parts
            .iter()
            .map(|(offset, bytes)| (*offset, *bytes as u64 * rows))
            .collect();
        let (between, warmed) = (std::sync::Arc::clone(&turn), std::sync::Arc::clone(&bytes));
        let whole: u64 = spans.iter().map(|(_, length)| length).sum();
        turn.change(|turn| {
            turn.warming = true;
            turn.left = (limit >= whole).then_some(whole);
        });
        let thread = std::thread::Builder::new()
            .name("side-rows-warm".to_owned())
            .spawn(move || {
                let read = warm_spans(&*warmed, &spans, limit, &between);
                between.change(|turn| turn.warming = false);
                read
            });
        let Ok(thread) = thread else {
            turn.change(|turn| turn.warming = false);
            return None;
        };
        Some(Self {
            bytes,
            table,
            turn,
            thread: Some(thread),
        })
    }
}

impl BringsTable for WarmUp {
    fn under_way(&self) -> bool {
        self.turn.whole_table_left().is_some()
    }

    fn sooner_than(&self, rows: &[u64], row_bytes: usize) -> bool {
        let Some(left) = self.turn.whole_table_left() else {
            return false;
        };
        let (parts, of) = &self.table;
        let whole: u64 = parts.iter().map(|(_, bytes)| *bytes as u64 * of).sum();
        let missing = rows_missing(rows, (parts, *of), whole.saturating_sub(left));
        let waits = table_is_nearer(left, missing.len()) && self.on_a_disk(&missing, row_bytes);
        if waits {
            self.turn.change(|turn| turn.awaited = true);
        }
        eprintln!(
            "tenta side-rows prompt_rows={} missing={} table_left={left} waits={waits}",
            rows.len(),
            missing.len()
        );
        waits
    }
}

impl WarmUp {
    /// Whether `rows` come from a disk, as [`LOOKED_AT_ROWS`] of them say, read between the warm-up's windows.
    fn on_a_disk(&self, rows: &[u64], row_bytes: usize) -> bool {
        let every = rows.len().div_ceil(LOOKED_AT_ROWS).max(1);
        let some: Vec<u64> = rows.iter().step_by(every).copied().collect();
        // (a reader of its own, which says the rows before it reads them, as a prompt's does where they lie on a disk)
        let (parts, of) = &self.table;
        let bytes = std::sync::Arc::clone(&self.bytes);
        let mut table = TableFile::in_parts(bytes, parts, *of, SIDE_ROW_READ_THREADS);
        let mut into = vec![0_u8; some.len() * row_bytes];
        let _look = self.turn.a_look();
        table.read_rows(&some, row_bytes, &mut into).is_ok() && table.reads_a_disk()
    }
}

impl Drop for WarmUp {
    fn drop(&mut self) {
        self.turn.change(|turn| turn.stopped = true);
        if let Some(thread) = self.thread.take() {
            // (a warm-up that panicked has nothing to give back: its rows are read as they are asked for)
            let _ = thread.join();
        }
    }
}

/// **The admitted bytes read through read-only mappings of their files** (`tenta_device::plugin::ffi::FileMapping`): a
/// stretch that lies in a file as it is ([`tenta_model_formats::FileStretch`]) is copied out of its file's mapping, every
/// other byte read by the admitted bytes' own read, so a read answers the bytes a positional read answers. A table's
/// row parts are then copies, where each was an `fstat` and a `pread` (Qwen4-35B-A3B's 8,192-token prompt, 131,072 rows
/// of three parts through the file cache: 317 to 354 ms of system calls against 1.2 to 1.5 ms of copies from pages
/// already touched, a C probe of the same reads on the M5 Max; `evidence/TF-P02-140/apple-side-rows-mapped-20261212.md`).
/// The files' lengths are checked once a batch ([`PositionalRead::before_batch`]), not once a piece: a file whose length
/// changed is refused at the next batch. Where a file maps nothing (Windows, a refusal) every read is the admitted
/// bytes' own.
pub struct MappedBytes {
    bytes: tenta_model_formats::AdmittedBytes,
    maps: Vec<tenta_device::plugin::ffi::FileMapping>,
    stretches: Vec<tenta_model_formats::FileStretch>,
}

impl MappedBytes {
    /// `bytes` read through mappings of every file they are read from, or through their own reads where any file maps
    /// nothing (named on stderr once).
    #[must_use]
    pub fn of(bytes: tenta_model_formats::AdmittedBytes) -> Self {
        // each file at the length it was admitted at: one rewritten since is refused here and read by the bytes' own
        // reads, which refuse it
        let mapped = bytes
            .files()
            .and_then(|files| {
                files
                    .into_iter()
                    .map(|(file, admitted)| {
                        tenta_device::plugin::ffi::FileMapping::of(file, admitted)
                    })
                    .collect::<std::io::Result<Vec<_>>>()
            })
            .and_then(|maps| Ok((maps, bytes.stretches()?)));
        match mapped {
            Ok((maps, stretches)) => Self {
                bytes,
                maps,
                stretches,
            },
            Err(error) => {
                eprintln!(
                    "tenta side-rows: the model's files are read in place, unmapped ({error})"
                );
                Self {
                    bytes,
                    maps: Vec::new(),
                    stretches: Vec::new(),
                }
            }
        }
    }

    /// The mapping `length` bytes from byte `at` lie in whole, and where in its file.
    fn mapped(
        &self,
        at: u64,
        length: usize,
    ) -> Option<(&tenta_device::plugin::ffi::FileMapping, u64)> {
        let index = self
            .stretches
            .partition_point(|stretch| stretch.start + stretch.length <= at);
        let stretch = self.stretches.get(index)?;
        let whole = stretch.start <= at && at + length as u64 <= stretch.start + stretch.length;
        let map = self.maps.get(stretch.file).filter(|_| whole)?;
        Some((map, stretch.offset + (at - stretch.start)))
    }
}

impl PositionalRead for MappedBytes {
    fn read_exact_at(&self, into: &mut [u8], at: u64) -> std::io::Result<()> {
        match self.mapped(at, into.len()) {
            Some((map, offset)) => map.read(into, offset),
            None => self.bytes.read_exact_at(into, at),
        }
    }

    fn before_batch(&self) -> std::io::Result<()> {
        for map in &self.maps {
            if !map.unchanged()? {
                return Err(std::io::Error::other(
                    "a model file changed length since it was admitted",
                ));
            }
        }
        Ok(())
    }

    fn will_read(&self, at: u64, length: usize) {
        if let Some((map, offset)) = self.mapped(at, length) {
            map.will_read(offset, length);
        }
    }
}

/// **The host memory a table warm-up leaves free**: the operating system's reserve and what the serving process still
/// takes while it serves (its requests' buffers, records and the side rows' own reads).
pub const WARM_MARGIN_BYTES: u64 = 4 << 30;

/// **The least warm-up worth its reads**: a budget below it warms nothing, and every row is read as it is asked for.
pub const WARM_FLOOR_BYTES: u64 = 256 << 20;

/// **The host reading a table warm-up is sized from**: `MemAvailable` where `/proc/meminfo` answers it, else the binary's
/// own reading (`host_available`, the Mac's and Windows' memory calls). Nothing but the warm-up reads the second: the pool
/// plans and every other division keep [`crate::placement::SystemMemory::read`] alone.
#[must_use]
pub const fn warm_reading(meminfo: Option<u64>, host_available: Option<u64>) -> Option<u64> {
    match meminfo {
        Some(available) => Some(available),
        None => host_available,
    }
}

/// **How many bytes of a `table`-byte n-gram table to warm**, front to back, where `available` is `MemAvailable` at the
/// bind and `kept` the model file's other bytes: what the host has beside those bytes and [`WARM_MARGIN_BYTES`], at most
/// the table; nothing where that is under [`WARM_FLOOR_BYTES`] or `MemAvailable` could not be read. The file's other
/// bytes are held whether or not the file cache holds them now: a warm-up never takes their room, so it never evicts the
/// weights, which are read through the same cache.
#[must_use]
pub fn warm_budget(available: Option<u64>, table: u64, kept: u64) -> u64 {
    let Some(available) = available else {
        return 0;
    };
    let room = available
        .saturating_sub(kept)
        .saturating_sub(WARM_MARGIN_BYTES);
    if room < WARM_FLOOR_BYTES {
        0
    } else {
        room.min(table)
    }
}

/// **The bytes a table warm-up reads at once**, the next as many asked for behind them: a disk with nothing left to do
/// between two reads gives less (a SATA disk behind USB 234 against 319 MB/s, and no more from further ahead), and a step's
/// rows wait behind these two at most (128 rows 65 against 63 ms there).
pub const WARM_READ_BYTES: usize = 1 << 20;

/// **Reads `spans` (offset, bytes) of `bytes` once, front to back**, so the system's file cache holds the n-gram table
/// before steps ask for its rows (ADR-0013 amendment of 2026-12-09, a side-reading model's chain): a step's rows are a
/// hash of its tokens, spread over the whole table, and each one the cache does not hold is a read of the disk on the
/// step's critical path (Qwen4-35B-A3B on one AMD card, eight clients: 332 against 421 tokens a second in aggregate
/// with the table evicted). Reads at most `limit` bytes ([`warm_budget`]), the spans' front; checks the files before each
/// window it reads ([`PositionalRead::before_batch`]: a mapping's files at their admitted lengths, so a file truncated
/// since is never touched) and says it whole and the one behind it before it reads it ([`PositionalRead::will_read`]: a
/// step's scattered faults between two windows make the system give up reading ahead of a fault); reads only between the
/// steps' reads
/// ([`ReadingTurn`]); stops at the first check or read that fails, and before any window once its [`WarmUp`] is dropped with
/// the model's records; answers the bytes read.
pub(crate) fn warm_spans(
    bytes: &dyn PositionalRead,
    spans: &[(u64, u64)],
    limit: u64,
    turn: &ReadingTurn,
) -> u64 {
    let mut buffer = vec![0_u8; WARM_READ_BYTES];
    let mut read = 0_u64;
    let table: u64 = spans.iter().map(|(_, length)| length).sum();
    for &(offset, length) in spans {
        let mut at = 0_u64;
        while at < length && read < limit {
            let take = (length - at).min(WARM_READ_BYTES as u64).min(limit - read) as usize;
            let Some(window) = buffer.get_mut(..take) else {
                return read;
            };
            if !turn.between_steps() || bytes.before_batch().is_err() {
                return read;
            }
            let behind = (length - at)
                .min(limit - read)
                .min(2 * WARM_READ_BYTES as u64);
            bytes.will_read(offset + at, behind as usize);
            if bytes.read_exact_at(window, offset + at).is_err() {
                return read;
            }
            at += take as u64;
            read += take as u64;
            turn.change(|turn| turn.left = (limit >= table).then(|| table - read));
        }
    }
    read
}

/// A table's gather, its parts (row-zero offset, bytes a row) and its rows.
type TableOf = (NgramGather, Vec<(u64, usize)>, u64);

/// The table's gather, its parts (row-zero offset, bytes a row) and its rows, of a `qwen4exp` document.
fn table_of(document: &tenta_model_formats::GgufDocument) -> ServingResult<TableOf> {
    let (_, block) = crate::qwen4exp_artifact::qwen4exp_block(document)?;
    let StreamEncoding::Stored { table: tensor, .. } = &block.encoding else {
        return Err(refusal(
            "a qwen4exp file's stream block names no table tensor",
        ));
    };
    let hash = NgramHash::from_buffers(
        block.table.order as usize,
        block.table.heads_per_order as usize,
        &block.table.multipliers,
        &block.table.sizes,
        &block.table.offsets,
        tensor.rows,
        block.table.eos,
    )
    .map_err(|error| refusal(error.to_string()))?;
    let width = block.stream.table_width;
    let gather = NgramGather::new(hash, tensor.encoding, width)
        .map_err(|error| refusal(error.to_string()))?;
    let parts = tensor
        .parts(width)
        .filter(|parts| parts.iter().map(|(_, bytes)| bytes).sum::<usize>() == gather.row_bytes())
        .ok_or_else(|| {
            refusal(format!(
                "{} rows of {} bytes where its {} encoding of {width} values takes {}",
                tensor.name,
                tensor.stride,
                tensor.encoding.name(),
                gather.row_bytes()
            ))
        })?;
    Ok((gather, parts, tensor.rows))
}

/// **The side rows of a `qwen4exp` document read from `bytes`**: the document's own hash buffers (`StreamTable`), the
/// table's row encoding, width and parts (one tensor of a GGUF file; an MLX release's codes, scales and biases, a staged
/// side row the three laid back to back), read in place by [`SIDE_ROW_READ_THREADS`] threads.
///
/// # Errors
///
/// A document whose table the reader or the hash refuses, or a table stored past the encoding's row size.
pub fn side_rows_of_document(
    document: &tenta_model_formats::GgufDocument,
    bytes: impl PositionalRead + 'static,
) -> ServingResult<NgramSideRows> {
    let (gather, parts, rows) = table_of(document)?;
    let table = TableFile::in_parts(bytes, &parts, rows, SIDE_ROW_READ_THREADS);
    Ok(NgramSideRows::new(gather, Box::new(table)))
}

#[cfg(test)]
mod tests {
    /// **The binary's own host reading sizes the table warm-up alone** (the coordinator's conditions of 2026-12-15 on the
    /// Mac's warm-up): `/proc/meminfo` wins where it answers, the binary's reading only where it does not;
    /// `SystemMemory::read` is the file's alone (unread on a Mac, as before); and the executor's field reaches the side
    /// rows' builder and nothing else, so no pool plan reads it.
    ///
    /// **Mutation caught.** Preferring the binary's reading over `MemAvailable`, reading it in `SystemMemory::read`, or
    /// handing the field to any other part of the executor each fail an assertion.
    #[test]
    fn the_binarys_host_reading_sizes_the_warm_up_alone() {
        assert_eq!(super::warm_reading(Some(7), Some(9)), Some(7));
        assert_eq!(super::warm_reading(None, Some(9)), Some(9));
        assert_eq!(super::warm_reading(None, None), None);
        let read = crate::placement::SystemMemory::read().available();
        if std::path::Path::new("/proc/meminfo").exists() {
            assert!(read.is_some(), "MemAvailable is read where the file is");
        } else {
            assert_eq!(read, None, "SystemMemory::read reads the file alone");
        }
        let execute = include_str!("execute.rs");
        assert_eq!(execute.matches("options.host_available").count(), 1);
        assert_eq!(
            execute.matches("host_available,\n").count(),
            1,
            "one call hands it on"
        );
        assert_eq!(
            execute
                .matches("side_rows_of(model?, host_available)")
                .count(),
            1
        );
        for source in [include_str!("placement.rs"), include_str!("concurrent.rs")] {
            assert!(
                !source.contains("host_available"),
                "no pool plan reads the warm-up's reading"
            );
        }
    }

    use crate::execute::side_rows_offered;
    use tenta_device::plugin::groups::CapabilityPredicate;

    /// **A table's warm-up reads every byte of its spans once, front to back** (the system's file cache then holds the
    /// table), in reads no larger than [`super::WARM_READ_BYTES`], the next one asked for behind each.
    ///
    /// **Mutation caught.** A span's last partial read skipped; a read of the whole span at once; one read said at a time.
    #[test]
    fn a_warm_up_reads_every_span_once() {
        use std::sync::Mutex;
        #[derive(Default)]
        struct Recorded(Mutex<Vec<(u64, usize)>>, Mutex<Vec<(u64, usize)>>);
        impl tenta_ngram::PositionalRead for Recorded {
            fn read_exact_at(&self, into: &mut [u8], at: u64) -> std::io::Result<()> {
                self.0.lock().expect("the record").push((at, into.len()));
                Ok(())
            }
            fn will_read(&self, at: u64, length: usize) {
                self.1.lock().expect("the record").push((at, length));
            }
        }
        let recorded = Recorded::default();
        let chunk = super::WARM_READ_BYTES as u64;
        let spans = [(100, 2 * chunk + 7), (10 * chunk, 5)];
        assert_eq!(
            super::warm_spans(&recorded, &spans, u64::MAX, &Default::default()),
            2 * chunk + 12
        );
        let reads = recorded.0.into_inner().expect("the record");
        let chunk = chunk as usize;
        assert_eq!(
            reads,
            vec![
                (100, chunk),
                (100 + chunk as u64, chunk),
                (100 + 2 * chunk as u64, 7),
                (10 * chunk as u64, 5)
            ]
        );
        let said = recorded.1.into_inner().expect("the record");
        assert_eq!(
            said,
            vec![
                (100, 2 * chunk),
                (100 + chunk as u64, chunk + 7),
                (100 + 2 * chunk as u64, 7),
                (10 * chunk as u64, 5)
            ],
            "each with the one behind it"
        );
    }

    /// **A warm-up takes only the room the host has beside the model's own bytes** ([`super::warm_budget`]): the whole
    /// table where it fits beside the file's other bytes and the margin, a prefix where part of it does, nothing where
    /// less than the floor does or `MemAvailable` was not read; and [`super::warm_spans`] stops at its limit, inside a
    /// span and before the next one.
    ///
    /// **Mutation caught.** The kept bytes or the margin not taken off; the floor dropped; a limit read past.
    #[test]
    fn a_warm_up_takes_only_the_room_beside_the_weights() {
        use super::{WARM_FLOOR_BYTES, WARM_MARGIN_BYTES, warm_budget};
        let gib = 1_u64 << 30;
        let (table, kept) = (11 * gib, 21 * gib);
        // room for all of it: the table
        assert_eq!(warm_budget(Some(40 * gib), table, kept), table);
        // room for part of it: the part, never the weights' room
        let part = 30 * gib - kept - WARM_MARGIN_BYTES;
        assert_eq!(warm_budget(Some(30 * gib), table, kept), part);
        // under the floor, or the weights alone past the host: nothing
        let short = kept + WARM_MARGIN_BYTES + WARM_FLOOR_BYTES - 1;
        assert_eq!(warm_budget(Some(short), table, kept), 0);
        assert_eq!(warm_budget(Some(kept + WARM_FLOOR_BYTES), table, kept), 0);
        assert_eq!(warm_budget(Some(gib), table, kept), 0);
        assert_eq!(warm_budget(None, table, kept), 0);
        // a prefix: front to back, cut inside the first span, the second never read
        struct Counted(std::sync::Mutex<Vec<(u64, usize)>>);
        impl tenta_ngram::PositionalRead for Counted {
            fn read_exact_at(&self, into: &mut [u8], at: u64) -> std::io::Result<()> {
                self.0.lock().expect("the record").push((at, into.len()));
                Ok(())
            }
        }
        let counted = Counted(std::sync::Mutex::new(Vec::new()));
        let chunk = super::WARM_READ_BYTES as u64;
        let spans = [(0, 3 * chunk), (100 * chunk, chunk)];
        assert_eq!(
            super::warm_spans(&counted, &spans, chunk + 9, &Default::default()),
            chunk + 9
        );
        let reads = counted.0.into_inner().expect("the record");
        assert_eq!(reads, vec![(0, chunk as usize), (chunk, 9)]);
    }

    /// **A model retired while its warm-up runs stops the warm-up and joins its thread before its records go** (the
    /// review of 015fb7128, its High): a warm-up over a slow reader of a long table, dropped with the side rows that keep
    /// it (`NgramSideRows::keep_beside`), reads no window after the drop answers, and the thread's hold of the mapping
    /// is given back by then (the reader's last strong reference is the test's).
    ///
    /// **Mutation caught.** The stop flag not read between windows (the drop waits out the whole table: the test's
    /// deadline fails); the thread detached instead of joined (a read after the drop, and the mapping still held).
    #[test]
    fn a_retired_models_warm_up_stops_and_joins_before_its_records_go() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Slow(AtomicUsize);
        impl tenta_ngram::PositionalRead for Slow {
            fn read_exact_at(&self, _into: &mut [u8], _at: u64) -> std::io::Result<()> {
                std::thread::sleep(std::time::Duration::from_millis(2));
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
        }
        let slow = std::sync::Arc::new(Slow(AtomicUsize::new(0)));
        // a terabyte of table: hours of windows at 2 ms each
        let turn = std::sync::Arc::default();
        let warm = super::WarmUp::start(
            std::sync::Arc::clone(&slow) as _,
            a_terabyte(),
            u64::MAX,
            turn,
        )
        .expect("a thread");
        while slow.0.load(Ordering::SeqCst) < 3 {
            std::thread::yield_now();
        }
        let dropped = std::time::Instant::now();
        let held = std::sync::Mutex::new(Some(warm));
        // the side rows that keep it go, and with them the warm-up
        drop(held.lock().expect("the guard").take());
        assert!(
            dropped.elapsed() < std::time::Duration::from_secs(5),
            "the drop waited {:?}: the warm-up was not stopped",
            dropped.elapsed()
        );
        let at_drop = slow.0.load(Ordering::SeqCst);
        assert_eq!(
            std::sync::Arc::strong_count(&slow),
            1,
            "the warm-up's thread still holds the mapping"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert_eq!(
            slow.0.load(Ordering::SeqCst),
            at_drop,
            "a window was read after the warm-up was dropped"
        );
    }

    /// **A step's rows go before the table's warm-up**: while a step reads, the warm-up reads no window but the one it had
    /// begun, goes on once the step has its rows, and dropped behind a step that still reads it ends at once.
    ///
    /// **Mutation caught.** The warm-up not asking whose turn it is: it reads through the step's read. The drop not waking
    /// it: the test never ends.
    #[test]
    fn a_steps_rows_go_before_the_warm_up() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Barrier};
        use tenta_ngram::TableRows;
        struct Windows(AtomicUsize);
        impl tenta_ngram::PositionalRead for Windows {
            fn read_exact_at(&self, _into: &mut [u8], _at: u64) -> std::io::Result<()> {
                std::thread::sleep(std::time::Duration::from_micros(200));
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
        }
        /// A step's read that begins at the first meeting and ends at the second.
        struct Held(Arc<Barrier>);
        impl TableRows for Held {
            fn read_rows(&mut self, _: &[u64], _: usize, _: &mut [u8]) -> std::io::Result<()> {
                self.0.wait();
                self.0.wait();
                Ok(())
            }
        }
        let windows = Arc::new(Windows(AtomicUsize::new(0)));
        let read = || windows.0.load(Ordering::SeqCst);
        let past = |count: usize| {
            while read() <= count {
                std::thread::yield_now();
            }
        };
        let turn = Arc::<super::ReadingTurn>::default();
        let warm = super::WarmUp::start(
            Arc::clone(&windows) as _,
            a_terabyte(),
            u64::MAX,
            Arc::clone(&turn),
        )
        .expect("a thread");
        past(3);
        let meeting = Arc::new(Barrier::new(2));
        let table = super::StepsFirst {
            table: Held(Arc::clone(&meeting)),
            turn,
        };
        let begin = |mut table: super::StepsFirst<Held>| {
            std::thread::spawn(move || {
                table.read_rows(&[], 1, &mut []).expect("read");
                table
            })
        };
        let step = begin(table);
        meeting.wait();
        let begun = read();
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(read() <= begun + 1, "the warm-up read beside the step");
        meeting.wait();
        let table = step.join().expect("the step");
        past(begun + 1);
        // the next step's read holds it again, and it is dropped there
        let step = begin(table);
        meeting.wait();
        drop(warm);
        assert_eq!(Arc::strong_count(&windows), 1, "its thread is gone");
        meeting.wait();
        drop(step.join().expect("the next step"));
    }

    /// **Behind a step that read a disk the warm-up has its share of it**: the next step's read begins only once the disk
    /// was the warm-up's for [`super::WARM_SHARE`] times as long, and at once where the step's rows came from the file cache
    /// or no warm-up is under way.
    ///
    /// **Mutation caught.** The next read not waiting: it begins behind the first one's end. The share owed without a
    /// warm-up: the last read waits.
    #[test]
    fn the_warm_up_has_its_share_of_a_disk_the_steps_read() {
        use std::sync::Arc;
        use std::time::{Duration, Instant};
        use tenta_ngram::TableRows;
        const READ: Duration = Duration::from_millis(5);
        struct Endless;
        impl tenta_ngram::PositionalRead for Endless {
            fn read_exact_at(&self, _into: &mut [u8], _at: u64) -> std::io::Result<()> {
                std::thread::sleep(Duration::from_micros(200));
                Ok(())
            }
        }
        /// A table that says when each read began and ended, from a disk or not.
        struct Timed(Vec<(Instant, Instant)>, bool);
        impl TableRows for Timed {
            fn read_rows(&mut self, _: &[u64], _: usize, _: &mut [u8]) -> std::io::Result<()> {
                let began = Instant::now();
                std::thread::sleep(READ);
                self.0.push((began, Instant::now()));
                Ok(())
            }
            fn reads_a_disk(&self) -> bool {
                self.1
            }
        }
        let turn = Arc::<super::ReadingTurn>::default();
        let table = Timed(Vec::new(), true);
        let turn_of_steps = Arc::clone(&turn);
        let mut steps = super::StepsFirst {
            table,
            turn: turn_of_steps,
        };
        let read = |steps: &mut super::StepsFirst<Timed>| {
            steps.read_rows(&[], 1, &mut []).expect("read");
            turn.turn().owed.is_some()
        };
        let warm =
            super::WarmUp::start(Arc::new(Endless), a_terabyte(), u64::MAX, Arc::clone(&turn));
        assert!(read(&mut steps) && read(&mut steps));
        let [(_, ended), (began, _)] = steps.table.0[..] else {
            panic!("two reads");
        };
        assert!(
            began - ended >= READ * super::WARM_SHARE.0,
            "{:?}",
            began - ended
        );
        steps.table.1 = false;
        assert!(!read(&mut steps), "rows of the file cache owe nothing");
        steps.table.1 = true;
        assert!(read(&mut steps));
        drop(warm);
        assert!(
            !turn.turn().warming,
            "nothing is owed to a warm-up that ended"
        );
    }

    /// A table of one part, a terabyte in rows of 1 KB: hours of windows.
    fn a_terabyte() -> (Vec<(u64, usize)>, u64) {
        (vec![(0, 1 << 10)], 1 << 30)
    }

    /// **A prompt waits by the rows it misses, not by a clock**: with 7.5 GB of the table to come the 132,000 a long text
    /// misses weigh more than four times as much, a few hundred a short call misses next to nothing, and 10,000 are weighed
    /// against what is left. A row is in once the warm-up is past every part of it.
    ///
    /// **Mutation caught.** The rows the warm-up passed counted as missing, or only a row's first part looked at.
    #[test]
    fn a_prompt_is_weighed_by_the_rows_it_misses() {
        use super::{rows_missing, table_is_nearer};
        const LEFT: u64 = 7_500_000_000;
        assert!(table_is_nearer(LEFT / 4, 132_000) && table_is_nearer(4 * LEFT, 132_000));
        assert!(!table_is_nearer(LEFT, 528) && !table_is_nearer(LEFT, 10_000));
        assert!(table_is_nearer(LEFT / 4, 10_000));
        assert!(!table_is_nearer(0, 0) && table_is_nearer(0, 1));
        // 100 rows of four bytes in one part and two in the one behind it
        let table = (&[(7, 4), (1_000, 2)][..], 100);
        let missing = |read| rows_missing(&[0, 10, 49, 50, 99], table, read);
        assert_eq!(missing(0), [0, 10, 49, 50, 99]);
        assert_eq!(
            missing(400),
            [0, 10, 49, 50, 99],
            "the second part is to come"
        );
        assert_eq!(missing(421), [10, 49, 50, 99]);
        assert_eq!(missing(500), [50, 99]);
        assert_eq!(missing(600), Vec::<u64>::new());
    }

    /// **A long prompt waits for the warm-up and a short one reads its rows**, with 64 GB of the table to come. Behind a
    /// prompt that waits the decoders' steps give the warm-up the larger share. Nobody waits whose rows are in memory, for a
    /// warm-up that reads only a part of the table, nor for one that ended.
    ///
    /// **Mutation caught.** The comparison turned round: the short prompt waits. The rows not looked at: the prompt whose
    /// rows are in memory waits. A disk that is waited for as the rows are said taken for memory. The part warmed taken for
    /// the whole: a long prompt waits for rows that never come.
    #[test]
    fn a_long_prompt_waits_for_the_warm_up_and_a_short_one_reads() {
        use std::sync::Arc;
        use std::time::Duration;
        use tenta_pool_runtime::side_rows::BringsTable;
        const ROW: Duration = Duration::from_micros(100);
        /// Where the rows lie: a disk waited for in their read, one waited for as they are said, or memory.
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Disk {
            Read,
            Said,
            Memory,
        }
        impl tenta_ngram::PositionalRead for Disk {
            fn read_exact_at(&self, into: &mut [u8], _at: u64) -> std::io::Result<()> {
                if into.len() == super::WARM_READ_BYTES {
                    std::thread::sleep(2 * ROW);
                } else if *self == Self::Read {
                    std::thread::sleep(ROW);
                }
                Ok(())
            }
            fn will_read(&self, _at: u64, length: usize) {
                if *self == Self::Said && length < super::WARM_READ_BYTES {
                    std::thread::sleep(ROW);
                }
            }
        }
        const GB: u64 = 1 << 30;
        // the table's last 300,000 rows, and its last thousand
        let long: Vec<u64> = ((64 << 20) - 300_000..64 << 20).collect();
        let short = &long[299_000..];
        let owed = |turn: &super::ReadingTurn| {
            turn.a_step_read(Some(100 * ROW));
            let owed = turn.turn().owed.expect("a disk was read");
            owed.saturating_duration_since(std::time::Instant::now())
        };
        for (limit, disk, waits) in [
            (64 * GB, Disk::Read, true),
            (64 * GB, Disk::Said, true),
            (64 * GB, Disk::Memory, false),
            (32 * GB, Disk::Read, false),
        ] {
            let turn = Arc::<super::ReadingTurn>::default();
            let table = (vec![(0, 1 << 10)], 64 << 20);
            let warm = super::WarmUp::start(Arc::new(disk), table, limit, Arc::clone(&turn))
                .expect("a thread");
            assert_eq!(warm.under_way(), limit == 64 * GB);
            assert!(owed(&turn) <= 100 * ROW * super::WARM_SHARE.0);
            assert!(!warm.sooner_than(short, 1 << 10), "a quarter of a GB");
            assert_eq!(warm.sooner_than(&long, 1 << 10), waits, "{limit} {disk:?}");
            assert_eq!(owed(&turn) > 100 * ROW * super::WARM_SHARE.0, waits);
            turn.change(|turn| turn.warming = false);
            assert!(!warm.under_way() && !warm.sooner_than(&long, 1 << 10));
        }
    }

    /// **A model whose device does not declare `step-side-rows` gets no payload** (ABI 78): no predicate, no bound
    /// model, or no admitted model, and the executor stages nothing before its step words.
    #[test]
    fn no_payload_without_the_predicate() {
        let every = u64::MAX;
        let without = every & !(1_u64 << CapabilityPredicate::StepSideRows.bit());
        assert!(side_rows_offered(without, true, None, None).is_none());
        assert!(side_rows_offered(0, true, None, None).is_none());
        assert!(side_rows_offered(every, false, None, None).is_none());
        // the predicate beside a bound model the executor was handed none of: nothing to read
        assert!(side_rows_offered(every, true, None, None).is_none());
    }

    /// **A model whose step reads no side rows gets none, whatever the device declares**: a dense Llama file beside
    /// `step-side-rows`.
    #[cfg(feature = "fixture")]
    #[test]
    fn no_payload_for_a_model_that_reads_none() {
        let (path, model) = crate::model::tests::tiny_model("no-side-rows");
        assert!(side_rows_offered(u64::MAX, true, Some(&model), None).is_none());
        drop(model);
        let _ = std::fs::remove_file(path);
    }

    /// **A release's side rows are its table's stored rows** (ADR-0013 amendment of 2026-12-09): a small MLX release of
    /// Qwen4 MoE through the door, its side rows staged for three tokens of one seat, are the hash's rows of those tokens
    /// read from the release's shards, each its codes, scale and bias laid back to back (80 bytes a row of 32 at 4 bits
    /// a group of 32 under `BF16` parameters: 16 + 2 + 2), and decode to `scale · code + bias`; the producer records the
    /// table's three spans and the checkpoint's form, and keeps the release's affine sources (version 3).
    ///
    /// **Mutation caught.** The scales and biases parts swapped in the reader; the table's row zero taken from the codes
    /// of the first shard alone (the second shard's rows wrong).
    #[cfg(feature = "fixture")]
    #[test]
    fn side_rows_from_a_release_are_its_stored_rows() {
        use tenta_device::plugin::repr::SideRowKey;
        use tenta_model_formats::qwen4exp_fixture::{
            EOS, RELEASE_TABLE_WIDTH, ReleaseFixture, release_table_config, release_table_row,
            write_release,
        };
        let directory =
            std::env::temp_dir().join(format!("tenta-side-rows-release-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        write_release(&directory, ReleaseFixture::default());
        let (document, files) = tenta_model_formats::read_release(&directory).expect("the release");
        let (_, block) = crate::qwen4exp_artifact::qwen4exp_block(&document).expect("the block");
        let table = block.table_tensor().expect("the table");
        let encoding =
            tenta_ngram::RowEncoding::mlx_affine(4, 32, tenta_ngram::AffineParameter::Bf16)
                .expect("admitted");
        assert_eq!((table.encoding, table.stride), (encoding, 16));
        assert_eq!(table.spans().len(), 3);
        assert_eq!(
            block.form(),
            Some(tenta_execution_artifact::StreamForm::Checkpoint)
        );
        let spans = crate::qwen4exp_artifact::qwen4exp_source_spans(&document)
            .expect("version 3's sources");
        assert!(
            spans
                .iter()
                .any(|span| span.encoding == tenta_execution_artifact::STREAM_MLX_AFFINE)
        );

        let mut side = super::side_rows_of_document(&document, files).expect("the side rows");
        let tokens = [5_u32, 7, 9];
        let keys: Vec<SideRowKey> = tokens
            .iter()
            .enumerate()
            .map(|(position, token)| SideRowKey {
                slot: 0,
                token: *token,
                position: position as u64,
            })
            .collect();
        let staged = side.stage(&keys).expect("staged");
        let hash = tenta_ngram::NgramHash::derive(&release_table_config(), EOS).expect("derive");
        let gather = tenta_ngram::NgramGather::new(hash, encoding, RELEASE_TABLE_WIDTH as usize)
            .expect("gather");
        let mut seat = tenta_ngram::NgramSeat::default();
        let mut rows = Vec::new();
        for token in tokens {
            gather.rows_of(token, &mut seat, &mut rows);
        }
        let expected: Vec<u8> = rows
            .iter()
            .flat_map(|row| {
                let (codes, scale, bias) = release_table_row(*row);
                [codes, scale.to_vec(), bias.to_vec()].concat()
            })
            .collect();
        assert_eq!(staged.rows.row_bytes(), 20);
        assert_eq!(staged.rows.bytes(), expected.as_slice());
        let mut values = [0.0_f32; 32];
        for (row, stored) in rows.iter().zip(expected.chunks(20)) {
            encoding.decode(stored, &mut values).expect("decode");
            let (scale, bias) = ((row % 4 + 1) as f32 / 8.0, -((row % 3) as f32));
            assert_eq!(values[3], scale * ((row + 3) % 16) as f32 + bias);
        }
        let _ = std::fs::remove_dir_all(&directory);
    }

    /// **The mapped bytes answer what the release's own reads answer** ([`super::MappedBytes`]): every byte of a small MLX
    /// release of Qwen4 MoE, read in windows of 1 to 97 bytes that cross every stretch's edges (its n-gram table's joined
    /// shards, its other tensors, its derived bytes), equals the stream's own read; the side rows staged through the
    /// mapping are the ones staged through the stream; and a shard whose length changed is refused at the next batch.
    ///
    /// **Mutation caught.** A stretch's file offset taken without the read's place within it; the length check dropped.
    #[cfg(feature = "fixture")]
    #[test]
    fn mapped_bytes_are_the_streams_bytes() {
        use tenta_device::plugin::repr::SideRowKey;
        use tenta_model_formats::AdmittedBytes;
        use tenta_model_formats::qwen4exp_fixture::{ReleaseFixture, write_release};
        use tenta_ngram::PositionalRead;
        let directory =
            std::env::temp_dir().join(format!("tenta-side-rows-mapped-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        write_release(&directory, ReleaseFixture::default());
        let (document, files) = tenta_model_formats::read_release(&directory).expect("the release");
        let length = files.len();
        let plain = AdmittedBytes::Release(files.try_clone().expect("a clone"));
        let mapped =
            super::MappedBytes::of(AdmittedBytes::Release(files.try_clone().expect("a clone")));
        assert!(
            !mapped.maps.is_empty() || cfg!(not(unix)),
            "every shard maps on Unix"
        );
        mapped.before_batch().expect("unchanged");
        let (mut at, mut window) = (0_u64, 1_usize);
        while at < length {
            let take = (window as u64).min(length - at) as usize;
            let (mut ours, mut theirs) = (vec![0_u8; take], vec![1_u8; take]);
            // said or not, inside a file or past its end, the bytes are the bytes
            mapped.will_read(at, 2 * take);
            mapped.read_exact_at(&mut ours, at).expect("a mapped read");
            plain.read_exact_at(&mut theirs, at).expect("a read");
            assert_eq!(ours, theirs, "{take} bytes from {at}");
            at += take as u64;
            window = window % 97 + 1;
        }
        let keys: Vec<SideRowKey> = (0..40_u32)
            .map(|position| SideRowKey {
                slot: 0,
                token: position * 7 % 50,
                position: u64::from(position),
            })
            .collect();
        let staged = |bytes: Box<dyn Fn() -> AdmittedBytes>, mapped: bool| {
            let mut side = if mapped {
                super::side_rows_of_document(&document, super::MappedBytes::of(bytes()))
            } else {
                super::side_rows_of_document(&document, bytes())
            }
            .expect("the side rows");
            side.stage(&keys).expect("staged").rows.bytes().to_vec()
        };
        let clone = || AdmittedBytes::Release(files.try_clone().expect("a clone"));
        assert_eq!(
            staged(Box::new(clone), true),
            staged(Box::new(clone), false)
        );
        // a shard grown under the mapping: refused at the next batch
        if cfg!(unix) {
            let shard = std::fs::read_dir(&directory)
                .expect("the directory")
                .filter_map(Result::ok)
                .map(|entry| entry.path())
                .find(|path| {
                    path.extension()
                        .is_some_and(|extension| extension == "safetensors")
                })
                .expect("a shard");
            let mut file = std::fs::OpenOptions::new()
                .append(true)
                .open(&shard)
                .expect("open");
            std::io::Write::write_all(&mut file, &[0]).expect("grown");
            assert!(mapped.before_batch().is_err(), "a changed shard is refused");
        }
        drop(mapped);
        // a shard rewritten after the admission, before the mapping: never mapped at its new length, every read of it
        // refused, and the warm-up reads none of it
        if cfg!(unix) {
            let late =
                super::MappedBytes::of(AdmittedBytes::Release(files.try_clone().expect("a clone")));
            assert!(late.maps.is_empty(), "a changed shard maps nothing");
            let mut byte = [0_u8; 1];
            let refused = (0..length)
                .step_by(4_093)
                .any(|at| late.read_exact_at(&mut byte, at).is_err());
            assert!(refused, "the changed shard's bytes are refused");
            let mapped_after =
                super::MappedBytes::of(AdmittedBytes::Release(files.try_clone().expect("a clone")));
            assert_eq!(
                super::warm_spans(&mapped_after, &[(0, length)], u64::MAX, &Default::default()),
                0,
                "the warm-up reads nothing of a changed release"
            );
        }
        let _ = std::fs::remove_dir_all(&directory);
    }
}
