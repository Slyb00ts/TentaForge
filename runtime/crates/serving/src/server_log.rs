//! **A serving thread never waits for the file its lines go to.**
//!
//! A server prints some lines behind every request. Written straight to a file, each is a `write` that waits where the system
//! holds the file's page for the disk: beside a busy disk a new request stood for 5.9 seconds behind such a line
//! (`evidence/TF-P02-140/nvidia-rounds-ask-the-driver-nothing-20261226.md`).
//!
//! [`begin`] puts a pipe where the process's two outputs were. Every print of every crate, and of a vendor's library, goes into
//! it as it did into the file, in the same order. A thread cuts what comes out into lines and queues them; another writes the
//! queue to the file. The first never touches the file, so the pipe is always read.
//!
//! **The queue holds [`MOST_BYTES`].** A line that finds no room is dropped and counted, and the count stands where the lines would
//! have. The last [`FAULT_RESERVE`] bytes are for lines that report a refusal, a fault or a fence ([`reports_a_fault`]).
//!
//! **What is queued is written before the process ends**, for [`END_LIMIT`] at most: at a return ([`Printing`]'s drop), behind a panic's
//! own lines, at `SIGINT` and `SIGTERM`, and before an end at once ([`flush`]). A process that is killed loses what the queue held.
#![cfg_attr(not(unix), allow(dead_code))]

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// The bytes of lines that wait for the file at most.
const MOST_BYTES: usize = 4 << 20;

/// The part of [`MOST_BYTES`] that only a line reporting a fault may take.
const FAULT_RESERVE: usize = 256 << 10;

/// The longest an end of the process waits for the file.
const END_LIMIT: Duration = Duration::from_secs(2);

/// The bytes written to the file at once at most.
const BATCH_BYTES: usize = 64 << 10;

/// What a count of dropped lines takes of the queue's bytes.
const COUNT_BYTES: usize = 128;

/// A mark in the pipe: every line printed before it lies before it. No line holds a zero byte followed by these words, and a
/// pipe takes a write this short as one piece.
const MARK: &[u8] = b"\0tenta: every line before this one\0";

/// **Whether a line reports a refusal, a fault or a fence**: it holds one of the words the server's crates name them by. A counter that reads zero
/// (`refused=0`, on the lines behind every request) reports none.
fn reports_a_fault(line: &[u8]) -> bool {
    const WORDS: [&[u8]; 10] = [
        b"refus",
        b"fault",
        b"fence",
        b"lost",
        b"panicked",
        b"error",
        b"fail",
        b"cannot",
        b"no number",
        b"overflow",
    ];
    WORDS.iter().any(|word| {
        line.windows(word.len()).enumerate().any(|(at, found)| {
            found.eq_ignore_ascii_case(word)
                && !counts_none(line.get(at + word.len()..).unwrap_or_default())
        })
    })
}

/// Whether a name that ends in `rest` is a counter of none: the rest of its word, `=` and zeros.
fn counts_none(rest: &[u8]) -> bool {
    let mut bytes = rest
        .iter()
        .skip_while(|byte| byte.is_ascii_alphanumeric() || **byte == b'_');
    let digits: Vec<u8> = match bytes.next() {
        Some(b'=') => bytes
            .take_while(|byte| !byte.is_ascii_whitespace())
            .copied()
            .collect(),
        _ => Vec::new(),
    };
    !digits.is_empty() && digits.iter().all(|byte| *byte == b'0')
}

/// What a pipe's bytes are cut into.
#[derive(Debug, PartialEq, Eq)]
enum Piece {
    Line(Vec<u8>),
    Mark,
}

/// **Cuts a pipe's bytes into lines and marks.** A line keeps its line end. A mark inside a line that is still being printed parts it: the part before it
/// goes on its way, for the process may end behind the mark, and the rest follows it to the same output.
#[derive(Default)]
struct Cutter {
    tail: Vec<u8>,
}

impl Cutter {
    fn cut(&mut self, bytes: &[u8], mut each: impl FnMut(Piece)) {
        self.tail.extend_from_slice(bytes);
        loop {
            let end = self.tail.iter().position(|byte| *byte == b'\n');
            let length = end.unwrap_or(self.tail.len());
            let mut places = self
                .tail
                .windows(MARK.len())
                .take((length + 1).saturating_sub(MARK.len()));
            if let Some(at) = places.position(|found| found == MARK) {
                let before: Vec<u8> = self.tail.drain(..at).collect();
                self.tail.drain(..MARK.len());
                if !before.is_empty() {
                    each(Piece::Line(before));
                }
                each(Piece::Mark);
            } else if let Some(end) = end {
                each(Piece::Line(self.tail.drain(..=end).collect()));
            } else {
                // a line longer than a batch goes on in pieces, unless a mark may have begun in it
                let mut last = self.tail.iter().rev().take(MARK.len());
                if self.tail.len() > BATCH_BYTES && !last.any(|byte| *byte == 0) {
                    each(Piece::Line(std::mem::take(&mut self.tail)));
                }
                return;
            }
        }
    }
}

/// Lines that were not written, and their bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Missed {
    lines: u64,
    bytes: u64,
}

impl Missed {
    fn count(&mut self, bytes: usize) {
        self.add(Self {
            lines: 1,
            bytes: bytes as u64,
        });
    }

    fn add(&mut self, more: Self) {
        self.lines += more.lines;
        self.bytes += more.bytes;
    }

    fn line(self) -> Vec<u8> {
        format!(
            "tenta server_log dropped_lines={} dropped_bytes={} reason=the-file-took-no-more\n",
            self.lines, self.bytes
        )
        .into_bytes()
    }
}

enum Item {
    /// A line for the output of this number.
    Line(usize, Vec<u8>),
    Missed(Missed),
    /// A mark of the pipe of this number.
    Mark(usize),
}

/// The lines that wait for the file, in the order they were printed.
struct Queue {
    items: VecDeque<Item>,
    bytes: usize,
    most: usize,
    reserve: usize,
    /// Dropped since the last item was queued.
    missed: Missed,
    /// The marks of each pipe that the writer has passed.
    passed: Vec<u64>,
}

impl Queue {
    fn admit(&mut self, output: usize, line: Vec<u8>) {
        let room = if reports_a_fault(&line) {
            self.most
        } else {
            self.most - self.reserve
        };
        let count = if self.missed.lines == 0 {
            0
        } else {
            COUNT_BYTES
        };
        if self.bytes + count + line.len() > room {
            self.missed.count(line.len());
            return;
        }
        self.name_the_missed();
        self.bytes += line.len();
        self.items.push_back(Item::Line(output, line));
    }

    fn name_the_missed(&mut self) {
        if self.missed.lines > 0 {
            self.bytes += COUNT_BYTES;
            self.items
                .push_back(Item::Missed(std::mem::take(&mut self.missed)));
        }
    }

    /// The next bytes for one output, at most [`BATCH_BYTES`] where they are more than one line, and the marks that lie before what is left.
    fn batch(&mut self) -> Batch {
        let mut batch = Batch::default();
        if self.items.is_empty() {
            self.name_the_missed();
        }
        while let Some(item) = self.items.front() {
            let (output, length) = match item {
                Item::Line(output, line) => (*output, line.len()),
                Item::Missed(_) => (self.passed.len() - 1, COUNT_BYTES),
                Item::Mark(_) => (batch.output, 0),
            };
            let holds = !batch.bytes.is_empty();
            if holds && (output != batch.output || batch.bytes.len() + length > BATCH_BYTES) {
                break;
            }
            batch.output = output;
            self.bytes -= length;
            match self.items.pop_front() {
                Some(Item::Line(_, line)) => {
                    batch.holds.count(line.len());
                    batch.bytes.extend_from_slice(&line);
                }
                Some(Item::Missed(missed)) => {
                    batch.holds.add(missed);
                    batch.bytes.extend_from_slice(&missed.line());
                }
                Some(Item::Mark(pipe)) => batch.marks.push(pipe),
                None => {}
            }
        }
        batch
    }
}

#[derive(Default)]
struct Batch {
    output: usize,
    bytes: Vec<u8>,
    /// What goes missing where the file refuses the batch.
    holds: Missed,
    marks: Vec<usize>,
}

/// The queue between the thread that reads and the thread that writes.
struct Shared {
    queue: Mutex<Queue>,
    came: Condvar,
    wrote: Condvar,
}

impl Shared {
    fn new(outputs: usize, most: usize, reserve: usize) -> Self {
        Self {
            queue: Mutex::new(Queue {
                items: VecDeque::new(),
                bytes: 0,
                most,
                reserve,
                missed: Missed::default(),
                passed: vec![0; outputs],
            }),
            came: Condvar::new(),
            wrote: Condvar::new(),
        }
    }

    fn queue(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Queues what comes out of `pipe`, until its last writer is gone.
    fn read(&self, output: usize, mut pipe: impl Read) {
        let (mut cutter, mut bytes) = (Cutter::default(), vec![0; BATCH_BYTES]);
        loop {
            let read = match pipe.read(&mut bytes) {
                Ok(0) => return,
                Ok(read) => read,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return,
            };
            let mut queue = self.queue();
            cutter.cut(bytes.get(..read).unwrap_or_default(), |piece| match piece {
                Piece::Line(line) => queue.admit(output, line),
                Piece::Mark => queue.items.push_back(Item::Mark(output)),
            });
            drop(queue);
            self.came.notify_one();
        }
    }

    /// Writes the queue to `files`, one for each output, for as long as the process lives. A line that a file refuses is counted as dropped, and the
    /// count waits for the next line.
    fn write(&self, mut files: Vec<impl Write>) {
        let mut refused = false;
        loop {
            let mut queue = self.queue();
            while queue.items.is_empty() && (refused || queue.missed.lines == 0) {
                queue = self
                    .came
                    .wait(queue)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            let batch = queue.batch();
            drop(queue);
            refused = !batch.bytes.is_empty()
                && files.get_mut(batch.output).is_none_or(|file| {
                    file.write_all(&batch.bytes)
                        .and_then(|()| file.flush())
                        .is_err()
                });
            let mut queue = self.queue();
            if refused {
                queue.missed.add(batch.holds);
            }
            for pipe in batch.marks {
                if let Some(passed) = queue.passed.get_mut(pipe) {
                    *passed += 1;
                }
            }
            drop(queue);
            self.wrote.notify_all();
        }
    }

    /// Waits until the writer has passed `marks` of every pipe, or until `limit` is over; whether it has.
    fn passed(&self, marks: u64, limit: Duration) -> bool {
        let end = Instant::now() + limit;
        let mut queue = self.queue();
        while queue.passed.iter().any(|passed| *passed < marks) {
            let Some(left) = end.checked_duration_since(Instant::now()) else {
                return false;
            };
            queue = self
                .wrote
                .wait_timeout(queue, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        true
    }
}

/// The write ends of the pipes, one mark after another in each of them.
struct Marks<W> {
    pipes: Vec<W>,
    set: u64,
}

impl<W: Write> Marks<W> {
    /// Sets a mark behind everything printed so far; how many each pipe has now.
    fn set(&mut self) -> u64 {
        for pipe in &mut self.pipes {
            // a pipe nobody reads any more has nothing to wait for but the limit
            let _ = pipe.write_all(MARK);
        }
        self.set += 1;
        self.set
    }
}

#[cfg(unix)]
pub use process::{Printing, begin, flush};

/// The process's own two outputs.
#[cfg(unix)]
mod process {
    use super::{
        Arc, Duration, END_LIMIT, FAULT_RESERVE, MOST_BYTES, Marks, Mutex, PoisonError, Read,
        Shared, Write,
    };
    use crate::plugin::{end_by_signal, put_output_on, tell_stop_signals};
    use std::cell::Cell;
    use std::fs::File;
    use std::io::{PipeWriter, stderr, stdout};
    use std::os::fd::{AsFd, OwnedFd};
    use std::os::unix::fs::MetadataExt;
    use std::sync::OnceLock;

    struct Outputs {
        shared: Arc<Shared>,
        marks: Mutex<Marks<PipeWriter>>,
        /// The process's outputs as they were, in the order standard output, error output.
        files: [OwnedFd; 2],
    }

    static OUTPUTS: OnceLock<Outputs> = OnceLock::new();

    thread_local! {
        /// A thread of this module: it never waits for itself.
        static WRITES: Cell<bool> = const { Cell::new(false) };
    }

    /// **While it lives, the process prints through the queue.** Its drop writes what is queued and gives the outputs back.
    #[must_use = "the lines go straight to the file again once this is dropped"]
    pub struct Printing(());

    impl Drop for Printing {
        fn drop(&mut self) {
            let Some(outputs) = OUTPUTS.get() else { return };
            let _ = stdout().flush();
            flush();
            for (output, file) in (1..).zip(&outputs.files) {
                let _ = put_output_on(output, file.as_fd());
            }
            // what another thread printed between the two
            flush();
        }
    }

    /// **Writes everything printed so far**, or as much as the file takes in [`END_LIMIT`]. Nothing to do where the outputs are the process's own.
    pub fn flush() {
        flush_within(END_LIMIT);
    }

    fn flush_within(limit: Duration) {
        let Some(outputs) = OUTPUTS.get() else { return };
        if WRITES.get() {
            return;
        }
        let set = outputs
            .marks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .set();
        outputs.shared.passed(set, limit);
    }

    /// **Puts the queue between the process and its outputs**, once a process. Where the system gives no pipe or no thread, the lines go straight to the
    /// file as before, and one of them says so.
    pub fn begin() -> Option<Printing> {
        match opened() {
            Ok(printing) => Some(printing),
            Err(error) => {
                eprintln!("tenta server_log direct=true error={error}");
                None
            }
        }
    }

    fn opened() -> std::io::Result<Printing> {
        if OUTPUTS.get().is_some() {
            return Err(std::io::Error::other("begun once already"));
        }
        stdout().flush()?;
        let kept = [
            stdout().as_fd().try_clone_to_owned()?,
            stderr().as_fd().try_clone_to_owned()?,
        ];
        let files = [
            File::from(kept[0].try_clone()?),
            File::from(kept[1].try_clone()?),
        ];
        let place = |file: &File| file.metadata().map(|at| (at.dev(), at.ino()));
        // two outputs into one file keep their order only in one pipe
        let one = place(&files[0])? == place(&files[1])?;
        let files: Vec<File> = files.into_iter().skip(usize::from(one)).collect();
        let shared = Arc::new(Shared::new(files.len(), MOST_BYTES, FAULT_RESERVE));
        let mut pipes = Vec::with_capacity(files.len());
        for output in 0..files.len() {
            let (read, write) = std::io::pipe()?;
            let queue = Arc::clone(&shared);
            thread("server-log-read", move || queue.read(output, read))?;
            pipes.push(write);
        }
        let queue = Arc::clone(&shared);
        thread("server-log-write", move || queue.write(files))?;
        let (mut stopped, stop) = std::io::pipe()?;
        thread("server-log-stop", move || {
            let mut signal = [0];
            if stopped.read_exact(&mut signal).is_ok() {
                WRITES.set(false);
                flush();
                end_by_signal(i32::from(signal[0]));
            }
        })?;
        let ([first, ..], [.., last]) = (pipes.as_slice(), pipes.as_slice()) else {
            return Err(std::io::Error::other("no pipe"));
        };
        let ends = [first.try_clone()?, last.try_clone()?];
        let outputs = Outputs {
            shared,
            marks: Mutex::new(Marks { pipes, set: 0 }),
            files: kept,
        };
        if OUTPUTS.set(outputs).is_err() {
            return Err(std::io::Error::other("begun once already"));
        }
        let printing = Printing(());
        for (output, pipe) in (1..).zip(&ends) {
            put_output_on(output, pipe.as_fd())?;
        }
        tell_stop_signals(OwnedFd::from(stop));
        let before = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |panic| {
            before(panic);
            flush();
        }));
        Ok(printing)
    }

    fn thread(name: &str, run: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
        std::thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || {
                WRITES.set(true);
                run();
            })?;
        Ok(())
    }
}

/// Off Unix the lines go straight to the process's outputs.
#[cfg(not(unix))]
#[must_use = "the lines go straight to the file again once this is dropped"]
pub struct Printing(());

/// Off Unix the lines go straight to the process's outputs: there is nothing to begin.
#[cfg(not(unix))]
pub fn begin() -> Option<Printing> {
    None
}

/// Off Unix every line is written where it is printed.
#[cfg(not(unix))]
pub fn flush() {}

#[cfg(test)]
mod tests;
