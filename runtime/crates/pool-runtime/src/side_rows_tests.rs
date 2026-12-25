// =============================================================================
// File: side_rows_tests.rs
// Description: The host's side rows against `tenta_ngram`'s own definitions on a synthetic IQ4_NL table in a file: the
//              payload a step word's rows stage, a prefix handle at position p carrying the ids before p, a seat that
//              cannot rewind, and a released seat.
// Example: cargo test -p tenta-pool-runtime side_rows
// =============================================================================

use super::*;
use tenta_ngram::{NgramHash, RowEncoding, TableFile};

/// Values a table row holds: one `IQ4_NL` block.
const WIDTH: usize = 32;
/// Rows of the synthetic table (the hash's sub-tables, 4 rows each, at offsets 0 and 4).
const TABLE_ROWS: u64 = 8;

/// The hash of `tenta_ngram`'s own gather test: order 3, one head an order, sub-tables of 4 rows, end-of-text id 9.
fn hash() -> NgramHash {
    NgramHash::from_buffers(3, 1, &[1, 3, 5], &[4, 4], &[0, 4], TABLE_ROWS, 9).expect("hash")
}

fn gather() -> NgramGather {
    NgramGather::new(hash(), RowEncoding::Iq4Nl, WIDTH).expect("gather")
}

/// **A synthetic table in a file**: 5 header bytes, then row `r` an `IQ4_NL` block of scale one whose codes are
/// `(r + i) mod 16`, so every row decodes to its own values.
fn table_file(name: &str) -> (std::path::PathBuf, TableFile) {
    let directory =
        std::env::temp_dir().join(format!("tenta-side-rows-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&directory).expect("directory");
    let path = directory.join("table.bin");
    let row_bytes = RowEncoding::Iq4Nl.row_bytes(WIDTH).expect("row bytes");
    let mut bytes = vec![0x5a_u8; 5];
    for row in 0..TABLE_ROWS as u8 {
        bytes.extend(0x3c00_u16.to_le_bytes());
        bytes.extend((0..16_u8).map(|i| ((row + i) % 16) | (((row + 2 * i) % 16) << 4)));
    }
    std::fs::write(&path, &bytes).expect("write");
    let file = std::fs::File::open(&path).expect("open");
    (
        directory,
        TableFile::whole(file, 5, TABLE_ROWS, row_bytes, 2),
    )
}

fn key(slot: u32, token: u32, position: u64) -> SideRowKey {
    SideRowKey {
        slot,
        token,
        position,
    }
}

/// **`tenta_ngram`'s reference of one seat's tokens**: the decoded values of every token's heads, fed from position
/// zero, read through the crate's own gather.
fn reference_values(tokens: &[u32]) -> Vec<f32> {
    // each call its own directory: the tests run at once and each removes what it made
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let (directory, mut table) = table_file(&format!("reference-{call}"));
    let gather = gather();
    let mut seat = NgramSeat::default();
    let mut rows = Vec::new();
    for token in tokens {
        gather.rows_of(*token, &mut seat, &mut rows);
    }
    let mut values = vec![0.0_f32; rows.len() * WIDTH];
    gather
        .gather(&mut table, &rows, &mut values)
        .expect("the reference gather");
    std::fs::remove_dir_all(directory).expect("clean");
    values
}

/// The decoded values of a payload's rows, key after key, each key's heads in order.
fn decoded(rows: &StepSideRows) -> Vec<f32> {
    let row_bytes = rows.row_bytes() as usize;
    let mut values = vec![0.0_f32; rows.bytes().len() / row_bytes * WIDTH];
    for (row, out) in rows.bytes().chunks(row_bytes).zip(values.chunks_mut(WIDTH)) {
        RowEncoding::Iq4Nl.decode(row, out).expect("decode");
    }
    values
}

/// **The host's gather is `tenta_ngram`'s**: two seats' rows staged in one word, one of them across two words (a
/// prompt chunk, then a decode row), decode to the values the crate's own gather reads for each seat's tokens alone.
///
/// **Mutation.** Continue a seat from the other seat's record, or skip `commit`: the second word's rows differ.
#[test]
fn the_host_gather_answers_the_reference_rows() {
    let (directory, table) = table_file("host");
    let mut side = NgramSideRows::new(gather(), Box::new(table));
    assert_eq!((side.heads(), side.row_bytes()), (2, 18));
    // a prompt chunk of seat 0 and the first token of seat 1, in one word
    let first = [key(0, 1, 0), key(0, 2, 1), key(0, 9, 2), key(1, 3, 0)];
    let staged = side.stage(&first).expect("stage");
    assert_eq!(staged.rows.keys(), &first);
    side.commit(staged.histories);
    // seat 0's decode row after its chunk
    let second = side.stage(&[key(0, 4, 3)]).expect("stage");
    side.commit(second.histories);
    assert_eq!(side.history(0).map(|history| history.next), Some(4));
    let seat0: Vec<f32> = decoded(&staged.rows)[..3 * 2 * WIDTH]
        .iter()
        .copied()
        .chain(decoded(&second.rows))
        .collect();
    assert_eq!(seat0, reference_values(&[1, 2, 9, 4]));
    assert_eq!(
        decoded(&staged.rows)[3 * 2 * WIDTH..],
        reference_values(&[3])[..]
    );
    std::fs::remove_dir_all(directory).expect("clean");
}

/// **A prefix handle at position p carries the ids before p** (ADR-0013 amendment of 2026-12-08, decision 4): a seat
/// fed `p` tokens publishes its record at `p`; another seat attached to that handle at `p` stages the next token's rows
/// as a seat fed every token from zero does, and as the record the prefix's tokens derive. A handle attached away
/// from its end gives the seat no record, and its next step is refused by name, as is a seat stepping behind where it
/// stands (a seat cannot rewind).
///
/// **Mutation.** Keep the handle's record at the seat's start, or let `attach` take a record at another position:
/// the attached seat's rows differ or its refusal goes.
#[test]
fn a_prefix_handle_at_position_p_carries_the_ids_before_p() {
    let (directory, table) = table_file("handle");
    let mut side = NgramSideRows::new(gather(), Box::new(table));
    let prompt = [5_u32, 6, 7, 2];
    let p = prompt.len() as u64;
    let keys: Vec<SideRowKey> = prompt
        .iter()
        .zip(0..)
        .map(|(token, position)| key(0, *token, position))
        .collect();
    let staged = side.stage(&keys).expect("stage");
    side.commit(staged.histories);
    // the seat publishes at its end; a handle behind it keeps nothing
    assert!(side.publish(0, p, 77));
    assert!(!side.publish(0, p - 1, 78));
    assert_eq!(side.handle_history(78), None);
    assert_eq!(
        side.handle_history(77),
        Some(SeatHistory::of_tokens(&prompt))
    );
    // a second seat attaches the handle at p and steps the next token
    assert!(side.attach(1, 77, p));
    let attached = side.stage(&[key(1, 3, p)]).expect("stage");
    // a cold seat fed every token from zero
    let cold_keys: Vec<SideRowKey> = prompt
        .iter()
        .chain([3_u32].iter())
        .zip(0..)
        .map(|(token, position)| key(2, *token, position))
        .collect();
    let cold = side.stage(&cold_keys).expect("stage");
    assert_eq!(
        attached.rows.row(0),
        cold.rows.row(prompt.len()),
        "the attached seat's row is the cold seat's"
    );
    // the record the prefix's tokens derive is the handle's
    side.attach_tokens(3, &prompt);
    assert_eq!(side.history(3), side.handle_history(77));
    // a handle attached away from its end: no record, and the seat's next step is refused
    assert!(!side.attach(4, 77, p - 1));
    assert!(matches!(
        side.stage(&[key(4, 3, p - 1)]),
        Err(SideRowRefusal::NotWhereTheSeatStands {
            slot: 4,
            held: None,
            ..
        })
    ));
    // a seat steps behind where it stands: refused, its record unchanged
    assert!(matches!(
        side.stage(&[key(0, 3, 2)]),
        Err(SideRowRefusal::NotWhereTheSeatStands {
            slot: 0,
            position: 2,
            held: Some(4)
        })
    ));
    // a released seat steps again from zero only
    side.release(0);
    assert!(side.stage(&[key(0, 3, p)]).is_err());
    assert!(side.stage(&[key(0, 3, 0)]).is_ok());
    side.drop_handle(77);
    assert!(!side.attach(1, 77, p));
    std::fs::remove_dir_all(directory).expect("clean");
}

/// **A stage that is refused, or never committed, advances nothing**: the seat's record stands where it stood.
#[test]
fn an_uncommitted_stage_leaves_the_records() {
    let (directory, table) = table_file("uncommitted");
    let mut side = NgramSideRows::new(gather(), Box::new(table));
    let staged = side.stage(&[key(0, 1, 0)]).expect("stage");
    side.commit(staged.histories);
    let before = side.history(0);
    let unread = side.stage(&[key(0, 2, 1)]).expect("stage");
    drop(unread);
    assert_eq!(side.history(0), before);
    // a token whose row would be past a table the hash was not built for is never read
    assert!(side.plan(&[key(0, 2, 1)]).is_ok());
    std::fs::remove_dir_all(directory).expect("clean");
}

/// **A chunk run's stage is its chunks' words**: the one payload is the chunks' payloads in order, and a run that wrote
/// `completed` chunks whole leaves the record where the words of those chunks alone leave it (none for zero).
#[test]
fn a_runs_stage_is_its_chunks_words_and_commits_what_it_wrote() {
    let tokens = [1_u32, 7, 2, 9, 3, 3, 6];
    let chunks: [&[u32]; 3] = [&tokens[..3], &tokens[3..5], &tokens[5..]];
    let keyed: Vec<Vec<SideRowKey>> = chunks
        .iter()
        .scan(0_u64, |at, chunk| {
            let keys = chunk
                .iter()
                .zip(*at..)
                .map(|(token, position)| key(4, *token, position))
                .collect();
            *at += chunk.len() as u64;
            Some(keys)
        })
        .collect();
    let views: Vec<&[SideRowKey]> = keyed.iter().map(Vec::as_slice).collect();
    let (directory, table) = table_file("run");
    let mut words = NgramSideRows::new(gather(), Box::new(table));
    let mut payload = Vec::new();
    let mut after = Vec::new();
    for keys in &keyed {
        let staged = words.stage(keys).expect("a chunk's word");
        payload.extend(decoded(&staged.rows));
        words.commit(staged.histories);
        after.push(words.history(4));
    }
    assert_eq!(payload, reference_values(&tokens));
    for completed in 0..=chunks.len() {
        let (directory, table) = table_file(&format!("run-{completed}"));
        let mut run = NgramSideRows::new(gather(), Box::new(table));
        let staged = run.stage_run(&views).expect("the run");
        assert_eq!(decoded(&staged.rows), payload);
        run.commit(staged.through(completed));
        let expected = completed.checked_sub(1).and_then(|last| after[last]);
        assert_eq!(run.history(4), expected, "completed {completed}");
        std::fs::remove_dir_all(directory).expect("clean");
    }
    std::fs::remove_dir_all(directory).expect("clean");
}

/// **A table that counts the rows it is asked for**, so a test sees which rows a read ahead spared the stage.
struct Counted {
    table: TableFile,
    rows: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl TableRows for Counted {
    fn read_rows(
        &mut self,
        indices: &[u64],
        row_bytes: usize,
        into: &mut [u8],
    ) -> std::io::Result<()> {
        self.rows
            .fetch_add(indices.len(), std::sync::atomic::Ordering::Relaxed);
        self.table.read_rows(indices, row_bytes, into)
    }
}

/// **A prompt's next word read ahead is the word's own payload** (`read_ahead`): the next chunk's rows, planned over the
/// records the chunk before will commit and read while it runs, are the rows a stage after that commit reads, byte for
/// byte, and the stage reads none of them again. A stage of a longer chunk than the read ahead's takes the rows read
/// ahead and reads the one past them; a read ahead at a position the seat does not stand at (other table rows for the
/// same tokens) is read again whole; keys the records refuse read nothing ahead.
///
/// **Mutation.** Take a row read ahead by its key alone (not its table rows), plan the read ahead over the committed
/// records instead of `after`, or read every row again: a payload or a count of rows read differs.
#[test]
fn a_read_ahead_is_the_next_words_payload_and_spares_its_reads() {
    let tokens = [1_u32, 7, 2, 9, 3, 3, 6, 5];
    let keys: Vec<SideRowKey> = tokens
        .iter()
        .zip(0_u64..)
        .map(|(token, position)| key(2, *token, position))
        .collect();
    let (directory, table) = table_file("ahead");
    let counted = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let rows_read = || counted.load(std::sync::atomic::Ordering::Relaxed);
    let mut side = NgramSideRows::new(
        gather(),
        Box::new(Counted {
            table,
            rows: std::sync::Arc::clone(&counted),
        }),
    );
    // the first chunk, then the second read ahead over its uncommitted records while the device runs the first
    let first = side.stage(&keys[..3]).expect("the first chunk");
    side.read_ahead(&keys[3..6], &first.histories);
    assert!(
        side.ahead.is_some(),
        "planned over the first chunk's records"
    );
    side.commit(first.histories);
    let second = side.stage(&keys[3..6]).expect("the second chunk");
    assert_eq!(
        rows_read(),
        2 * 6,
        "the first chunk's rows and the read ahead's, nothing again"
    );
    side.commit(second.histories);
    // the third chunk read ahead shorter than its stage: the rows read ahead taken, the key past them read
    side.read_ahead(&keys[6..7], &PendingHistories::default());
    let third = side.stage(&keys[6..8]).expect("the third chunk");
    assert_eq!(
        rows_read(),
        2 * 6 + 2 + 2,
        "the read ahead's key, then only the key past it"
    );
    side.commit(third.histories);
    // every payload is the plain stage's, and the plain stage is the reference
    let (plain_directory, plain_table) = table_file("ahead-plain");
    let mut plain = NgramSideRows::new(gather(), Box::new(plain_table));
    let own_first = plain.stage(&keys[..3]).expect("plain");
    plain.commit(own_first.histories);
    for (range, rows) in [(3..6, &second.rows), (6..8, &third.rows)] {
        let own = plain.stage(&keys[range.clone()]).expect("plain");
        assert_eq!(own.rows.bytes(), rows.bytes(), "{range:?}");
        plain.commit(own.histories);
    }
    let mut payload = decoded(&second.rows);
    payload.extend(decoded(&third.rows));
    assert_eq!(payload, reference_values(&tokens)[3 * 2 * WIDTH..]);
    // a read ahead whose keys' table rows are not the stage's (the same tokens planned from position zero, the seat's
    // record taken away) is read again whole
    let (other_directory, other_table) = table_file("ahead-other");
    let read_again = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut other = NgramSideRows::new(
        gather(),
        Box::new(Counted {
            table: other_table,
            rows: std::sync::Arc::clone(&read_again),
        }),
    );
    let fed = other.stage(&keys[..3]).expect("the first chunk");
    other.commit(fed.histories);
    // planned over another record than the seat's: the history of seat 2 at position 3 fed other ids
    let mut elsewhere = NgramSideRows::new(gather(), Box::new(table_file("ahead-elsewhere").1));
    let wrong = elsewhere
        .stage(&[key(2, 5, 0), key(2, 5, 1), key(2, 5, 2)])
        .expect("another history");
    other.read_ahead(&keys[3..6], &wrong.histories);
    let before = read_again.load(std::sync::atomic::Ordering::Relaxed);
    let staged = other.stage(&keys[3..6]).expect("the second chunk");
    let again = read_again.load(std::sync::atomic::Ordering::Relaxed) - before;
    assert_eq!(staged.rows.bytes(), second.rows.bytes());
    assert!(again > 0, "rows whose table rows differ are read again");
    // keys the records refuse (a position the seat does not stand at) read nothing ahead
    let before = read_again.load(std::sync::atomic::Ordering::Relaxed);
    other.read_ahead(&[key(2, 1, 40)], &PendingHistories::default());
    assert!(other.ahead.is_none());
    assert_eq!(
        read_again.load(std::sync::atomic::Ordering::Relaxed),
        before
    );
    assert!(other.stage(&[key(2, 1, 40)]).is_err());
    for made in [plain_directory, other_directory, directory] {
        std::fs::remove_dir_all(made).expect("clean");
    }
    let _ = std::fs::remove_dir_all(std::env::temp_dir().join(format!(
        "tenta-side-rows-{}-ahead-elsewhere",
        std::process::id()
    )));
}

/// **A table whose read ahead blocks inside its first piece until told to go**, counting the read ahead's pieces: a test
/// holds a read ahead in flight while the serving loop's words act.
struct Gated {
    table: TableFile,
    entered: std::sync::mpsc::Sender<()>,
    go: std::sync::mpsc::Receiver<()>,
    pieces: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl TableRows for Gated {
    fn read_rows(
        &mut self,
        indices: &[u64],
        row_bytes: usize,
        into: &mut [u8],
    ) -> std::io::Result<()> {
        if std::thread::current().name() == Some("side-rows-ahead") {
            let earlier = self
                .pieces
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if earlier == 0 {
                let _ = self.entered.send(());
                let _ = self.go.recv();
            }
        }
        self.table.read_rows(indices, row_bytes, into)
    }
}

/// **A read ahead nobody will take is stopped, never waited for** (the review's Medium of 047e21dbb): a read ahead whose
/// seat is released goes at the release, and one a read names none of the keys of goes at that read, each while its
/// thread is still inside its first piece (a wait on it would never end here: the piece goes on only once the test says
/// so). Each stopped thread ends after the piece it was reading, and the reads beside it answer the plain stage's rows.
///
/// **Mutation.** Join the read ahead at the release or at a read of other keys (the test hangs), or read the whole read
/// ahead in one hold of the table (more than one piece is read after the stop).
#[test]
fn a_read_ahead_nobody_takes_is_stopped_unwaited() {
    let keys: Vec<SideRowKey> = [1_u32, 7, 2, 9, 3, 3, 6, 5]
        .iter()
        .zip(0_u64..)
        .map(|(token, position)| key(2, *token, position))
        .collect();
    for (name, released) in [("stale-release", true), ("stale-read", false)] {
        let (directory, table) = table_file(name);
        let (entered_tx, entered) = std::sync::mpsc::channel();
        let (go, go_rx) = std::sync::mpsc::channel();
        let pieces = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut side = NgramSideRows::new(
            gather(),
            Box::new(Gated {
                table,
                entered: entered_tx,
                go: go_rx,
                pieces: std::sync::Arc::clone(&pieces),
            }),
        );
        // two rows a piece: the five keys' ten rows are five pieces
        side.piece_rows = 2;
        let first = side.stage(&keys[..3]).expect("the first chunk");
        side.read_ahead(&keys[3..8], &first.histories);
        side.commit(first.histories);
        entered
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the read ahead is inside its first piece");
        let other = if released {
            side.release(2);
            assert!(side.ahead.is_none(), "{name}: the stale read ahead went");
            go.send(()).expect("go");
            side.stage(&[key(3, 4, 0)]).expect("another seat's word")
        } else {
            // another seat's word plans none of the keys read ahead: the read ahead is stopped before the table is
            // read, and the word waits for the table's one piece in flight alone (let go from beside)
            let letting_go = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(100));
                go.send(()).expect("go");
            });
            let other = side.stage(&[key(3, 4, 0)]).expect("another seat's word");
            letting_go.join().expect("let go");
            assert!(side.ahead.is_none(), "{name}: the stale read ahead went");
            other
        };
        let (plain_directory, plain_table) = table_file(&format!("{name}-plain"));
        let mut plain = NgramSideRows::new(gather(), Box::new(plain_table));
        assert_eq!(
            other.rows.bytes(),
            plain.stage(&[key(3, 4, 0)]).expect("plain").rows.bytes()
        );
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert_eq!(
            pieces.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "{name}: the stopped read ahead ended after its piece"
        );
        for made in [plain_directory, directory] {
            std::fs::remove_dir_all(made).expect("clean");
        }
    }
}

/// **A prompt's chunk whose rows lie on a disk waits for them beside the steps**: it is told they are not here yet, the
/// decoders' steps between two of its questions read their own rows by their own reader, never waiting for the prompt's and
/// never stopping it, and once they are here its stage takes them and reads nothing. From the file cache nothing is asked
/// ahead.
///
/// **Mutation.** The step stops the read ahead: the next question starts another, which reads a first piece again. One
/// reader for both: the step waits for the prompt's piece, which is let go only behind it (the test hangs).
#[test]
fn a_prompts_chunk_waits_for_its_rows_beside_the_steps() {
    use std::sync::atomic::{AtomicBool, Ordering};
    /// A reader that says whether it reads a disk.
    struct Told<T>(T, std::sync::Arc<AtomicBool>);
    impl<T: TableRows> TableRows for Told<T> {
        fn read_rows(
            &mut self,
            rows: &[u64],
            bytes: usize,
            into: &mut [u8],
        ) -> std::io::Result<()> {
            self.0.read_rows(rows, bytes, into)
        }
        fn reads_a_disk(&self) -> bool {
            self.1.load(Ordering::SeqCst)
        }
    }
    let keys: Vec<SideRowKey> = [1_u32, 7, 2, 9, 3, 3, 6, 5]
        .iter()
        .zip(0_u64..)
        .map(|(token, position)| key(2, *token, position))
        .collect();
    let chunk = &keys[3..];
    let (directory, table) = table_file("awaited");
    let (steps_directory, steps_table) = table_file("awaited-steps");
    let (plain_directory, plain_table) = table_file("awaited-plain");
    let (entered_tx, entered) = std::sync::mpsc::channel();
    let (go, go_rx) = std::sync::mpsc::channel();
    let pieces = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let disk = std::sync::Arc::new(AtomicBool::new(true));
    let told = std::sync::Arc::clone(&disk);
    let prompts = Gated {
        table,
        entered: entered_tx,
        go: go_rx,
        pieces: std::sync::Arc::clone(&pieces),
    };
    let steps = Told(steps_table, std::sync::Arc::new(AtomicBool::new(false)));
    let mut side = NgramSideRows::new(gather(), Box::new(steps))
        .reading_prompts_from(Box::new(Told(prompts, told)));
    let mut plain = NgramSideRows::new(gather(), Box::new(plain_table));
    // two rows a key and a piece: a step's two rows are its own reader's, the chunk's ten the prompts'
    (side.piece_rows, side.step_rows) = (2, 4);
    let at_once = std::time::Duration::ZERO;
    for side in [&mut side, &mut plain] {
        let first = side.stage(&keys[..3]).expect("the first chunk");
        side.commit(first.histories);
    }
    assert!(
        !side.lands_within(chunk, at_once),
        "its rows are on the disk"
    );
    entered
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("they are being read");
    for position in 0..3 {
        let step = [key(3, 4, position)];
        let read = side.stage(&step).expect("a step beside it");
        let same = plain.stage(&step).expect("plain");
        assert_eq!(read.rows.bytes(), same.rows.bytes());
        side.commit(read.histories);
        plain.commit(same.histories);
        assert!(!side.lands_within(chunk, at_once), "still not here");
    }
    assert_eq!(pieces.load(Ordering::SeqCst), 1, "the same read goes on");
    go.send(()).expect("go");
    assert!(side.lands_within(chunk, std::time::Duration::from_secs(10)));
    assert_eq!(pieces.load(Ordering::SeqCst), 5, "read whole, once");
    let read = side.stage(chunk).expect("the chunk");
    assert_eq!(
        read.rows.bytes(),
        plain.stage(chunk).expect("plain").rows.bytes()
    );
    assert_eq!(pieces.load(Ordering::SeqCst), 5, "its stage took them");
    side.commit(read.histories);
    disk.store(false, Ordering::SeqCst);
    assert!(side.lands_within(&[key(2, 8, 8)], at_once) && side.ahead.is_none());
    for made in [directory, steps_directory, plain_directory] {
        std::fs::remove_dir_all(made).expect("clean");
    }
}

/// **A prompt is asked about before it is seated**: its table's warm-up is given its different rows in the table's order, a
/// repeated text's once. One no longer than a step's pass is not asked about, nor any once
/// nothing brings the table in.
///
/// **Mutation.** The rows given with their repeats: the second prompt is said to read forty. The step's length not
/// asked: the short one is asked about.
#[test]
fn a_prompt_is_asked_about_with_its_different_rows() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    type Asked = Arc<Mutex<Vec<(Vec<u64>, usize)>>>;
    /// Sooner than any prompt of more rows than the last figure.
    struct Brings(Arc<AtomicBool>, Asked, usize);
    impl BringsTable for Brings {
        fn under_way(&self) -> bool {
            self.0.load(Ordering::SeqCst)
        }
        fn sooner_than(&self, rows: &[u64], row_bytes: usize) -> bool {
            { self.1.lock().expect("the record") }.push((rows.to_vec(), row_bytes));
            rows.len() > self.2
        }
    }
    let (directory, table) = table_file("asked");
    let mut side = NgramSideRows::new(gather(), Box::new(table));
    side.step_rows = 6;
    let words = |count: u32| -> Vec<u32> { (1..=count).collect() };
    assert!(!side.table_comes_first(&words(8)) && !side.table_coming());
    let different = |tokens: &[u32]| -> Vec<u64> {
        let (gather, mut before, mut rows) = (gather(), NgramSeat::default(), Vec::new());
        for token in tokens {
            gather.rows_of(*token, &mut before, &mut rows);
        }
        { rows.into_iter() }
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect()
    };
    let (long, repeated) = (words(20), vec![3; 20]);
    let rows = [different(&long), different(&repeated)];
    let few = rows[1].len();
    assert!(rows[0].len() > few, "{rows:?}");
    let (under_way, asked) = (Arc::new(AtomicBool::new(true)), Asked::default());
    let warm_up = Brings(Arc::clone(&under_way), Arc::clone(&asked), few);
    side.keep_beside(Box::new(warm_up));
    assert!(side.table_coming());
    assert!(side.table_comes_first(&long));
    assert!(!side.table_comes_first(&repeated));
    assert!(!side.table_comes_first(&words(3)), "a step's length");
    let row_bytes = RowEncoding::Iq4Nl.row_bytes(WIDTH).expect("row bytes");
    let seen = std::mem::take(&mut *asked.lock().expect("the record"));
    let expected = rows.map(|rows| (rows, row_bytes));
    assert_eq!(seen, expected);
    under_way.store(false, Ordering::SeqCst);
    assert!(!side.table_comes_first(&long) && !side.table_coming());
    assert!(asked.lock().expect("the record").is_empty());
    std::fs::remove_dir_all(directory).expect("clean");
}

/// **A table whose read ahead panics on its first read**, every later read answered.
struct PanicsAhead {
    table: TableFile,
    panicked: bool,
}

impl TableRows for PanicsAhead {
    fn read_rows(
        &mut self,
        indices: &[u64],
        row_bytes: usize,
        into: &mut [u8],
    ) -> std::io::Result<()> {
        if !self.panicked && std::thread::current().name() == Some("side-rows-ahead") {
            self.panicked = true;
            panic!("a reader that panics holding the table");
        }
        self.table.read_rows(indices, row_bytes, into)
    }
}

/// **A read ahead that panicked holding the table leaves the table readable** (the review's Medium of 047e21dbb): the
/// stage that would have taken its rows reads them itself and answers the plain stage's payload, the panic is named
/// once, and every later read of the table goes on (its lock is taken back, never refused as poisoned).
///
/// **Mutation.** Refuse a poisoned lock: the stage after the panic fails.
#[test]
fn a_read_ahead_that_panicked_leaves_the_table_readable() {
    let keys: Vec<SideRowKey> = [1_u32, 7, 2, 9, 3, 3]
        .iter()
        .zip(0_u64..)
        .map(|(token, position)| key(2, *token, position))
        .collect();
    let (directory, table) = table_file("panics");
    let mut side = NgramSideRows::new(
        gather(),
        Box::new(PanicsAhead {
            table,
            panicked: false,
        }),
    );
    let (plain_directory, plain_table) = table_file("panics-plain");
    let mut plain = NgramSideRows::new(gather(), Box::new(plain_table));
    let first = side.stage(&keys[..3]).expect("the first chunk");
    side.read_ahead(&keys[3..6], &first.histories);
    side.commit(first.histories);
    let own = plain.stage(&keys[..3]).expect("plain");
    plain.commit(own.histories);
    let second = side
        .stage(&keys[3..6])
        .expect("the chunk whose read ahead panicked");
    assert!(side.panic_named, "the panic is named");
    assert_eq!(
        second.rows.bytes(),
        plain.stage(&keys[3..6]).expect("plain").rows.bytes()
    );
    side.commit(second.histories);
    assert!(
        side.stage(&[key(3, 4, 0)]).is_ok(),
        "a later read of the table goes on"
    );
    for made in [plain_directory, directory] {
        std::fs::remove_dir_all(made).expect("clean");
    }
}

/// **A verify word's stage is its rows' words, and its commit keeps what it kept**: two seats' runs staged in one
/// payload decode to each seat's tokens fed one by one, nothing advances at the stage, and a commit of `kept` rows leaves
/// the seat's record where `kept` plain words leave it (where it stood for zero); a released seat's run is forgotten.
///
/// **Mutation.** Commit the record after `kept` rows instead of `kept - 1`'s index, or advance at the stage: a record
/// differs from the plain words'.
#[test]
fn a_verify_stage_is_its_rows_words_and_commits_what_it_kept() {
    let prompt = [5_u32, 6, 7];
    let run = [2_u32, 9, 3, 4];
    let (directory, table) = table_file("verify-plain");
    let mut plain = NgramSideRows::new(gather(), Box::new(table));
    let staged = plain
        .stage(&[key(1, 5, 0), key(1, 6, 1), key(1, 7, 2)])
        .expect("the prompt");
    plain.commit(staged.histories);
    let mut after = vec![plain.history(1)];
    let mut payload = Vec::new();
    for (token, position) in run.iter().zip(3..) {
        let staged = plain.stage(&[key(1, *token, position)]).expect("a word");
        payload.extend(decoded(&staged.rows));
        plain.commit(staged.histories);
        after.push(plain.history(1));
    }
    for kept in 0..=run.len() {
        let (directory, table) = table_file(&format!("verify-{kept}"));
        let mut side = NgramSideRows::new(gather(), Box::new(table));
        let prompt_keys: Vec<SideRowKey> = prompt
            .iter()
            .zip(0..)
            .map(|(token, position)| key(1, *token, position))
            .collect();
        let staged = side.stage(&prompt_keys).expect("the prompt");
        side.commit(staged.histories);
        // seat 0 verifies one token from zero beside seat 1's run
        let mut keys = vec![key(0, 8, 0)];
        keys.extend(
            run.iter()
                .zip(3..)
                .map(|(token, position)| key(1, *token, position)),
        );
        let rows = side.stage_verify(&keys).expect("the verify");
        assert_eq!(decoded(&rows)[2 * WIDTH..], payload[..], "kept {kept}");
        assert_eq!(side.history(1), after[0], "nothing advances at the stage");
        side.commit_kept(1, kept);
        side.commit_kept(0, 1);
        assert_eq!(side.history(1), after[kept], "kept {kept}");
        assert_eq!(side.history(0).map(|history| history.next), Some(1));
        // the run's records went with its commit
        side.commit_kept(1, run.len());
        assert_eq!(side.history(1), after[kept]);
        std::fs::remove_dir_all(directory).expect("clean");
    }
    // a released seat's pending run is forgotten
    let staged = plain
        .stage_verify(&[key(1, 1, 7), key(1, 2, 8)])
        .expect("the verify");
    drop(staged);
    plain.release(1);
    plain.commit_kept(1, 2);
    assert_eq!(plain.history(1), None);
    // a verify the word never answered, its seat then stepping plainly: a later commit moves nothing back
    let staged = plain.stage(&[key(1, 5, 0)]).expect("a word");
    plain.commit(staged.histories);
    drop(
        plain
            .stage_verify(&[key(1, 6, 1), key(1, 7, 2)])
            .expect("the verify"),
    );
    let staged = plain.stage(&[key(1, 6, 1)]).expect("the plain step");
    plain.commit(staged.histories);
    let stepped = plain.history(1);
    plain.commit_kept(1, 2);
    assert_eq!(
        plain.history(1),
        stepped,
        "a void verify's records moved the seat"
    );
    std::fs::remove_dir_all(directory).expect("clean");
}

/// **A cut prompt pass's chunk staged again after a decode round reads nothing from the table** (ABI 80, `stage`'s
/// recent stages): seat 2's chunk is staged, a decode row of seat 5 is staged and committed between, and the chunk
/// offered again (its word cut, nothing committed) stages the same payload byte for byte, reading no row; a third stage
/// between pushes the chunk out, and it is read again whole. A chunk at another position (other table rows for the same
/// tokens) is never taken from a recent stage.
///
/// **Mutation.** Take a recent stage by its keys alone (not its table rows), or keep no recent stage: a payload or a
/// count of rows read differs.
#[test]
fn a_cut_chunk_staged_again_reads_no_row() {
    let (directory, table) = table_file("recent");
    let counted = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let rows_read = || counted.load(std::sync::atomic::Ordering::Relaxed);
    let mut side = NgramSideRows::new(
        gather(),
        Box::new(Counted {
            table,
            rows: std::sync::Arc::clone(&counted),
        }),
    );
    let chunk: Vec<SideRowKey> = [1_u32, 7, 2, 9]
        .iter()
        .zip(0_u64..)
        .map(|(token, position)| key(2, *token, position))
        .collect();
    let decode = side.stage(&[key(5, 3, 0)]).expect("a decode row");
    side.commit(decode.histories);
    let before_chunk = rows_read();
    let first = side.stage(&chunk).expect("the chunk");
    let read_once = rows_read() - before_chunk;
    let decode = side.stage(&[key(5, 6, 1)]).expect("the round between");
    side.commit(decode.histories);
    let after_round = rows_read();
    let again = side.stage(&chunk).expect("the chunk again");
    assert_eq!(again.rows.bytes(), first.rows.bytes(), "byte for byte");
    assert_eq!(again.rows.keys(), first.rows.keys());
    assert_eq!(rows_read(), after_round, "the chunk again reads no row");
    // a cut pass's every segment: a round between each, the chunk taken again each time
    for position in 2..5 {
        let decode = side.stage(&[key(5, 6, position)]).expect("a round");
        side.commit(decode.histories);
        let before = rows_read();
        let again = side.stage(&chunk).expect("the chunk again");
        assert_eq!(again.rows.bytes(), first.rows.bytes());
        assert_eq!(rows_read(), before, "the chunk again reads no row");
    }
    // two other stages between: the chunk is read again
    for position in 5..7 {
        let decode = side.stage(&[key(5, 6, position)]).expect("a round");
        side.commit(decode.histories);
    }
    let before = rows_read();
    let late = side.stage(&chunk).expect("the chunk late");
    assert_eq!(late.rows.bytes(), first.rows.bytes());
    assert_eq!(rows_read() - before, read_once, "read again whole");
    // the same tokens one position on are other rows
    side.commit(late.histories);
    let on: Vec<SideRowKey> = [1_u32, 7, 2, 9]
        .iter()
        .zip(4_u64..)
        .map(|(token, position)| key(2, *token, position))
        .collect();
    let before = rows_read();
    let moved = side.stage(&on).expect("the next chunk");
    assert!(rows_read() > before, "another chunk reads its rows");
    let reference = reference_values(&[1, 7, 2, 9, 1, 7, 2, 9]);
    let values = decoded(&moved.rows);
    assert_eq!(values, reference[reference.len() - values.len()..].to_vec());
    std::fs::remove_dir_all(directory).expect("clean");
}
