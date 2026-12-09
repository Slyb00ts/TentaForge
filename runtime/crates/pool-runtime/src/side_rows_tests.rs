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
