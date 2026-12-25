// =============================================================================
// File: table.rs
// Description: Where a pass's n-gram rows are read from (the table's file read in place through the system's file cache, by positional reads on a few threads, a small pass's on the calling thread) and the gather that hashes each fed token, reads its rows and writes their decoded values, head after head, into the buffer a device copies into its pass.
// Example: let mut table = TableFile::whole(file, offset, rows, row_bytes, 16); gather.gather(&mut table, &rows, &mut values)?;
// =============================================================================

use std::io;
use std::time::{Duration, Instant};

use crate::{NgramError, NgramHash, NgramSeat, RowEncoding};

/// **Where the table's rows are read from** (ADR-0068 §4.4): the file in place, a host copy or a row cache.
pub trait TableRows: Send {
    /// **Rows `indices`, each `row_bytes` long, back to back into `into`**: a pass's rows at once (a reader may read
    /// them in parallel).
    ///
    /// # Errors
    ///
    /// A row past the table, an `into` of another length or a read that fails.
    fn read_rows(&mut self, indices: &[u64], row_bytes: usize, into: &mut [u8]) -> io::Result<()>;

    /// Whether the rows of the next pass may have to come from a disk: a caller that has other work does it meanwhile.
    fn reads_a_disk(&self) -> bool {
        false
    }
}

fn invalid(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, what.to_owned())
}

/// **The rows a reader thread of [`TableFile`] takes at least**: a pass of fewer rows a thread is read on fewer threads,
/// one of [`ROWS_A_READER`] rows or fewer on the calling thread itself. A thread's start and join cost more than its
/// share of a decode step's reads: one decode row's 16 rows of Qwen4-35B-A3B's file read through the file cache took
/// 3.4 to 3.6 us on the calling thread and 57 to 72 us on four threads started for them (the GB10 at rest, the medians
/// of 2,000 passes of a C program of the same positional reads, its threads of 2 MiB stacks; TF-P02-140).
const ROWS_A_READER: usize = 64;

/// **The threads a read of `rows` rows takes** of a table read by up to `threads`: one a [`ROWS_A_READER`] rows, at
/// least one (the calling thread, none started), at most `threads`.
#[must_use]
const fn readers_of(rows: usize, threads: usize) -> usize {
    let wanted = rows / ROWS_A_READER;
    let most = if threads == 0 { 1 } else { threads };
    if wanted == 0 {
        1
    } else if wanted < most {
        wanted
    } else {
        most
    }
}

/// **The time a piece of a row takes its reader at most, on average over a pass, where the file cache holds the pass**: a
/// positional read through the cache takes 0.8 to 0.9 us and a copy from a mapped page under 0.1, or 1.5 where the page is
/// touched for the first time and four readers touch at once; a read of a disk takes 60 us and more.
const CACHED_PIECE: Duration = Duration::from_micros(5);

/// **The time a piece takes to be said at most, on average over a pass, where the file cache holds it**: 5 to 9 us. Some
/// disks bring the rows in while they are said, 150 to 1,200 us a row (an SSD behind USB), and the read behind it finds
/// them in memory, 3 us a row: there the saying is what tells the disk.
const SAID_PIECE: Duration = Duration::from_micros(30);

/// Whether a pass of `pieces` pieces read a disk: what its readers took to say them and to read them, each added up over
/// the readers and each held to its own bound. (One bound for both would take a table in memory for a disk for good: the
/// saying alone passes [`CACHED_PIECE`] there.)
fn read_a_disk((saying, reading): (Duration, Duration), pieces: usize) -> bool {
    let pieces = u32::try_from(pieces).unwrap_or(u32::MAX);
    saying > SAID_PIECE.saturating_mul(pieces) || reading > CACHED_PIECE.saturating_mul(pieces)
}

/// A positional read of exactly `into.len()` bytes (`seek_read` in a loop on Windows).
fn read_exact_at(file: &std::fs::File, into: &mut [u8], at: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::read_exact_at(file, into, at)
    }
    #[cfg(windows)]
    {
        let (mut into, mut at) = (into, at);
        while !into.is_empty() {
            match std::os::windows::fs::FileExt::seek_read(file, into, at) {
                Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(read) => {
                    into = into.split_at_mut(read).1;
                    at += read as u64;
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
}

/// **Bytes read at a position, from any thread**: a file, or a release's virtual stream over its shards
/// (`tenta_model_formats::AdmittedBytes`).
pub trait PositionalRead: Send + Sync {
    /// Exactly `into.len()` bytes from byte `at`.
    ///
    /// # Errors
    ///
    /// A read past the end, or the read's own error.
    fn read_exact_at(&self, into: &mut [u8], at: u64) -> io::Result<()>;

    /// **Before a batch of reads** ([`TableFile`]'s rows of a pass): a reader that checks its source once a batch rather
    /// than once a read (a mapped file's length) checks it here. Nothing by default.
    ///
    /// # Errors
    ///
    /// A source that changed since it was opened.
    fn before_batch(&self) -> io::Result<()> {
        Ok(())
    }

    /// **Says that `length` bytes from byte `at` are read next**: a reader whose bytes may lie on a disk starts bringing
    /// them in without waiting, so the pieces of a pass come at once and not one after the other. Nothing by default, and
    /// nothing fails here: the read itself does.
    fn will_read(&self, _at: u64, _length: usize) {}
}

impl<T: PositionalRead + ?Sized> PositionalRead for std::sync::Arc<T> {
    fn read_exact_at(&self, into: &mut [u8], at: u64) -> io::Result<()> {
        (**self).read_exact_at(into, at)
    }

    fn before_batch(&self) -> io::Result<()> {
        (**self).before_batch()
    }

    fn will_read(&self, at: u64, length: usize) {
        (**self).will_read(at, length);
    }
}

impl PositionalRead for std::fs::File {
    fn read_exact_at(&self, into: &mut [u8], at: u64) -> io::Result<()> {
        read_exact_at(self, into, at)
    }
}

/// **One part of every row**: where each shard's row zero of the part lies and the bytes the part takes a row.
#[derive(Clone, Debug, PartialEq, Eq)]
struct RowPart {
    shards: Vec<u64>,
    bytes: u64,
}

/// **The table read in place from its file** (ADR-0068 §4.4's disk home, §12's positional reader before `io_uring`):
/// each shard's row zero at a known byte offset (one shard for a GGUF tensor, the converter's shards for its own table
/// file), a pass's rows read by up to `threads` threads at once. The reads go through the system's file cache. A row
/// stored in several parts (an MLX release's codes, scales and biases, [`RowEncoding::row_parts`]) is read part by
/// part and laid back to back.
///
/// **A pass whose rows lie on a disk says them all before it reads one** ([`PositionalRead::will_read`]): they are a hash of
/// the tokens, spread over the whole table, and read one after another each waits for the disk alone. The first pass says
/// them, and every one behind a pass that read a disk ([`read_a_disk`]); from the file cache the saying would cost as much as
/// the read.
pub struct TableFile {
    file: Box<dyn PositionalRead>,
    parts: Vec<RowPart>,
    rows_per_shard: u64,
    row_bytes: u64,
    threads: usize,
    /// Whether the next pass says its rows before it reads them.
    from_a_disk: bool,
}

impl TableFile {
    /// The table of `shards` (each shard's row-zero offset in `file`), `rows_per_shard` rows a shard of `row_bytes`
    /// bytes, read by up to `threads` threads a pass.
    #[must_use]
    pub fn new(
        file: impl PositionalRead + 'static,
        shards: Vec<u64>,
        rows_per_shard: u64,
        row_bytes: usize,
        threads: usize,
    ) -> Self {
        Self {
            file: Box::new(file),
            parts: vec![RowPart {
                shards,
                bytes: row_bytes as u64,
            }],
            rows_per_shard: rows_per_shard.max(1),
            row_bytes: row_bytes as u64,
            threads: threads.max(1),
            from_a_disk: true,
        }
    }

    /// The table of one region: `rows` rows of `row_bytes` from byte `offset` (a GGUF file's `per_layer_token_embd`).
    #[must_use]
    pub fn whole(
        file: impl PositionalRead + 'static,
        offset: u64,
        rows: u64,
        row_bytes: usize,
        threads: usize,
    ) -> Self {
        Self::new(file, vec![offset], rows, row_bytes, threads)
    }

    /// **The table of one region a part**: `rows` rows, part `p` of each row `parts[p].1` bytes from row zero at
    /// `parts[p].0` (an MLX release's codes, scales and biases), a row the parts back to back.
    #[must_use]
    pub fn in_parts(
        file: impl PositionalRead + 'static,
        parts: &[(u64, usize)],
        rows: u64,
        threads: usize,
    ) -> Self {
        Self {
            file: Box::new(file),
            parts: parts
                .iter()
                .map(|(offset, bytes)| RowPart {
                    shards: vec![*offset],
                    bytes: *bytes as u64,
                })
                .collect(),
            rows_per_shard: rows.max(1),
            row_bytes: parts.iter().map(|(_, bytes)| *bytes as u64).sum(),
            threads: threads.max(1),
            from_a_disk: true,
        }
    }

    /// Where part `part` of row `index` lies.
    fn offset(&self, part: &RowPart, index: u64) -> io::Result<u64> {
        let shard = usize::try_from(index / self.rows_per_shard)
            .map_err(|_| invalid("a table row past the shards"))?;
        let first = part
            .shards
            .get(shard)
            .ok_or_else(|| invalid("a table row past the shards"))?;
        (index % self.rows_per_shard)
            .checked_mul(part.bytes)
            .and_then(|at| at.checked_add(*first))
            .ok_or_else(|| invalid("a table row past the address space"))
    }
}

impl TableRows for TableFile {
    fn read_rows(&mut self, indices: &[u64], row_bytes: usize, into: &mut [u8]) -> io::Result<()> {
        if row_bytes as u64 != self.row_bytes
            || Some(into.len()) != indices.len().checked_mul(row_bytes)
        {
            return Err(invalid("a read of rows of another size than the table's"));
        }
        if indices.is_empty() {
            return Ok(());
        }
        // every part of every row: (where it lies, where it lands in its row, its length)
        let mut pieces = Vec::with_capacity(indices.len() * self.parts.len());
        for index in indices {
            let mut within = 0_u64;
            for part in &self.parts {
                pieces.push((self.offset(part, *index)?, within, part.bytes));
                within += part.bytes;
            }
        }
        let pieces_a_row = self.parts.len();
        let file = &*self.file;
        file.before_batch()?;
        let say = self.from_a_disk;
        // the rows of `slots`, their pieces in the same order, and what saying them and reading them took
        let read = |slots: &mut [u8], pieces: &[(u64, u64, u64)]| {
            let began = Instant::now();
            if say {
                for (at, _, length) in pieces {
                    file.will_read(*at, *length as usize);
                }
            }
            let saying = began.elapsed();
            for (slot, pieces) in slots.chunks_mut(row_bytes).zip(pieces.chunks(pieces_a_row)) {
                for (at, within, length) in pieces {
                    let target = slot
                        .get_mut(*within as usize..(*within + *length) as usize)
                        .ok_or_else(|| invalid("a row part past its row"))?;
                    file.read_exact_at(target, *at)?;
                }
            }
            Ok::<_, io::Error>((saying, began.elapsed().saturating_sub(saying)))
        };
        let readers = readers_of(indices.len(), self.threads);
        let took = if readers == 1 {
            read(into, &pieces)?
        } else {
            let per = indices.len().div_ceil(readers).max(1);
            std::thread::scope(|scope| {
                let handles: Vec<_> = into
                    .chunks_mut(per * row_bytes)
                    .zip(pieces.chunks(per * pieces_a_row))
                    .map(|(slots, pieces)| {
                        let read = &read;
                        scope.spawn(move || read(slots, pieces))
                    })
                    .collect();
                let mut took = (Duration::ZERO, Duration::ZERO);
                for handle in handles {
                    let (saying, reading) = handle
                        .join()
                        .map_err(|_| io::Error::other("a table reader panicked"))??;
                    took = (took.0 + saying, took.1 + reading);
                }
                Ok::<_, io::Error>(took)
            })?
        };
        self.from_a_disk = read_a_disk(took, pieces.len());
        Ok(())
    }

    fn reads_a_disk(&self) -> bool {
        self.from_a_disk
    }
}

/// **The host's n-gram gather**: the hash, the rows' encoding and their width. A token's values are its heads' rows
/// decoded and concatenated in head order, `heads · width` values (the PLE layer's input width).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramGather {
    hash: NgramHash,
    encoding: RowEncoding,
    width: usize,
    row_bytes: usize,
}

impl NgramGather {
    /// The gather of `hash` over rows of `width` values in `encoding`.
    ///
    /// # Errors
    ///
    /// A width that is not whole blocks of the encoding.
    pub fn new(hash: NgramHash, encoding: RowEncoding, width: usize) -> Result<Self, NgramError> {
        let row_bytes = encoding.row_bytes(width)?;
        Ok(Self {
            hash,
            encoding,
            width,
            row_bytes,
        })
    }

    /// The hash.
    #[must_use]
    pub const fn hash(&self) -> &NgramHash {
        &self.hash
    }

    /// The rows' encoding.
    #[must_use]
    pub const fn encoding(&self) -> RowEncoding {
        self.encoding
    }

    /// Values one row holds.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Bytes one row takes.
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Values one token adds: `heads · width`.
    #[must_use]
    pub fn token_values(&self) -> usize {
        self.hash.heads() * self.width
    }

    /// **The rows of `token` fed to `seat`**, appended to `into` in head order; the seat then holds `token` as its
    /// latest previous id.
    pub fn rows_of(&self, token: u32, seat: &mut NgramSeat, into: &mut Vec<u64>) {
        let context = self.hash.context(token, seat);
        self.hash.rows_into(&context, into);
        seat.advance(token);
    }

    /// **Reads `indices` (whole tokens' rows, as [`Self::rows_of`] appended them) from `table` and writes their values
    /// into `out`**, token after token, each token's heads in order.
    ///
    /// # Errors
    ///
    /// Indices that are not whole tokens, an `out` of another length, a row past the table or a failed read.
    pub fn gather(
        &self,
        table: &mut dyn TableRows,
        indices: &[u64],
        out: &mut [f32],
    ) -> io::Result<()> {
        let heads = self.hash.heads();
        if !indices.len().is_multiple_of(heads)
            || Some(out.len()) != indices.len().checked_mul(self.width)
        {
            return Err(invalid(
                "an n-gram gather of rows that are not whole tokens",
            ));
        }
        if let Some(past) = indices
            .iter()
            .find(|index| **index >= self.hash.table_rows())
        {
            return Err(invalid(&format!("n-gram row {past} past the table")));
        }
        let mut bytes = vec![0_u8; indices.len() * self.row_bytes];
        table.read_rows(indices, self.row_bytes, &mut bytes)?;
        for (row, values) in bytes.chunks(self.row_bytes).zip(out.chunks_mut(self.width)) {
            self.encoding.decode(row, values)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NgramConfig;

    /// A table in host memory: row `r`'s every value is `r` (BF16 rows), for the gather's own test.
    struct Counting;

    impl TableRows for Counting {
        fn read_rows(
            &mut self,
            indices: &[u64],
            row_bytes: usize,
            into: &mut [u8],
        ) -> io::Result<()> {
            for (index, slot) in indices.iter().zip(into.chunks_mut(row_bytes)) {
                let bits = ((*index as f32).to_bits() >> 16) as u16;
                for pair in slot.chunks_mut(2) {
                    pair.copy_from_slice(&bits.to_le_bytes());
                }
            }
            Ok(())
        }
    }

    #[test]
    fn the_gather_writes_each_tokens_heads_in_order() {
        let hash = NgramHash::from_buffers(3, 1, &[1, 3, 5], &[4, 4], &[0, 4], 8, 9).expect("hash");
        let gather = NgramGather::new(hash, RowEncoding::Bf16, 2).expect("gather");
        let mut seat = NgramSeat::default();
        let mut rows = Vec::new();
        gather.rows_of(1, &mut seat, &mut rows);
        gather.rows_of(2, &mut seat, &mut rows);
        // token 1 after nothing: bigram 1·1 ⊕ 9·3 = 26 mod 4 = 2; trigram 26 ⊕ 9·5 = 55 mod 4 = 3, + 4
        assert_eq!(rows[..2], [2, 7]);
        // token 2 after 1: bigram 2 ⊕ 3 = 1; trigram 1 ⊕ 45 = 44 mod 4 = 0, + 4
        assert_eq!(rows[2..], [1, 4]);
        let mut values = vec![0.0_f32; gather.token_values() * 2];
        gather
            .gather(&mut Counting, &rows, &mut values)
            .expect("gather");
        assert_eq!(values, [2.0, 2.0, 7.0, 7.0, 1.0, 1.0, 4.0, 4.0]);
        assert!(
            gather
                .gather(&mut Counting, &rows[..3], &mut values[..6])
                .is_err()
        );
        assert!(
            gather
                .gather(&mut Counting, &[0, 8], &mut values[..4])
                .is_err()
        );
    }

    #[test]
    fn a_few_rows_read_on_the_calling_thread() {
        assert_eq!(readers_of(0, 4), 1);
        assert_eq!(readers_of(16, 4), 1);
        assert_eq!(readers_of(ROWS_A_READER, 4), 1);
        assert_eq!(readers_of(2 * ROWS_A_READER, 4), 2);
        assert_eq!(readers_of(2_048 * 16, 4), 4);
        assert_eq!(readers_of(2_048, 0), 1);
    }

    /// **A pass whose rows lie on a disk says them all before it reads one**, on the calling thread and on several, and
    /// what it says is what it reads; once the file cache gives the rows, none is said, although the saying passes what a read from memory takes; a disk
    /// that brings the rows in while they are said is still a disk.
    ///
    /// **Mutation caught.** A row said just before its own read (the disk brings one at a time); a table that says its rows
    /// for good; the saying held to the read's bound, or not looked at.
    #[test]
    fn rows_on_a_disk_are_all_said_before_the_first_is_read() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};
        /// What was said (`true`) and read (`false`), by thread, in order.
        type Seen = Vec<(std::thread::ThreadId, bool, u64, usize)>;
        #[derive(Clone, Default)]
        struct Disk(Arc<(AtomicBool, Mutex<Seen>)>);
        impl Disk {
            fn see(&self, said: bool, at: u64, length: usize) {
                let me = std::thread::current().id();
                self.0.1.lock().expect("seen").push((me, said, at, length));
            }
        }
        impl PositionalRead for Disk {
            fn read_exact_at(&self, into: &mut [u8], at: u64) -> io::Result<()> {
                if !self.0.0.load(Ordering::Relaxed) {
                    self.see(false, at, into.len());
                    std::thread::sleep(Duration::from_micros(50));
                }
                Ok(())
            }
            fn will_read(&self, at: u64, length: usize) {
                self.see(true, at, length);
                // what the saying takes where the rows lie in memory (a sleep this short takes several times as long)
                let began = Instant::now();
                while began.elapsed() < Duration::from_micros(9) {
                    std::hint::spin_loop();
                }
            }
        }
        let disk = Disk::default();
        let mut table = TableFile::in_parts(disk.clone(), &[(0, 3), (1 << 20, 1)], 1 << 10, 4);
        for rows in [16, 4 * ROWS_A_READER] {
            let indices: Vec<u64> = (0..rows as u64).map(|row| row * 3).collect();
            let mut into = vec![0_u8; 4 * rows];
            table.read_rows(&indices, 4, &mut into).expect("read");
            let seen = std::mem::take(&mut *disk.0.1.lock().expect("seen"));
            assert_eq!(seen.len(), 4 * rows, "two pieces a row, said and read");
            let readers: std::collections::HashSet<_> = seen.iter().map(|(by, ..)| *by).collect();
            assert_eq!(readers.len(), readers_of(rows, 4));
            for reader in readers {
                let own = seen.iter().filter(|(by, ..)| *by == reader);
                let own: Vec<_> = own
                    .map(|(_, said, at, length)| (*said, *at, *length))
                    .collect();
                let (said, read) = own.split_at(own.len() / 2);
                assert!(
                    said.iter().all(|(said, ..)| *said),
                    "a row was read before all were said"
                );
                let read: Vec<_> = read
                    .iter()
                    .map(|(said, at, length)| (!said, *at, *length))
                    .collect();
                assert_eq!(said, read, "what was said is what is read");
            }
        }
        // the cache holds the rows now: a pass soon says none (a busy machine may make one look slow)
        disk.0.0.store(true, Ordering::Relaxed);
        let quiet = (0..10_000).any(|_| {
            disk.0.1.lock().expect("seen").clear();
            table.read_rows(&[1, 2], 4, &mut [0; 8]).expect("read");
            disk.0.1.lock().expect("seen").is_empty()
        });
        assert!(quiet, "rows from the file cache are said for good");
        let took = |saying: u64, reading: u64, pieces: usize| {
            let of = |us: u64| Duration::from_micros(us * pieces as u64);
            read_a_disk((of(saying), of(reading)), pieces)
        };
        // (microseconds a piece: a disk that is waited for in the read, one that is waited for as its rows are said, and
        // the file cache with and without the saying)
        assert!(took(9, 60, 48) && took(0, 60, 100_000));
        assert!(took(150, 3, 64) && took(1_200, 3, 512));
        assert!(!took(9, 1, 4096) && !took(0, 1, 100_000));
    }

    #[test]
    fn the_table_file_reads_rows_in_place() {
        let directory = std::env::temp_dir().join(format!("tenta-ngram-{}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("directory");
        let path = directory.join("table.bin");
        // 7 header bytes, then 6 rows of 4 bytes, row r holding [r; 4]
        let mut bytes = vec![0xaa_u8; 7];
        for row in 0..6_u8 {
            bytes.extend([row; 4]);
        }
        std::fs::write(&path, &bytes).expect("write");
        let open = || std::fs::File::open(&path).expect("open");
        let mut whole = TableFile::whole(open(), 7, 6, 4, 3);
        let mut into = [0_u8; 12];
        whole.read_rows(&[5, 0, 3], 4, &mut into).expect("read");
        assert_eq!(into, [5, 5, 5, 5, 0, 0, 0, 0, 3, 3, 3, 3]);
        let mut sharded = TableFile::new(open(), vec![7, 19], 3, 4, 2);
        sharded.read_rows(&[4, 1], 4, &mut into[..8]).expect("read");
        assert_eq!(into[..8], [4, 4, 4, 4, 1, 1, 1, 1]);
        assert!(sharded.read_rows(&[6], 4, &mut into[..4]).is_err());
        assert!(whole.read_rows(&[0], 3, &mut into[..3]).is_err());
        // a row in two parts: 2 bytes from 7 and 1 byte from 19 (the file's bytes 13, 14, 22 for row 3; 9, 10, 20 for row 1)
        let mut parted = TableFile::in_parts(open(), &[(7, 2), (19, 1)], 4, 2);
        let mut three = [0_u8; 6];
        parted.read_rows(&[3, 1], 3, &mut three).expect("read");
        assert_eq!(three, [1, 1, 3, 0, 0, 3]);
        // a pass past one reader's rows reads on several threads, each row where the calling thread would read it
        let rows = 4 * ROWS_A_READER as u64 + 3;
        let mut wide = vec![0_u8; 7];
        for row in 0..rows {
            wide.extend((row as u32).to_le_bytes());
        }
        std::fs::write(&path, &wide).expect("write");
        let mut threaded = TableFile::whole(open(), 7, rows, 4, 3);
        let indices: Vec<u64> = (0..rows).rev().collect();
        let mut into = vec![0_u8; indices.len() * 4];
        threaded.read_rows(&indices, 4, &mut into).expect("read");
        for (slot, index) in into.chunks(4).zip(&indices) {
            assert_eq!(
                u64::from(u32::from_le_bytes(slot.try_into().expect("4"))),
                *index
            );
        }
        std::fs::remove_dir_all(&directory).expect("clean");
        let derived = NgramHash::derive(&NgramConfig::flash_next(), 248_044).expect("derive");
        assert_eq!(derived.heads(), 16);
    }
}
