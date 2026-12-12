// =============================================================================
// File: table.rs
// Description: Where a pass's n-gram rows are read from (the table's file read in place through the system's file cache, by positional reads on a few threads, a small pass's on the calling thread) and the gather that hashes each fed token, reads its rows and writes their decoded values, head after head, into the buffer a device copies into its pass.
// Example: let mut table = TableFile::whole(file, offset, rows, row_bytes, 16); gather.gather(&mut table, &rows, &mut values)?;
// =============================================================================

use std::io;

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
}

impl<T: PositionalRead + ?Sized> PositionalRead for std::sync::Arc<T> {
    fn read_exact_at(&self, into: &mut [u8], at: u64) -> io::Result<()> {
        (**self).read_exact_at(into, at)
    }

    fn before_batch(&self) -> io::Result<()> {
        (**self).before_batch()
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
pub struct TableFile {
    file: Box<dyn PositionalRead>,
    parts: Vec<RowPart>,
    rows_per_shard: u64,
    row_bytes: u64,
    threads: usize,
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
        let readers = readers_of(indices.len(), self.threads);
        if readers == 1 {
            for (slot, pieces) in into.chunks_mut(row_bytes).zip(pieces.chunks(pieces_a_row)) {
                for (at, within, length) in pieces {
                    let target = slot
                        .get_mut(*within as usize..(*within + *length) as usize)
                        .ok_or_else(|| invalid("a row part past its row"))?;
                    file.read_exact_at(target, *at)?;
                }
            }
            return Ok(());
        }
        let per = indices.len().div_ceil(readers).max(1);
        std::thread::scope(|scope| {
            let handles: Vec<_> = into
                .chunks_mut(per * row_bytes)
                .zip(pieces.chunks(per * pieces_a_row))
                .map(|(slots, pieces)| {
                    scope.spawn(move || -> io::Result<()> {
                        for (slot, pieces) in
                            slots.chunks_mut(row_bytes).zip(pieces.chunks(pieces_a_row))
                        {
                            for (at, within, length) in pieces {
                                let target = slot
                                    .get_mut(*within as usize..(*within + *length) as usize)
                                    .ok_or_else(|| invalid("a row part past its row"))?;
                                file.read_exact_at(target, *at)?;
                            }
                        }
                        Ok(())
                    })
                })
                .collect();
            for handle in handles {
                handle
                    .join()
                    .map_err(|_| io::Error::other("a table reader panicked"))??;
            }
            Ok(())
        })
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
