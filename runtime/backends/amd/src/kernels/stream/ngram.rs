// =============================================================================
// File: ngram.rs
// Description: The host half of Flash-Next's n-gram layer (ADR-0068 §10.2, the F0 note §5.2): the hash's constants derived from the configuration, the sixteen table rows of a token from it and the seat's two previous ids under the end-of-text rule, and the Q4_0 row's exact dequantization the card's rows are written from.
// Example: let rows = hash.rows(token, seat.previous); let values = dequantize_q4_0(&row);
// =============================================================================

//! **When the token is chosen, its rows are known** (ADR-0068 §10.2): the host derives them from
//! the token and the seat's last two ids, reads the sixteen `Q4_0` rows from the table's home and
//! writes their values, concatenated in head order (bigram heads first), into the pass's input
//! rows. Nothing here is shared with the oracle (ADR-0002): the derivation is written again from
//! the note.

use std::io;

/// `0x9E3779B97F4A7C15`, the splitmix64 increment and the multipliers' seed step.
const NGRAM_MIX_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
const NGRAM_MIX_FIRST: u64 = 0xbf58_476d_1ce4_e5b9;
const NGRAM_MIX_SECOND: u64 = 0x94d0_49bb_1331_11eb;
/// The per-PLE-layer seed stride of `_build_layer_multipliers`.
const NGRAM_SEED_STRIDE: u64 = 10_007;

/// Values of one table row (`2560 / 16`).
pub const TABLE_ROW_VALUES: usize = 160;
/// Bytes of one `Q4_0` row: five blocks of an `f16` scale and sixteen code bytes.
pub const Q4_0_ROW_BYTES: usize = 90;

/// **The hash of one PLE layer**: the order-`n` multipliers, each head's sub-table size and offset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramHash {
    multipliers: Vec<i64>,
    sizes: Vec<u64>,
    offsets: Vec<u64>,
    heads_per_order: usize,
    order: usize,
    eos: u32,
    rows: u64,
}

fn splitmix64(value: u64) -> u64 {
    let mut value = value.wrapping_add(NGRAM_MIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(NGRAM_MIX_FIRST);
    value = (value ^ (value >> 27)).wrapping_mul(NGRAM_MIX_SECOND);
    value ^ (value >> 31)
}

fn prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut divisor = 3;
    while divisor * divisor <= value {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}

impl NgramHash {
    /// **The constants of PLE layer `ple_index`** (`_build_layer_multipliers` and
    /// `_find_nth_prime_after`): `order` the n-gram size (3), `heads_per_order` (8), the base of the
    /// sub-table sizes (20,000,000), the padding divisor (128), the seed (1234), the vocabulary and
    /// the end-of-text id.
    #[must_use]
    #[allow(
        clippy::too_many_arguments,
        reason = "the checkpoint's eight constants, named as its buffers are"
    )]
    pub fn derive(
        vocabulary: u64,
        order: usize,
        heads_per_order: usize,
        base: u64,
        divisor: u64,
        seed: u64,
        eos: u32,
        ple_index: u64,
    ) -> Self {
        let heads = (order - 1) * heads_per_order;
        let mut sizes = Vec::with_capacity(heads);
        let mut offsets = Vec::with_capacity(heads);
        let mut candidate = base - 1;
        let mut total = 0_u64;
        // `_find_nth_prime_after(base - 1, global_head + 1)` with `global_head = 16 ple + h`
        for _ in 0..ple_index as usize * heads {
            candidate += 1;
            while !prime(candidate) {
                candidate += 1;
            }
        }
        for _ in 0..heads {
            candidate += 1;
            while !prime(candidate) {
                candidate += 1;
            }
            sizes.push(candidate);
            offsets.push(total);
            total += candidate;
        }
        let half = ((i64::MAX as u64) / vocabulary.max(1) / 2).max(1);
        let start = seed.wrapping_add(NGRAM_SEED_STRIDE.wrapping_mul(ple_index));
        let multipliers = (0..order as u64)
            .map(|index| {
                let value = start.wrapping_add(NGRAM_MIX_GAMMA.wrapping_mul(index + 1));
                (2 * (splitmix64(value) % half) + 1) as i64
            })
            .collect();
        Self {
            multipliers,
            sizes,
            offsets,
            heads_per_order,
            order,
            eos,
            rows: total.div_ceil(divisor) * divisor,
        }
    }

    /// The table's rows, padded to the divisor.
    #[must_use]
    pub const fn table_rows(&self) -> u64 {
        self.rows
    }

    /// The three `I64` buffers' values: multipliers, sizes, offsets.
    #[must_use]
    pub fn constants(&self) -> (&[i64], &[u64], &[u64]) {
        (&self.multipliers, &self.sizes, &self.offsets)
    }

    /// **The context ids of `token`** given the seat's previous two (`previous[0]` the one just
    /// before it, `None` before the sequence): `c_s` is the token `s` back when nothing strictly
    /// between it and the current token is the end of text, else the end-of-text id.
    #[must_use]
    pub fn context(&self, token: u32, previous: [Option<u32>; 2]) -> [u32; 3] {
        let first = previous[0].unwrap_or(self.eos);
        let second = match (previous[0], previous[1]) {
            (Some(one), Some(two)) if one != self.eos => two,
            _ => self.eos,
        };
        [token, first, second]
    }

    /// **The sixteen table rows of a token with context `c`**: for order `n` in `2..=order`, `mixed
    /// = c0·m0 ⊕ … ⊕ c_{n-1}·m_{n-1}` (wrapping `i64`), and each of the order's heads `mixed mod
    /// size + offset`.
    #[must_use]
    pub fn rows(&self, context: [u32; 3]) -> Vec<u64> {
        let mut rows = Vec::with_capacity(self.sizes.len());
        for n in 2..=self.order {
            let mut mixed = i64::from(context[0]).wrapping_mul(self.multipliers[0]);
            for (token, multiplier) in context.iter().zip(&self.multipliers).take(n).skip(1) {
                mixed ^= i64::from(*token).wrapping_mul(*multiplier);
            }
            let first = (n - 2) * self.heads_per_order;
            for head in first..first + self.heads_per_order {
                rows.push(mixed.rem_euclid(self.sizes[head] as i64) as u64 + self.offsets[head]);
            }
        }
        rows
    }
}

/// **Where the table's rows are read from** (ADR-0068 §4.4): the host home, or the file in place.
pub trait TableRows: Send {
    /// Row `index`'s 90 `Q4_0` bytes.
    ///
    /// # Errors
    ///
    /// A row past the table or a read that fails.
    fn row(&mut self, index: u64, into: &mut [u8; Q4_0_ROW_BYTES]) -> io::Result<()>;

    /// **Rows `indices`, each into its own slot of `into`**: a pass's rows at once (a reader may
    /// read them in parallel), one after another by default.
    ///
    /// # Errors
    ///
    /// As [`Self::row`].
    fn rows(&mut self, indices: &[u64], into: &mut [[u8; Q4_0_ROW_BYTES]]) -> io::Result<()> {
        for (index, slot) in indices.iter().zip(into.iter_mut()) {
            self.row(*index, slot)?;
        }
        Ok(())
    }
}

/// **The `Q4_0` table read in place from its file** (ADR-0068 §4.4's disk home, §12's positional
/// reader before `io_uring`): each shard's first row at a known byte offset, a pass's rows read by
/// `threads` threads at once with positional reads of the one file.
pub struct TableFile {
    file: std::fs::File,
    /// The byte offset of each shard's row zero.
    shards: Vec<u64>,
    rows_per_shard: u64,
    threads: usize,
}

impl TableFile {
    /// The table of `shards` (each shard's row-zero offset in `file`), `rows_per_shard` rows a
    /// shard, read by up to `threads` threads a pass.
    #[must_use]
    pub fn new(file: std::fs::File, shards: Vec<u64>, rows_per_shard: u64, threads: usize) -> Self {
        Self {
            file,
            shards,
            rows_per_shard,
            threads: threads.max(1),
        }
    }

    fn offset(&self, index: u64) -> io::Result<u64> {
        let shard = usize::try_from(index / self.rows_per_shard).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "a table row past the shards")
        })?;
        let first = self.shards.get(shard).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "a table row past the shards")
        })?;
        Ok(first + (index % self.rows_per_shard) * Q4_0_ROW_BYTES as u64)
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

impl TableRows for TableFile {
    fn row(&mut self, index: u64, into: &mut [u8; Q4_0_ROW_BYTES]) -> io::Result<()> {
        let at = self.offset(index)?;
        read_exact_at(&self.file, into, at)
    }

    fn rows(&mut self, indices: &[u64], into: &mut [[u8; Q4_0_ROW_BYTES]]) -> io::Result<()> {
        let offsets = indices
            .iter()
            .map(|index| self.offset(*index))
            .collect::<io::Result<Vec<u64>>>()?;
        let per = offsets.len().div_ceil(self.threads).max(1);
        let file = &self.file;
        std::thread::scope(|scope| {
            let handles: Vec<_> = into
                .chunks_mut(per)
                .zip(offsets.chunks(per))
                .map(|(slots, offsets)| {
                    scope.spawn(move || -> io::Result<()> {
                        for (slot, at) in slots.iter_mut().zip(offsets) {
                            read_exact_at(file, slot, *at)?;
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

fn f16_to_f32(bits: u16) -> f32 {
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = u32::from(bits & 0x3ff);
    let magnitude = match exponent {
        // a subnormal is `mantissa · 2^-24`, exact in binary32
        0 => mantissa as f32 * f32::from_bits(0x3380_0000),
        31 if mantissa == 0 => f32::INFINITY,
        31 => f32::NAN,
        _ => f32::from_bits(((u32::from(exponent) + 112) << 23) | (mantissa << 13)),
    };
    if bits >> 15 == 1 {
        -magnitude
    } else {
        magnitude
    }
}

/// **A `Q4_0` row's values**, exactly: block `b` element `j` is `f32(d) · (q − 8)`, `q` the low
/// nibble of byte `j` for `j < 16` and the high nibble of byte `j − 16` above.
#[must_use]
pub fn dequantize_q4_0(row: &[u8; Q4_0_ROW_BYTES]) -> [f32; TABLE_ROW_VALUES] {
    let mut values = [0.0_f32; TABLE_ROW_VALUES];
    for (block, bytes) in row.as_chunks::<18>().0.iter().enumerate() {
        let scale = f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
        for j in 0..16 {
            let byte = bytes[2 + j];
            values[block * 32 + j] = scale * (f32::from(byte & 15) - 8.0);
            values[block * 32 + j + 16] = scale * (f32::from(byte >> 4) - 8.0);
        }
    }
    values
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flash_next() -> NgramHash {
        NgramHash::derive(248_320, 3, 8, 20_000_000, 128, 1234, 248_044, 0)
    }

    #[test]
    fn the_derived_constants_are_the_checkpoints_buffers() {
        let hash = flash_next();
        let (multipliers, sizes, offsets) = hash.constants();
        assert_eq!(
            multipliers,
            [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
        );
        assert_eq!(sizes[0], 20_000_003);
        assert_eq!(sizes[15], 20_000_171);
        assert_eq!(offsets[1], 20_000_003);
        assert_eq!(offsets[15], 300_001_275);
        assert_eq!(hash.table_rows(), 320_001_536);
    }

    #[test]
    fn the_end_of_text_cuts_the_context() {
        let hash = flash_next();
        assert_eq!(hash.context(5, [None, None]), [5, 248_044, 248_044]);
        assert_eq!(hash.context(5, [Some(4), None]), [5, 4, 248_044]);
        assert_eq!(hash.context(5, [Some(4), Some(3)]), [5, 4, 3]);
        assert_eq!(
            hash.context(5, [Some(248_044), Some(3)]),
            [5, 248_044, 248_044]
        );
        assert_eq!(hash.context(248_044, [Some(4), Some(3)]), [248_044, 4, 3]);
        let rows = hash.rows([5, 4, 3]);
        assert_eq!(rows.len(), 16);
        for (head, row) in rows.iter().enumerate() {
            let (_, sizes, offsets) = hash.constants();
            assert!(*row >= offsets[head] && *row < offsets[head] + sizes[head]);
        }
    }

    #[test]
    fn a_q4_0_row_reads_its_scale_and_nibbles() {
        let mut row = [0_u8; Q4_0_ROW_BYTES];
        for block in 0..5 {
            row[block * 18..block * 18 + 2].copy_from_slice(&0x3c00_u16.to_le_bytes());
            for j in 0..16 {
                row[block * 18 + 2 + j] = (j as u8) | (((15 - j) as u8) << 4);
            }
        }
        let values = dequantize_q4_0(&row);
        assert_eq!(values[0], -8.0);
        assert_eq!(values[15], 7.0);
        assert_eq!(values[16], 7.0);
        assert_eq!(values[31], -8.0);
        assert_eq!(f16_to_f32(0x0001), f32::from_bits(0x3380_0000));
        assert_eq!(f16_to_f32(0x8001), -f32::from_bits(0x3380_0000));
    }
}
