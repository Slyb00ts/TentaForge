// =============================================================================
// File: stream_side_rows.rs
// Description: The Metal Stream program's side rows (ABI 78, group 50; TF-P02-140 phase 3, slice 4): the n-gram table's
//              rows the host staged for the next step word, admitted against the table's heads and encoding and
//              decoded on the host to the `f32` values the n-gram layer's products read, a pass's rows in its order.
// Example: side.stage(rows)?; side.decode(&keys, &mut values)?;
// =============================================================================

//! **The host decodes** (the coordinator, 2026-12-09; AMD's road): the payload is the table's rows as the file stores
//! them (`tenta_pool_runtime::side_rows` reads them), and each is decoded by the shared definition
//! (`tenta_ngram::RowEncoding::decode`) into the buffer the key and value products read. On one memory the decode writes
//! the device's buffer in place, so it costs no copy.

use crate::refusal::{AppleRefusal, AppleResult};
use tenta_device::plugin::repr::{SideRowKey, StepSideRows};
use tenta_ngram::RowEncoding;

/// **The side rows of a routed-stream workspace**: the table's encoding, heads and row width, and the rows last staged.
#[derive(Debug)]
pub(crate) struct StreamSideRows {
    encoding: RowEncoding,
    heads: u32,
    width: usize,
    row_bytes: usize,
    staged: Option<StepSideRows>,
}

fn refused(reason: String) -> AppleRefusal {
    AppleRefusal::InputRefused(reason)
}

impl StreamSideRows {
    /// The side rows of a table of `heads` rows a token, each `width` values in `encoding`.
    ///
    /// # Errors
    ///
    /// [`AppleRefusal::ModelManifest`] for no head, or a width the encoding does not hold in whole blocks.
    pub(crate) fn new(encoding: RowEncoding, heads: u32, width: usize) -> AppleResult<Self> {
        let row_bytes = encoding.row_bytes(width).map_err(|error| {
            AppleRefusal::ModelManifest(format!(
                "an n-gram row of {width} values in {}: {error}",
                encoding.name()
            ))
        })?;
        if heads == 0 || width == 0 {
            return Err(AppleRefusal::ModelManifest(format!(
                "an n-gram table of {heads} heads of {width} values"
            )));
        }
        Ok(Self {
            encoding,
            heads,
            width,
            row_bytes,
            staged: None,
        })
    }

    /// Values a step row's decoded side rows take: its heads' rows, head after head.
    pub(crate) const fn values(&self) -> usize {
        self.heads as usize * self.width
    }

    /// **The rows of the next step word** (`stage_side_rows`), replacing any staged before; nothing is kept on a
    /// refusal.
    ///
    /// # Errors
    ///
    /// [`AppleRefusal::InputRefused`] for rows of another count or size than the table's.
    pub(crate) fn stage(&mut self, rows: StepSideRows) -> AppleResult<()> {
        self.admit(&rows)?;
        self.staged = Some(rows);
        Ok(())
    }

    /// Rows of the table's count and size, or the refusal that names both.
    fn admit(&self, rows: &StepSideRows) -> AppleResult<()> {
        if rows.heads() != self.heads || rows.row_bytes() as usize != self.row_bytes {
            return Err(refused(format!(
                "side rows of {} heads of {} bytes; the n-gram table's are {} of {} ({})",
                rows.heads(),
                rows.row_bytes(),
                self.heads,
                self.row_bytes,
                self.encoding.name()
            )));
        }
        Ok(())
    }

    /// **A pass's rows decoded**: for each of `keys` in order, its staged rows decoded into its [`Self::values`] of
    /// `into`.
    ///
    /// # Errors
    ///
    /// [`AppleRefusal::InputRefused`] for nothing staged, a key no staged row is (by its seat, token and position),
    /// or an `into` of another length; nothing is decoded then.
    pub(crate) fn decode(&self, keys: &[SideRowKey], into: &mut [f32]) -> AppleResult<()> {
        let staged = self
            .staged
            .as_ref()
            .ok_or_else(|| refused("a routed-stream pass with no side rows staged".to_owned()))?;
        let keys: Vec<Option<SideRowKey>> = keys.iter().copied().map(Some).collect();
        self.decode_from(staged, &keys, into)
    }

    /// **The rows staged behind a chained round decoded** (ABI 79): [`Self::decode`] over `rows` in place of the rows
    /// staged for the next step word, a key that is `None` (a row whose previous pick was no token) leaving its values
    /// as they were.
    ///
    /// # Errors
    ///
    /// [`AppleRefusal::InputRefused`] for rows of another count or size than the table's, a key no row is, or an `into`
    /// of another length; nothing is decoded then.
    pub(crate) fn decode_behind(
        &self,
        rows: &StepSideRows,
        keys: &[Option<SideRowKey>],
        into: &mut [f32],
    ) -> AppleResult<()> {
        self.admit(rows)?;
        self.decode_from(rows, keys, into)
    }

    fn decode_from(
        &self,
        staged: &StepSideRows,
        keys: &[Option<SideRowKey>],
        into: &mut [f32],
    ) -> AppleResult<()> {
        let values = self.values();
        if into.len() != keys.len() * values {
            return Err(refused(format!(
                "{} values for the side rows of {} rows of {values}",
                into.len(),
                keys.len()
            )));
        }
        // **each key's row, found once** (`StepSideRows::row_of`'s first match, by one map of the payload's keys): a
        // pass's rows looked up one search a row cost 3 ms a 4,096-row pass on the serving loop
        let mut first_of: std::collections::HashMap<SideRowKey, usize> =
            std::collections::HashMap::with_capacity(staged.keys().len());
        for (index, key) in staged.keys().iter().enumerate() {
            first_of.entry(*key).or_insert(index);
        }
        let rows = keys
            .iter()
            .map(|key| {
                key.map(|key| {
                    first_of
                        .get(&key)
                        .and_then(|index| staged.row(*index))
                        .ok_or_else(|| {
                            refused(format!(
                                "no side rows staged for seat {}, token {}, position {}",
                                key.slot, key.token, key.position
                            ))
                        })
                })
                .transpose()
            })
            .collect::<AppleResult<Vec<Option<&[u8]>>>>()?;
        // **the rows decoded over the host's cores** (each row by the shared definition, so the values are the one
        // thread's bits): one thread took 8 ms a 4,096-row pass of the MLX affine table before the pass was encoded
        let (row_bytes, width, encoding) = (self.row_bytes, self.width, self.encoding);
        let decode_rows = |rows: &[Option<&[u8]>], into: &mut [f32]| -> AppleResult<()> {
            for (bytes, out) in rows.iter().zip(into.chunks_exact_mut(values)) {
                let Some(bytes) = bytes else {
                    continue;
                };
                for (part, head) in bytes
                    .chunks_exact(row_bytes)
                    .zip(out.chunks_exact_mut(width))
                {
                    encoding
                        .decode(part, head)
                        .map_err(|error| refused(format!("a side row: {error}")))?;
                }
            }
            Ok(())
        };
        let lanes = host_lanes(rows.len(), SIDE_ROWS_A_LANE);
        if lanes <= 1 {
            return decode_rows(&rows, into);
        }
        let per = rows.len().div_ceil(lanes);
        std::thread::scope(|scope| {
            let workers: Vec<_> = rows
                .chunks(per)
                .zip(into.chunks_mut(per * values))
                .map(|(rows, into)| scope.spawn(move || decode_rows(rows, into)))
                .collect();
            workers.into_iter().try_for_each(|worker| {
                worker.join().unwrap_or_else(|_| {
                    Err(refused("a side rows' decode thread panicked".to_owned()))
                })
            })
        })
    }
}

/// **The fewest rows a host thread of a pass's side-row decode takes**: below it the rows are decoded on the caller's
/// thread (a decode step's few rows, where a thread's start would outweigh its share).
const SIDE_ROWS_A_LANE: usize = 256;

/// **The host threads a pass's per-row work of `items` takes**: one per `floor` items, at most the host's cores and
/// eight, at least one.
pub(crate) fn host_lanes(items: usize, floor: usize) -> usize {
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    (items / floor.max(1)).clamp(1, cores.clamp(1, 8))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(slot: u32, token: u32, position: u64) -> SideRowKey {
        SideRowKey {
            slot,
            token,
            position,
        }
    }

    /// One `Q4_0` block of 32 values: scale `d` (a half), codes `codes[j]` for element `j` (low nibbles first).
    fn q4_0_block(scale: u16, codes: [u8; 32]) -> Vec<u8> {
        let mut block = scale.to_le_bytes().to_vec();
        block.extend((0..16).map(|j| codes[j] | (codes[j + 16] << 4)));
        block
    }

    #[test]
    fn a_passs_rows_are_decoded_in_its_order() {
        // two heads of 32 values in Q4_0, scale 0.5 (0x3800)
        let mut side = StreamSideRows::new(RowEncoding::Q4_0, 2, 32).expect("a table");
        assert_eq!(side.values(), 64);
        let codes = |base: u8| -> [u8; 32] { std::array::from_fn(|j| (base + j as u8) % 16) };
        let keys = vec![key(3, 70, 9), key(0, 12, 0)];
        let mut bytes = Vec::new();
        for base in [1, 2, 3, 4] {
            bytes.extend(q4_0_block(0x3800, codes(base)));
        }
        let rows = StepSideRows::new(keys.clone(), 2, 18, bytes).expect("a payload");
        side.stage(rows).expect("staged");
        // the pass reads the second key first
        let mut into = vec![0.0_f32; 2 * 64];
        side.decode(&[keys[1], keys[0]], &mut into)
            .expect("decoded");
        let value = |base: u8, j: usize| 0.5 * (f32::from((base + j as u8) % 16) - 8.0);
        for j in 0..32 {
            assert_eq!(into[j], value(3, j), "key 1, head 0");
            assert_eq!(into[32 + j], value(4, j), "key 1, head 1");
            assert_eq!(into[64 + j], value(1, j), "key 0, head 0");
            assert_eq!(into[96 + j], value(2, j), "key 0, head 1");
        }
    }

    #[test]
    fn a_stage_or_a_pass_the_table_does_not_hold_is_refused_by_name() {
        let mut side = StreamSideRows::new(RowEncoding::F32, 1, 4).expect("a table");
        let mut into = vec![0.0_f32; 4];
        let refusal = side
            .decode(&[key(0, 1, 0)], &mut into)
            .expect_err("nothing staged");
        assert!(
            refusal.to_string().contains("no side rows staged"),
            "{refusal}"
        );
        let wrong = StepSideRows::new(vec![key(0, 1, 0)], 2, 16, vec![0; 32]).expect("a payload");
        let refusal = side.stage(wrong).expect_err("two heads");
        assert!(
            refusal
                .to_string()
                .contains("the n-gram table's are 1 of 16"),
            "{refusal}"
        );
        let bytes: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let rows = StepSideRows::new(vec![key(0, 1, 0)], 1, 16, bytes).expect("a payload");
        side.stage(rows).expect("staged");
        side.decode(&[key(0, 1, 0)], &mut into).expect("decoded");
        assert_eq!(into, [1.0, 2.0, 3.0, 4.0]);
        let refusal = side
            .decode(&[key(0, 2, 0)], &mut into)
            .expect_err("another token");
        assert!(
            refusal.to_string().contains("seat 0, token 2, position 0"),
            "{refusal}"
        );
        assert!(side.decode(&[key(0, 1, 0)], &mut [0.0; 3]).is_err());
        assert!(StreamSideRows::new(RowEncoding::Q4_0, 1, 30).is_err());
        assert!(StreamSideRows::new(RowEncoding::F32, 0, 4).is_err());
    }

    /// **Mutation caught.** A lane that decodes another lane's rows, a key found at its last match, or a row skipped
    /// past a lane's end each break the comparison with each row's own decode.
    #[test]
    fn a_long_pass_decoded_over_threads_is_each_rows_own_decode() {
        let rows = 1_500_usize;
        let mut side = StreamSideRows::new(RowEncoding::Q4_0, 2, 32).expect("a table");
        let values = side.values();
        // every row's two blocks differ: a scale and codes of their own
        let block = |row: usize, head: usize| -> Vec<u8> {
            let scale = 0x3000_u16 + ((row * 7 + head * 3) % 1_024) as u16;
            q4_0_block(
                scale,
                std::array::from_fn(|j| ((row + head * 5 + j) % 16) as u8),
            )
        };
        let staged_keys: Vec<SideRowKey> = (0..rows)
            .map(|row| key(1, row as u32 % 97, row as u64))
            .collect();
        let mut bytes = Vec::new();
        for row in 0..rows {
            bytes.extend(block(row, 0));
            bytes.extend(block(row, 1));
        }
        side.stage(
            StepSideRows::new(staged_keys.clone(), 2, 18, bytes.clone()).expect("a payload"),
        )
        .expect("staged");
        // the pass names the rows out of the payload's order
        let order: Vec<usize> = (0..rows).map(|at| (at * 389) % rows).collect();
        let keys: Vec<SideRowKey> = order.iter().map(|row| staged_keys[*row]).collect();
        let mut into = vec![f32::NAN; rows * values];
        side.decode(&keys, &mut into).expect("decoded");
        for (at, row) in order.iter().enumerate() {
            let mut own = vec![0.0_f32; values];
            for head in 0..2 {
                RowEncoding::Q4_0
                    .decode(&block(*row, head), &mut own[head * 32..(head + 1) * 32])
                    .expect("a row");
            }
            let got = &into[at * values..(at + 1) * values];
            assert!(
                own.iter().zip(got).all(|(a, b)| a.to_bits() == b.to_bits()),
                "row {row} at {at}"
            );
        }
    }
}
