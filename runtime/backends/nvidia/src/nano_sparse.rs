// =============================================================================
// File: nano_sparse.rs
// Description: Rank-local FP8 target cache for Nano sparse attention.
// Example: cache.store(layer, position, &row)?;
// =============================================================================

use crate::driver::{CLASS_GRANULE, Card, DeviceBuffer, DeviceView};
use crate::engine::EngineError;
use std::ops::Range;
use std::slice::from_ref;
use std::sync::Arc;
use tenta_device::plugin::repr::PrecisionRoleRepr;
use tenta_tensor_parallel::nemochonk::{
    SparsePlanes, seat_state, sparse_backing, sparse_before, stage_backing, target_sparse_row,
};
use tenta_tensor_parallel::partition::{GRID_BLOCK_POSITIONS, slice_positions};

/// Normalize one row of the index in binary64: its mean and its variance are summed in the order of the row. The program
/// `index_norm` has the same bits.
pub(crate) fn normalize(x: &[f32], gain: &[f32], bias: &[f32]) -> Result<Vec<f32>, EngineError> {
    if x.is_empty() || x.len() != gain.len() || x.len() != bias.len() {
        return Err("invalid Nano sparse input".into());
    }
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / x.len() as f64;
    let var = x
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / x.len() as f64;
    let denom = (var + 1e-6).sqrt();
    Ok(x.iter()
        .zip(gain)
        .zip(bias)
        .map(|((&a, &g), &b)| ((f64::from(a) - mean) / denom * f64::from(g) + f64::from(b)) as f32)
        .collect())
}

/// The rows of a block that one rank owns, and the place of the first of them in the rank's planes. Compaction
/// keeps the order of a rank's positions and leaves no gap, so they follow each other there.
fn own_run(
    [rank, ranks]: [usize; 2],
    capacity: usize,
    layer: usize,
    first: usize,
    count: usize,
) -> Result<(usize, Vec<usize>), EngineError> {
    let mut start = 0;
    let mut own = Vec::new();
    for row in 0..count {
        let (owner, local) = target_sparse_row(layer, first.saturating_add(row), capacity, ranks)
            .map_err(|e| EngineError(e.to_string()))?;
        if owner != rank {
            continue;
        }
        if own.is_empty() {
            start = local;
        }
        if local != start + own.len() {
            return Err(EngineError("scattered Nano sparse rows".into()));
        }
        own.push(row);
    }
    Ok((start, own))
}

/// The planes that each rank holds of the sparse layers among `layers`. Only a card that holds every position is cut by
/// layers.
pub(crate) fn planes(
    layers: &Range<usize>,
    ranks: usize,
    capacity: usize,
    precision: (&[PrecisionRoleRepr], &[PrecisionRoleRepr]),
) -> Result<Vec<SparsePlanes>, EngineError> {
    if ranks == 1 {
        let one = stage_backing(capacity, layers, CLASS_GRANULE, precision);
        return one.map(|p| vec![p]).map_err(|e| EngineError(e.to_string()));
    }
    let all = sparse_backing(capacity, 0, &vec![CLASS_GRANULE; ranks], precision, None);
    let all = all.map_err(|e| EngineError(e.to_string()))?;
    Ok(all.into_iter().map(|(target, _)| target).collect())
}

/// One rank of a single seat. The caller owns the visible prefix and must
/// invalidate the group on a failed transfer before publishing any row.
pub struct NanoSparse {
    rank: usize,
    ranks: usize,
    capacity: usize,
    stride: usize,
    /// The plane rows of the sparse layers before those that the card holds.
    before: usize,
    planes: Option<[DeviceBuffer; 3]>,
}

impl NanoSparse {
    pub fn allocate(
        card: &Arc<Card>,
        [rank, ranks]: [usize; 2],
        layers: &Range<usize>,
        capacity: usize,
        precision: (&[PrecisionRoleRepr], &[PrecisionRoleRepr]),
        free: u64,
    ) -> Result<(Self, u64), EngineError> {
        let invalid = || EngineError("invalid Nano sparse rank".into());
        let seats = seat_state(capacity, ranks).map_err(|e| EngineError(e.to_string()))?;
        let stride = seats
            .get(rank)
            .ok_or_else(invalid)?
            .positions
            .next_multiple_of(GRID_BLOCK_POSITIONS);
        let before = sparse_before(layers.start).map_err(|e| EngineError(e.to_string()))? * stride;
        let prices = planes(layers, ranks, capacity, precision)?;
        let price = *prices.get(rank).ok_or_else(invalid)?;
        let left = price.debit(free).map_err(|e| EngineError(e.to_string()))?;
        let planes = if stride == 0 {
            None
        } else {
            Some([
                card.alloc(price.keys as usize)?,
                card.alloc(price.values as usize)?,
                card.alloc(price.index as usize)?,
            ])
        };
        Ok((
            Self {
                rank,
                ranks,
                capacity,
                stride,
                before,
                planes,
            },
            left,
        ))
    }

    fn buffers(&self) -> Result<&[DeviceBuffer; 3], EngineError> {
        self.planes
            .as_ref()
            .ok_or_else(|| EngineError("empty Nano sparse rank".into()))
    }

    /// Where a plane row of the whole target lies in the planes of the card.
    fn held(&self, row: usize) -> Result<usize, EngineError> {
        row.checked_sub(self.before)
            .ok_or_else(|| EngineError("a Nano layer of another stage".into()))
    }

    pub fn store(&self, layer: usize, position: usize, row: &[u8; 640]) -> Result<(), EngineError> {
        let (owner, _) = target_sparse_row(layer, position, self.capacity, self.ranks)
            .map_err(|e| EngineError(e.to_string()))?;
        if owner != self.rank {
            return Err(EngineError("wrong Nano sparse write owner".into()));
        }
        self.store_rows(layer, position, from_ref(row))
    }

    /// Store those of the consecutive rows from `first` on that this rank owns, with one write a plane. Every
    /// row is checked before the first write, whoever owns it.
    pub(crate) fn store_rows(
        &self,
        layer: usize,
        first: usize,
        rows: &[[u8; 640]],
    ) -> Result<(), EngineError> {
        if rows.as_flattened().iter().any(|byte| byte & 0x7f == 0x7f) {
            return Err(EngineError("nonfinite Nano FP8 cache row".into()));
        }
        let place = [self.rank, self.ranks];
        let (start, own) = own_run(place, self.capacity, layer, first, rows.len())?;
        if own.is_empty() {
            return Ok(());
        }
        let start = self.held(start)?;
        let [k, v, index] = self.buffers()?;
        for (plane, from, width) in [(k, 0, 256), (v, 256, 256), (index, 512, 128)] {
            let mut bytes = Vec::with_capacity(own.len() * width);
            for &row in &own {
                bytes.extend_from_slice(&rows[row][from..from + width]);
            }
            plane.view(start * width, bytes.len())?.write(&bytes)?;
        }
        Ok(())
    }

    /// Return only the visible local prefix, excluding allocator padding and
    /// rejected speculative rows. Empty slices do not participate in reads.
    pub fn visible(
        &self,
        layer: usize,
        length: usize,
    ) -> Result<Option<[DeviceView<'_>; 3]>, EngineError> {
        target_sparse_row(
            layer,
            length
                .checked_sub(1)
                .ok_or_else(|| EngineError("empty Nano prefix".into()))?,
            self.capacity,
            self.ranks,
        )
        .map_err(|e| EngineError(e.to_string()))?;
        let count = slice_positions(length, self.rank, self.ranks);
        if count == 0 {
            return Ok(None);
        }
        let (_, base) = target_sparse_row(
            layer,
            self.rank * GRID_BLOCK_POSITIONS,
            self.capacity,
            self.ranks,
        )
        .map_err(|e| EngineError(e.to_string()))?;
        if count > self.stride {
            return Err(EngineError("Nano prefix exceeds slice".into()));
        }
        let base = self.held(base)?;
        let [k, v, index] = self.buffers()?;
        Ok(Some([
            k.view(base * 256, count * 256)?,
            v.view(base * 256, count * 256)?,
            index.view(base * 128, count * 128)?,
        ]))
    }
}

/// A single MTP layer. The allowances are residual bytes after target placement.
/// Only the prefix up to the last complete three-plane write can be read.
pub struct NanoMtpCache {
    ranks: Vec<Option<[DeviceBuffer; 3]>>,
    capacity: usize,
    length: usize,
    lost: bool,
}

impl NanoMtpCache {
    pub fn allocate(
        cards: &[Arc<Card>],
        free: &[u64],
        capacity: usize,
        target: (&[PrecisionRoleRepr], &[PrecisionRoleRepr]),
        draft: (&[PrecisionRoleRepr], &[PrecisionRoleRepr]),
    ) -> Result<(Self, Vec<u64>), EngineError> {
        if cards.is_empty()
            || cards.len() != free.len()
            || cards.iter().enumerate().any(|(i, c)| {
                cards[..i]
                    .iter()
                    .any(|old| old.info().ordinal == c.info().ordinal)
            })
        {
            return Err(EngineError("invalid Nano MTP card grid".into()));
        }
        let prices = sparse_backing(
            capacity,
            0,
            &vec![CLASS_GRANULE; cards.len()],
            target,
            Some(draft),
        )
        .map_err(|e| EngineError(e.to_string()))?;
        let left = prices
            .iter()
            .zip(free)
            .map(|((_, p), &limit)| p.debit(limit).map_err(|e| EngineError(e.to_string())))
            .collect::<Result<Vec<_>, _>>()?;
        let mut ranks = Vec::with_capacity(cards.len());
        for (card, (_, p)) in cards.iter().zip(prices) {
            ranks.push(if p.keys == 0 {
                None
            } else {
                Some([
                    card.alloc(p.keys as usize)?,
                    card.alloc(p.values as usize)?,
                    card.alloc(p.index as usize)?,
                ])
            });
        }
        Ok((
            Self {
                ranks,
                capacity,
                length: 0,
                lost: false,
            },
            left,
        ))
    }

    pub fn truncate(&mut self, keep: usize) -> Result<(), EngineError> {
        if self.lost || keep > self.length {
            return Err(EngineError("invalid Nano MTP prefix".into()));
        }
        self.length = keep;
        Ok(())
    }

    pub fn append(&mut self, position: usize, input: &[f32; 640]) -> Result<(), EngineError> {
        if self.lost || position != self.length {
            return Err(EngineError("invalid Nano MTP position".into()));
        }
        let (rank, row) = tenta_tensor_parallel::nemochonk::mtp_sparse_row(
            position,
            self.capacity,
            self.ranks.len(),
        )
        .map_err(|e| EngineError(e.to_string()))?;
        let bytes = tenta_numerics::nano_cache::mtp_row(input)
            .ok_or_else(|| EngineError("invalid Nano MTP row".into()))?;
        let [k, v, index] = self.ranks[rank]
            .as_ref()
            .ok_or_else(|| EngineError("empty Nano MTP owner".into()))?;
        self.lost = true;
        k.view(row * 512, 512)?.write(&bytes[..512])?;
        v.view(row * 512, 512)?.write(&bytes[512..1024])?;
        index.view(row * 128, 128)?.write(&bytes[1024..])?;
        self.length += 1;
        self.lost = false;
        Ok(())
    }

    /// Copy the visible, compact prefix into exact-sized caller buffers.
    /// No writable device handle escapes the cache.
    pub fn read_prefix(&self, rank: usize, output: [&mut [u8]; 3]) -> Result<(), EngineError> {
        let Some(views) = self.visible(rank)? else {
            return if output.iter().all(|v| v.is_empty()) {
                Ok(())
            } else {
                Err(EngineError(
                    "nonempty output for empty Nano MTP slice".into(),
                ))
            };
        };
        if views.iter().zip(&output).any(|(v, o)| v.len() != o.len()) {
            return Err(EngineError("wrong Nano MTP output length".into()));
        }
        for (view, bytes) in views.iter().zip(output) {
            view.read(bytes)?;
        }
        Ok(())
    }

    fn visible(&self, rank: usize) -> Result<Option<[DeviceView<'_>; 3]>, EngineError> {
        if self.lost || rank >= self.ranks.len() {
            return Err(EngineError("invalid Nano MTP read".into()));
        }
        let count = slice_positions(self.length, rank, self.ranks.len());
        if count == 0 {
            return Ok(None);
        }
        let [k, v, index] = self.ranks[rank]
            .as_ref()
            .ok_or_else(|| EngineError("empty Nano MTP owner".into()))?;
        Ok(Some([
            k.view(0, count * 512)?,
            v.view(0, count * 512)?,
            index.view(0, count * 128)?,
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::Driver;

    /// Every row of a block lies in exactly one run, at the place where a one-row store puts it.
    #[test]
    fn a_blocks_rows_are_one_run_on_each_rank() {
        for ranks in 1..=6 {
            for (first, count) in [(0, 64), (39, 1), (5, 59), (2040, 8), (2048, 64), (4031, 64)] {
                let mut seen = vec![0; count];
                for rank in 0..ranks {
                    let (start, own) = own_run([rank, ranks], 4096, 36, first, count).unwrap();
                    for (place, row) in (start..).zip(own) {
                        let one = target_sparse_row(36, first + row, 4096, ranks).unwrap();
                        assert_eq!(one, (rank, place));
                        seen[row] += 1;
                    }
                }
                assert!(seen.iter().all(|&n| n == 1), "{ranks} {first}");
            }
            assert!(own_run([0, ranks], 4096, 36, 4090, 7).is_err());
            assert!(own_run([0, ranks], 4096, 35, 0, 1).is_err());
            assert!(own_run([0, ranks], 4096, 36, usize::MAX, 2).is_err());
        }
    }

    /// A block's rows against one-row stores over four ranks of one card, read back byte for byte.
    #[test]
    #[ignore = "opens card 0"]
    fn a_block_store_leaves_the_bytes_of_one_row_stores() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let plan = [KV_CACHE_KEY, KV_CACHE_VALUE].map(|role| {
            PrecisionRoleRepr::request(role, PrecisionRoleRepr::REQUIRED, PLAN_FP8_E4M3, [0; 4])
        });
        let rows: Vec<[u8; 640]> = (0..150)
            .map(|row| std::array::from_fn(|i| ((row * 31 + i * 7) % 120) as u8))
            .collect();
        for ranks in [1, 4] {
            for rank in 0..ranks {
                let make = || {
                    let free = 3 * CLASS_GRANULE;
                    NanoSparse::allocate(&card, [rank, ranks], &(0..40), 150, (&plan, &plan), free)
                        .unwrap()
                        .0
                };
                let [one, block] = [make(), make()];
                for (position, row) in rows.iter().enumerate() {
                    if target_sparse_row(7, position, 150, ranks).unwrap().0 == rank {
                        one.store(7, position, row).unwrap();
                    }
                }
                for (at, part) in [(0, 39), (39, 25), (64, 64), (128, 22)] {
                    block.store_rows(7, at, &rows[at..at + part]).unwrap();
                }
                let read = |seat: &NanoSparse| {
                    seat.visible(7, 150).unwrap().unwrap().map(|view| {
                        let mut bytes = vec![0; view.len()];
                        view.read(&mut bytes).unwrap();
                        bytes
                    })
                };
                assert_eq!(read(&one), read(&block), "rank {rank} of {ranks}");
                let mut bad = rows[..40].to_vec();
                bad[39][639] = 0xff;
                assert!(block.store_rows(7, 0, &bad).is_err());
                assert_eq!(read(&one), read(&block), "refused rows have no effect");
            }
        }
    }
    use tenta_core_types::encoding_code::PLAN_FP8_E4M3;
    use tenta_device::plugin::repr::precision_role::{KV_CACHE_KEY, KV_CACHE_VALUE};

    #[test]
    #[ignore = "opens card 0"]
    fn sparse_prefix_excludes_rejected_rows_and_empty_slices() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let plan = [KV_CACHE_KEY, KV_CACHE_VALUE].map(|role| {
            PrecisionRoleRepr::request(role, PrecisionRoleRepr::REQUIRED, PLAN_FP8_E4M3, [0; 4])
        });
        let make =
            |rank, free| NanoSparse::allocate(&card, [rank, 4], &(0..40), 33, (&plan, &plan), free);
        let price = 3 * CLASS_GRANULE;
        assert!(make(0, price - 1).is_err());
        assert!(make(4, price).is_err());
        let (empty, left) = make(3, 0).unwrap();
        assert_eq!(left, 0);
        assert!(empty.visible(3, 33).unwrap().is_none());
        assert!(empty.store(3, 32, &[0; 640]).is_err());
        let (first, left) = make(0, price).unwrap();
        assert_eq!(left, 0);
        assert!(first.store(3, 16, &[0; 640]).is_err());
        assert!(first.store(4, 0, &[0; 640]).is_err());
        assert!(first.visible(3, 0).is_err());
        assert!(first.visible(3, 34).is_err());
        let (tail, _) = make(2, price).unwrap();
        assert!(tail.visible(36, 32).unwrap().is_none());
        assert!(tail.store(36, 33, &[0; 640]).is_err());
        let check = |seat: &NanoSparse, layer, n, size: usize, stamp: u8| {
            let views = seat.visible(layer, n).unwrap().unwrap();
            for (i, (view, width)) in views.iter().zip([256usize, 256, 128]).enumerate() {
                assert_eq!(view.len(), size * width);
                let mut bytes = vec![0; view.len()];
                view.read(&mut bytes).unwrap();
                assert!(bytes.iter().all(|&b| b == stamp + i as u8));
            }
        };
        let row = |stamp: u8| std::array::from_fn(|i| stamp + (i / 256) as u8);
        for p in 0..16 {
            first.store(3, p, &row(1)).unwrap();
            first.store(36, p, &row(5)).unwrap();
        }
        for offset in [0, 255, 256, 511, 512, 639] {
            for invalid in [0x7f, 0xff] {
                let mut bad = row(9);
                bad[offset] = invalid;
                assert!(first.store(3, 0, &bad).is_err());
                check(&first, 3, 16, 16, 1);
            }
        }
        check(&first, 3, 15, 15, 1);
        check(&first, 36, 33, 16, 5);
        tail.store(36, 32, &row(9)).unwrap();
        check(&tail, 36, 33, 1, 9);
        assert!(tail.visible(36, 32).unwrap().is_none());
        tail.store(36, 32, &row(12)).unwrap();
        check(&tail, 36, 33, 1, 12);
    }

    #[test]
    #[ignore = "opens card 0"]
    fn draft_prefix_cannot_restore_a_discarded_suffix() {
        use tenta_core_types::encoding_code::PLAN_FP16;
        let card = Driver::load().unwrap().open(0).unwrap();
        let plan = |encoding| {
            [KV_CACHE_KEY, KV_CACHE_VALUE].map(|role| {
                PrecisionRoleRepr::request(role, PrecisionRoleRepr::REQUIRED, encoding, [0; 4])
            })
        };
        let target = plan(PLAN_FP8_E4M3);
        let draft = plan(PLAN_FP16);
        let make = |bytes| {
            NanoMtpCache::allocate(
                std::slice::from_ref(&card),
                &[bytes],
                2,
                (&target, &target),
                (&draft, &draft),
            )
        };
        let price = 3 * CLASS_GRANULE;
        assert!(make(price - 1).is_err());
        let (mut cache, left) = make(price).unwrap();
        assert_eq!(left, [0]);
        assert!(cache.append(1, &[1.; 640]).is_err());
        cache.append(0, &[1.; 640]).unwrap();
        cache.append(1, &[2.; 640]).unwrap();
        cache.truncate(1).unwrap();
        assert!(cache.truncate(2).is_err());
        let mut keys = [0; 1024];
        let mut values = [0; 1024];
        let mut index = [0; 256];
        assert!(
            cache
                .read_prefix(0, [&mut keys, &mut values, &mut index])
                .is_err()
        );
        assert!(cache.append(1, &[f32::NAN; 640]).is_err());
        cache.append(1, &[3.; 640]).unwrap();
        cache
            .read_prefix(0, [&mut keys, &mut values, &mut index])
            .unwrap();
        for (i, value) in [1., 3.].into_iter().enumerate() {
            let expected = tenta_numerics::nano_cache::mtp_row(&[value; 640]).unwrap();
            assert_eq!(keys[i * 512..][..512], expected[..512]);
            assert_eq!(values[i * 512..][..512], expected[512..1024]);
            assert_eq!(index[i * 128..][..128], expected[1024..]);
        }
    }
}

#[path = "nano_prediction.rs"]
pub mod prediction;
